# -*- coding: utf-8 -*-
"""End-to-end security closure tests for manual trading (paper & live).

Verifies:
1. Session gate: fails closed when auth is disabled (403), 401 without login,
   and refuses forged Host/Origin/Referer local scripts.
2. Session binding: an approval token issued to session A cannot be redeemed by session B.
3. Live TOTP: live approvals require a valid RFC 6238 6-digit TOTP code.
4. Live hard notional caps: per-order ($5,000) & daily ($15,000) caps cannot be loosened by env.
5. Live market-order restriction: live mode forbids market orders; paper still allows them.
6. Live key physical isolation: requires chmod 600 isolated file; refuses 0644 and raw .env by default.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.v1.endpoints import manual_trading
from src import auth
from src.services import totp_service
from src.services import trade_approval_service as approval

TEST_TOTP_SECRET = "JBSWY3DPEHPK3PXP"


class TradingSecurityClosureTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._env_backup = {
            k: os.environ.get(k)
            for k in (
                "TRADE_APPROVAL_DB_PATH",
                "DSA_ALPACA_LIVE_TOTP_SECRET",
                "DSA_ALPACA_LIVE_CREDENTIALS_FILE",
                "DSA_ALPACA_LIVE_ALLOW_ENV_FALLBACK",
                "DSA_ALPACA_LIVE_MAX_ORDER_NOTIONAL",
                "DSA_ALPACA_LIVE_MAX_DAILY_NOTIONAL",
                "DSA_ALPACA_LIVE_KEY_ID",
                "DSA_ALPACA_LIVE_SECRET_KEY",
            )
        }
        os.environ["TRADE_APPROVAL_DB_PATH"] = os.path.join(self._tmp.name, "approval_ledger.db")
        for k in (
            "DSA_ALPACA_LIVE_TOTP_SECRET",
            "DSA_ALPACA_LIVE_CREDENTIALS_FILE",
            "DSA_ALPACA_LIVE_ALLOW_ENV_FALLBACK",
            "DSA_ALPACA_LIVE_MAX_ORDER_NOTIONAL",
            "DSA_ALPACA_LIVE_MAX_DAILY_NOTIONAL",
            "DSA_ALPACA_LIVE_KEY_ID",
            "DSA_ALPACA_LIVE_SECRET_KEY",
        ):
            os.environ.pop(k, None)
        manual_trading._session_credentials.clear()
        app = FastAPI()
        app.include_router(manual_trading.router)
        self.app = app
        self.origin = {"Origin": "http://localhost"}

    def tearDown(self):
        manual_trading._session_credentials.clear()
        for k, v in self._env_backup.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self._tmp.cleanup()

    def _client(self, cookie: str | None = None) -> TestClient:
        c = TestClient(self.app, base_url="http://localhost", client=("127.0.0.1", 1234))
        if cookie:
            c.cookies.set(auth.COOKIE_NAME, cookie)
        return c

    def test_forged_local_script_blocked_when_auth_disabled(self):
        client = self._client()
        with patch.object(auth, "is_auth_enabled", return_value=False):
            r = client.post(
                "/paper/intents",
                json={"symbol": "AAPL", "side": "buy", "quantity": 1, "limit_price": "150.00"},
                headers={"Origin": "http://localhost", "Referer": "http://localhost/"},
            )
            self.assertEqual(r.status_code, 403)

    def test_unauthenticated_client_blocked_with_401_when_auth_enabled(self):
        client = self._client()
        with patch.object(auth, "is_auth_enabled", return_value=True), \
             patch.object(auth, "verify_session", return_value=False):
            r = client.post(
                "/paper/intents",
                json={"symbol": "AAPL", "side": "buy", "quantity": 1, "limit_price": "150.00"},
                headers=self.origin,
            )
            self.assertEqual(r.status_code, 401)

    def test_all_trading_reads_require_a_signed_in_admin_session(self):
        client = self._client()
        endpoints = ("account", "status", "orders", "positions", "approval-rules",
                     "intents", "intents/test-intent", "audit")
        with patch.object(manual_trading, "trading_request") as broker:
            for auth_enabled, expected in ((False, 403), (True, 401)):
                with patch.object(auth, "is_auth_enabled", return_value=auth_enabled):
                    for mode in ("paper", "live"):
                        for endpoint in endpoints:
                            with self.subTest(mode=mode, endpoint=endpoint, auth_enabled=auth_enabled):
                                response = client.get(f"/{mode}/{endpoint}", headers=self.origin)
                                self.assertEqual(response.status_code, expected, response.text)
            broker.assert_not_called()

    def test_approval_token_bound_to_issuing_session(self):
        client_a = self._client("session-cookie-A")
        client_b = self._client("session-cookie-B")
        with patch.object(auth, "is_auth_enabled", return_value=True), \
             patch.object(auth, "verify_session", return_value=True), \
             patch.object(manual_trading, "trading_request") as broker:
            intent = client_a.post(
                "/paper/intents",
                json={"symbol": "AAPL", "side": "buy", "quantity": 1, "limit_price": "150.00"},
                headers=self.origin,
            ).json()["intent"]
            approved = client_a.post(
                f"/paper/intents/{intent['id']}/approve",
                json={
                    "symbol": "AAPL", "side": "buy", "quantity": 1, "limit_price": "150.00",
                    "order_type": "limit", "acknowledgement": approval.PAPER_ACKNOWLEDGEMENT,
                },
                headers=self.origin,
            )
            self.assertEqual(approved.status_code, 200, approved.text)
            token = approved.json()["approval_token"]
            with closing(approval._prepared_connection()) as conn:
                row = conn.execute(
                    "SELECT actor FROM trade_approvals WHERE intent_id = ?", (intent["id"],),
                ).fetchone()
            self.assertEqual(row["actor"], hashlib.sha256(b"session-cookie-A").hexdigest()[:16])

            # Session B cannot redeem Session A's token
            stolen = client_b.post(
                "/paper/orders",
                json={"intent_id": intent["id"], "approval_token": token},
                headers=self.origin,
            )
            self.assertEqual(stolen.status_code, 403)
            broker.assert_not_called()

            broker.side_effect = [
                None, {"class": "us_equity", "tradable": True}, {"id": "order-1", "status": "accepted"},
            ]
            submitted = client_a.post(
                "/paper/orders", json={"intent_id": intent["id"], "approval_token": token},
                headers=self.origin,
            )
            self.assertEqual(submitted.status_code, 200, submitted.text)

    def test_live_market_orders_are_forbidden_while_paper_allows_them(self):
        client = self._client("session-cookie-A")
        with patch.object(auth, "is_auth_enabled", return_value=True), \
             patch.object(auth, "verify_session", return_value=True):
            live_mkt = client.post(
                "/live/intents",
                json={"symbol": "AAPL", "side": "buy", "quantity": 1, "order_type": "market"},
                headers=self.origin,
            )
            self.assertEqual(live_mkt.status_code, 403)

            paper_mkt = client.post(
                "/paper/intents",
                json={"symbol": "AAPL", "side": "buy", "quantity": 1, "order_type": "market"},
                headers=self.origin,
            )
            self.assertEqual(paper_mkt.status_code, 200)

    def test_live_approval_requires_valid_totp_code(self):
        client = self._client("session-cookie-A")
        with patch.object(auth, "is_auth_enabled", return_value=True), \
             patch.object(auth, "verify_session", return_value=True):
            intent = client.post(
                "/live/intents",
                json={"symbol": "AAPL", "side": "buy", "quantity": 1, "limit_price": "150.00"},
                headers=self.origin,
            ).json()["intent"]
            base_body = {
                "symbol": "AAPL", "side": "buy", "quantity": 1, "limit_price": "150.00",
                "order_type": "limit", "acknowledgement": approval.LIVE_ACKNOWLEDGEMENT,
                "live_ack": "live",
            }
            # Without TOTP secret configured -> 403 fail closed
            self.assertEqual(
                client.post(f"/live/intents/{intent['id']}/approve", json=base_body, headers=self.origin).status_code,
                403,
            )
            # With TOTP secret configured, wrong code -> 403
            os.environ["DSA_ALPACA_LIVE_TOTP_SECRET"] = TEST_TOTP_SECRET
            self.assertEqual(
                client.post(
                    f"/live/intents/{intent['id']}/approve",
                    json={**base_body, "totp_code": "000000"},
                    headers=self.origin,
                ).status_code,
                403,
            )
            # With valid dynamic 6-digit TOTP -> 200
            valid_code = totp_service.generate_totp(TEST_TOTP_SECRET)
            ok = client.post(
                f"/live/intents/{intent['id']}/approve",
                json={**base_body, "totp_code": valid_code},
                headers=self.origin,
            )
            self.assertEqual(ok.status_code, 200, ok.text)

    def test_live_hard_notional_caps_cannot_be_loosened_by_env(self):
        os.environ["DSA_ALPACA_LIVE_MAX_ORDER_NOTIONAL"] = "999999"
        os.environ["DSA_ALPACA_LIVE_MAX_DAILY_NOTIONAL"] = "999999"
        self.assertEqual(approval.live_max_order_notional(), approval.LIVE_HARD_MAX_ORDER_NOTIONAL)
        self.assertEqual(approval.live_max_daily_notional(), approval.LIVE_HARD_MAX_DAILY_NOTIONAL)

        client = self._client("session-cookie-A")
        with patch.object(auth, "is_auth_enabled", return_value=True), \
             patch.object(auth, "verify_session", return_value=True):
            # 100 * 100 = $10,000 > $5,000 hard cap -> 403
            too_big = client.post(
                "/live/intents",
                json={"symbol": "AAPL", "side": "buy", "quantity": 100, "limit_price": "100.00"},
                headers=self.origin,
            )
            self.assertEqual(too_big.status_code, 403)

    def test_live_credentials_require_chmod_600_isolated_file(self):
        # Raw env vars alone are refused for live mode by default
        os.environ["DSA_ALPACA_LIVE_KEY_ID"] = "LIVE_KEY_ENV"
        os.environ["DSA_ALPACA_LIVE_SECRET_KEY"] = "LIVE_SECRET_ENV"
        self.assertIsNone(manual_trading.credential_source("live"))
        with self.assertRaises(manual_trading.HTTPException) as ctx:
            manual_trading.trading_headers("live")
        self.assertEqual(ctx.exception.status_code, 503)

        # World-readable file (0644) must be rejected
        cred_path = Path(self._tmp.name) / "live_creds.json"
        cred_path.write_text(
            json.dumps({
                "key_id": "LIVE_ISO_KEY",
                "secret_key": "LIVE_ISO_SECRET",
                "totp_secret": TEST_TOTP_SECRET,
            }),
            encoding="utf-8",
        )
        os.chmod(cred_path, 0o644)
        os.environ["DSA_ALPACA_LIVE_CREDENTIALS_FILE"] = str(cred_path)
        self.assertIsNone(manual_trading.credential_source("live"))
        with self.assertRaises(manual_trading.HTTPException) as ctx2:
            manual_trading.trading_headers("live")
        self.assertEqual(ctx2.exception.status_code, 503)

        # chmod 600 -> accepted and supplies both credentials and TOTP secret
        os.chmod(cred_path, 0o600)
        self.assertEqual(manual_trading.credential_source("live"), "isolated_file")
        headers = manual_trading.trading_headers("live")
        self.assertEqual(headers["APCA-API-KEY-ID"], "LIVE_ISO_KEY")
        self.assertEqual(totp_service.resolve_live_totp_secret(), TEST_TOTP_SECRET)


if __name__ == "__main__":
    unittest.main()

import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.v1.endpoints import manual_trading
from src import auth
from src.services import totp_service
from src.services import trade_approval_service as approval

_TEST_TOTP_SECRET = "JBSWY3DPEHPK3PXP"


class ApprovalGatedTradingTest(unittest.TestCase):
    """Every order must pass a real human approval gate before the broker."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        os.environ["TRADE_APPROVAL_DB_PATH"] = os.path.join(self._tmp.name, "approval_ledger.db")
        self._prev_totp = os.environ.get("DSA_ALPACA_LIVE_TOTP_SECRET")
        os.environ["DSA_ALPACA_LIVE_TOTP_SECRET"] = _TEST_TOTP_SECRET
        self._auth_enabled_patch = patch.object(auth, "is_auth_enabled", return_value=True)
        self._auth_verify_patch = patch.object(auth, "verify_session", return_value=True)
        self._auth_enabled_patch.start()
        self._auth_verify_patch.start()
        app = FastAPI()
        app.include_router(manual_trading.router)
        self.client = TestClient(app, base_url="http://localhost", client=("127.0.0.1", 1234))
        self.client.cookies.set(auth.COOKIE_NAME, "test-authenticated-session")
        self.origin = {"Origin": "http://localhost"}

    def tearDown(self):
        self._auth_enabled_patch.stop()
        self._auth_verify_patch.stop()
        os.environ.pop("TRADE_APPROVAL_DB_PATH", None)
        if self._prev_totp is None:
            os.environ.pop("DSA_ALPACA_LIVE_TOTP_SECRET", None)
        else:
            os.environ["DSA_ALPACA_LIVE_TOTP_SECRET"] = self._prev_totp
        self._tmp.cleanup()

    def make_intent(self, mode: str = "paper", **overrides) -> dict:
        body = {"symbol": "AAPL", "side": "buy", "quantity": 2, "limit_price": "150.25"}
        body.update(overrides)
        response = self.client.post(f"/{mode}/intents", json=body, headers=self.origin)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["intent"]

    def approve(self, intent: dict, mode: str = "paper", **overrides):
        echo = {
            "symbol": intent["symbol"], "side": intent["side"],
            "quantity": intent["quantity"], "limit_price": intent["limit_price"],
            "order_type": intent["order_type"],
            "acknowledgement": approval.LIVE_ACKNOWLEDGEMENT if mode == "live" else approval.PAPER_ACKNOWLEDGEMENT,
        }
        if mode == "live":
            echo["live_ack"] = "live"
            echo["totp_code"] = totp_service.generate_totp(_TEST_TOTP_SECRET)
        echo.update(overrides)
        return self.client.post(f"/{mode}/intents/{intent['id']}/approve", json=echo, headers=self.origin)

    def test_submission_without_any_approval_is_refused_before_the_broker(self):
        intent = self.make_intent("live")
        legacy = {"symbol": "AAPL", "side": "buy", "quantity": 2, "limit_price": "150.25", "confirmed": True}
        with patch.object(manual_trading, "trading_request") as broker:
            self.assertEqual(self.client.post("/live/orders", json=legacy, headers=self.origin).status_code, 422)
            self.assertEqual(self.client.post("/live/orders", json={"intent_id": intent["id"]}, headers=self.origin).status_code, 422)
            self.assertEqual(self.client.post(
                "/live/orders", json={"intent_id": intent["id"], "approval_token": "x" * 20}, headers=self.origin
            ).status_code, 403)
            self.assertEqual(self.client.post("/live/orders", json={"intent_id": "deadbeefdeadbeef"}, headers=self.origin).status_code, 422)
            broker.assert_not_called()

    def test_creating_an_intent_never_contacts_the_broker(self):
        with patch.object(manual_trading, "trading_request") as broker:
            intent = self.make_intent("paper", source="decision_signal", signal_ref="signal-7",
                                      signal_summary={"action": "buy", "score": 78.4})
            self.assertEqual(broker.call_count, 0)
            self.assertEqual(intent["status"], "draft")
            self.assertEqual(self.client.get("/paper/intents", headers=self.origin).json()["intents"][0]["id"], intent["id"])
            broker.assert_not_called()

    def test_approval_is_required_and_issues_a_single_use_token(self):
        intent = self.make_intent()
        with patch.object(manual_trading, "trading_request") as broker:
            result = self.approve(intent)
            self.assertEqual(result.status_code, 200, result.text)
            token = result.json()["approval_token"]
            self.assertTrue(len(token) >= 16)
            broker.assert_not_called()
            self.assertEqual(self.client.get(f"/paper/intents/{intent['id']}", headers=self.origin).json()["intent"]["status"], "approved")

    def test_approved_order_is_the_only_path_that_reaches_the_broker(self):
        intent = self.make_intent()
        token = self.approve(intent).json()["approval_token"]
        with patch.object(manual_trading, "trading_request", side_effect=[
            None, {"class": "us_equity", "tradable": True}, {"id": "test-order", "status": "accepted"},
        ]) as broker:
            result = self.client.post("/paper/orders", json={"intent_id": intent["id"], "approval_token": token}, headers=self.origin)
            self.assertEqual(result.status_code, 200, result.text)
            self.assertEqual(result.json()["order"]["status"], "accepted")
            self.assertEqual(result.json()["intent"]["status"], "submitted")
            self.assertEqual([call.args[0] for call in broker.call_args_list], ["paper"] * 3)
            self.assertEqual([call.args[1] for call in broker.call_args_list], ["GET", "GET", "POST"])
            self.assertEqual(broker.call_args.args[2], "/v2/orders")
            self.assertEqual(broker.call_args.kwargs["json"], {
                "symbol": "AAPL", "side": "buy", "qty": "2", "type": "limit", "limit_price": "150.25",
                "time_in_force": "day", "position_intent": "buy_to_open",
                "client_order_id": intent["client_order_id"],
            })

    def test_market_order_goes_through_the_same_gate_without_a_limit_price(self):
        # Live mode refuses market orders to protect against uncontrolled slippage.
        live_refused = self.client.post(
            "/live/intents",
            json={"symbol": "AAPL", "side": "buy", "quantity": 2, "order_type": "market"},
            headers=self.origin,
        )
        self.assertEqual(live_refused.status_code, 403)

        for mode in ("paper",):
            intent = self.make_intent(mode, order_type="market", limit_price=None)
            self.assertEqual(intent["order_type"], "market")
            self.assertIsNone(intent["limit_price"])
            with patch.object(manual_trading, "trading_request") as broker:
                # Unapproved market intents cannot reach the broker either.
                refused = self.client.post(
                    f"/{mode}/orders", json={"intent_id": intent["id"], "approval_token": "x" * 20}, headers=self.origin,
                )
                self.assertEqual(refused.status_code, 403)
                broker.assert_not_called()
            approved = self.approve(intent, mode)
            self.assertEqual(approved.status_code, 200, approved.text)
            token = approved.json()["approval_token"]
            with patch.object(manual_trading, "trading_request", side_effect=[
                None, {"class": "us_equity", "tradable": True}, {"id": f"{mode}-order", "status": "accepted", "type": "market"},
            ]) as broker:
                result = self.client.post(
                    f"/{mode}/orders", json={"intent_id": intent["id"], "approval_token": token}, headers=self.origin,
                )
                self.assertEqual(result.status_code, 200, result.text)
                self.assertEqual(broker.call_args.kwargs["json"], {
                    "symbol": "AAPL", "side": "buy", "qty": "2", "type": "market",
                    "time_in_force": "day", "position_intent": "buy_to_open",
                    "client_order_id": intent["client_order_id"],
                })

    def test_order_type_and_price_must_agree(self):
        base = {"symbol": "AAPL", "side": "buy", "quantity": 2}
        with patch.object(manual_trading, "trading_request") as broker:
            for body in (
                {**base},
                {**base, "order_type": "limit", "limit_price": None},
                {**base, "order_type": "market", "limit_price": "150.25"},
                {**base, "order_type": "stop", "limit_price": "150.25"},
            ):
                response = self.client.post("/paper/intents", json=body, headers=self.origin)
                self.assertEqual(response.status_code, 422, body)
            broker.assert_not_called()

    def test_approving_a_different_order_type_than_stored_fails(self):
        limit_intent = self.make_intent()
        market_intent = self.make_intent(order_type="market", limit_price=None)
        with patch.object(manual_trading, "trading_request") as broker:
            result = self.approve(limit_intent, order_type="market", limit_price=None)
            self.assertEqual(result.json()["detail"]["error"], "params_mismatch")
            result = self.approve(market_intent, order_type="limit", limit_price="150.25")
            self.assertEqual(result.json()["detail"]["error"], "params_mismatch")
            broker.assert_not_called()

    def test_ledger_created_before_market_orders_is_migrated(self):
        import sqlite3
        path = os.environ["TRADE_APPROVAL_DB_PATH"]
        legacy = sqlite3.connect(path)
        legacy.executescript(
            "CREATE TABLE trade_intents (id TEXT PRIMARY KEY, mode TEXT NOT NULL, symbol TEXT NOT NULL, side TEXT NOT NULL, "
            "quantity INTEGER NOT NULL, limit_price TEXT NOT NULL, client_order_id TEXT NOT NULL UNIQUE, source TEXT NOT NULL, "
            "signal_ref TEXT, signal_summary TEXT, note TEXT, status TEXT NOT NULL, created_at TEXT NOT NULL, "
            "updated_at TEXT NOT NULL, broker_order_id TEXT);"
            "CREATE TABLE trade_approvals (id TEXT PRIMARY KEY, intent_id TEXT NOT NULL, token_hash TEXT NOT NULL, "
            "issued_at TEXT NOT NULL, expires_at TEXT NOT NULL, redeemed_at TEXT, echo_symbol TEXT NOT NULL, "
            "echo_side TEXT NOT NULL, echo_quantity INTEGER NOT NULL, echo_limit_price TEXT NOT NULL, "
            "acknowledgement TEXT NOT NULL, actor TEXT NOT NULL);"
            "INSERT INTO trade_intents VALUES ('old1', 'paper', 'AAPL', 'buy', 1, '10.00', 'cid-old', 'manual', "
            "NULL, NULL, NULL, 'draft', '2026-01-01T00:00:00+00:00', '2026-01-01T00:00:00+00:00', NULL);"
        )
        legacy.commit()
        legacy.close()
        old = self.client.get("/paper/intents/old1", headers=self.origin).json()["intent"]
        self.assertEqual((old["order_type"], old["limit_price"]), ("limit", "10.00"))
        self.assertEqual(self.approve(old).status_code, 200)
        self.assertEqual(self.make_intent(order_type="market", limit_price=None)["order_type"], "market")

    def test_a_token_cannot_be_replayed(self):
        intent = self.make_intent()
        token = self.approve(intent).json()["approval_token"]
        with patch.object(manual_trading, "trading_request", side_effect=[
            None, {"class": "us_equity", "tradable": True}, {"id": "test-order", "status": "accepted"},
        ]) as broker:
            self.assertEqual(self.client.post("/paper/orders", json={"intent_id": intent["id"], "approval_token": token},
                                             headers=self.origin).status_code, 200)
            replay = self.client.post("/paper/orders", json={"intent_id": intent["id"], "approval_token": token},
                                      headers=self.origin)
            self.assertEqual(replay.status_code, 409)
            self.assertEqual(replay.json()["detail"]["error"], "already_submitted")
            self.assertEqual(sum(1 for call in broker.call_args_list if call.args[1] == "POST"), 1)

    def test_expired_approval_is_rejected_and_no_order_is_sent(self):
        intent = self.make_intent()
        token = self.approve(intent).json()["approval_token"]
        later = datetime.now(timezone.utc) + timedelta(seconds=approval.approval_ttl_seconds() + 60)
        with patch.object(approval, "_utc_now", return_value=later), patch.object(manual_trading, "trading_request") as broker:
            result = self.client.post("/paper/orders", json={"intent_id": intent["id"], "approval_token": token}, headers=self.origin)
            self.assertEqual(result.status_code, 410)
            self.assertEqual(result.json()["detail"]["error"], "approval_expired")
            broker.assert_not_called()

    def test_approving_different_parameters_than_the_stored_intent_fails(self):
        intent = self.make_intent()
        with patch.object(manual_trading, "trading_request") as broker:
            for override in ({"quantity": 5}, {"limit_price": "151.00"}, {"side": "sell"}, {"symbol": "MSFT"}):
                result = self.approve(intent, **override)
                self.assertEqual(result.status_code, 400, result.text)
                self.assertEqual(result.json()["detail"]["error"], "params_mismatch")
            result = self.approve(intent, acknowledgement="yes")
            self.assertEqual(result.status_code, 400)
            self.assertEqual(result.json()["detail"]["error"], "acknowledgement_required")
            broker.assert_not_called()

    def test_live_mode_needs_the_extra_real_money_confirmation(self):
        intent = self.make_intent("live")
        missing = self.approve(intent, "live", live_ack=None)
        self.assertEqual(missing.status_code, 400)
        self.assertEqual(missing.json()["detail"]["error"], "live_acknowledgement_required")
        token = self.approve(intent, "live").json()["approval_token"]
        with patch.object(manual_trading, "trading_request", side_effect=[
            None, {"class": "us_equity", "tradable": True}, {"id": "live-order", "status": "accepted"},
        ]) as broker:
            result = self.client.post("/live/orders", json={"intent_id": intent["id"], "approval_token": token}, headers=self.origin)
            self.assertEqual(result.status_code, 200, result.text)
            self.assertEqual(broker.call_args.args[0], "live")

    def test_an_intent_created_for_paper_cannot_be_executed_on_live(self):
        intent = self.make_intent("paper")
        token = self.approve(intent, "paper").json()["approval_token"]
        with patch.object(manual_trading, "trading_request") as broker:
            result = self.client.post("/live/orders", json={"intent_id": intent["id"], "approval_token": token}, headers=self.origin)
            self.assertEqual(result.status_code, 403)
            self.assertEqual(result.json()["detail"]["error"], "mode_mismatch")
            broker.assert_not_called()

    def test_cancelled_intent_cannot_be_submitted(self):
        intent = self.make_intent()
        token = self.approve(intent).json()["approval_token"]
        self.assertEqual(self.client.post(f"/paper/intents/{intent['id']}/cancel", headers=self.origin).status_code, 200)
        with patch.object(manual_trading, "trading_request") as broker:
            result = self.client.post("/paper/orders", json={"intent_id": intent["id"], "approval_token": token}, headers=self.origin)
            self.assertEqual(result.status_code, 409)
            broker.assert_not_called()

    def test_insufficient_sellable_shares_stop_before_the_order_post(self):
        intent = self.make_intent(side="sell", quantity=5)
        token = self.approve(intent).json()["approval_token"]
        with patch.object(manual_trading, "trading_request", side_effect=[
            None, {"class": "us_equity", "tradable": True}, {"qty_available": "1.5"},
        ]) as broker:
            result = self.client.post("/paper/orders", json={"intent_id": intent["id"], "approval_token": token}, headers=self.origin)
            self.assertEqual(result.status_code, 422)
            self.assertTrue(all(call.args[1] == "GET" for call in broker.call_args_list))
            self.assertEqual(self.client.get(f"/paper/intents/{intent['id']}", headers=self.origin).json()["intent"]["status"], "draft")

    def test_network_failure_returns_the_intent_to_draft_and_needs_a_new_approval(self):
        from fastapi import HTTPException

        intent = self.make_intent()
        token = self.approve(intent).json()["approval_token"]
        with patch.object(manual_trading, "trading_request", side_effect=[
            None, {"class": "us_equity", "tradable": True}, HTTPException(502, "Alpaca did not respond"),
        ]):
            result = self.client.post("/paper/orders", json={"intent_id": intent["id"], "approval_token": token}, headers=self.origin)
            self.assertEqual(result.status_code, 502)
        self.assertEqual(self.client.get(f"/paper/intents/{intent['id']}", headers=self.origin).json()["intent"]["status"], "draft")
        replay = self.client.post("/paper/orders", json={"intent_id": intent["id"], "approval_token": token}, headers=self.origin)
        self.assertEqual(replay.status_code, 409)
        fresh_token = self.approve(intent).json()["approval_token"]
        with patch.object(manual_trading, "trading_request", side_effect=[
            None, {"class": "us_equity", "tradable": True}, {"id": "retry-order", "status": "accepted"},
        ]) as broker:
            retry = self.client.post("/paper/orders", json={"intent_id": intent["id"], "approval_token": fresh_token}, headers=self.origin)
            self.assertEqual(retry.status_code, 200, retry.text)
            posts = [call for call in broker.call_args_list if call.args[1] == "POST"]
            self.assertEqual(len(posts), 1)

    def test_audit_trail_records_every_gate_step(self):
        intent = self.make_intent()
        token = self.approve(intent).json()["approval_token"]
        with patch.object(manual_trading, "trading_request", side_effect=[
            None, {"class": "us_equity", "tradable": True}, {"id": "test-order", "status": "accepted"},
        ]):
            self.client.post("/paper/orders", json={"intent_id": intent["id"], "approval_token": token}, headers=self.origin)
        actions = [entry["action"] for entry in self.client.get("/paper/audit", headers=self.origin).json()["audit"]]
        self.assertEqual(actions, ["order_submitted", "approval_redeemed", "approved", "intent_created"])

    def test_tokens_are_stored_hashed_not_in_plaintext(self):
        intent = self.make_intent()
        token = self.approve(intent).json()["approval_token"]
        with open(os.environ["TRADE_APPROVAL_DB_PATH"], "rb") as handle:
            self.assertNotIn(token.encode("utf-8"), handle.read())

    def test_the_gate_applies_to_every_writing_endpoint(self):
        intent = self.make_intent()
        non_local = TestClient(self.client.app, base_url="http://trading.example")
        bodies = {
            "/paper/intents": {"symbol": "AAPL", "side": "buy", "quantity": 1, "limit_price": "10.00"},
            f"/paper/intents/{intent['id']}/approve": {
                "symbol": "AAPL", "side": "buy", "quantity": 2, "limit_price": "150.25",
                "acknowledgement": approval.PAPER_ACKNOWLEDGEMENT,
            },
            f"/paper/intents/{intent['id']}/cancel": {},
            "/paper/orders": {"intent_id": intent["id"], "approval_token": "x" * 20},
        }
        with patch.object(manual_trading, "trading_request") as broker:
            for path, body in bodies.items():
                self.assertEqual(non_local.post(path, json=body, headers={"Origin": "http://trading.example"}).status_code, 403, path)
                self.assertEqual(self.client.post(path, json=body).status_code, 403, path)
                self.assertEqual(self.client.post(path, json=body, headers={"Origin": "https://evil.example"}).status_code, 403, path)
            broker.assert_not_called()

    def test_a_local_dev_server_origin_on_another_port_is_allowed(self):
        dev_server = TestClient(self.client.app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 4321))
        dev_server.cookies.set(auth.COOKIE_NAME, "test-authenticated-session")
        with patch.object(manual_trading, "trading_request") as broker:
            response = dev_server.post(
                "/paper/intents",
                json={"symbol": "AAPL", "side": "buy", "quantity": 1, "limit_price": "10.00"},
                headers={"Origin": "http://127.0.0.1:4173"},
            )
        self.assertEqual(response.status_code, 200)
        broker.assert_not_called()

    def test_a_browser_post_without_origin_but_a_local_referer_is_allowed(self):
        with patch.object(manual_trading, "trading_request") as broker:
            response = self.client.post(
                "/paper/intents",
                json={"symbol": "AAPL", "side": "buy", "quantity": 1, "limit_price": "10.00"},
                headers={"Referer": "http://localhost/portfolio"},
            )
        self.assertEqual(response.status_code, 200)
        broker.assert_not_called()

    def test_a_foreign_referer_is_rejected(self):
        with patch.object(manual_trading, "trading_request") as broker:
            response = self.client.post(
                "/paper/intents",
                json={"symbol": "AAPL", "side": "buy", "quantity": 1, "limit_price": "10.00"},
                headers={"Referer": "http://evil.example/portfolio"},
            )
        self.assertEqual(response.status_code, 403)
        broker.assert_not_called()

    def test_the_source_has_exactly_one_broker_order_post_and_it_is_gated(self):
        source = Path(manual_trading.__file__).read_text()
        order_posts = [line for line in source.splitlines() if '"POST", "/v2/orders"' in line]
        self.assertEqual(len(order_posts), 1)
        helper_start = source.index("def _place_approved_order(")
        gate_start = source.index("def submit_approved_order(")
        self.assertIn("approval.redeem_approval", source[gate_start:helper_start])
        calls = [line for line in source.splitlines() if "_place_approved_order(" in line]
        self.assertEqual(len(calls), 2)  # definition plus the single gated caller

    def test_no_other_backend_module_can_submit_an_order(self):
        root = Path(manual_trading.__file__).resolve().parents[2]
        offenders = []
        for module in list((root / "api").rglob("*.py")) + list((root / "src").rglob("*.py")):
            text = module.read_text(encoding="utf-8")
            if "POST" in text and "/v2/orders" in text and module.name != "manual_trading.py":
                offenders.append(str(module))
        self.assertEqual(offenders, [])

    def test_approval_rules_advertise_that_auto_trading_is_off(self):
        rules = self.client.get("/paper/approval-rules", headers=self.origin).json()
        self.assertFalse(rules["auto_trading"])
        self.assertTrue(rules["human_approval_required"])
        self.assertEqual(rules["acknowledgement"], approval.PAPER_ACKNOWLEDGEMENT)


class BrokerOrderCancelReplaceTest(unittest.TestCase):
    """[美股定制] 人工撤单 / 改价：只作用于券商上未结束的订单；改价需要与批准相同的人工确认。"""

    ORDER_ID = "0f2c9a3e-1111-4222-8333-944455556666"

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        os.environ["TRADE_APPROVAL_DB_PATH"] = os.path.join(self._tmp.name, "approval_ledger.db")
        self._prev_totp = os.environ.get("DSA_ALPACA_LIVE_TOTP_SECRET")
        os.environ["DSA_ALPACA_LIVE_TOTP_SECRET"] = _TEST_TOTP_SECRET
        self._auth_enabled_patch = patch.object(auth, "is_auth_enabled", return_value=True)
        self._auth_verify_patch = patch.object(auth, "verify_session", return_value=True)
        self._auth_enabled_patch.start()
        self._auth_verify_patch.start()
        app = FastAPI()
        app.include_router(manual_trading.router)
        self.client = TestClient(app, base_url="http://localhost", client=("127.0.0.1", 1234))
        self.client.cookies.set(auth.COOKIE_NAME, "test-authenticated-session")
        self.origin = {"Origin": "http://localhost"}

    def tearDown(self):
        self._auth_enabled_patch.stop()
        self._auth_verify_patch.stop()
        os.environ.pop("TRADE_APPROVAL_DB_PATH", None)
        if self._prev_totp is None:
            os.environ.pop("DSA_ALPACA_LIVE_TOTP_SECRET", None)
        else:
            os.environ["DSA_ALPACA_LIVE_TOTP_SECRET"] = self._prev_totp
        self._tmp.cleanup()

    def order(self, **overrides):
        order = {"id": self.ORDER_ID, "symbol": "NVDA", "side": "buy", "qty": "10", "status": "new",
                 "type": "limit", "limit_price": "150", "filled_qty": "0"}
        order.update(overrides)
        return order

    def replace_body(self, **overrides):
        body = {"symbol": "NVDA", "side": "buy", "quantity": "10", "current_limit_price": "150.00",
                "new_limit_price": "152.50", "acknowledgement": approval.PAPER_ACKNOWLEDGEMENT}
        body.update(overrides)
        return body

    def test_cancel_open_order_sends_delete_and_audits(self):
        with patch.object(manual_trading, "trading_request", side_effect=[
            self.order(), {}, self.order(status="pending_cancel"),
        ]) as broker:
            response = self.client.post(f"/paper/orders/{self.ORDER_ID}/cancel", json={"symbol": "nvda"}, headers=self.origin)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["order"]["status"], "pending_cancel")
        self.assertEqual([c.args[1] for c in broker.call_args_list], ["GET", "DELETE", "GET"])
        self.assertEqual(broker.call_args_list[1].args[2], f"/v2/orders/{self.ORDER_ID}")
        actions = [row["action"] for row in approval.audit_trail()]
        self.assertIn("broker_cancel_requested", actions)

    def test_cancel_refuses_finished_or_mismatched_orders(self):
        for order, symbol in ((self.order(status="filled"), "NVDA"), (self.order(status="canceled"), "NVDA"),
                              (self.order(), "AAPL")):
            with patch.object(manual_trading, "trading_request", side_effect=[order]) as broker:
                response = self.client.post(f"/paper/orders/{self.ORDER_ID}/cancel", json={"symbol": symbol}, headers=self.origin)
            self.assertEqual(response.status_code, 409, response.text)
            self.assertEqual([c.args[1] for c in broker.call_args_list], ["GET"])

    def test_replace_changes_only_the_limit_price(self):
        with patch.object(manual_trading, "trading_request", side_effect=[
            self.order(), self.order(id="new-order-id-0001", limit_price="152.5", status="accepted"),
        ]) as broker:
            response = self.client.post(f"/paper/orders/{self.ORDER_ID}/replace", json=self.replace_body(), headers=self.origin)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["order"]["id"], "new-order-id-0001")
        patch_call = broker.call_args_list[1]
        self.assertEqual((patch_call.args[1], patch_call.args[2]), ("PATCH", f"/v2/orders/{self.ORDER_ID}"))
        self.assertEqual(patch_call.kwargs["json"], {"limit_price": "152.50"})
        self.assertIn("broker_replace_requested", [row["action"] for row in approval.audit_trail()])

    def test_replace_needs_the_human_acknowledgement_before_the_broker(self):
        with patch.object(manual_trading, "trading_request") as broker:
            no_ack = self.client.post(f"/paper/orders/{self.ORDER_ID}/replace",
                                      json=self.replace_body(acknowledgement="ok"), headers=self.origin)
            live_no_extra = self.client.post(f"/live/orders/{self.ORDER_ID}/replace",
                                             json=self.replace_body(acknowledgement=approval.LIVE_ACKNOWLEDGEMENT),
                                             headers=self.origin)
        self.assertEqual(no_ack.status_code, 400)
        self.assertEqual(live_no_extra.status_code, 400)
        broker.assert_not_called()

    def test_replace_refuses_a_stale_view_or_same_price(self):
        cases = [
            (self.order(limit_price="149"), self.replace_body()),            # 价格已变
            (self.order(qty="5"), self.replace_body()),                      # 数量已变
            (self.order(status="filled"), self.replace_body()),              # 已成交
            (self.order(), self.replace_body(new_limit_price="150.00")),     # 新旧价相同
        ]
        for order, body in cases:
            with patch.object(manual_trading, "trading_request", side_effect=[order]) as broker:
                response = self.client.post(f"/paper/orders/{self.ORDER_ID}/replace", json=body, headers=self.origin)
            self.assertIn(response.status_code, (400, 409), response.text)
            self.assertEqual([c.args[1] for c in broker.call_args_list], ["GET"])

    def test_cancel_and_replace_are_local_browser_only(self):
        non_local = TestClient(self.client.app, base_url="http://trading.example")
        with patch.object(manual_trading, "trading_request") as broker:
            for path, body in ((f"/paper/orders/{self.ORDER_ID}/cancel", {"symbol": "NVDA"}),
                               (f"/paper/orders/{self.ORDER_ID}/replace", self.replace_body())):
                self.assertEqual(non_local.post(path, json=body, headers={"Origin": "http://trading.example"}).status_code, 403)
                self.assertEqual(self.client.post(path, json=body).status_code, 403)
            broker.assert_not_called()

    def test_bad_order_id_is_rejected_before_the_broker(self):
        with patch.object(manual_trading, "trading_request") as broker:
            response = self.client.post("/paper/orders/..%2Fpositions/cancel", json={"symbol": "NVDA"}, headers=self.origin)
        self.assertIn(response.status_code, (400, 404))
        broker.assert_not_called()

if __name__ == "__main__":
    unittest.main()

import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

from api.v1.endpoints import manual_trading
from src.services import trade_approval_service as approval


class ApprovalGatedTradingTest(unittest.TestCase):
    """Every order must pass a real human approval gate before the broker."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        os.environ["TRADE_APPROVAL_DB_PATH"] = os.path.join(self._tmp.name, "approval_ledger.db")
        app = FastAPI()
        app.include_router(manual_trading.router)
        self.client = TestClient(app, base_url="http://localhost", client=("127.0.0.1", 1234))
        self.origin = {"Origin": "http://localhost"}

    def tearDown(self):
        os.environ.pop("TRADE_APPROVAL_DB_PATH", None)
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
            "acknowledgement": approval.LIVE_ACKNOWLEDGEMENT if mode == "live" else approval.PAPER_ACKNOWLEDGEMENT,
        }
        if mode == "live":
            echo["live_ack"] = "live"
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


if __name__ == "__main__":
    unittest.main()

"""End-to-end paper-trading check for the approval-gated order flow.

Runs the real FastAPI endpoints against Alpaca paper trading. Nothing is written
to .env and no credentials are created; it only reads the existing paper keys.
"""
from __future__ import annotations

import json
import os
import sys
from decimal import Decimal
from pathlib import Path

from dotenv import dotenv_values
from fastapi import FastAPI
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

for name, value in dotenv_values(Path(__file__).resolve().parents[1] / ".env").items():
    if value and not os.environ.get(name):
        os.environ[name] = value

os.environ["TRADE_APPROVAL_DB_PATH"] = "/tmp/dsa_paper_flow_check.db"

from api.v1.endpoints import manual_trading  # noqa: E402

app = FastAPI()
app.include_router(manual_trading.router, prefix="/api/v1/manual-trading")
client = TestClient(app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 8000))
ORIGIN = {"Origin": "http://127.0.0.1:8000"}
MODE = "paper"


def step(label: str, response) -> dict:
    print(f"{label}: {response.status_code} {json.dumps(response.json(), default=str)[:220]}")
    return response.json() if response.status_code < 300 else {}


status = client.get(f"/api/v1/manual-trading/{MODE}/status").json()
print("status:", status)
if not status.get("configured"):
    raise SystemExit("paper credentials not configured; aborting")

def last_price(symbol: str) -> Decimal:
    """Only used to pick a realistic limit price that will not fill."""
    try:
        import requests
        response = requests.get(
            f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}",
            params={"interval": "1d", "range": "1d"},
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=10,
        )
        price = response.json()["chart"]["result"][0]["meta"].get("regularMarketPrice")
        if price:
            return Decimal(str(price))
    except Exception:
        pass
    return Decimal("100.00")


manual_trading.trading_request(MODE, "GET", "/v2/assets/AAPL")
current = last_price("AAPL")
limit = (current * Decimal("0.90")).quantize(Decimal("0.01"))
print(f"AAPL reference price {current} -> limit {limit} (below market, will not fill)")

intent = step("1. create intent", client.post(
    f"/api/v1/manual-trading/{MODE}/intents",
    headers=ORIGIN,
    json={"symbol": "AAPL", "side": "buy", "quantity": 1, "limit_price": str(limit), "source": "manual"},
))
intent_id = intent["intent"]["id"]

print("2. order endpoint without a token ->",
      client.post(f"/api/v1/manual-trading/{MODE}/orders", headers=ORIGIN,
                  json={"symbol": "AAPL", "side": "buy", "quantity": 1, "limit_price": str(limit), "confirmed": True}).status_code)
print("3. order endpoint with a forged token ->",
      client.post(f"/api/v1/manual-trading/{MODE}/orders", headers=ORIGIN,
                  json={"intent_id": intent_id, "approval_token": "forged" + "x" * 30}).status_code)
print("4. approval from a non-local origin ->",
      client.post(f"/api/v1/manual-trading/{MODE}/intents/{intent_id}/approve",
                  headers={"Origin": "http://evil.example"},
                  json={"symbol": "AAPL", "side": "buy", "quantity": 1, "limit_price": str(limit),
                        "acknowledgement": manual_trading.approval.PAPER_ACKNOWLEDGEMENT}).status_code)

approval = step("5. human approval", client.post(
    f"/api/v1/manual-trading/{MODE}/intents/{intent_id}/approve",
    headers=ORIGIN,
    json={"symbol": "AAPL", "side": "buy", "quantity": 1, "limit_price": str(limit),
          "acknowledgement": manual_trading.approval.PAPER_ACKNOWLEDGEMENT},
))
token = approval["approval_token"]

order = step("6. submit approved order", client.post(
    f"/api/v1/manual-trading/{MODE}/orders", headers=ORIGIN,
    json={"intent_id": intent_id, "approval_token": token},
))
broker_order_id = order["order"]["id"]

print("7. replay the same token ->",
      client.post(f"/api/v1/manual-trading/{MODE}/orders", headers=ORIGIN,
                  json={"intent_id": intent_id, "approval_token": token}).status_code)

step("8. broker order list", client.get(f"/api/v1/manual-trading/{MODE}/orders"))
step("9. audit trail", client.get(f"/api/v1/manual-trading/{MODE}/audit?intent_id={intent_id}"))

import requests

cancel = requests.delete(
    f"{manual_trading.BASE_URL[MODE]}/v2/orders/{broker_order_id}",
    headers=manual_trading.trading_headers(MODE),
    timeout=10,
)
print(f"paper order {broker_order_id} cancelled (HTTP {cancel.status_code}); no real money involved")

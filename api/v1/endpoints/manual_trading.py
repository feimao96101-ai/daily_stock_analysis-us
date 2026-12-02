"""Local, human-approved Alpaca limit and market orders.

Every broker POST in this module is gated by a single-use approval token that
was issued by an explicit human action on a stored intent. Orders cannot be
created, retried or replayed without that token; there is no automatic path to
the broker anywhere in this module.
"""

import hashlib
import logging
import os
import re
from decimal import Decimal, InvalidOperation
from threading import Lock
from typing import Any, Literal, Optional
from urllib.parse import urlsplit

import requests
from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError, model_validator
from starlette.concurrency import run_in_threadpool

from src import auth
from src.services import totp_service
from src.services import trade_approval_service as approval

logger = logging.getLogger(__name__)
router = APIRouter()
TradingMode = Literal["paper", "live"]
BASE_URL = {"paper": "https://paper-api.alpaca.markets", "live": "https://api.alpaca.markets"}
_session_credentials: dict[str, tuple[str, str]] = {}
_credential_lock = Lock()
LOCAL_HOSTS = {"127.0.0.1", "::1", "localhost"}
ORDER_FIELDS = ("id", "client_order_id", "symbol", "side", "qty", "status", "filled_qty", "filled_avg_price", "submitted_at", "limit_price", "type")
ACCOUNT_FIELDS = (
    "id", "status", "equity", "market_wide_margin_equity", "buying_power", "cash_balance",
    "net_liqidity", "long_market_value", "short_market_value", "realized_pl", "unrealized_pl",
    "daytrade_count", "max_position_size", "settled", "currency",
    # Standard Alpaca account fields used by the holdings board.
    "cash", "last_equity", "portfolio_value",
)
POSITION_FIELDS = (
    "symbol", "qty", "qty_available", "avg_entry_price", "current_price", "unrealized_pl", "unrealized_plpc", "market_value",
)


class ConnectRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    key_id: SecretStr = Field(min_length=1, max_length=256)
    secret_key: SecretStr = Field(min_length=1, max_length=256)


OrderType = Literal["limit", "market"]


class _OrderPriceRule(BaseModel):
    """Limit orders carry a price; market orders fill at the broker's price and must not."""

    order_type: OrderType = "limit"
    limit_price: Optional[Decimal] = Field(None, gt=0, max_digits=12, decimal_places=2)

    @model_validator(mode="after")
    def _check_price(self):
        if self.order_type == "limit" and self.limit_price is None:
            raise ValueError("limit_price is required for limit orders")
        if self.order_type == "market" and self.limit_price is not None:
            raise ValueError("market orders must not carry limit_price")
        return self


class IntentRequest(_OrderPriceRule):
    """An order proposal the human still has to approve. Never reaches the broker."""

    model_config = ConfigDict(extra="forbid")

    symbol: str = Field(min_length=1, max_length=10)
    side: Literal["buy", "sell"]
    quantity: int = Field(strict=True, gt=0, le=9_007_199_254_740_991)
    source: Literal["manual", "decision_signal", "report"] = "manual"
    signal_ref: Optional[str] = Field(None, max_length=64)
    signal_summary: Optional[dict[str, Any]] = None
    note: Optional[str] = Field(None, max_length=500)


class ApprovalRequest(_OrderPriceRule):
    """The human echoes back the exact parameters they are approving."""

    model_config = ConfigDict(extra="forbid")

    symbol: str = Field(min_length=1, max_length=10)
    side: Literal["buy", "sell"]
    quantity: int = Field(strict=True, gt=0, le=9_007_199_254_740_991)
    acknowledgement: str = Field(min_length=1, max_length=200)
    live_ack: Optional[str] = Field(None, max_length=20)
    totp_code: Optional[str] = Field(None, max_length=16)


class CancelBrokerOrderRequest(BaseModel):
    """The human names the symbol of the order they are cancelling (guards against a stale list)."""

    model_config = ConfigDict(extra="forbid")

    symbol: str = Field(min_length=1, max_length=10)


class ReplaceBrokerOrderRequest(BaseModel):
    """Reprice an open limit order. The human echoes the order as shown and confirms like a new approval."""

    model_config = ConfigDict(extra="forbid")

    symbol: str = Field(min_length=1, max_length=10)
    side: Literal["buy", "sell"]
    quantity: Decimal = Field(gt=0, max_digits=18, decimal_places=9)
    current_limit_price: Decimal = Field(gt=0, max_digits=12, decimal_places=2)
    new_limit_price: Decimal = Field(gt=0, max_digits=12, decimal_places=2)
    acknowledgement: str = Field(min_length=1, max_length=200)
    live_ack: Optional[str] = Field(None, max_length=20)
    totp_code: Optional[str] = Field(None, max_length=16)


class ApprovedOrderRequest(BaseModel):
    """Submission is only possible with the token issued by a human approval."""

    model_config = ConfigDict(extra="forbid")

    intent_id: str = Field(min_length=8, max_length=64)
    approval_token: str = Field(min_length=16, max_length=256)


def require_local_browser(request: Request) -> None:
    """Only a browser running on this machine may reach the trading endpoints.

    Origin is absent for same-origin same-page POSTs, so the Referer counts as
    browser evidence too. Both, when present, must point at this local host.
    The dev server proxies /api to the backend on another port, so ports may
    differ while hostnames must still match.
    """
    host_name = urlsplit(f"//{request.headers.get('host', '')}").hostname
    origin = request.headers.get("origin")
    referer = request.headers.get("referer")
    origin_name = urlsplit(origin).hostname if origin else None
    referer_name = urlsplit(referer).hostname if referer else None
    local_origin = origin is not None and origin_name in LOCAL_HOSTS and origin_name == host_name
    local_referer = referer is not None and referer_name in LOCAL_HOSTS and referer_name == host_name
    if (
        not request.client
        or request.client.host not in LOCAL_HOSTS
        or host_name not in LOCAL_HOSTS
        or (request.method == "POST" and not (local_origin or local_referer))
        or (origin is not None and not local_origin)
        or (referer is not None and not local_referer)
    ):
        raise HTTPException(403, "Trading is available only in the local browser.")


def require_trading_session(request: Request) -> str:
    """Require both local-browser origin check AND an authenticated web session.

    Fails closed (403) when admin auth is disabled, and 401 when the session
    cookie is missing or invalid. Returns a stable hash binding the approval
    token to the issuing session.
    """
    require_local_browser(request)
    if not auth.is_auth_enabled():
        raise HTTPException(
            403,
            "Trading requires web authentication (ADMIN_AUTH_ENABLED=true).",
        )
    cookie_value = request.cookies.get(auth.COOKIE_NAME)
    if not cookie_value or not auth.verify_session(cookie_value):
        raise HTTPException(401, "Login required for trading actions.")
    return hashlib.sha256(cookie_value.encode("utf-8")).hexdigest()


def credential_names(mode: TradingMode) -> tuple[str, str]:
    return f"DSA_ALPACA_{mode.upper()}_KEY_ID", f"DSA_ALPACA_{mode.upper()}_SECRET_KEY"


def _live_env_fallback_allowed() -> bool:
    return os.getenv("DSA_ALPACA_LIVE_ALLOW_ENV_FALLBACK", "").strip().lower() in ("true", "1", "yes")


def _extract_isolated_live_pair() -> tuple[Optional[tuple[str, str]], Optional[str]]:
    data, err = totp_service.load_isolated_live_file()
    if err is not None:
        return None, err
    if not data:
        return None, None
    key = (data.get("DSA_ALPACA_LIVE_KEY_ID") or data.get("key_id") or "").strip()
    secret = (data.get("DSA_ALPACA_LIVE_SECRET_KEY") or data.get("secret_key") or "").strip()
    if not key or not secret:
        return None, "Isolated live credentials file is missing key_id/secret_key."
    return (key, secret), None


def credential_source(mode: TradingMode) -> str | None:
    """Where the credentials currently used by this mode come from."""
    if mode in _session_credentials:
        return "session"
    if mode == "live":
        pair, err = _extract_isolated_live_pair()
        if err is None and pair is not None:
            return "isolated_file"
        if _live_env_fallback_allowed() and all(os.getenv(name) for name in credential_names(mode)):
            return "env"
        return None
    if all(os.getenv(name) for name in credential_names(mode)):
        return "env"
    return None


def trading_headers(mode: TradingMode) -> dict[str, str]:
    if mode in _session_credentials:
        key, secret = _session_credentials[mode]
        return {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}
    if mode == "live":
        pair, err = _extract_isolated_live_pair()
        if err is not None:
            raise HTTPException(503, err)
        if pair is not None:
            return {"APCA-API-KEY-ID": pair[0], "APCA-API-SECRET-KEY": pair[1]}
        if not _live_env_fallback_allowed():
            raise HTTPException(
                503,
                "Live Alpaca credentials must be loaded from a chmod-600 DSA_ALPACA_LIVE_CREDENTIALS_FILE.",
            )
    key_name, secret_name = credential_names(mode)
    key, secret = os.getenv(key_name), os.getenv(secret_name)
    if not key or not secret:
        raise HTTPException(503, "Alpaca credentials for this environment are not configured.")
    return {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}


def trading_request(mode: TradingMode, method: str, path: str, *, allow_missing: bool = False, headers_override=None, **kwargs):
    try:
        response = requests.request(
            method, f"{BASE_URL[mode]}{path}", headers=headers_override if headers_override is not None else trading_headers(mode),
            timeout=(3, 10), allow_redirects=False, **kwargs,
        )
    except requests.RequestException:
        raise HTTPException(502, "Alpaca did not respond. Check the order with the same request ID before retrying.") from None
    if response.status_code == 404 and allow_missing:
        return None
    if response.status_code == 204:
        return {}
    if response.status_code == 401:
        raise HTTPException(424, "Alpaca rejected the credentials for this environment.")
    if response.status_code in {403, 422}:
        raise HTTPException(response.status_code, "Alpaca rejected the request. Check permissions, buying power or available shares.")
    if not 200 <= response.status_code < 300:
        raise HTTPException(502, "Alpaca service returned an error.")
    try:
        return response.json()
    except ValueError:
        raise HTTPException(502, "Alpaca returned an unreadable response.") from None


def public_order(order: dict) -> dict:
    if not isinstance(order, dict) or not order.get("id") or not order.get("status"):
        raise HTTPException(502, "Alpaca returned incomplete order data.")
    return {field: order.get(field) for field in ORDER_FIELDS}


def public_account(account: dict) -> dict:
    return {field: account.get(field) for field in ACCOUNT_FIELDS}


def public_position(position: dict) -> dict:
    return {field: position.get(field) for field in POSITION_FIELDS}


@router.get("/{mode}/account")
def trading_account(mode: TradingMode, request: Request):
    require_trading_session(request)
    account = trading_request(mode, "GET", "/v2/account")
    if not isinstance(account, dict) or not account.get("id"):
        raise HTTPException(502, "Alpaca returned incomplete account data.")
    return {"account": public_account(account)}


@router.get("/{mode}/status")
def trading_status(mode: TradingMode, request: Request):
    require_trading_session(request)
    source = credential_source(mode)
    return {"configured": source is not None, "source": source}


@router.post("/{mode}/connect")
async def connect_trading(mode: TradingMode, request: Request):
    require_trading_session(request)
    try:
        body = ConnectRequest.model_validate(await request.json())
    except (ValueError, ValidationError):
        raise HTTPException(422, "Invalid Alpaca credentials.") from None
    return await run_in_threadpool(_connect_trading, mode, body)


def _connect_trading(mode: TradingMode, body: ConnectRequest):
    key = body.key_id.get_secret_value().strip()
    secret = body.secret_key.get_secret_value().strip()
    if not key or not secret or not key.isascii() or not secret.isascii() or any(
        char.isspace() or not char.isprintable() for char in key + secret
    ):
        raise HTTPException(422, "Invalid Alpaca credentials.")
    with _credential_lock:
        if _session_credentials.get(mode) == (key, secret):
            raise HTTPException(409, "This trading mode is already connected with these credentials.")
        account = trading_request(mode, "GET", "/v2/account", headers_override={
            "APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret,
        })
        if not isinstance(account, dict) or not account.get("id"):
            raise HTTPException(502, "Alpaca returned incomplete account data.")
        _session_credentials[mode] = (key, secret)
    return {"configured": True, "source": "session"}


@router.delete("/{mode}/connect")
def disconnect_trading(mode: TradingMode, request: Request):
    require_trading_session(request)
    with _credential_lock:
        _session_credentials.pop(mode, None)
    source = credential_source(mode)
    return {"configured": source is not None, "source": source}


@router.get("/{mode}/orders")
def list_orders(mode: TradingMode, request: Request):
    require_trading_session(request)
    orders = trading_request(mode, "GET", "/v2/orders", params={"status": "all", "limit": 25})
    if not isinstance(orders, list):
        raise HTTPException(502, "Alpaca returned an invalid order list.")
    return {"orders": [public_order(order) for order in orders]}


@router.get("/{mode}/positions")
def list_positions(mode: TradingMode, request: Request):
    require_trading_session(request)
    positions = trading_request(mode, "GET", "/v2/positions")
    if not isinstance(positions, list):
        raise HTTPException(502, "Alpaca returned an invalid position list.")
    return {"positions": [public_position(position) for position in positions if isinstance(position, dict)]}


def approval_http_error(exc: approval.ApprovalError) -> HTTPException:
    return HTTPException(exc.status, {"error": exc.code, "message": exc.message})


@router.get("/{mode}/approval-rules")
def approval_rules(mode: TradingMode, request: Request):
    """What the panel has to show before an order can be approved."""
    require_trading_session(request)
    ttl = approval.approval_ttl_seconds()
    return {
        "mode": mode,
        "auto_trading": False,
        "approval_ttl_seconds": ttl,
        "acknowledgement": approval.LIVE_ACKNOWLEDGEMENT if mode == "live" else approval.PAPER_ACKNOWLEDGEMENT,
        "live_extra_confirmation": mode == "live",
        "human_approval_required": True,
        "auth_enabled": auth.is_auth_enabled(),
        "live_totp_required": mode == "live",
        "live_totp_configured": totp_service.resolve_live_totp_secret() is not None,
        "live_market_orders_allowed": False,
        "live_max_order_notional": str(approval.live_max_order_notional()),
        "live_max_daily_notional": str(approval.live_max_daily_notional()),
        "live_isolated_credentials_required": not _live_env_fallback_allowed(),
    }


@router.post("/{mode}/intents")
def create_intent(mode: TradingMode, intent: IntentRequest, request: Request):
    """Record an order proposal. No broker request is made here."""
    require_trading_session(request)
    try:
        stored = approval.create_intent(
            mode=mode,
            symbol=intent.symbol,
            side=intent.side,
            quantity=intent.quantity,
            order_type=intent.order_type,
            limit_price=intent.limit_price,
            source=intent.source,
            signal_ref=intent.signal_ref,
            signal_summary=intent.signal_summary,
            note=intent.note,
        )
    except approval.ApprovalError as exc:
        raise approval_http_error(exc) from None
    return {"intent": stored, "submitted": False}


@router.get("/{mode}/intents")
def list_intents(mode: TradingMode, request: Request, status: Optional[str] = Query(None), limit: int = Query(50, ge=1, le=200)):
    require_trading_session(request)
    return {"intents": approval.list_intents(mode, status=status, limit=limit)}


@router.get("/{mode}/intents/{intent_id}")
def get_intent(mode: TradingMode, intent_id: str, request: Request):
    require_trading_session(request)
    try:
        return {"intent": approval.get_intent(intent_id)}
    except approval.ApprovalError as exc:
        raise approval_http_error(exc) from None


@router.post("/{mode}/intents/{intent_id}/approve")
def approve_intent(mode: TradingMode, intent_id: str, body: ApprovalRequest, request: Request):
    """The human approval step: issues a single-use token, contacts no broker."""
    session_id = require_trading_session(request)
    try:
        return approval.approve_intent(
            intent_id=intent_id,
            mode=mode,
            symbol=body.symbol,
            side=body.side,
            quantity=body.quantity,
            order_type=body.order_type,
            limit_price=body.limit_price,
            acknowledgement=body.acknowledgement,
            live_ack=body.live_ack,
            totp_code=body.totp_code,
            session_id=session_id,
            actor=session_id[:16],
        )
    except approval.ApprovalError as exc:
        raise approval_http_error(exc) from None


@router.post("/{mode}/intents/{intent_id}/cancel")
def cancel_intent(mode: TradingMode, intent_id: str, request: Request):
    require_trading_session(request)
    try:
        return {"intent": approval.cancel_intent(intent_id)}
    except approval.ApprovalError as exc:
        raise approval_http_error(exc) from None


@router.get("/{mode}/audit")
def audit_trail(mode: TradingMode, request: Request, intent_id: Optional[str] = Query(None), limit: int = Query(50, ge=1, le=200)):
    require_trading_session(request)
    return {"audit": approval.audit_trail(intent_id=intent_id, limit=limit)}


@router.post("/{mode}/orders")
def submit_approved_order(mode: TradingMode, payload: ApprovedOrderRequest, request: Request):
    """The only path to the broker, and it requires a fresh human approval token."""
    session_id = require_trading_session(request)
    try:
        intent = approval.redeem_approval(
            payload.intent_id,
            mode,
            payload.approval_token,
            session_id=session_id,
        )
    except approval.ApprovalError as exc:
        raise approval_http_error(exc) from None

    client_id = intent["client_order_id"]
    try:
        order = _place_approved_order(mode, intent, client_id)
    except HTTPException as exc:
        # The broker never confirmed an order, so the intent goes back to draft
        # and any retry needs a new human approval click.
        approval.mark_submission_uncertain(intent["id"], str(exc.detail))
        raise
    return {
        "order": public_order(order),
        "intent": approval.mark_submitted(intent["id"], order.get("id")),
    }


def _place_approved_order(mode: TradingMode, intent: dict, client_id: str) -> dict:
    """Broker calls for an already human-approved intent. Callers are only the
    token-gated endpoint above; nothing else in the codebase reaches the broker."""
    existing = trading_request(
        mode, "GET", "/v2/orders:by_client_order_id", allow_missing=True, params={"client_order_id": client_id},
    )
    if existing is not None:
        public_order(existing)
        if (
            existing.get("symbol") != intent["symbol"] or existing.get("side") != intent["side"]
            or Decimal(str(existing.get("qty"))) != Decimal(intent["quantity"])
            or (existing.get("type") or "limit") != intent["order_type"]
            or Decimal(str(existing.get("limit_price") or 0)) != Decimal(intent["limit_price"] or 0)
        ):
            raise HTTPException(409, "This request ID already belongs to a different order.")
        return existing
    asset = trading_request(mode, "GET", f"/v2/assets/{intent['symbol']}", allow_missing=True)
    if not asset or asset.get("class") != "us_equity" or not asset.get("tradable"):
        raise HTTPException(422, "Symbol is not a tradable US equity.")
    if intent["side"] == "sell":
        position = trading_request(mode, "GET", f"/v2/positions/{intent['symbol']}", allow_missing=True)
        try:
            available = Decimal(str(position.get("qty_available", "0"))) if isinstance(position, dict) else Decimal(0)
        except InvalidOperation:
            available = Decimal(0)
        if not available.is_finite() or available < Decimal(intent["quantity"]):
            raise HTTPException(422, "Available shares are insufficient for this sale.")
    order_body = {
        "symbol": intent["symbol"], "side": intent["side"], "qty": str(intent["quantity"]),
        "type": intent["order_type"],
        "time_in_force": "day", "client_order_id": client_id,
        "position_intent": "buy_to_open" if intent["side"] == "buy" else "sell_to_close",
    }
    if intent["order_type"] == "limit":
        order_body["limit_price"] = str(intent["limit_price"])
    submitted = trading_request(mode, "POST", "/v2/orders", json=order_body)
    return submitted


# 美股定制：人工撤单 / 改价。只作用于券商上已存在、仍未结束的限价单；
# 撤单只会减少风险；改价等同于重新下单，因此要求与批准新订单相同的人工确认。
OPEN_ORDER_STATUSES = {"new", "accepted", "pending_new", "partially_filled", "accepted_for_bidding", "held"}
_ORDER_ID_PATTERN = re.compile(r"^[0-9a-fA-F-]{8,64}$")


def _open_order(mode: TradingMode, order_id: str, symbol: str) -> dict:
    if not _ORDER_ID_PATTERN.fullmatch(order_id or ""):
        raise HTTPException(400, "Invalid order id.")
    order = trading_request(mode, "GET", f"/v2/orders/{order_id}", allow_missing=True)
    if order is None:
        raise HTTPException(404, "Order not found at the broker.")
    public_order(order)
    try:
        expected_symbol = approval.normalize_symbol(symbol)
    except approval.ApprovalError as exc:
        raise approval_http_error(exc) from None
    if order.get("symbol") != expected_symbol:
        raise HTTPException(409, "The order does not match the symbol shown. Refresh the order list.")
    if order.get("status") not in OPEN_ORDER_STATUSES:
        raise HTTPException(409, f"The order is already {order.get('status')} and can no longer be changed.")
    return order


@router.post("/{mode}/orders/{order_id}/cancel")
def cancel_broker_order(mode: TradingMode, order_id: str, body: CancelBrokerOrderRequest, request: Request):
    """Human-initiated cancellation of an open order. Never places or enlarges an order."""
    require_trading_session(request)
    order = _open_order(mode, order_id, body.symbol)
    trading_request(mode, "DELETE", f"/v2/orders/{order_id}")
    approval.record_broker_action(
        action="broker_cancel_requested", mode=mode, symbol=order.get("symbol"), side=order.get("side"),
        quantity=None, limit_price=str(order.get("limit_price") or ""),
        detail={"order_id": order_id, "qty": order.get("qty"), "status_before": order.get("status")},
    )
    after = trading_request(mode, "GET", f"/v2/orders/{order_id}", allow_missing=True) or order
    return {"order": public_order(after)}


@router.post("/{mode}/orders/{order_id}/replace")
def replace_broker_order(mode: TradingMode, order_id: str, body: ReplaceBrokerOrderRequest, request: Request):
    """Change only the limit price of an open order, after the same human confirmation as an approval."""
    require_trading_session(request)
    try:
        approval.check_acknowledgement(mode, body.acknowledgement, body.live_ack)
        approval.check_live_totp(mode, body.totp_code)
        current_price = approval.normalize_price(body.current_limit_price)
        new_price = approval.normalize_price(body.new_limit_price)
        if mode == "live":
            approval.enforce_live_order_guards(mode, "limit", int(body.quantity), new_price)
    except approval.ApprovalError as exc:
        raise approval_http_error(exc) from None
    order = _open_order(mode, order_id, body.symbol)
    if order.get("type") not in (None, "limit"):
        raise HTTPException(409, "Only limit orders can be repriced here.")
    try:
        order_price = approval.normalize_price(order.get("limit_price"))
        order_qty = Decimal(str(order.get("qty")))
    except (approval.ApprovalError, InvalidOperation):
        raise HTTPException(502, "Alpaca returned incomplete order data.") from None
    if order.get("side") != body.side or order_qty != body.quantity or order_price != current_price:
        raise HTTPException(409, "The order changed since it was shown. Refresh the order list and try again.")
    if new_price == order_price:
        raise HTTPException(400, "The new limit price is the same as the current one.")
    replaced = trading_request(mode, "PATCH", f"/v2/orders/{order_id}", json={"limit_price": new_price})
    approval.record_broker_action(
        action="broker_replace_requested", mode=mode, symbol=order.get("symbol"), side=order.get("side"),
        quantity=None, limit_price=new_price,
        detail={"order_id": order_id, "new_order_id": (replaced or {}).get("id"),
                "qty": order.get("qty"), "old_limit_price": order_price},
    )
    return {"order": public_order(replaced), "replaced_order_id": order_id}

# -*- coding: utf-8 -*-
"""Human approval ledger for Alpaca order execution.

Every order DSA sends to Alpaca must pass through this ledger. A broker POST
is reachable only after a human explicitly approved a stored intent and the
single-use token issued by that approval is redeemed at submit time. There is
no code path that submits an order without redeeming such a token, and an
expired or already-redeemed token can never be replayed.

Lifecycle:  draft -> approved (token issued) -> submitted (token redeemed)
                     -> cancelled / expired
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import secrets
import sqlite3
import threading
from contextlib import closing
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Optional

from src.services import totp_service

logger = logging.getLogger(__name__)

MODES = ("paper", "live")
SIDES = ("buy", "sell")
SOURCES = ("manual", "decision_signal", "report")
ORDER_TYPES = ("limit", "market")
STATUSES = ("draft", "approved", "submitted", "cancelled")

PAPER_ACKNOWLEDGEMENT = "I personally approve this order"
LIVE_ACKNOWLEDGEMENT = "I personally approve this live order and accept real-money risk"
DEFAULT_APPROVAL_TTL_SECONDS = 120

# Live-trading hard caps (env vars may only tighten, never loosen)
LIVE_HARD_MAX_ORDER_NOTIONAL = Decimal("5000.00")
LIVE_HARD_MAX_DAILY_NOTIONAL = Decimal("15000.00")

_db_lock = threading.RLock()
_schema_ready: set[str] = set()


class ApprovalError(Exception):
    """Approval gate failure. `code` is stable so the API can map it."""

    def __init__(self, code: str, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(value: datetime) -> str:
    return value.isoformat()


def _clamped_live_cap(env_name: str, hard_cap: Decimal) -> Decimal:
    raw = os.getenv(env_name, "").strip()
    if not raw:
        return hard_cap
    try:
        val = Decimal(raw)
    except (InvalidOperation, ValueError):
        return hard_cap
    if not val.is_finite() or val <= 0:
        return hard_cap
    return min(val, hard_cap).quantize(Decimal("0.01"))


def live_max_order_notional() -> Decimal:
    """Per-order notional cap for live trading (env may only tighten)."""
    return _clamped_live_cap("DSA_ALPACA_LIVE_MAX_ORDER_NOTIONAL", LIVE_HARD_MAX_ORDER_NOTIONAL)


def live_max_daily_notional() -> Decimal:
    """UTC daily cumulative notional cap for live trading (env may only tighten)."""
    return _clamped_live_cap("DSA_ALPACA_LIVE_MAX_DAILY_NOTIONAL", LIVE_HARD_MAX_DAILY_NOTIONAL)


def check_live_totp(mode: str, totp_code: Any = None) -> None:
    """Require valid out-of-band 6-digit TOTP confirmation for live mode."""
    if mode != "live":
        return
    secret = totp_service.resolve_live_totp_secret()
    if not secret:
        raise ApprovalError(
            "live_totp_not_configured",
            "Live trading requires out-of-band TOTP (DSA_ALPACA_LIVE_TOTP_SECRET or isolated live file).",
            status=403,
        )
    if not totp_service.verify_totp(secret, str(totp_code or "")):
        raise ApprovalError(
            "live_totp_invalid",
            "Invalid or missing 6-digit TOTP code for live trading.",
            status=403,
        )


def _live_daily_submitted_notional(connection: sqlite3.Connection, utc_day_prefix: str) -> Decimal:
    rows = connection.execute(
        "SELECT quantity, limit_price FROM trade_intents "
        "WHERE mode = 'live' AND status = 'submitted' AND updated_at LIKE ?",
        (f"{utc_day_prefix}%",),
    ).fetchall()
    total = Decimal("0.00")
    for r in rows:
        try:
            price = Decimal(str(r["limit_price"] or "0"))
            qty = Decimal(int(r["quantity"]))
            if price > 0 and qty > 0:
                total += qty * price
        except (InvalidOperation, TypeError, ValueError):
            continue
    return total


def enforce_live_order_guards(
    mode: str,
    order_type: str,
    quantity: int,
    limit_price: Optional[str],
    connection: Optional[sqlite3.Connection] = None,
) -> None:
    """Enforce live-only safety caps: limit-only + per-order & daily notional caps."""
    if mode != "live":
        return
    if order_type != "limit":
        raise ApprovalError(
            "live_market_order_disabled",
            "Live mode only allows limit orders to protect against uncontrolled slippage.",
            status=403,
        )
    if not limit_price:
        raise ApprovalError("invalid_price", "Live limit orders require a valid limit price.", status=400)
    notional = (Decimal(int(quantity)) * Decimal(limit_price)).quantize(Decimal("0.01"))
    order_cap = live_max_order_notional()
    if notional > order_cap:
        raise ApprovalError(
            "live_order_notional_exceeded",
            f"Live order notional ${notional} exceeds the hard per-order cap of ${order_cap}.",
            status=403,
        )
    daily_cap = live_max_daily_notional()
    utc_day = _utc_now().strftime("%Y-%m-%d")
    if connection is not None:
        used = _live_daily_submitted_notional(connection, utc_day)
    else:
        with _db_lock, closing(_prepared_connection()) as conn:
            used = _live_daily_submitted_notional(conn, utc_day)
    if used + notional > daily_cap:
        raise ApprovalError(
            "live_daily_notional_exceeded",
            f"Live order notional ${notional} plus today's submitted ${used} exceeds the daily cap of ${daily_cap}.",
            status=403,
        )


def approval_ttl_seconds() -> int:
    raw = os.getenv("DSA_ORDER_APPROVAL_TTL", "").strip()
    if not raw:
        return DEFAULT_APPROVAL_TTL_SECONDS
    try:
        value = int(raw)
    except ValueError:
        return DEFAULT_APPROVAL_TTL_SECONDS
    return max(15, min(900, value))


def database_path() -> Path:
    configured = os.getenv("TRADE_APPROVAL_DB_PATH", "").strip()
    if configured:
        return Path(configured)
    base = Path(os.getenv("DATABASE_PATH", "./data/stock_analysis.db"))
    return base.with_name("trade_approval_ledger.db")


def _connect() -> sqlite3.Connection:
    path = database_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(path), timeout=10)
    connection.row_factory = sqlite3.Row
    return connection


def _prepared_connection() -> sqlite3.Connection:
    path = database_path()
    connection = _connect()
    _ensure_schema(connection, str(path))
    return connection
    path = database_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(path), timeout=10)
    connection.row_factory = sqlite3.Row
    return connection


def _ensure_schema(connection: sqlite3.Connection, path: str) -> None:
    if path in _schema_ready:
        return
    with _db_lock:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS trade_intents (
                id TEXT PRIMARY KEY,
                mode TEXT NOT NULL CHECK (mode IN ('paper', 'live')),
                symbol TEXT NOT NULL,
                side TEXT NOT NULL CHECK (side IN ('buy', 'sell')),
                quantity INTEGER NOT NULL CHECK (quantity > 0),
                limit_price TEXT NOT NULL,
                client_order_id TEXT NOT NULL UNIQUE,
                source TEXT NOT NULL,
                signal_ref TEXT,
                signal_summary TEXT,
                note TEXT,
                status TEXT NOT NULL CHECK (status IN ('draft', 'approved', 'submitted', 'cancelled')),
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                broker_order_id TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_trade_intents_mode_status
                ON trade_intents (mode, status, created_at DESC);
            CREATE TABLE IF NOT EXISTS trade_approvals (
                id TEXT PRIMARY KEY,
                intent_id TEXT NOT NULL REFERENCES trade_intents(id),
                token_hash TEXT NOT NULL,
                issued_at TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                redeemed_at TEXT,
                echo_symbol TEXT NOT NULL,
                echo_side TEXT NOT NULL,
                echo_quantity INTEGER NOT NULL,
                echo_limit_price TEXT NOT NULL,
                acknowledgement TEXT NOT NULL,
                actor TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_trade_approvals_intent
                ON trade_approvals (intent_id, issued_at DESC);
            CREATE TABLE IF NOT EXISTS trade_audit (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                intent_id TEXT,
                action TEXT NOT NULL,
                mode TEXT,
                symbol TEXT,
                side TEXT,
                quantity INTEGER,
                limit_price TEXT,
                detail TEXT,
                at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_trade_audit_intent ON trade_audit (intent_id, id DESC);
            """
        )
        _add_column_if_missing(connection, "trade_intents", "order_type", "TEXT NOT NULL DEFAULT 'limit'")
        _add_column_if_missing(connection, "trade_approvals", "echo_order_type", "TEXT NOT NULL DEFAULT 'limit'")
        _add_column_if_missing(connection, "trade_approvals", "session_id", "TEXT NOT NULL DEFAULT ''")
        connection.commit()
    _schema_ready.add(path)


def _add_column_if_missing(connection: sqlite3.Connection, table: str, column: str, ddl: str) -> None:
    """Additive migration for ledgers created before market orders existed (old rows stay limit)."""
    columns = {row[1] for row in connection.execute(f"PRAGMA table_info({table})").fetchall()}
    if column not in columns:
        connection.execute(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}")


def _normalize_order(order_type: Any, limit_price: Any) -> tuple[str, Optional[str]]:
    """Limit orders need a price; market orders must not carry one."""
    kind = str(order_type or "limit").strip().lower()
    if kind not in ORDER_TYPES:
        raise ApprovalError("invalid_order_type", "Order type must be limit or market.")
    if kind == "market":
        if limit_price not in (None, ""):
            raise ApprovalError("invalid_price", "Market orders must not carry a limit price.")
        return kind, None
    return kind, _normalize_price(limit_price)


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _normalize_price(value: Any) -> str:
    try:
        price = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        raise ApprovalError("invalid_price", "Limit price must be a positive number with at most 2 decimals.")
    if not price.is_finite() or price <= 0 or price > Decimal("1000000"):
        raise ApprovalError("invalid_price", "Limit price must be a positive number with at most 2 decimals.")
    if price != price.quantize(Decimal("0.01")):
        raise ApprovalError("invalid_price", "Limit price must be a positive number with at most 2 decimals.")
    return f"{price:.2f}"


def _normalize_symbol(value: Any) -> str:
    symbol = str(value or "").strip().upper()
    if not symbol or len(symbol) > 10:
        raise ApprovalError("invalid_symbol", "Symbol is not a valid US equity ticker.")
    if not all(char.isalnum() or char in ".-" for char in symbol):
        raise ApprovalError("invalid_symbol", "Symbol is not a valid US equity ticker.")
    return symbol


def _intent_row(row: sqlite3.Row) -> dict[str, Any]:
    summary = row["signal_summary"]
    try:
        signal_summary = json.loads(summary) if summary else None
    except (TypeError, ValueError):
        signal_summary = None
    return {
        "id": row["id"],
        "mode": row["mode"],
        "symbol": row["symbol"],
        "side": row["side"],
        "quantity": row["quantity"],
        "order_type": row["order_type"] or "limit",
        "limit_price": row["limit_price"] or None,
        "client_order_id": row["client_order_id"],
        "source": row["source"],
        "signal_ref": row["signal_ref"],
        "signal_summary": signal_summary,
        "note": row["note"],
        "status": row["status"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "broker_order_id": row["broker_order_id"],
    }


def _record_audit(
    connection: sqlite3.Connection,
    *,
    intent_id: Optional[str],
    action: str,
    mode: Optional[str],
    symbol: Optional[str],
    side: Optional[str],
    quantity: Optional[int],
    limit_price: Optional[str],
    detail: Optional[dict[str, Any]] = None,
) -> None:
    connection.execute(
        "INSERT INTO trade_audit (intent_id, action, mode, symbol, side, quantity, limit_price, detail, at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            intent_id, action, mode, symbol, side, quantity, limit_price,
            json.dumps(detail, ensure_ascii=False) if detail is not None else None,
            _iso(_utc_now()),
        ),
    )


def create_intent(
    *,
    mode: str,
    symbol: Any,
    side: str,
    quantity: Any,
    limit_price: Any = None,
    order_type: str = "limit",
    source: str = "manual",
    signal_ref: Optional[str] = None,
    signal_summary: Optional[dict[str, Any]] = None,
    note: Optional[str] = None,
) -> dict[str, Any]:
    """Store an order proposal. This never talks to the broker."""
    if mode not in MODES:
        raise ApprovalError("invalid_mode", "Trading mode must be paper or live.")
    if side not in SIDES:
        raise ApprovalError("invalid_side", "Order side must be buy or sell.")
    if source not in SOURCES:
        raise ApprovalError("invalid_source", "Order source must be manual, decision_signal or report.")
    try:
        shares = int(quantity)
    except (TypeError, ValueError):
        raise ApprovalError("invalid_quantity", "Quantity must be a positive whole number of shares.")
    if shares <= 0 or shares > 9_007_199_254_740_991:
        raise ApprovalError("invalid_quantity", "Quantity must be a positive whole number of shares.")

    normalized_symbol = _normalize_symbol(symbol)
    normalized_type, normalized_price = _normalize_order(order_type, limit_price)
    enforce_live_order_guards(mode, normalized_type, shares, normalized_price)
    intent_id = secrets.token_hex(16)
    client_order_id = secrets.token_urlsafe(32)
    now = _utc_now()

    with _db_lock, closing(_prepared_connection()) as connection:
        connection.execute(
            "INSERT INTO trade_intents (id, mode, symbol, side, quantity, order_type, limit_price, client_order_id, source, "
            "signal_ref, signal_summary, note, status, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'draft', ?, ?)",
            (
                intent_id, mode, normalized_symbol, side, shares, normalized_type,
                normalized_price or "", client_order_id, source,
                signal_ref, json.dumps(signal_summary, ensure_ascii=False) if signal_summary else None,
                note.strip() if note else None, _iso(now), _iso(now),
            ),
        )
        _record_audit(
            connection, intent_id=intent_id, action="intent_created", mode=mode,
            symbol=normalized_symbol, side=side, quantity=shares, limit_price=normalized_price,
            detail={"source": source, "signal_ref": signal_ref, "order_type": normalized_type},
        )
        connection.commit()
        row = connection.execute("SELECT * FROM trade_intents WHERE id = ?", (intent_id,)).fetchone()
    return _intent_row(row)


def get_intent(intent_id: str) -> dict[str, Any]:
    with _db_lock, closing(_prepared_connection()) as connection:
        row = connection.execute("SELECT * FROM trade_intents WHERE id = ?", (intent_id,)).fetchone()
    if row is None:
        raise ApprovalError("intent_not_found", "Order intent does not exist.", status=404)
    return _intent_row(row)


def list_intents(mode: str, status: Optional[str] = None, limit: int = 50) -> list[dict[str, Any]]:
    limit = max(1, min(200, int(limit)))
    sql = "SELECT * FROM trade_intents WHERE mode = ?"
    params: list[Any] = [mode]
    if status:
        sql += " AND status = ?"
        params.append(status)
    sql += " ORDER BY created_at DESC LIMIT ?"
    params.append(limit)
    with _db_lock, closing(_prepared_connection()) as connection:
        rows = connection.execute(sql, params).fetchall()
    return [_intent_row(row) for row in rows]


def active_pending_count(mode: str) -> int:
    return sum(1 for intent in list_intents(mode, "draft", 200)) + sum(1 for intent in list_intents(mode, "approved", 200))


def approve_intent(
    *,
    intent_id: str,
    mode: str,
    symbol: Any,
    side: str,
    quantity: Any,
    limit_price: Any = None,
    acknowledgement: str = "",
    order_type: str = "limit",
    live_ack: Optional[str] = None,
    totp_code: Optional[str] = None,
    session_id: Optional[str] = None,
    actor: str = "local_user",
) -> dict[str, Any]:
    """Issue a single-use approval token. The broker is not contacted here."""
    intent = get_intent(intent_id)
    if intent["mode"] != mode:
        raise ApprovalError("mode_mismatch", "Approval mode does not match the intent's trading mode.", status=403)
    if intent["status"] == "submitted":
        raise ApprovalError("already_submitted", "This intent was already sent to the broker.", status=409)
    if intent["status"] == "cancelled":
        raise ApprovalError("cancelled", "This intent was cancelled.", status=409)

    echo_symbol = _normalize_symbol(symbol)
    echo_type, echo_price = _normalize_order(order_type, limit_price)
    try:
        echo_quantity = int(quantity)
    except (TypeError, ValueError):
        raise ApprovalError("invalid_quantity", "Quantity must be a positive whole number of shares.")

    if (
        echo_symbol != intent["symbol"]
        or side != intent["side"]
        or echo_quantity != intent["quantity"]
        or echo_type != intent["order_type"]
        or echo_price != intent["limit_price"]
    ):
        raise ApprovalError(
            "params_mismatch",
            "The approved parameters do not match the stored order. Nothing was sent to the broker.",
        )

    expected_ack = check_acknowledgement(mode, acknowledgement, live_ack)
    check_live_totp(mode, totp_code)

    token = secrets.token_urlsafe(32)
    ttl = approval_ttl_seconds()
    now = _utc_now()
    approval_id = secrets.token_hex(12)
    bound_session = str(session_id or "").strip()

    with _db_lock, closing(_prepared_connection()) as connection:
        enforce_live_order_guards(mode, echo_type, echo_quantity, echo_price, connection=connection)
        connection.execute(
            "INSERT INTO trade_approvals (id, intent_id, token_hash, issued_at, expires_at, echo_symbol, echo_side, "
            "echo_quantity, echo_limit_price, echo_order_type, acknowledgement, actor, session_id) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (approval_id, intent_id, _token_hash(token), _iso(now), _iso(now + timedelta(seconds=ttl)),
             echo_symbol, side, echo_quantity, echo_price or "", echo_type, expected_ack, actor, bound_session),
        )
        connection.execute("UPDATE trade_intents SET status = 'approved', updated_at = ? WHERE id = ?", (_iso(now), intent_id))
        _record_audit(
            connection, intent_id=intent_id, action="approved", mode=mode, symbol=echo_symbol,
            side=side, quantity=echo_quantity, limit_price=echo_price,
            detail={"ttl_seconds": ttl, "approval_id": approval_id, "order_type": echo_type},
        )
        connection.commit()

    return {
        "intent": get_intent(intent_id),
        "approval_token": token,
        "issued_at": _iso(now),
        "expires_at": _iso(now + timedelta(seconds=ttl)),
        "ttl_seconds": ttl,
    }


def check_acknowledgement(mode: str, acknowledgement: Any, live_ack: Any = None) -> str:
    """Same human confirmation for approving a new order and for repricing a live one."""
    expected_ack = LIVE_ACKNOWLEDGEMENT if mode == "live" else PAPER_ACKNOWLEDGEMENT
    if str(acknowledgement or "").strip() != expected_ack:
        raise ApprovalError("acknowledgement_required", "The approval acknowledgement was not confirmed.")
    if mode == "live" and str(live_ack or "").strip().lower() != "live":
        raise ApprovalError(
            "live_acknowledgement_required",
            "Live orders need the extra live-trading confirmation: type 'live'.",
        )
    return expected_ack


def normalize_price(value: Any) -> str:
    return _normalize_price(value)


def normalize_symbol(value: Any) -> str:
    return _normalize_symbol(value)


def record_broker_action(
    *,
    action: str,
    mode: str,
    symbol: Optional[str],
    side: Optional[str],
    quantity: Optional[int],
    limit_price: Optional[str],
    detail: Optional[dict[str, Any]] = None,
) -> None:
    """Audit a human action on an order already at the broker (cancel / reprice)."""
    with _db_lock, closing(_prepared_connection()) as connection:
        _record_audit(
            connection, intent_id=None, action=action, mode=mode, symbol=symbol,
            side=side, quantity=quantity, limit_price=limit_price, detail=detail,
        )
        connection.commit()


def cancel_intent(intent_id: str, reason: Optional[str] = None) -> dict[str, Any]:
    intent = get_intent(intent_id)
    if intent["status"] == "submitted":
        raise ApprovalError("already_submitted", "This intent was already sent to the broker.", status=409)
    now = _utc_now()
    with _db_lock, closing(_prepared_connection()) as connection:
        connection.execute("UPDATE trade_intents SET status = 'cancelled', updated_at = ? WHERE id = ?", (_iso(now), intent_id))
        _record_audit(
            connection, intent_id=intent_id, action="cancelled", mode=intent["mode"], symbol=intent["symbol"],
            side=intent["side"], quantity=intent["quantity"], limit_price=intent["limit_price"],
            detail={"reason": reason},
        )
        connection.commit()
    return get_intent(intent_id)


def redeem_approval(
    intent_id: str,
    mode: str,
    token: str,
    *,
    session_id: Optional[str] = None,
) -> dict[str, Any]:
    """Validate and consume the approval token. Single use, time limited."""
    intent = get_intent(intent_id)
    if intent["mode"] != mode:
        raise ApprovalError("mode_mismatch", "Order mode does not match the intent's trading mode.", status=403)
    if not token or len(token) < 16:
        raise ApprovalError("approval_required", "No human approval token was supplied.", status=403)
    if intent["status"] == "submitted":
        raise ApprovalError("already_submitted", "This intent was already sent to the broker.", status=409)
    if intent["status"] == "cancelled":
        raise ApprovalError("cancelled", "This intent was cancelled.", status=409)

    token_hash = _token_hash(token)
    now = _utc_now()
    with _db_lock, closing(_prepared_connection()) as connection:
        row = connection.execute(
            "SELECT * FROM trade_approvals WHERE intent_id = ? ORDER BY issued_at DESC LIMIT 1", (intent_id,)
        ).fetchone()
        if row is None or not hmac.compare_digest(row["token_hash"], token_hash):
            _record_audit(
                connection, intent_id=intent_id, action="approval_rejected", mode=mode,
                symbol=intent["symbol"], side=intent["side"], quantity=intent["quantity"],
                limit_price=intent["limit_price"], detail={"reason": "token_missing_or_invalid"},
            )
            connection.commit()
            raise ApprovalError("approval_required", "This order has no valid human approval.", status=403)
        if row["redeemed_at"]:
            raise ApprovalError("approval_reused", "This approval token was already used.", status=409)
        stored_session = str(row["session_id"] or "").strip()
        caller_session = str(session_id or "").strip()
        if stored_session and not hmac.compare_digest(stored_session, caller_session):
            _record_audit(
                connection, intent_id=intent_id, action="approval_rejected", mode=mode,
                symbol=intent["symbol"], side=intent["side"], quantity=intent["quantity"],
                limit_price=intent["limit_price"], detail={"reason": "session_mismatch"},
            )
            connection.commit()
            raise ApprovalError(
                "session_mismatch",
                "This approval token was issued to a different authenticated session.",
                status=403,
            )
        if now > datetime.fromisoformat(row["expires_at"]):
            _record_audit(
                connection, intent_id=intent_id, action="approval_expired", mode=mode,
                symbol=intent["symbol"], side=intent["side"], quantity=intent["quantity"],
                limit_price=intent["limit_price"], detail={"expired_at": row["expires_at"]},
            )
            connection.commit()
            raise ApprovalError("approval_expired", "The approval expired. Approve the order again.", status=410)
        enforce_live_order_guards(
            mode,
            intent["order_type"],
            intent["quantity"],
            intent["limit_price"],
            connection=connection,
        )
        connection.execute(
            "UPDATE trade_approvals SET redeemed_at = ? WHERE id = ?", (_iso(now), row["id"])
        )
        _record_audit(
            connection, intent_id=intent_id, action="approval_redeemed", mode=mode,
            symbol=intent["symbol"], side=intent["side"], quantity=intent["quantity"],
            limit_price=intent["limit_price"], detail={"approval_id": row["id"]},
        )
        connection.commit()
    return intent


def mark_submitted(intent_id: str, broker_order_id: Optional[str]) -> dict[str, Any]:
    now = _utc_now()
    with _db_lock, closing(_prepared_connection()) as connection:
        connection.execute(
            "UPDATE trade_intents SET status = 'submitted', broker_order_id = ?, updated_at = ? WHERE id = ?",
            (broker_order_id, _iso(now), intent_id),
        )
        row = connection.execute("SELECT * FROM trade_intents WHERE id = ?", (intent_id,)).fetchone()
        if row is not None:
            _record_audit(
                connection, intent_id=intent_id, action="order_submitted", mode=row["mode"], symbol=row["symbol"],
                side=row["side"], quantity=row["quantity"], limit_price=row["limit_price"] or None,
                detail={"broker_order_id": broker_order_id},
            )
        connection.commit()
    return get_intent(intent_id)


def mark_submission_uncertain(intent_id: str, reason: str) -> dict[str, Any]:
    """Broker call failed after the token was consumed: the human must approve again to retry."""
    now = _utc_now()
    with _db_lock, closing(_prepared_connection()) as connection:
        connection.execute("UPDATE trade_intents SET status = 'draft', updated_at = ? WHERE id = ?", (_iso(now), intent_id))
        _record_audit(
            connection, intent_id=intent_id, action="submission_failed", detail={"reason": reason},
            mode=None, symbol=None, side=None, quantity=None, limit_price=None,
        )
        connection.commit()
    return get_intent(intent_id)


def audit_trail(intent_id: Optional[str] = None, limit: int = 50) -> list[dict[str, Any]]:
    limit = max(1, min(200, int(limit)))
    if intent_id:
        sql = "SELECT * FROM trade_audit WHERE intent_id = ? ORDER BY id DESC LIMIT ?"
        params: list[Any] = [intent_id, limit]
    else:
        sql = "SELECT * FROM trade_audit ORDER BY id DESC LIMIT ?"
        params = [limit]
    with _db_lock, closing(_prepared_connection()) as connection:
        rows = connection.execute(sql, params).fetchall()
    trail = []
    for row in rows:
        try:
            detail = json.loads(row["detail"]) if row["detail"] else None
        except (TypeError, ValueError):
            detail = None
        trail.append({
            "id": row["id"],
            "intent_id": row["intent_id"],
            "action": row["action"],
            "mode": row["mode"],
            "symbol": row["symbol"],
            "side": row["side"],
            "quantity": row["quantity"],
            "limit_price": row["limit_price"],
            "detail": detail,
            "at": row["at"],
        })
    return trail

# -*- coding: utf-8 -*-
"""第 4 期治理层：SHA-256 哈希链决策账本（decision_ledger）+ 全局总开关（Kill Switch）。

设计原则：
1. 哈希链账本持久化在独立数据库 `data/quant.db` 的 `decision_ledger` 表中，绝不碰 `data/stock_analysis.db`。
2. 每条账本记录通过 SHA-256 链接前一条的 `entry_hash`（首条 `prev_hash = "GENESIS"`）；
   任意单条篡改、删行或重排均会被 `verify_chain()` 精确检出。
3. Kill Switch（总开关）采用文件哨兵（`data/QUANT_KILL_SWITCH.json`）+ 哈希链账本双写审计，
   绝不修改现有手动交易审批闸门或 TOTP 逻辑。
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import uuid

from src.quant.quant_db import DEFAULT_QUANT_DB_PATH, QuantDatabase


DEFAULT_KILL_SWITCH_PATH = Path(__file__).resolve().parents[2] / "data" / "QUANT_KILL_SWITCH.json"
GENESIS_HASH = "GENESIS"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def compute_entry_hash(
    *,
    prev_hash: str,
    decision_id: str,
    event_type: str,
    ticker: Optional[str],
    action: Optional[str],
    payload_json: str,
    created_at: str,
) -> str:
    """计算单条账本记录的确定性 SHA-256 哈希值。"""
    canonical = json.dumps(
        {
            "prev_hash": prev_hash,
            "decision_id": decision_id,
            "event_type": event_type,
            "ticker": ticker or "",
            "action": action or "",
            "payload_json": payload_json,
            "created_at": created_at,
        },
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class HashChainLedger:
    """不可篡改的 SHA-256 哈希链决策账本（落库 data/quant.db -> decision_ledger）。"""

    def __init__(self, db_path: Optional[Path | str] = None) -> None:
        self.db = QuantDatabase(db_path or DEFAULT_QUANT_DB_PATH)

    def append(
        self,
        *,
        event_type: str,
        payload: Dict[str, Any],
        ticker: Optional[str] = None,
        action: Optional[str] = None,
        decision_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """追加一条带 SHA-256 哈希链指针的决策记录。"""
        did = decision_id or f"dec_{uuid.uuid4().hex[:16]}"
        created_at = _utc_now_iso()
        norm_ticker = ticker.strip().upper() if ticker else None
        payload_json = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))

        with self.db.connect() as conn:
            last = conn.execute(
                "SELECT entry_hash FROM decision_ledger ORDER BY seq_id DESC LIMIT 1"
            ).fetchone()
            prev_hash = str(last["entry_hash"]) if last is not None else GENESIS_HASH
            entry_hash = compute_entry_hash(
                prev_hash=prev_hash,
                decision_id=did,
                event_type=event_type,
                ticker=norm_ticker,
                action=action,
                payload_json=payload_json,
                created_at=created_at,
            )
            cur = conn.execute(
                """
                INSERT INTO decision_ledger (
                    decision_id, event_type, ticker, action, payload_json,
                    prev_hash, entry_hash, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (did, event_type, norm_ticker, action, payload_json, prev_hash, entry_hash, created_at),
            )
            seq_id = int(cur.lastrowid)

        return {
            "seq_id": seq_id,
            "decision_id": did,
            "event_type": event_type,
            "ticker": norm_ticker,
            "action": action,
            "payload": payload,
            "prev_hash": prev_hash,
            "entry_hash": entry_hash,
            "created_at": created_at,
        }

    def list_entries(
        self,
        *,
        ticker: Optional[str] = None,
        event_type: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> Dict[str, Any]:
        clauses: List[str] = []
        params: List[Any] = []
        if ticker:
            clauses.append("ticker = ?")
            params.append(ticker.strip().upper())
        if event_type:
            clauses.append("event_type = ?")
            params.append(event_type.strip())
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        with self.db.connect() as conn:
            total = int(
                conn.execute(f"SELECT COUNT(*) AS c FROM decision_ledger {where_sql}", params).fetchone()["c"]
            )
            rows = conn.execute(
                f"""
                SELECT * FROM decision_ledger
                {where_sql}
                ORDER BY seq_id DESC
                LIMIT ? OFFSET ?
                """,
                [*params, int(limit), int(offset)],
            ).fetchall()

        items: List[Dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            d["payload"] = json.loads(d.pop("payload_json", "{}") or "{}")
            items.append(d)
        return {"total": total, "limit": int(limit), "offset": int(offset), "items": items}

    def verify_chain(self) -> Dict[str, Any]:
        """从 GENESIS 起逐条重算 SHA-256，验证全链零篡改。"""
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM decision_ledger ORDER BY seq_id ASC"
            ).fetchall()

        expected_prev = GENESIS_HASH
        checked = 0
        for r in rows:
            checked += 1
            seq_id = int(r["seq_id"])
            stored_prev = str(r["prev_hash"])
            stored_hash = str(r["entry_hash"])
            if stored_prev != expected_prev:
                return {
                    "valid": False,
                    "checked_count": checked,
                    "broken_seq_id": seq_id,
                    "reason": f"seq_id={seq_id} 的 prev_hash 断裂（期望 {expected_prev[:12]}...，实际 {stored_prev[:12]}...）",
                    "head_hash": stored_hash,
                }
            recomputed = compute_entry_hash(
                prev_hash=stored_prev,
                decision_id=str(r["decision_id"]),
                event_type=str(r["event_type"]),
                ticker=r["ticker"],
                action=r["action"],
                payload_json=str(r["payload_json"]),
                created_at=str(r["created_at"]),
            )
            if recomputed != stored_hash:
                return {
                    "valid": False,
                    "checked_count": checked,
                    "broken_seq_id": seq_id,
                    "reason": f"seq_id={seq_id} 内容哈希不匹配（疑似被篡改）",
                    "head_hash": stored_hash,
                }
            expected_prev = stored_hash

        return {
            "valid": True,
            "checked_count": checked,
            "broken_seq_id": None,
            "reason": "哈希链完整，未发现篡改" if checked > 0 else "账本为空（有效）",
            "head_hash": expected_prev,
        }


class QuantKillSwitch:
    """量化全局总开关（Kill Switch）：文件哨兵持久化 + 哈希链账本双写审计。"""

    def __init__(
        self,
        *,
        state_path: Optional[Path | str] = None,
        db_path: Optional[Path | str] = None,
    ) -> None:
        self.state_path = Path(state_path) if state_path is not None else DEFAULT_KILL_SWITCH_PATH
        self.ledger = HashChainLedger(db_path=db_path)

    def get_status(self) -> Dict[str, Any]:
        if not self.state_path.is_file():
            return {
                "engaged": False,
                "reason": "",
                "actor": "",
                "updated_at": None,
                "state_path": str(self.state_path),
            }
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
        except Exception:
            # 文件损坏时 fail-closed：保守视为熔断开启
            return {
                "engaged": True,
                "reason": "kill_switch_file_corrupted_fail_closed",
                "actor": "system",
                "updated_at": _utc_now_iso(),
                "state_path": str(self.state_path),
            }
        return {
            "engaged": bool(data.get("engaged", False)),
            "reason": str(data.get("reason", "")),
            "actor": str(data.get("actor", "")),
            "updated_at": data.get("updated_at"),
            "state_path": str(self.state_path),
        }

    def set_state(
        self,
        *,
        engaged: bool,
        reason: str = "",
        actor: str = "user",
    ) -> Dict[str, Any]:
        now = _utc_now_iso()
        state = {
            "engaged": bool(engaged),
            "reason": reason.strip() or ("人工开启总开关熔断" if engaged else "人工解除总开关熔断"),
            "actor": actor.strip() or "user",
            "updated_at": now,
        }
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")

        ledger_entry = self.ledger.append(
            event_type="kill_switch",
            ticker=None,
            action="ENGAGE" if engaged else "RELEASE",
            payload=state,
        )
        return {
            **state,
            "state_path": str(self.state_path),
            "ledger_seq_id": ledger_entry["seq_id"],
            "ledger_entry_hash": ledger_entry["entry_hash"],
        }

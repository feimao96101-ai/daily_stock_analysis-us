# -*- coding: utf-8 -*-
"""独立量化数据库 data/quant.db（与 data/stock_analysis.db 完全隔离）。

严格包含 6 张表（按 HANDOFF 第 2 期约定）：
1. factor_registry   —— 全量因子注册表（287 Vibe-Trading + 158 DSA Alpha158 + 未来因子），
                        记录用途角色（profile_only / candidate_signal）、IC 验证状态与选股资格。
2. factor_values     —— 因子截面/时序计算值存储。
3. validation_runs   —— 每次因子或策略验证的完整运行记录与门禁结论。
4. rl_models         —— 强化学习模型注册与评估表（第 3 期启用）。
5. decision_ledger   —— 哈希链决策账本表（第 4 期启用，含 prev_hash / entry_hash）。
6. data_manifest     —— 外部与本地量化数据集清单（日线、1 分钟 parquet、因子源等）。
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple


DEFAULT_QUANT_DB_PATH = Path(__file__).resolve().parents[2] / "data" / "quant.db"

REQUIRED_TABLES: Tuple[str, ...] = (
    "factor_registry",
    "factor_values",
    "validation_runs",
    "rl_models",
    "decision_ledger",
    "data_manifest",
)


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS factor_registry (
    factor_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    source TEXT NOT NULL,                  -- vibe_academic / vibe_alpha101 / vibe_fundamental / vibe_qlib158 / dsa_alpha158
    family TEXT NOT NULL,                  -- academic / alpha101 / fundamental / qlib158 / alpha158
    role TEXT NOT NULL DEFAULT 'candidate_signal',  -- candidate_signal | profile_only
    ic_status TEXT NOT NULL DEFAULT 'unverified',   -- passed | failed | missing_required_columns | error | unverified
    screening_eligible INTEGER NOT NULL DEFAULT 0,  -- 0=不可进选股, 1=通过IC门禁可进选股（Alpha158 强制 0）
    eval_horizon_days INTEGER DEFAULT 5,
    n_periods INTEGER,
    pearson_ic_mean REAL,
    rank_ic_mean REAL,
    rank_ic_std REAL,
    rank_icir REAL,
    rank_ic_nw_tstat REAL,
    top_minus_bottom_mean REAL,
    quantile_monotonicity REAL,
    top_quantile_turnover_mean REAL,
    columns_required_json TEXT DEFAULT '[]',
    note TEXT DEFAULT '',
    meta_json TEXT DEFAULT '{}',
    validated_at TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_factor_registry_source ON factor_registry(source);
CREATE INDEX IF NOT EXISTS idx_factor_registry_role ON factor_registry(role);
CREATE INDEX IF NOT EXISTS idx_factor_registry_status ON factor_registry(ic_status);
CREATE INDEX IF NOT EXISTS idx_factor_registry_eligible ON factor_registry(screening_eligible);

CREATE TABLE IF NOT EXISTS factor_values (
    factor_id TEXT NOT NULL,
    as_of_date TEXT NOT NULL,
    ticker TEXT NOT NULL,
    value REAL,
    zscore REAL,
    percentile REAL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (factor_id, as_of_date, ticker),
    FOREIGN KEY (factor_id) REFERENCES factor_registry(factor_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_factor_values_date_ticker ON factor_values(as_of_date, ticker);

CREATE TABLE IF NOT EXISTS validation_runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    target_type TEXT NOT NULL,             -- factor | strategy | crosscheck
    target_id TEXT NOT NULL,
    engine TEXT NOT NULL,
    stage TEXT NOT NULL,                   -- validated | rejected | screening_only | error
    verdict TEXT NOT NULL,                 -- passed | failed | screening_only_not_validated | error
    passed INTEGER NOT NULL DEFAULT 0,
    horizon_days INTEGER,
    dataset_id TEXT,
    metrics_json TEXT NOT NULL DEFAULT '{}',
    gate_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_validation_runs_target ON validation_runs(target_type, target_id);
CREATE INDEX IF NOT EXISTS idx_validation_runs_created ON validation_runs(created_at);

CREATE TABLE IF NOT EXISTS rl_models (
    model_id TEXT PRIMARY KEY,
    framework TEXT NOT NULL,               -- finrl_x | finrl_classic
    algorithm TEXT NOT NULL,               -- PPO | A2C | DDPG | TD3 | SAC
    universe TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'registered',  -- registered | evaluated | paper_dry_run | archived
    artifact_path TEXT,
    train_start TEXT,
    train_end TEXT,
    eval_metrics_json TEXT NOT NULL DEFAULT '{}',
    risk_config_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS decision_ledger (
    seq_id INTEGER PRIMARY KEY AUTOINCREMENT,
    decision_id TEXT NOT NULL UNIQUE,
    event_type TEXT NOT NULL,              -- signal | debate | risk_check | kill_switch | manual_intent
    ticker TEXT,
    action TEXT,
    payload_json TEXT NOT NULL,
    prev_hash TEXT NOT NULL,
    entry_hash TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_decision_ledger_ticker ON decision_ledger(ticker);
CREATE INDEX IF NOT EXISTS idx_decision_ledger_created ON decision_ledger(created_at);

CREATE TABLE IF NOT EXISTS data_manifest (
    dataset_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    kind TEXT NOT NULL,                    -- daily_ohlcv | minute_ohlcv | factor_zoo | pit_universe
    path TEXT NOT NULL,
    file_size_bytes INTEGER,
    row_count INTEGER,
    ticker_count INTEGER,
    date_start TEXT,
    date_end TEXT,
    dirty_dates_json TEXT NOT NULL DEFAULT '[]',
    meta_json TEXT NOT NULL DEFAULT '{}',
    updated_at TEXT NOT NULL
);
"""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class QuantDatabase:
    """独立量化数据库 `data/quant.db` 的轻量 SQLite 访问层。"""

    def __init__(self, db_path: Optional[Path | str] = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else DEFAULT_QUANT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(_SCHEMA_SQL)

    def list_tables(self) -> List[str]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
            return [str(r["name"]) for r in rows]

    # ------------------------------------------------------------------
    # factor_registry
    # ------------------------------------------------------------------

    def upsert_factor(self, record: Dict[str, Any]) -> None:
        now = _utc_now_iso()
        role = str(record.get("role", "candidate_signal"))
        # 硬规则：profile_only（例如 Alpha158）永不允许进入选股
        eligible = 0 if role == "profile_only" else (1 if record.get("screening_eligible") else 0)
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO factor_registry (
                    factor_id, name, source, family, role, ic_status, screening_eligible,
                    eval_horizon_days, n_periods, pearson_ic_mean, rank_ic_mean, rank_ic_std,
                    rank_icir, rank_ic_nw_tstat, top_minus_bottom_mean, quantile_monotonicity,
                    top_quantile_turnover_mean, columns_required_json, note, meta_json,
                    validated_at, created_at, updated_at
                ) VALUES (
                    :factor_id, :name, :source, :family, :role, :ic_status, :screening_eligible,
                    :eval_horizon_days, :n_periods, :pearson_ic_mean, :rank_ic_mean, :rank_ic_std,
                    :rank_icir, :rank_ic_nw_tstat, :top_minus_bottom_mean, :quantile_monotonicity,
                    :top_quantile_turnover_mean, :columns_required_json, :note, :meta_json,
                    :validated_at, :created_at, :updated_at
                )
                ON CONFLICT(factor_id) DO UPDATE SET
                    name = excluded.name,
                    source = excluded.source,
                    family = excluded.family,
                    role = excluded.role,
                    ic_status = excluded.ic_status,
                    screening_eligible = excluded.screening_eligible,
                    eval_horizon_days = excluded.eval_horizon_days,
                    n_periods = excluded.n_periods,
                    pearson_ic_mean = excluded.pearson_ic_mean,
                    rank_ic_mean = excluded.rank_ic_mean,
                    rank_ic_std = excluded.rank_ic_std,
                    rank_icir = excluded.rank_icir,
                    rank_ic_nw_tstat = excluded.rank_ic_nw_tstat,
                    top_minus_bottom_mean = excluded.top_minus_bottom_mean,
                    quantile_monotonicity = excluded.quantile_monotonicity,
                    top_quantile_turnover_mean = excluded.top_quantile_turnover_mean,
                    columns_required_json = excluded.columns_required_json,
                    note = excluded.note,
                    meta_json = excluded.meta_json,
                    validated_at = excluded.validated_at,
                    updated_at = excluded.updated_at
                """,
                {
                    "factor_id": str(record["factor_id"]),
                    "name": str(record.get("name", record["factor_id"])),
                    "source": str(record["source"]),
                    "family": str(record["family"]),
                    "role": role,
                    "ic_status": str(record.get("ic_status", "unverified")),
                    "screening_eligible": eligible,
                    "eval_horizon_days": record.get("eval_horizon_days", 5),
                    "n_periods": record.get("n_periods"),
                    "pearson_ic_mean": record.get("pearson_ic_mean"),
                    "rank_ic_mean": record.get("rank_ic_mean"),
                    "rank_ic_std": record.get("rank_ic_std"),
                    "rank_icir": record.get("rank_icir"),
                    "rank_ic_nw_tstat": record.get("rank_ic_nw_tstat"),
                    "top_minus_bottom_mean": record.get("top_minus_bottom_mean"),
                    "quantile_monotonicity": record.get("quantile_monotonicity"),
                    "top_quantile_turnover_mean": record.get("top_quantile_turnover_mean"),
                    "columns_required_json": json.dumps(
                        record.get("columns_required", []), ensure_ascii=False
                    ),
                    "note": str(record.get("note", "")),
                    "meta_json": json.dumps(record.get("meta", {}), ensure_ascii=False),
                    "validated_at": record.get("validated_at"),
                    "created_at": now,
                    "updated_at": now,
                },
            )

    def list_factors(
        self,
        *,
        source: Optional[str] = None,
        family: Optional[str] = None,
        role: Optional[str] = None,
        ic_status: Optional[str] = None,
        screening_eligible: Optional[bool] = None,
        search: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> Tuple[int, List[Dict[str, Any]]]:
        clauses: List[str] = []
        params: List[Any] = []
        if source:
            clauses.append("source = ?")
            params.append(source)
        if family:
            clauses.append("family = ?")
            params.append(family)
        if role:
            clauses.append("role = ?")
            params.append(role)
        if ic_status:
            clauses.append("ic_status = ?")
            params.append(ic_status)
        if screening_eligible is not None:
            clauses.append("screening_eligible = ?")
            params.append(1 if screening_eligible else 0)
        if search:
            clauses.append("(factor_id LIKE ? OR name LIKE ? OR note LIKE ?)")
            like = f"%{search.strip()}%"
            params.extend([like, like, like])

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self.connect() as conn:
            total = int(
                conn.execute(f"SELECT COUNT(*) AS c FROM factor_registry {where_sql}", params).fetchone()["c"]
            )
            rows = conn.execute(
                f"""
                SELECT * FROM factor_registry
                {where_sql}
                ORDER BY screening_eligible DESC, ABS(COALESCE(rank_ic_mean, 0.0)) DESC, factor_id ASC
                LIMIT ? OFFSET ?
                """,
                [*params, int(limit), int(offset)],
            ).fetchall()

        items = [self._decode_factor_row(dict(r)) for r in rows]
        return total, items

    @staticmethod
    def _decode_factor_row(row: Dict[str, Any]) -> Dict[str, Any]:
        row["screening_eligible"] = bool(row.get("screening_eligible"))
        row["columns_required"] = json.loads(row.pop("columns_required_json", "[]") or "[]")
        row["meta"] = json.loads(row.pop("meta_json", "{}") or "{}")
        return row

    def get_registry_summary(self) -> Dict[str, Any]:
        with self.connect() as conn:
            total = int(conn.execute("SELECT COUNT(*) AS c FROM factor_registry").fetchone()["c"])
            eligible = int(
                conn.execute("SELECT COUNT(*) AS c FROM factor_registry WHERE screening_eligible = 1").fetchone()["c"]
            )
            profile_only = int(
                conn.execute("SELECT COUNT(*) AS c FROM factor_registry WHERE role = 'profile_only'").fetchone()["c"]
            )
            by_source_rows = conn.execute(
                """
                SELECT source,
                       COUNT(*) AS total,
                       SUM(CASE WHEN ic_status = 'passed' THEN 1 ELSE 0 END) AS ic_passed,
                       SUM(CASE WHEN ic_status = 'failed' THEN 1 ELSE 0 END) AS ic_failed,
                       SUM(CASE WHEN ic_status = 'missing_required_columns' THEN 1 ELSE 0 END) AS missing_columns,
                       SUM(CASE WHEN ic_status = 'error' THEN 1 ELSE 0 END) AS errors,
                       SUM(CASE WHEN screening_eligible = 1 THEN 1 ELSE 0 END) AS screening_eligible
                FROM factor_registry
                GROUP BY source
                ORDER BY source
                """
            ).fetchall()
            by_status_rows = conn.execute(
                "SELECT ic_status, COUNT(*) AS count FROM factor_registry GROUP BY ic_status ORDER BY ic_status"
            ).fetchall()

        return {
            "db_path": str(self.db_path),
            "total_factors": total,
            "screening_eligible_count": eligible,
            "profile_only_count": profile_only,
            "alpha158_policy": "Alpha158 强制 role='profile_only' 且 screening_eligible=0，仅作描述性画像，不进选股。",
            "by_status": {str(r["ic_status"]): int(r["count"]) for r in by_status_rows},
            "by_source": [dict(r) for r in by_source_rows],
        }

    # ------------------------------------------------------------------
    # factor_values & validation_runs
    # ------------------------------------------------------------------

    def upsert_factor_values(
        self,
        rows: Sequence[Tuple[str, str, str, Optional[float], Optional[float], Optional[float]]],
    ) -> int:
        if not rows:
            return 0
        now = _utc_now_iso()
        with self.connect() as conn:
            conn.executemany(
                """
                INSERT INTO factor_values (factor_id, as_of_date, ticker, value, zscore, percentile, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(factor_id, as_of_date, ticker) DO UPDATE SET
                    value = excluded.value,
                    zscore = excluded.zscore,
                    percentile = excluded.percentile,
                    created_at = excluded.created_at
                """,
                [(fid, dt, tk, val, z, pct, now) for (fid, dt, tk, val, z, pct) in rows],
            )
        return len(rows)

    def record_validation_run(
        self,
        *,
        target_type: str,
        target_id: str,
        engine: str,
        stage: str,
        verdict: str,
        passed: bool,
        horizon_days: Optional[int] = None,
        dataset_id: Optional[str] = None,
        metrics: Optional[Dict[str, Any]] = None,
        gate: Optional[Dict[str, Any]] = None,
    ) -> int:
        now = _utc_now_iso()
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO validation_runs (
                    target_type, target_id, engine, stage, verdict, passed,
                    horizon_days, dataset_id, metrics_json, gate_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    target_type,
                    target_id,
                    engine,
                    stage,
                    verdict,
                    1 if passed else 0,
                    horizon_days,
                    dataset_id,
                    json.dumps(metrics or {}, ensure_ascii=False),
                    json.dumps(gate or {}, ensure_ascii=False),
                    now,
                ),
            )
            return int(cur.lastrowid)

    # ------------------------------------------------------------------
    # data_manifest
    # ------------------------------------------------------------------

    def upsert_data_manifest(self, record: Dict[str, Any]) -> None:
        now = _utc_now_iso()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO data_manifest (
                    dataset_id, name, kind, path, file_size_bytes, row_count,
                    ticker_count, date_start, date_end, dirty_dates_json, meta_json, updated_at
                ) VALUES (
                    :dataset_id, :name, :kind, :path, :file_size_bytes, :row_count,
                    :ticker_count, :date_start, :date_end, :dirty_dates_json, :meta_json, :updated_at
                )
                ON CONFLICT(dataset_id) DO UPDATE SET
                    name = excluded.name,
                    kind = excluded.kind,
                    path = excluded.path,
                    file_size_bytes = excluded.file_size_bytes,
                    row_count = excluded.row_count,
                    ticker_count = excluded.ticker_count,
                    date_start = excluded.date_start,
                    date_end = excluded.date_end,
                    dirty_dates_json = excluded.dirty_dates_json,
                    meta_json = excluded.meta_json,
                    updated_at = excluded.updated_at
                """,
                {
                    "dataset_id": str(record["dataset_id"]),
                    "name": str(record["name"]),
                    "kind": str(record["kind"]),
                    "path": str(record["path"]),
                    "file_size_bytes": record.get("file_size_bytes"),
                    "row_count": record.get("row_count"),
                    "ticker_count": record.get("ticker_count"),
                    "date_start": record.get("date_start"),
                    "date_end": record.get("date_end"),
                    "dirty_dates_json": json.dumps(record.get("dirty_dates", []), ensure_ascii=False),
                    "meta_json": json.dumps(record.get("meta", {}), ensure_ascii=False),
                    "updated_at": now,
                },
            )

    def list_data_manifest(self) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM data_manifest ORDER BY dataset_id").fetchall()
        out: List[Dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            d["dirty_dates"] = json.loads(d.pop("dirty_dates_json", "[]") or "[]")
            d["meta"] = json.loads(d.pop("meta_json", "{}") or "{}")
            out.append(d)
        return out

    # ------------------------------------------------------------------
    # rl_models (第 3 期)
    # ------------------------------------------------------------------

    def upsert_rl_model(self, record: Dict[str, Any]) -> None:
        now = _utc_now_iso()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO rl_models (
                    model_id, framework, algorithm, universe, status, artifact_path,
                    train_start, train_end, eval_metrics_json, risk_config_json,
                    created_at, updated_at
                ) VALUES (
                    :model_id, :framework, :algorithm, :universe, :status, :artifact_path,
                    :train_start, :train_end, :eval_metrics_json, :risk_config_json,
                    :created_at, :updated_at
                )
                ON CONFLICT(model_id) DO UPDATE SET
                    framework = excluded.framework,
                    algorithm = excluded.algorithm,
                    universe = excluded.universe,
                    status = excluded.status,
                    artifact_path = excluded.artifact_path,
                    train_start = excluded.train_start,
                    train_end = excluded.train_end,
                    eval_metrics_json = excluded.eval_metrics_json,
                    risk_config_json = excluded.risk_config_json,
                    updated_at = excluded.updated_at
                """,
                {
                    "model_id": str(record["model_id"]),
                    "framework": str(record.get("framework", "finrl_sb3")),
                    "algorithm": str(record.get("algorithm", "PPO")),
                    "universe": str(record.get("universe", "")),
                    "status": str(record.get("status", "evaluated")),
                    "artifact_path": record.get("artifact_path"),
                    "train_start": record.get("train_start"),
                    "train_end": record.get("train_end"),
                    "eval_metrics_json": json.dumps(record.get("eval_metrics", {}), ensure_ascii=False),
                    "risk_config_json": json.dumps(record.get("risk_config", {}), ensure_ascii=False),
                    "created_at": now,
                    "updated_at": now,
                },
            )

    def list_rl_models(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM rl_models ORDER BY updated_at DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        out: List[Dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            d["eval_metrics"] = json.loads(d.pop("eval_metrics_json", "{}") or "{}")
            d["risk_config"] = json.loads(d.pop("risk_config_json", "{}") or "{}")
            out.append(d)
        return out

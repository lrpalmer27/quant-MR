"""SQLite storage for signal snapshots, backtest runs, and paper trades.

Snapshots and runs are insert-only: history is never rewritten, so a
signal's track record can't be quietly edited after the fact.
"""

from __future__ import annotations

import io
import json
import sqlite3
import subprocess
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from dipbuyer.backtest import BacktestResult
from dipbuyer.config import StrategyConfig

SCHEMA = """
CREATE TABLE IF NOT EXISTS snapshots (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    universe TEXT NOT NULL,
    as_of TEXT NOT NULL,
    variant TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    git_commit TEXT,
    payload_json TEXT NOT NULL,
    cost_model_version TEXT,
    cost_model_hash TEXT
);
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    universe TEXT NOT NULL,
    variant TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    git_commit TEXT,
    config_json TEXT NOT NULL,
    metrics_json TEXT NOT NULL,
    warnings_json TEXT NOT NULL,
    cost_model_version TEXT,
    cost_model_hash TEXT,
    cost_model_json TEXT,
    benchmark_label TEXT
);
CREATE TABLE IF NOT EXISTS screen_snapshots (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    as_of TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    git_commit TEXT,
    payload_json TEXT NOT NULL,
    cost_model_version TEXT,
    cost_model_hash TEXT
);
CREATE TABLE IF NOT EXISTS pair_snapshots (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    as_of TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    git_commit TEXT,
    payload_json TEXT NOT NULL,
    cost_model_version TEXT,
    cost_model_hash TEXT
);
CREATE TABLE IF NOT EXISTS pairs_runs (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    git_commit TEXT,
    verdict TEXT,
    payload_json TEXT NOT NULL,
    cost_model_version TEXT,
    cost_model_hash TEXT,
    cost_model_json TEXT,
    benchmark_label TEXT
);
CREATE TABLE IF NOT EXISTS paper_trades (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    owner TEXT NOT NULL,
    ticker TEXT NOT NULL,
    side TEXT NOT NULL,
    quantity REAL,
    price REAL,
    strategy TEXT,
    notes TEXT
);
"""


def git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=5, check=False,
        )
        commit = out.stdout.strip()
        return commit or None
    except (OSError, subprocess.SubprocessError):
        return None


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, float) and (value != value or value in (float("inf"), float("-inf"))):
        return None
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    return value


class Storage:
    def __init__(self, db_path: str | Path = "data/dipbuyer.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(SCHEMA)
            # Migrate pre-cost-model databases in place (insert-only data
            # is preserved; new columns are nullable for old rows).
            additions = {
                "snapshots": ["cost_model_version", "cost_model_hash"],
                "runs": ["cost_model_version", "cost_model_hash",
                         "cost_model_json", "benchmark_label"],
                "screen_snapshots": ["cost_model_version", "cost_model_hash"],
                "pair_snapshots": ["cost_model_version", "cost_model_hash"],
                "pairs_runs": ["cost_model_version", "cost_model_hash",
                               "cost_model_json", "benchmark_label"],
            }
            for table, columns in additions.items():
                existing = {row[1] for row in conn.execute(
                    f"PRAGMA table_info({table})")}
                for column in columns:
                    if column not in existing:
                        conn.execute(
                            f"ALTER TABLE {table} ADD COLUMN {column} TEXT")

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def save_snapshot(
        self,
        snapshot: pd.DataFrame,
        *,
        universe: str,
        as_of: str,
        config: StrategyConfig,
        cost_model_version: str = "",
        cost_model_hash: str = "",
    ) -> str:
        snapshot_id = uuid.uuid4().hex[:12]
        payload = snapshot.to_json(orient="records", date_format="iso")
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO snapshots (id, created_at, universe, as_of, "
                "variant, config_hash, git_commit, payload_json, "
                "cost_model_version, cost_model_hash) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    snapshot_id, _now(), universe, as_of, config.name,
                    config.config_hash(), git_commit(), payload,
                    cost_model_version, cost_model_hash,
                ),
            )
        return snapshot_id

    def save_run(
        self, result: BacktestResult, *, reports_dir: str | Path = "data/reports"
    ) -> str:
        run_id = uuid.uuid4().hex[:12]
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO runs (id, created_at, universe, variant, "
                "config_hash, git_commit, config_json, metrics_json, "
                "warnings_json, cost_model_version, cost_model_hash, "
                "cost_model_json, benchmark_label) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    run_id, _now(), result.universe_name, result.config.name,
                    result.config.config_hash(), git_commit(),
                    json.dumps(_jsonable(result.config.to_dict())),
                    json.dumps(_jsonable(result.metrics)),
                    json.dumps(result.warnings),
                    getattr(result, "cost_model_version", ""),
                    getattr(result, "cost_model_hash", ""),
                    json.dumps(_jsonable(getattr(result, "cost_model", {}))),
                    getattr(result, "benchmark_label", ""),
                ),
            )
        out_dir = Path(reports_dir) / run_id
        out_dir.mkdir(parents=True, exist_ok=True)
        result.trades.to_csv(out_dir / "trades.csv", index=False)
        result.equity.to_csv(out_dir / "equity.csv", index=False)
        if getattr(result, "sector_exposure", None) is not None:
            result.sector_exposure.to_csv(out_dir / "sector_exposure.csv", index=False)
        (out_dir / "metrics.json").write_text(
            json.dumps(_jsonable(result.metrics), indent=2), encoding="utf-8"
        )
        (out_dir / "config.json").write_text(
            json.dumps(_jsonable(result.config.to_dict()), indent=2), encoding="utf-8"
        )
        (out_dir / "cost_model.json").write_text(
            json.dumps(_jsonable(getattr(result, "cost_model", {})), indent=2),
            encoding="utf-8",
        )
        (out_dir / "cost_drag.json").write_text(
            json.dumps(_jsonable(getattr(result, "cost_drag", {})), indent=2),
            encoding="utf-8",
        )
        return run_id

    def list_runs(self) -> pd.DataFrame:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, created_at, universe, variant, config_hash, "
                "metrics_json, cost_model_version, cost_model_hash, "
                "benchmark_label FROM runs ORDER BY created_at DESC"
            ).fetchall()
        records = []
        for (run_id, created_at, universe, variant, cfg_hash, metrics_json,
             cost_version, cost_hash, benchmark_label) in rows:
            record = {
                "run_id": run_id, "created_at": created_at, "universe": universe,
                "variant": variant, "config_hash": cfg_hash,
                "cost_model_version": cost_version,
                "cost_model_hash": cost_hash,
                "benchmark_label": benchmark_label,
            }
            record.update(json.loads(metrics_json))
            records.append(record)
        return pd.DataFrame(records)

    def list_snapshots(self) -> pd.DataFrame:
        """Saved signal snapshots (metadata only), newest first."""
        with self._connect() as conn:
            return pd.read_sql_query(
                "SELECT id, created_at, universe, as_of, variant, config_hash "
                "FROM snapshots ORDER BY as_of DESC, created_at DESC",
                conn,
            )

    def load_snapshot(self, snapshot_id: str) -> pd.DataFrame:
        """One saved snapshot payload as a DataFrame (empty if unknown id)."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM snapshots WHERE id = ?", (snapshot_id,)
            ).fetchone()
        if row is None:
            return pd.DataFrame()
        frame = pd.read_json(io.StringIO(row[0]), orient="records")
        if "date" in frame:
            frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
        return frame

    def load_all_snapshots(
        self, *, universe: str | None = None, variant: str | None = None
    ) -> pd.DataFrame:
        """All saved snapshot rows stacked, with snapshot_as_of/variant tags.

        Used by the Signal Lab follow-through report. Returns an empty
        frame when nothing has been saved yet — never fabricated.
        """
        meta = self.list_snapshots()
        if universe is not None:
            meta = meta[meta["universe"] == universe]
        if variant is not None:
            meta = meta[meta["variant"] == variant]
        frames = []
        for _, row in meta.iterrows():
            frame = self.load_snapshot(str(row["id"]))
            if len(frame):
                frame["snapshot_as_of"] = row["as_of"]
                frame["snapshot_variant"] = row["variant"]
                frame["snapshot_universe"] = row["universe"]
                frames.append(frame)
        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, ignore_index=True)

    def add_paper_trade(
        self, *, owner: str, ticker: str, side: str,
        quantity: float | None = None, price: float | None = None,
        strategy: str | None = None, notes: str | None = None,
    ) -> str:
        trade_id = uuid.uuid4().hex[:12]
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO paper_trades VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (trade_id, _now(), owner, ticker, side, quantity, price, strategy, notes),
            )
        return trade_id

    def list_paper_trades(self) -> pd.DataFrame:
        with self._connect() as conn:
            return pd.read_sql_query(
                "SELECT * FROM paper_trades ORDER BY created_at", conn
            )


    # -- Phase 3: immutable screen / pair snapshots + pairs runs --------
    def _save_frame_snapshot(self, table: str, frame: pd.DataFrame, *,
                             as_of: str, config_hash: str,
                             cost_model_version: str = "",
                             cost_model_hash: str = "") -> str:
        snapshot_id = uuid.uuid4().hex[:12]
        payload = frame.to_json(orient="records", date_format="iso")
        with self._connect() as conn:
            conn.execute(
                f"INSERT INTO {table} (id, created_at, as_of, config_hash, "
                "git_commit, payload_json, cost_model_version, "
                "cost_model_hash) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (snapshot_id, _now(), as_of, config_hash, git_commit(), payload,
                 cost_model_version, cost_model_hash),
            )
        return snapshot_id

    def save_screen_snapshot(self, frame: pd.DataFrame, *, as_of: str,
                             config_hash: str,
                             cost_model_version: str = "",
                             cost_model_hash: str = "") -> str:
        """Insert-only quality-producer screen snapshot (never rewritten)."""
        return self._save_frame_snapshot(
            "screen_snapshots", frame, as_of=as_of, config_hash=config_hash,
            cost_model_version=cost_model_version,
            cost_model_hash=cost_model_hash)

    def save_pair_snapshot(self, frame: pd.DataFrame, *, as_of: str,
                           config_hash: str,
                           cost_model_version: str = "",
                           cost_model_hash: str = "") -> str:
        """Insert-only pairs-scan snapshot (pair, z, status, explanation)."""
        return self._save_frame_snapshot(
            "pair_snapshots", frame, as_of=as_of, config_hash=config_hash,
            cost_model_version=cost_model_version,
            cost_model_hash=cost_model_hash)

    def list_screen_snapshots(self) -> pd.DataFrame:
        with self._connect() as conn:
            return pd.read_sql_query(
                "SELECT id, created_at, as_of, config_hash FROM screen_snapshots "
                "ORDER BY as_of DESC, created_at DESC", conn)

    def load_screen_snapshot(self, snapshot_id: str) -> pd.DataFrame:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM screen_snapshots WHERE id = ?",
                (snapshot_id,)).fetchone()
        if row is None:
            return pd.DataFrame()
        return pd.read_json(io.StringIO(row[0]), orient="records")

    def save_pairs_run(self, payload: dict, *, config_hash: str,
                       verdict: str = "",
                       cost_model_version: str = "",
                       cost_model_hash: str = "",
                       cost_model: dict | None = None,
                       benchmark_label: str = "") -> str:
        """Insert-only record of a pairs-compare run (metrics + verdict)."""
        run_id = uuid.uuid4().hex[:12]
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO pairs_runs (id, created_at, config_hash, "
                "git_commit, verdict, payload_json, cost_model_version, "
                "cost_model_hash, cost_model_json, benchmark_label) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (run_id, _now(), config_hash, git_commit(), verdict,
                 json.dumps(_jsonable(payload)), cost_model_version,
                 cost_model_hash, json.dumps(_jsonable(cost_model or {})),
                 benchmark_label),
            )
        return run_id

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
    payload_json TEXT NOT NULL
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
    warnings_json TEXT NOT NULL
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

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def save_snapshot(
        self,
        snapshot: pd.DataFrame,
        *,
        universe: str,
        as_of: str,
        config: StrategyConfig,
    ) -> str:
        snapshot_id = uuid.uuid4().hex[:12]
        payload = snapshot.to_json(orient="records", date_format="iso")
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO snapshots VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    snapshot_id, _now(), universe, as_of, config.name,
                    config.config_hash(), git_commit(), payload,
                ),
            )
        return snapshot_id

    def save_run(
        self, result: BacktestResult, *, reports_dir: str | Path = "data/reports"
    ) -> str:
        run_id = uuid.uuid4().hex[:12]
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO runs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    run_id, _now(), result.universe_name, result.config.name,
                    result.config.config_hash(), git_commit(),
                    json.dumps(_jsonable(result.config.to_dict())),
                    json.dumps(_jsonable(result.metrics)),
                    json.dumps(result.warnings),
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
        return run_id

    def list_runs(self) -> pd.DataFrame:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, created_at, universe, variant, config_hash, metrics_json "
                "FROM runs ORDER BY created_at DESC"
            ).fetchall()
        records = []
        for run_id, created_at, universe, variant, cfg_hash, metrics_json in rows:
            record = {
                "run_id": run_id, "created_at": created_at, "universe": universe,
                "variant": variant, "config_hash": cfg_hash,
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

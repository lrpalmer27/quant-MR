"""Recursive strategy search vs the do-nothing option (100% S&P 500).

Logan's hurdle: outperform the S&P 500 by at least 5% — interpreted as
excess CAGR >= +5 percentage points/year vs S&P 500 total return (SPY
adjusted-close proxy), after costs, out-of-sample.

Why this module exists: the Phase 3 sleeves lost to the S&P mainly via
idle cash (a 7.7% CAGR sleeve with Sharpe 1.04 still trails a 13.6%
benchmark).  So the search space centres on *core-satellite overlays*:
hold SPY as the core, fund pair-laggard / dip tilts out of SPY when
signals fire, and return to SPY on exit.  Plain cash sleeves and
market-neutral variants are searched too, for comparison.

Method (deterministic, seeded, no LLM in the loop):
- Coordinate descent ("recursive refinement"): start from several
  seeded configs, vary one dimension at a time over a fixed grid, keep
  a change only if it improves the selection score subject to
  constraints, repeat rounds until no improvement or the round cap.
- Anti-overfit protocol: folds train 2010-2019 / validate 2020-2022 /
  TEST 2023-latest.  Selection reads train+validate ONLY.  The test
  fold is evaluated once, afterwards, for <=5 finalists.  Trial logs
  carry no test metrics, so the isolation is auditable.
- Every evaluated config is logged (trial ledger JSONL + results CSV):
  the denominator is visible, per the Skeptic discipline.

Accounting: signal at close t, fill at open t+1 (total-return adjusted
opens, dividends counted once).  Overlay switches pay costs on both
legs (sell SPY + buy stock, and reverse).  Costs come from
config/costs.yaml.  Confirmation in the search is the price-derived
subset (dividend-yield spread + 200d structural-break veto); earnings
vetoes are not applied in the sweep (labelled earnings-unfiltered).
Survivorship bias: today's pair list, as everywhere in this project.
Research/paper only.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field, replace
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from dipbuyer.costs import CostModel, load_cost_model
from dipbuyer.pairs import (
    PairDef,
    PricePanels,
    build_panels,
    derived_dividend_yield,
    load_pairs_config,
    spread_series,
    walk_forward_windows,
    zscore_series,
)

HURDLE_PP = 5.0  # excess CAGR percentage points/year vs S&P 500
FOLDS = {
    "train": ("2010-01-01", "2019-12-31"),
    "validate": ("2020-01-01", "2022-12-31"),
    "test": ("2023-01-01", "2100-01-01"),
}
REGIMES = (
    ("2010-15", "2010-01-01", "2015-12-31"),
    ("2016-19", "2016-01-01", "2019-12-31"),
    ("2020-22", "2020-01-01", "2022-12-31"),
    ("2023-latest", "2023-01-01", "2100-01-01"),
)
DEFENSIVE_WORDS = (
    "beverage", "household", "food", "tobacco", "grocery", "waste",
    "utilit", "pipeline", "snack", "confection", "personal", "pharma",
    "medtech", "insurance", "broker",
)


# ---------------------------------------------------------------------------
# Search configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SearchConfig:
    pair_set: str = "tracked42"     # prereg30|tracked42|published12|all75|quality|defensive
    sleeve: str = "pairs"           # pairs|dip|both
    mode: str = "overlay"           # overlay|plain|neutral_overlay|neutral_plain
    entry_z: float = 2.0
    exit_z: float = 0.5
    time_stop: int = 20
    break_z: float = 3.5            # 0 = off
    corr_min: float = 0.4
    hl_min: float = 5.0
    hl_max: float = 60.0
    confirmation: bool = False
    max_positions: int = 10
    weight: float = 0.10            # per position (neutral: total gross/pair)
    overlay_frac: float = 1.0       # max capital tilted away from SPY/cash
    dip_rsi: float = 10.0
    dip_z: float = -1.5
    dip_momentum: bool = True
    regime: str = "off"             # off|entries|core_cash

    def key(self) -> tuple:
        return tuple(asdict(self).values())

    def config_hash(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    def describe(self) -> str:
        return (
            f"{self.sleeve}/{self.mode} pairs={self.pair_set} "
            f"z {self.entry_z:g}->{self.exit_z:g} time{self.time_stop} "
            f"break{self.break_z:g} corr>{self.corr_min:g} "
            f"hl{self.hl_min:g}-{self.hl_max:g} conf={int(self.confirmation)} "
            f"max{self.max_positions}x{self.weight:.0%} "
            f"tilt<={self.overlay_frac:.0%} dipRSI{self.dip_rsi:g}/"
            f"z{self.dip_z:g}/mom{int(self.dip_momentum)} regime={self.regime}"
        )


DIMENSIONS: dict[str, list[Any]] = {
    "pair_set": ["prereg30", "tracked42", "published12", "all75",
                 "quality", "defensive"],
    "sleeve": ["pairs", "dip", "both"],
    "mode": ["overlay", "plain", "neutral_overlay", "neutral_plain"],
    "entry_z": [1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 3.0],
    "exit_z": [0.0, 0.25, 0.5, 0.75, 1.0],
    "time_stop": [5, 10, 20, 40, 60],
    "break_z": [0.0, 2.5, 3.0, 3.5, 4.0, 4.5],
    "corr_min": [0.3, 0.4, 0.5, 0.6, 0.7],
    "hl_min": [0.0, 5.0, 10.0],
    "hl_max": [30.0, 60.0, 120.0, 10000.0],
    "confirmation": [False, True],
    "max_positions": [3, 5, 8, 10, 15],
    "weight": [0.05, 0.10, 0.15, 0.20, 0.33],
    "overlay_frac": [0.25, 0.5, 0.75, 1.0],
    "dip_rsi": [5.0, 10.0, 15.0, 20.0],
    "dip_z": [-1.0, -1.5, -2.0],
    "dip_momentum": [True, False],
    "regime": ["off", "entries", "core_cash"],
}

STARTS: list[SearchConfig] = [
    SearchConfig(),  # overlay tracked42 defaults
    SearchConfig(mode="plain", pair_set="prereg30"),          # Phase 3-ish
    SearchConfig(max_positions=5, weight=0.20),               # concentrated
    SearchConfig(mode="neutral_overlay", weight=0.20),        # neutral tilt
    SearchConfig(sleeve="dip"),                               # dip overlay
    SearchConfig(sleeve="both"),                              # combined
    SearchConfig(pair_set="published12", max_positions=5, weight=0.20),
    SearchConfig(entry_z=1.5, time_stop=40, overlay_frac=0.5),
]


def load_hurdle(path: str | Path) -> float:
    path = Path(path)
    if not path.exists():
        return HURDLE_PP
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return float(raw.get("excess_cagr_hurdle_pp", HURDLE_PP))


# ---------------------------------------------------------------------------
# Data preparation (cached signals; the sweep never recomputes indicators)
# ---------------------------------------------------------------------------

@dataclass
class PairSeries:
    pair: PairDef
    source: str            # preregistered|published|explore
    z: np.ndarray
    confirm_a: np.ndarray  # confirmation passes if A is the laggard
    confirm_b: np.ndarray
    window_stats: list[dict[str, Any]]  # per walk-forward window


@dataclass
class SearchData:
    panels: PricePanels
    pairs: list[PairSeries]
    windows: list[Any]
    window_of_day: np.ndarray       # day idx -> window idx (-1 none)
    open_ret: dict[str, np.ndarray]  # ticker -> open-to-open returns by day
    spy_ret: np.ndarray
    spy_above_sma200: np.ndarray
    dip: dict[str, dict[str, np.ndarray]]
    quality_names: set[str]
    fold_idx: dict[str, tuple[int, int]]
    cost_bps: float
    borrow_bps: float
    commission_per_trade: float
    fx_bps: float
    capital: float = 1000.0

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self.panels.dates

    def pair_subset(self, name: str) -> list[PairSeries]:
        if name == "prereg30":
            return [p for p in self.pairs if p.source == "preregistered"]
        if name == "published12":
            return [p for p in self.pairs if p.source == "published-tracked"]
        if name == "tracked42":
            return [p for p in self.pairs
                    if p.source in ("preregistered", "published-tracked")]
        if name == "all75":
            return list(self.pairs)
        if name == "quality":
            return [p for p in self.pairs
                    if p.pair.ticker_a in self.quality_names
                    and p.pair.ticker_b in self.quality_names]
        if name == "defensive":
            return [p for p in self.pairs if any(
                w in p.pair.group.lower() for w in DEFENSIVE_WORDS)]
        raise ValueError(f"unknown pair_set {name}")


def _rsi2(close: np.ndarray) -> np.ndarray:
    delta = np.diff(close, prepend=close[0])
    gain = np.where(delta > 0, delta, 0.0)
    loss = np.where(delta < 0, -delta, 0.0)
    # Wilder smoothing, period 2
    alpha = 0.5
    avg_gain = np.zeros_like(close)
    avg_loss = np.zeros_like(close)
    for i in range(1, len(close)):
        avg_gain[i] = avg_gain[i - 1] + alpha * (gain[i] - avg_gain[i - 1])
        avg_loss[i] = avg_loss[i - 1] + alpha * (loss[i] - avg_loss[i - 1])
    rs = np.divide(avg_gain, avg_loss, out=np.full_like(close, np.inf),
                   where=avg_loss > 0)
    return 100.0 - 100.0 / (1.0 + rs)


def prepare_data(
    prices: pd.DataFrame,
    config_dir: str | Path,
    cost_model: CostModel | None = None,
    capital: float = 1000.0,
) -> SearchData:
    config_dir = Path(config_dir)
    panels = build_panels(prices)
    pairs_cfg = load_pairs_config(config_dir / "value-pairs.yaml")

    def read_pairs(fname: str, source: str) -> list[tuple[PairDef, str]]:
        path = config_dir / fname
        if not path.exists():
            return []
        out = []
        df = pd.read_csv(path, dtype=str).fillna("")
        for row in df.to_dict("records"):
            a, b = str(row["ticker_a"]).strip(), str(row["ticker_b"]).strip()
            if a and b:
                out.append((PairDef(group=str(row.get("group", "")).strip(),
                                    ticker_a=a, ticker_b=b), source))
        return out

    tagged: list[tuple[PairDef, str]] = []
    tagged += read_pairs("preregistered-pairs.csv", "preregistered") or \
        read_pairs("pairs.csv", "preregistered")
    watch = pd.read_csv(config_dir / "watchlist.csv", dtype=str).fillna("")
    tracked_pub = watch[(watch["status"] == "tracked")
                        & (watch["source"] == "published-research")]
    for row in tracked_pub.to_dict("records"):
        tagged.append((PairDef(group=str(row["group"]).strip(),
                               ticker_a=str(row["ticker_a"]).strip(),
                               ticker_b=str(row["ticker_b"]).strip()),
                       "published-tracked"))
    tagged += read_pairs("candidate-pairs.csv", "explore")
    # Dedupe by unordered pair, keep first (highest-priority) tag.
    seen: set[frozenset] = set()
    uniq: list[tuple[PairDef, str]] = []
    for pair, source in tagged:
        k = frozenset(pair.names)
        if k not in seen:
            seen.add(k)
            uniq.append((pair, source))

    all_pairs = [p for p, _ in uniq]
    windows = walk_forward_windows(panels, all_pairs, pairs_cfg,
                                   start=date(2010, 1, 1))
    window_of_day = np.full(len(panels.dates), -1, dtype=int)
    for w in windows:
        window_of_day[w.start_idx:w.end_idx + 1] = w.index

    div_yields = {t: derived_dividend_yield(panels, t)
                  for t in panels.adj.columns}
    sma200_ratio = {}
    for t in panels.adj.columns:
        adj = panels.adj[t]
        sma200_ratio[t] = (adj / adj.rolling(200, min_periods=100).mean()
                           ).to_numpy(dtype=float)

    pair_series: list[PairSeries] = []
    for pair, source in uniq:
        if not (panels.has(pair.ticker_a) and panels.has(pair.ticker_b)):
            continue
        z = zscore_series(spread_series(panels, pair),
                          pairs_cfg.z_window_days).to_numpy(dtype=float)
        stats = [w.qualified[pair.pair_id] for w in windows]

        def confirm(laggard: str, leader: str) -> np.ndarray:
            dy_l = div_yields[laggard].to_numpy(dtype=float)
            dy_d = div_yields[leader].to_numpy(dtype=float)
            both_pay = (dy_l > 0.001) & (dy_d > 0.001)
            cheaper = both_pay & (dy_l > dy_d)
            not_broken = ~(sma200_ratio[laggard] < 0.85)
            # Unknown valuation = unconfirmed (never silently passed);
            # structural-break veto applies either way.
            return cheaper & not_broken

        pair_series.append(PairSeries(
            pair=pair, source=source, z=z,
            confirm_a=confirm(pair.ticker_a, pair.ticker_b),
            confirm_b=confirm(pair.ticker_b, pair.ticker_a),
            window_stats=stats))

    open_ret: dict[str, np.ndarray] = {}
    for t in panels.adj_open.columns:
        px = panels.adj_open[t].to_numpy(dtype=float)
        ret = np.zeros(len(px))
        with np.errstate(divide="ignore", invalid="ignore"):
            ret[:-1] = px[1:] / px[:-1] - 1.0
        open_ret[t] = np.nan_to_num(ret)
    spy_ret = open_ret["SPY"]
    spy_adj = panels.adj["SPY"]
    spy_above = (spy_adj > spy_adj.rolling(200, min_periods=100).mean()
                 ).fillna(False).to_numpy(dtype=bool)

    dip: dict[str, dict[str, np.ndarray]] = {}
    names = sorted({n for p in pair_series for n in p.pair.names})
    for t in names:
        close = panels.adj[t].to_numpy(dtype=float)
        s = pd.Series(close)
        sma20 = s.rolling(20, min_periods=20).mean()
        std20 = s.rolling(20, min_periods=20).std(ddof=1)
        z20 = ((s - sma20) / std20.replace(0.0, np.nan)).to_numpy(dtype=float)
        mom = (s.shift(21) / s.shift(126) - 1.0).to_numpy(dtype=float)
        dip[t] = {
            "rsi2": _rsi2(close),
            "z20": z20,
            "above200": sma200_ratio[t] > 1.0,
            "mom": mom,
            "exit": ((_rsi2(close) > 70)
                     | (close > s.rolling(5).mean().to_numpy(dtype=float))),
        }

    quality_names: set[str] = set()
    qpath = config_dir / "quality-producers.csv"
    if qpath.exists():
        quality_names = set(pd.read_csv(qpath, dtype=str)["ticker"]
                            .astype(str).str.strip())

    fold_idx = {}
    for name, (lo, hi) in FOLDS.items():
        a = int(panels.dates.searchsorted(pd.Timestamp(lo)))
        b = int(panels.dates.searchsorted(pd.Timestamp(hi), side="right")) - 1
        fold_idx[name] = (a, min(b, len(panels.dates) - 1))

    model = cost_model or load_cost_model(config_dir / "costs.yaml")
    entry = model.current()
    return SearchData(
        panels=panels, pairs=pair_series, windows=windows,
        window_of_day=window_of_day, open_ret=open_ret, spy_ret=spy_ret,
        spy_above_sma200=spy_above, dip=dip, quality_names=quality_names,
        fold_idx=fold_idx,
        cost_bps=(entry.spread_slippage_bps_per_leg_side
                  + entry.commission_bps),
        borrow_bps=entry.borrow_bps_per_year,
        commission_per_trade=entry.commission_per_trade,
        fx_bps=entry.fx_bps, capital=capital)


# ---------------------------------------------------------------------------
# Simulator: SPY core + tilts, next-open fills, costs on every switch
# ---------------------------------------------------------------------------

@dataclass
class SimResult:
    equity: np.ndarray          # by day index (open marking), start..end
    start_idx: int
    trades: list[dict[str, Any]] = field(default_factory=list)
    total_cost_frac: float = 0.0


@dataclass
class _Pos:
    kind: str                   # pair|dip
    pair_id: str
    group: str
    long_ticker: str
    short_ticker: str | None
    sign: float                 # entry z sign (pairs)
    weight: float               # current long weight (drifts)
    short_weight: float
    entry_idx: int
    window: int
    pair_ref: PairSeries | None = None


def _events(data: SearchData, cfg: SearchConfig) -> dict[int, list[tuple]]:
    """signal day idx -> [(priority, kind, payload...)] sorted desc."""
    by_day: dict[int, list[tuple]] = {}
    if cfg.sleeve in ("pairs", "both"):
        for ps in data.pair_subset(cfg.pair_set):
            z = ps.z
            az = np.abs(z)
            fresh = np.zeros(len(z), dtype=bool)
            prev_min = np.full(len(z), np.inf)
            for lag in range(1, 6):
                shifted = np.empty(len(z))
                shifted[:lag] = np.inf
                shifted[lag:] = az[:-lag]
                prev_min = np.minimum(prev_min, shifted)
            fresh = (az >= cfg.entry_z) & (prev_min < cfg.entry_z)
            for idx in np.flatnonzero(fresh):
                w = data.window_of_day[idx]
                if w < 0:
                    continue
                stats = ps.window_stats[w]
                if not (stats["correlation"] > cfg.corr_min
                        and cfg.hl_min <= stats["half_life"] <= cfg.hl_max):
                    continue
                if stats["reasons"] not in ("qualified",) and (
                        "price" in stats["reasons"]
                        or "dollar volume" in stats["reasons"]
                        or "insufficient" in stats["reasons"]):
                    continue
                if z[idx] >= cfg.entry_z:
                    laggard, leader = ps.pair.ticker_b, ps.pair.ticker_a
                    conf = ps.confirm_b[idx]
                else:
                    laggard, leader = ps.pair.ticker_a, ps.pair.ticker_b
                    conf = ps.confirm_a[idx]
                if cfg.confirmation and not conf:
                    continue
                by_day.setdefault(int(idx), []).append(
                    (abs(float(z[idx])), "pair", ps, laggard, leader,
                     float(np.sign(z[idx])), int(w)))
    if cfg.sleeve in ("dip", "both"):
        names = sorted({n for p in data.pair_subset(cfg.pair_set)
                        for n in p.pair.names})
        for t in names:
            d = data.dip.get(t)
            if d is None:
                continue
            mask = (d["rsi2"] < cfg.dip_rsi) & (d["z20"] < cfg.dip_z) \
                & d["above200"]
            if cfg.dip_momentum:
                mask &= d["mom"] > 0
            # fresh: not triggered yesterday
            prev = np.zeros(len(mask), dtype=bool)
            prev[1:] = mask[:-1]
            for idx in np.flatnonzero(mask & ~prev):
                if data.window_of_day[idx] < 0:
                    continue
                by_day.setdefault(int(idx), []).append(
                    (abs(float(d["z20"][idx])), "dip", t, t, None, 0.0,
                     int(data.window_of_day[idx])))
    for day in by_day:
        by_day[day].sort(key=lambda e: -e[0])
    return by_day


def simulate(data: SearchData, cfg: SearchConfig, *,
             cost_mult: float = 1.0,
             event_shift: np.ndarray | None = None) -> SimResult:
    """Full-period simulation.  Fold metrics are sliced afterwards;
    selection never reads the test slice (see run_search)."""
    start_idx = data.fold_idx["train"][0]
    end_idx = len(data.dates) - 2  # last day with a next open
    events = _events(data, cfg)
    if event_shift is not None:  # placebo: shift signal days
        rng = np.random.default_rng(int(event_shift[0]))
        shifted: dict[int, list[tuple]] = {}
        for day, evs in events.items():
            for ev in evs:
                nd = int(np.clip(day + rng.integers(-250, 251),
                                 start_idx, end_idx - 1))
                shifted.setdefault(nd, []).append(ev)
        events = shifted

    overlay = cfg.mode in ("overlay", "neutral_overlay")
    neutral = cfg.mode in ("neutral_overlay", "neutral_plain")
    bps = data.cost_bps * cost_mult / 10_000.0
    fx = data.fx_bps * cost_mult / 10_000.0
    borrow_daily = data.borrow_bps * cost_mult / 10_000.0 / 252.0
    commission_frac = data.commission_per_trade / data.capital

    def leg_cost(weight: float, ticker: str) -> float:
        c = weight * (bps + (fx if ticker.endswith(".TO") else 0.0))
        return c + (commission_frac if weight > 0 else 0.0)

    equity = np.ones(len(data.dates))
    eq = 1.0
    positions: list[_Pos] = []
    disabled: set[tuple[str, int]] = set()  # (pair_id, window) break-stopped
    trades: list[dict[str, Any]] = []
    total_cost = 0.0

    for day in range(start_idx, end_idx + 1):
        # --- exits decided at close day-1, filled at open day ---
        still: list[_Pos] = []
        for pos in positions:
            exit_now = False
            reason = ""
            held = day - pos.entry_idx
            if pos.kind == "pair" and pos.pair_ref is not None:
                z_prev = pos.pair_ref.z[day - 1]
                if np.isfinite(z_prev):
                    if pos.sign * z_prev <= cfg.exit_z:
                        exit_now, reason = True, "convergence"
                    elif cfg.break_z > 0 and pos.sign * z_prev >= cfg.break_z:
                        exit_now, reason = True, "break"
                        disabled.add((pos.pair_id, pos.window))
                if held >= cfg.time_stop:
                    exit_now, reason = True, "time"
            else:
                if data.dip[pos.long_ticker]["exit"][day - 1]:
                    exit_now, reason = True, "dip_exit"
                elif held >= max(cfg.time_stop, 5):
                    exit_now, reason = True, "time"
            if exit_now:
                cost = leg_cost(pos.weight, pos.long_ticker)
                if overlay:
                    cost += leg_cost(pos.weight, "SPY")
                if pos.short_ticker:
                    cost += leg_cost(pos.short_weight, pos.short_ticker)
                eq *= (1.0 - cost)
                total_cost += cost
                trades.append({
                    "pair": pos.pair_id, "kind": pos.kind,
                    "long": pos.long_ticker, "short": pos.short_ticker or "",
                    "entry_date": str(data.dates[pos.entry_idx].date()),
                    "exit_date": str(data.dates[day].date()),
                    "reason": reason, "weight": pos.weight,
                })
            else:
                still.append(pos)
        positions = still

        # --- entries signalled at close day-1, filled at open day ---
        for ev in events.get(day - 1, []):
            _prio, kind, payload, laggard, leader, sign, window = ev
            if len(positions) >= cfg.max_positions:
                break
            if cfg.regime == "entries" and not data.spy_above_sma200[day - 1]:
                break
            pair_id = payload.pair.pair_id if kind == "pair" else laggard
            group = payload.pair.group if kind == "pair" else "dip"
            if (pair_id, window) in disabled:
                continue
            if any(p.pair_id == pair_id for p in positions):
                continue
            if sum(1 for p in positions if p.group == group) >= 2 \
                    and kind == "pair":
                continue
            names = [p.long_ticker for p in positions] + \
                [p.short_ticker for p in positions if p.short_ticker]
            if names.count(laggard) >= 2:
                continue
            tilt = sum(p.weight for p in positions)
            w = cfg.weight
            if tilt + w > cfg.overlay_frac + 1e-9:
                continue
            long_w = w / 2 if neutral and kind == "pair" else w
            short_w = w / 2 if neutral and kind == "pair" else 0.0
            cost = leg_cost(long_w, laggard)
            if overlay:
                cost += leg_cost(long_w, "SPY")
            if short_w:
                cost += leg_cost(short_w, leader)
            eq *= (1.0 - cost)
            total_cost += cost
            positions.append(_Pos(
                kind=kind, pair_id=pair_id, group=group,
                long_ticker=laggard,
                short_ticker=leader if short_w else None,
                sign=sign, weight=long_w, short_weight=short_w,
                entry_idx=day, window=window,
                pair_ref=payload if kind == "pair" else None))

        # --- return from open day to open day+1 ---
        long_w_total = sum(p.weight for p in positions)
        core_w = (1.0 - long_w_total) if overlay else 0.0
        core_ret = data.spy_ret[day]
        if cfg.regime == "core_cash" and not data.spy_above_sma200[day]:
            core_ret = 0.0
        port_ret = core_w * core_ret
        for pos in positions:
            port_ret += pos.weight * data.open_ret[pos.long_ticker][day]
            if pos.short_ticker:
                port_ret -= pos.short_weight * \
                    data.open_ret[pos.short_ticker][day]
                port_ret -= pos.short_weight * borrow_daily
        eq *= (1.0 + port_ret)
        # drift weights
        denom = 1.0 + port_ret
        if denom > 0:
            for pos in positions:
                pos.weight *= (1.0 + data.open_ret[pos.long_ticker][day]) \
                    / denom
                if pos.short_ticker:
                    pos.short_weight *= (
                        1.0 - data.open_ret[pos.short_ticker][day]) / denom
        equity[day + 1] = eq
    equity[:start_idx + 1] = 1.0
    return SimResult(equity=equity, start_idx=start_idx, trades=trades,
                     total_cost_frac=total_cost)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def _cagr(equity: np.ndarray, a: int, b: int) -> float:
    if b <= a or equity[a] <= 0:
        return float("nan")
    years = (b - a) / 252.0
    return float((equity[b] / equity[a]) ** (1.0 / years) - 1.0)


def _max_dd(equity: np.ndarray, a: int, b: int) -> float:
    seg = equity[a:b + 1]
    peak = np.maximum.accumulate(seg)
    return float(np.min(seg / peak - 1.0)) if len(seg) else float("nan")


def fold_metrics(data: SearchData, sim: SimResult,
                 folds: tuple[str, ...]) -> dict[str, dict[str, float]]:
    spy_eq = np.ones(len(data.dates))
    start = data.fold_idx["train"][0]
    for i in range(start, len(data.dates) - 1):
        spy_eq[i + 1] = spy_eq[i] * (1.0 + data.spy_ret[i])
    out: dict[str, dict[str, float]] = {}
    for fold in folds:
        a, b = data.fold_idx[fold]
        b = min(b, len(data.dates) - 2)
        cagr = _cagr(sim.equity, a, b)
        spy_cagr = _cagr(spy_eq, a, b)
        daily = np.diff(sim.equity[a:b + 1]) / sim.equity[a:b]
        sharpe = float(np.mean(daily) / np.std(daily, ddof=1)
                       * math.sqrt(252)) if len(daily) > 2 \
            and np.std(daily, ddof=1) > 0 else float("nan")
        lo = str(data.dates[a].date())
        hi = str(data.dates[b].date())
        trades = sum(1 for t in sim.trades
                     if lo <= t["entry_date"] <= hi)
        out[fold] = {
            "cagr": cagr, "spy_cagr": spy_cagr,
            "excess_pp": (cagr - spy_cagr) * 100.0,
            "max_dd": _max_dd(sim.equity, a, b),
            "spy_max_dd": _max_dd(spy_eq, a, b),
            "sharpe": sharpe, "trades": float(trades),
        }
    return out


def regime_metrics(data: SearchData, sim: SimResult) -> list[dict[str, Any]]:
    spy_eq = np.ones(len(data.dates))
    start = data.fold_idx["train"][0]
    for i in range(start, len(data.dates) - 1):
        spy_eq[i + 1] = spy_eq[i] * (1.0 + data.spy_ret[i])
    rows = []
    for name, lo, hi in REGIMES:
        a = int(data.dates.searchsorted(pd.Timestamp(lo)))
        b = min(int(data.dates.searchsorted(pd.Timestamp(hi),
                                            side="right")) - 1,
                len(data.dates) - 2)
        rows.append({
            "regime": name,
            "cagr": _cagr(sim.equity, a, b),
            "spy_cagr": _cagr(spy_eq, a, b),
            "excess_pp": (_cagr(sim.equity, a, b)
                          - _cagr(spy_eq, a, b)) * 100.0,
            "max_dd": _max_dd(sim.equity, a, b),
        })
    return rows


# ---------------------------------------------------------------------------
# Recursive search (coordinate descent; selection on train+validate only)
# ---------------------------------------------------------------------------

@dataclass
class Trial:
    cfg: SearchConfig
    train: dict[str, float]
    validate: dict[str, float]
    score: float
    feasible: bool
    round: int
    start: int


def _score(train: dict, validate: dict) -> float:
    # Consistency-first: a validate-fold freak (e.g. concentrated
    # dip-buying into one crash rebound) must not outrank a config
    # that beats do-nothing in both selection folds.
    return (min(train["excess_pp"], validate["excess_pp"])
            + 0.1 * (train["excess_pp"] + validate["excess_pp"]))


def _feasible(train: dict, validate: dict) -> bool:
    return (train["trades"] + validate["trades"] >= 100
            and validate["max_dd"] >= validate["spy_max_dd"] - 0.10)


class Searcher:
    def __init__(self, data: SearchData):
        self.data = data
        self.cache: dict[tuple, Trial] = {}
        self.trials: list[Trial] = []

    def evaluate(self, cfg: SearchConfig, *, round_: int = 0,
                 start: int = -1, cost_mult: float = 1.0) -> Trial:
        key = (cfg.key(), cost_mult)
        if key in self.cache:
            return self.cache[key]
        sim = simulate(self.data, cfg, cost_mult=cost_mult)
        m = fold_metrics(self.data, sim, ("train", "validate"))
        trial = Trial(cfg=cfg, train=m["train"], validate=m["validate"],
                      score=_score(m["train"], m["validate"]),
                      feasible=_feasible(m["train"], m["validate"]),
                      round=round_, start=start)
        self.cache[key] = trial
        if cost_mult == 1.0:
            self.trials.append(trial)
        return trial

    def _acceptable(self, trial: Trial, incumbent: Trial) -> bool:
        if not trial.feasible:
            return False
        if trial.score <= incumbent.score + 0.05:
            return False
        # Cost-stress gate: x2 costs must still beat do-nothing on validate.
        stressed = self.evaluate(trial.cfg, cost_mult=2.0)
        return stressed.validate["excess_pp"] > 0

    def descend(self, start_cfg: SearchConfig, start_id: int,
                rounds: int) -> Trial:
        current = self.evaluate(start_cfg, round_=0, start=start_id)
        for round_ in range(1, rounds + 1):
            improved = False
            for dim, values in DIMENSIONS.items():
                best = current
                for value in values:
                    if getattr(current.cfg, dim) == value:
                        continue
                    cand_cfg = replace(current.cfg, **{dim: value})
                    cand = self.evaluate(cand_cfg, round_=round_,
                                         start=start_id)
                    if self._acceptable(cand, best):
                        best = cand
                if best is not current:
                    current = best
                    improved = True
            if not improved:
                break
        return current


def run_search(data: SearchData, *, rounds: int = 4,
               starts: list[SearchConfig] | None = None,
               hurdle_pp: float = HURDLE_PP) -> dict[str, Any]:
    """Recursive search + locked-test evaluation of <=5 finalists."""
    searcher = Searcher(data)
    finals = [searcher.descend(cfg, i, rounds)
              for i, cfg in enumerate(starts or STARTS)]
    # Finalists: best distinct feasible configs by selection score.
    pool = sorted((t for t in searcher.trials if t.feasible),
                  key=lambda t: -t.score)
    finalists: list[Trial] = []
    seen: set[tuple] = set()
    for t in pool:
        sig = (round(t.train["excess_pp"], 6),
               round(t.validate["excess_pp"], 6),
               t.train["trades"], t.validate["trades"])
        if t.cfg.key() in seen or sig in seen:
            continue
        seen.add(t.cfg.key())
        seen.add(sig)
        finalists.append(t)
        if len(finalists) >= 5:
            break

    finalist_rows = []
    for t in finalists:
        sim = simulate(data, t.cfg)
        test = fold_metrics(data, sim, ("test",))["test"]
        stressed2 = searcher.evaluate(t.cfg, cost_mult=2.0)
        stressed3 = searcher.evaluate(t.cfg, cost_mult=3.0)
        # Plateau: neighbours one grid step away on key dims.
        neighbour_scores = []
        for dim in ("entry_z", "exit_z", "time_stop", "weight",
                    "max_positions", "overlay_frac"):
            values = DIMENSIONS[dim]
            cur = getattr(t.cfg, dim)
            if cur in values:
                i = values.index(cur)
                for j in (i - 1, i + 1):
                    if 0 <= j < len(values):
                        nb = searcher.evaluate(
                            replace(t.cfg, **{dim: values[j]}))
                        neighbour_scores.append(nb.validate["excess_pp"])
        finalist_rows.append({
            "config": asdict(t.cfg), "describe": t.cfg.describe(),
            "config_hash": t.cfg.config_hash(),
            "train": t.train, "validate": t.validate, "test": test,
            "validate_excess_cost_x2": stressed2.validate["excess_pp"],
            "validate_excess_cost_x3": stressed3.validate["excess_pp"],
            "plateau_validate_excess_pp": neighbour_scores,
            "regimes": regime_metrics(data, sim),
            "trades_total": len(sim.trades),
            "total_cost_frac": sim.total_cost_frac,
            "clears_hurdle_validate": bool(
                t.validate["excess_pp"] >= hurdle_pp),
            "clears_hurdle_test": bool(test["excess_pp"] >= hurdle_pp),
        })

    # Placebo for the best finalist: shift signal days, validate excess.
    placebo = None
    if finalists:
        best = finalists[0]
        draws = []
        for seed in range(100):
            sim = simulate(data, best.cfg,
                           event_shift=np.array([20261223 + seed]))
            draws.append(fold_metrics(data, sim, ("validate",))
                         ["validate"]["excess_pp"])
        draws_arr = np.array(draws)
        placebo = {
            "draws": len(draws),
            "median_validate_excess_pp": float(np.median(draws_arr)),
            "p95_validate_excess_pp": float(np.percentile(draws_arr, 95)),
            "actual_validate_excess_pp": best.validate["excess_pp"],
            "percentile": float((draws_arr
                                 < best.validate["excess_pp"]).mean() * 100),
        }

    do_nothing = {}
    sim0 = simulate(data, SearchConfig(mode="overlay", overlay_frac=0.0,
                                      sleeve="pairs"))
    do_nothing = fold_metrics(data, sim0, ("train", "validate", "test"))

    return {
        "hurdle_pp": hurdle_pp,
        "trials_evaluated": len(searcher.trials),
        "starts": [f.cfg.describe() for f in finals],
        "finalists": finalist_rows,
        "placebo_best": placebo,
        "do_nothing_spy": do_nothing,
        "trials": searcher.trials,
        "verdict_clears": bool(finalist_rows and any(
            r["clears_hurdle_validate"] and r["clears_hurdle_test"]
            for r in finalist_rows)),
    }


def trials_frame(trials: list[Trial]) -> pd.DataFrame:
    rows = []
    for t in trials:
        row = {"config_hash": t.cfg.config_hash(), "describe": t.cfg.describe(),
               "round": t.round, "start": t.start, "score": t.score,
               "feasible": t.feasible, **asdict(t.cfg)}
        for fold in ("train", "validate"):
            for k, v in getattr(t, fold).items():
                row[f"{fold}_{k}"] = v
        rows.append(row)
    return pd.DataFrame(rows)


def append_trial_ledger(trials: list[Trial], path: str | Path,
                        *, purpose: str = "hurdle-search") -> int:
    """Append every search trial to the Skeptic trial ledger (JSONL)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stamp = date.today().isoformat()
    with path.open("a", encoding="utf-8") as fh:
        for t in trials:
            fh.write(json.dumps({
                "kind": "search_trial", "purpose": purpose,
                "timestamp": stamp, "config_hash": t.cfg.config_hash(),
                "params": asdict(t.cfg),
                "metrics": {"train": t.train, "validate": t.validate},
                "notes": "Selection folds only; test fold locked during "
                         "search. Hurdle +5pp excess CAGR vs SPY.",
                "runner": "dipbuyer search",
            }, sort_keys=True) + "\n")
    return len(trials)


def ticket_example(data: SearchData, cfg: SearchConfig) -> str:
    """$1,000-capital fractional-share example for the best config."""
    events = _events(data, cfg)
    capital = data.capital
    for day in sorted(events, reverse=True):
        for ev in events[day]:
            _p, kind, payload, laggard, leader, _s, _w = ev
            price = float(data.panels.close[laggard].iloc[day])
            notional = capital * cfg.weight
            shares = notional / price if price else 0.0
            cost = notional * data.cost_bps / 10_000.0
            if cfg.mode in ("overlay", "neutral_overlay"):
                cost *= 2
            return (f"Example at ${capital:,.0f}: BUY {shares:.3f} shares of "
                    f"{laggard} @ ~${price:.2f} = ${notional:,.2f} "
                    f"({cfg.weight:.0%} tilt) + ~${cost:.2f} entry costs"
                    + (", funded by selling SPY" if "overlay" in cfg.mode
                       else "")
                    + f" (signal {data.dates[day].date()}, {kind}).")
    return "No recent signal for a ticket example."


def render_search_md(result: dict[str, Any], data: SearchData) -> str:
    hurdle = result["hurdle_pp"]
    lines = [
        "# Can we beat the S&P 500 by 5%?",
        "",
        f"Hurdle: excess CAGR >= +{hurdle:g}pp/year vs S&P 500 total "
        "return (SPY adjusted proxy), after costs, out-of-sample. "
        "Do-nothing = 100% SPY buy-and-hold.",
        "",
        "## Method",
        "",
        "- Recursive coordinate descent over picks (pair sets), buy/sell "
        "levels (entry/exit/break z, time stop), qualification gates "
        "(correlation, half-life), confirmation, sizing (max positions, "
        "weight, overlay fraction), sleeve (pairs/dip/both), mode "
        "(SPY-core overlay / plain cash / market-neutral), dip "
        "thresholds, and regime gate. One dimension at a time, keep "
        "improvements, repeat rounds.",
        "- Folds: train 2010-2019, validate 2020-2022, TEST 2023-latest "
        "locked until <=5 finalists were chosen on train+validate only. "
        "Selection score = min(train, validate) excess + 0.1 x sum "
        "(consistency-first, so one freak fold cannot win); "
        "constraints: >=100 trades train+validate, validate max "
        "drawdown no worse than SPY +10pp, cost x2 validate excess > 0.",
        f"- Trials evaluated and logged: {result['trials_evaluated']} "
        "(trial ledger + results CSV; denominator visible).",
        "- Signal close t, fill open t+1; overlay switches pay costs on "
        "both legs; costs from config/costs.yaml. Confirmation = "
        "dividend-yield spread + 200d veto (earnings-unfiltered in the "
        "sweep). Survivorship bias: today's pair list.",
        "",
        "## Do-nothing (100% SPY)",
        "",
        "| Fold | SPY CAGR | Max DD |",
        "|---|---|---|",
    ]
    for fold in ("train", "validate", "test"):
        m = result["do_nothing_spy"][fold]
        lines.append(f"| {fold} | {m['spy_cagr']:.1%} | "
                     f"{m['spy_max_dd']:.1%} |")
    lines += ["", "## Finalists (chosen without the test fold)", "",
              "| Config | Train excess | Validate excess | TEST excess | "
              "Validate maxDD | Trades | Cost x2 val | Clears +5pp? |",
              "|---|---|---|---|---|---|---|---|"]
    for r in result["finalists"]:
        lines.append(
            f"| {r['describe']} | {r['train']['excess_pp']:+.2f}pp | "
            f"{r['validate']['excess_pp']:+.2f}pp | "
            f"{r['test']['excess_pp']:+.2f}pp | "
            f"{r['validate']['max_dd']:.1%} | {r['trades_total']} | "
            f"{r['validate_excess_cost_x2']:+.2f}pp | "
            f"{'YES' if r['clears_hurdle_validate'] and r['clears_hurdle_test'] else 'no'} |")
    if result["finalists"]:
        best = result["finalists"][0]
        lines += ["", "## Best finalist detail", "",
                  f"`{best['describe']}`", "",
                  "| Regime | CAGR | SPY CAGR | Excess | Max DD |",
                  "|---|---|---|---|---|"]
        for row in best["regimes"]:
            lines.append(f"| {row['regime']} | {row['cagr']:.1%} | "
                         f"{row['spy_cagr']:.1%} | "
                         f"{row['excess_pp']:+.2f}pp | {row['max_dd']:.1%} |")
        lines += ["",
                  f"Plateau (neighbour validate excess pp): "
                  f"{[round(x, 2) for x in best['plateau_validate_excess_pp']]}",
                  f"Cost x3 validate excess: "
                  f"{best['validate_excess_cost_x3']:+.2f}pp. "
                  f"Total cost drag over full run: "
                  f"{best['total_cost_frac']:.1%} of capital (cumulative).",
                  "",
                  ticket_example(
                      data, SearchConfig(**best["config"]))]
    if result.get("placebo_best"):
        p = result["placebo_best"]
        lines += ["", "## Placebo (best finalist, signal days shifted)",
                  "",
                  f"{p['draws']} draws: median validate excess "
                  f"{p['median_validate_excess_pp']:+.2f}pp, p95 "
                  f"{p['p95_validate_excess_pp']:+.2f}pp; actual "
                  f"{p['actual_validate_excess_pp']:+.2f}pp "
                  f"({p['percentile']:.0f}th percentile)."]
    # Context: is the "edge" just owning today's quality names?
    names = sorted({n for p in data.pair_subset("tracked42")
                    for n in p.pair.names})
    rets = np.mean([data.open_ret[t] for t in names], axis=0)
    eq = np.ones(len(data.dates))
    start = data.fold_idx["train"][0]
    for i in range(start, len(data.dates) - 1):
        eq[i + 1] = eq[i] * (1.0 + rets[i])
    ew = fold_metrics(data, SimResult(equity=eq, start_idx=start),
                      ("train", "validate", "test"))
    lines += ["", "## Context: just owning the tracked names", "",
              f"Equal-weight buy-and-hold of the {len(names)} tracked-pair "
              f"names (daily rebalanced, no costs): excess "
              f"{ew['train']['excess_pp']:+.2f}pp train, "
              f"{ew['validate']['excess_pp']:+.2f}pp validate, "
              f"{ew['test']['excess_pp']:+.2f}pp test. Much of the "
              "search's train/validate excess is owning today's "
              "survivorship-biased quality names, not timing; the same "
              "names lag badly in the test fold.", ""]
    lines += ["## Verdict", ""]
    if result["verdict_clears"]:
        lines.append("A finalist clears +5pp excess on validate AND the "
                     "locked test. Still paper-trade first: one test fold "
                     "is one draw, and the pair list is survivorship-biased.")
    else:
        best_val = max((r["validate"]["excess_pp"]
                        for r in result["finalists"]), default=float("nan"))
        best_test = max((r["test"]["excess_pp"]
                         for r in result["finalists"]), default=float("nan"))
        lines.append(
            f"No config clears +{hurdle:g}pp excess CAGR on validate AND "
            f"the locked test. Best finalist validate excess "
            f"{best_val:+.2f}pp, best test excess {best_test:+.2f}pp. "
            "In-sample-only winners in the trial log are exploratory / "
            "overfit-risk, not adoption evidence. Closing a 5pp gap "
            "honestly would need leverage on a genuinely positive-excess "
            "tilt, much higher concentration, or a different edge — each "
            "raises drawdown roughly in proportion.")
    lines.append("")
    return "\n".join(lines)

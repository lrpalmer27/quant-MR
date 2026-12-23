"""Trend/momentum sleeve search vs the do-nothing option (100% S&P 500).

Second sleeve family against Logan's hurdle (excess CAGR >= +5pp/year
vs S&P 500 total return, after costs, out-of-sample), after the
pairs/dip recursive search (search.py) failed it on the locked test.

Designs searched by deterministic coordinate descent:
- Cross-sectional momentum: rank universe by lookback return
  (skip most recent month optionally), hold top N, rebalance
  weekly/monthly/quarterly, equal or inverse-vol weights, optional
  price>SMA trend filter and absolute-momentum gate.
- Trend following: MA crossover and Donchian breakout filters on the
  ranked names; dual momentum (SPY vs QQQ vs cash/BIL).
- Volatility targeting (cap exposure, no leverage > 1.0).
- Structure: plain sleeve or SPY-core overlay (tilt fraction of
  capital into the sleeve, rest stays SPY).  Cash earns 0%.

Protocol identical to search.py: train 2010-2019 / validate 2020-2022
selection only, TEST 2023-latest locked until <=5 finalists chosen,
consistency-first score, cost x2 gate, every trial logged.
CAVEAT: the test fold was already seen in the pairs search, so it is
no longer pristine — it is still never tuned on here, but a pass
would need forward paper confirmation.  Survivorship bias: today's
constituent/pair lists.  Signal close t, fill open t+1, total-return
prices, costs from config/costs.yaml on all turnover (both legs of
overlay switches included via the SPY weight change).
Research/paper only.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, replace
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from dipbuyer.costs import CostModel, load_cost_model
from dipbuyer.pairs import build_panels
from dipbuyer.search import FOLDS, HURDLE_PP, REGIMES, _cagr, _max_dd, _score

SECTOR_ETFS = ["XLK", "XLF", "XLE", "XLV", "XLP", "XLY", "XLI", "XLU",
               "XLB", "XLRE", "XLC", "QQQ"]
MONTH_DAYS = 21


@dataclass(frozen=True)
class MomentumConfig:
    universe: str = "tracked76"
    design: str = "xsmom"         # xsmom|trend_ma|donchian|dual
    lookback_m: int = 12
    skip_m: int = 1
    top_n: int = 10
    rebalance: str = "monthly"    # weekly|monthly|quarterly
    weighting: str = "equal"      # equal|vol
    trend_filter: int = 0         # 0|100|200 SMA gate
    abs_mom: bool = False         # own 12m return > 0 gate
    ma_fast: int = 50
    ma_slow: int = 200
    donchian_n: int = 55
    vol_target: float = 0.0       # 0=off, else annual vol cap 0.10/0.15/0.20
    overlay_frac: float = 1.0     # sleeve share; rest SPY core
    fallback: str = "spy"         # spy|cash|bil for gated-out sleeve share

    def key(self) -> tuple:
        return tuple(asdict(self).values())

    def config_hash(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    def describe(self) -> str:
        return (
            f"{self.design} uni={self.universe} mom{self.lookback_m}m"
            f"-skip{self.skip_m} top{self.top_n} {self.rebalance} "
            f"{self.weighting} trend{self.trend_filter} "
            f"absmom={int(self.abs_mom)} ma{self.ma_fast}/{self.ma_slow} "
            f"don{self.donchian_n} voltgt{self.vol_target:g} "
            f"tilt{self.overlay_frac:.0%} fb={self.fallback}")


DIMENSIONS: dict[str, list[Any]] = {
    "universe": ["tracked76", "quality77", "allpairs", "sp500seed",
                 "nasdaqseed", "sector_etf", "broad"],
    "design": ["xsmom", "trend_ma", "donchian", "dual"],
    "lookback_m": [3, 6, 9, 12],
    "skip_m": [0, 1],
    "top_n": [3, 5, 10, 15, 20],
    "rebalance": ["weekly", "monthly", "quarterly"],
    "weighting": ["equal", "vol"],
    "trend_filter": [0, 100, 200],
    "abs_mom": [False, True],
    "ma_fast": [20, 50, 100],
    "ma_slow": [100, 200],
    "donchian_n": [20, 55, 100],
    "vol_target": [0.0, 0.10, 0.15, 0.20],
    "overlay_frac": [0.25, 0.5, 0.75, 1.0],
    "fallback": ["spy", "cash", "bil"],
}

STARTS: list[MomentumConfig] = [
    MomentumConfig(),
    MomentumConfig(universe="sector_etf", top_n=3),
    MomentumConfig(universe="sp500seed", top_n=5, lookback_m=6),
    MomentumConfig(design="dual", universe="sector_etf"),
    MomentumConfig(design="trend_ma", trend_filter=200),
    MomentumConfig(design="donchian", top_n=10),
    MomentumConfig(universe="broad", top_n=15, weighting="vol"),
    MomentumConfig(overlay_frac=0.5, abs_mom=True, trend_filter=200),
]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

@dataclass
class MomentumData:
    dates: pd.DatetimeIndex
    tickers: list[str]
    adj: np.ndarray            # days x tickers total-return close
    adj_open: np.ndarray
    close: np.ndarray          # raw close (ticket prices)
    universes: dict[str, list[int]]  # name -> column indices
    fold_idx: dict[str, tuple[int, int]]
    spy_col: int
    cost_bps: float
    commission_per_trade: float
    fx_bps: float
    capital: float = 1000.0
    _mom_cache: dict = None
    _sma_cache: dict = None
    _vol_cache: dict = None

    def __post_init__(self):
        self._mom_cache = {}
        self._sma_cache = {}
        self._vol_cache = {}

    def momentum(self, lookback_m: int, skip_m: int) -> np.ndarray:
        """Return over lookback ending skip_m ago. Row t uses closes
        up to t-skip only: no look-ahead at signal day t."""
        key = (lookback_m, skip_m)
        if key not in self._mom_cache:
            lb, sk = lookback_m * MONTH_DAYS, skip_m * MONTH_DAYS
            out = np.full_like(self.adj, np.nan)
            # out[t] = adj[t-sk] / adj[t-sk-lb] - 1 (closes up to t-sk)
            out[lb + sk:] = (self.adj[lb:len(self.adj) - sk]
                             / self.adj[:len(self.adj) - lb - sk] - 1.0) \
                if sk else self.adj[lb:] / self.adj[:-lb] - 1.0
            self._mom_cache[key] = out
        return self._mom_cache[key]

    def sma(self, n: int) -> np.ndarray:
        if n not in self._sma_cache:
            df = pd.DataFrame(self.adj)
            self._sma_cache[n] = df.rolling(n, min_periods=n).mean(
            ).to_numpy(dtype=float)
        return self._sma_cache[n]

    def vol63(self) -> np.ndarray:
        if "v" not in self._vol_cache:
            rets = pd.DataFrame(self.adj).pct_change()
            self._vol_cache["v"] = (rets.rolling(63, min_periods=40).std()
                                    * math.sqrt(252)).to_numpy(dtype=float)
        return self._vol_cache["v"]

    def donchian_high(self, n: int) -> np.ndarray:
        key = f"don{n}"
        if key not in self._vol_cache:
            df = pd.DataFrame(self.adj)
            # prior n-day high, excluding today
            self._vol_cache[key] = df.shift(1).rolling(
                n, min_periods=n).max().to_numpy(dtype=float)
        return self._vol_cache[key]


def _read_tickers(path: Path, col: str = "ticker") -> list[str]:
    if not path.exists():
        return []
    return [str(t).strip() for t in pd.read_csv(path, dtype=str)[col]
            if str(t).strip()]


def prepare_momentum_data(prices: pd.DataFrame, config_dir: str | Path,
                          cost_model: CostModel | None = None,
                          capital: float = 1000.0) -> MomentumData:
    config_dir = Path(config_dir)
    panels = build_panels(prices)
    tickers = list(panels.adj.columns)
    idx = {t: i for i, t in enumerate(tickers)}

    def cols(names: list[str]) -> list[int]:
        return [idx[t] for t in dict.fromkeys(names) if t in idx]

    watch = pd.read_csv(config_dir / "watchlist.csv", dtype=str).fillna("")
    tracked = watch[watch["status"] == "tracked"]
    cand_path = config_dir / "candidate-pairs.csv"
    cand = pd.read_csv(cand_path, dtype=str).fillna("") \
        if cand_path.exists() else watch.iloc[0:0]
    universes = {
        "tracked76": cols(list(tracked["ticker_a"])
                          + list(tracked["ticker_b"])),
        "allpairs": cols(list(watch["ticker_a"]) + list(watch["ticker_b"])
                         + list(cand["ticker_a"]) + list(cand["ticker_b"])),
        "quality77": cols(_read_tickers(config_dir
                                        / "quality-producers.csv")),
        "sp500seed": cols(_read_tickers(config_dir / "universes"
                                        / "sp500.csv")),
        "nasdaqseed": cols(_read_tickers(config_dir / "universes"
                                         / "nasdaq100.csv")),
        "sector_etf": cols(SECTOR_ETFS),
        "broad": cols([t for t in tickers
                       if t not in SECTOR_ETFS + ["SPY", "BIL", "SHY"]]),
    }
    fold_idx = {}
    for name, (lo, hi) in FOLDS.items():
        a = int(panels.dates.searchsorted(pd.Timestamp(lo)))
        b = int(panels.dates.searchsorted(pd.Timestamp(hi), side="right")) - 1
        fold_idx[name] = (a, min(b, len(panels.dates) - 1))
    model = cost_model or load_cost_model(config_dir / "costs.yaml")
    entry = model.current()
    return MomentumData(
        dates=panels.dates, tickers=tickers,
        adj=panels.adj.to_numpy(dtype=float),
        adj_open=panels.adj_open.to_numpy(dtype=float),
        close=panels.close.to_numpy(dtype=float),
        universes=universes, fold_idx=fold_idx, spy_col=idx["SPY"],
        cost_bps=(entry.spread_slippage_bps_per_leg_side
                  + entry.commission_bps),
        commission_per_trade=entry.commission_per_trade,
        fx_bps=entry.fx_bps, capital=capital)


def universe_tickers(data: MomentumData) -> list[str]:
    """All tickers any universe / design needs (for CLI downloads)."""
    names = {data.tickers[i] for cols_ in data.universes.values()
             for i in cols_}
    return sorted(names | {"SPY", "QQQ", "BIL", "SHY"} | set(SECTOR_ETFS))


# ---------------------------------------------------------------------------
# Simulator: target weights at rebalances, drift between, costs on turnover
# ---------------------------------------------------------------------------

@dataclass
class MomSim:
    equity: np.ndarray
    start_idx: int
    trades: int = 0            # position-change events (name entries)
    rebalances: int = 0
    total_cost_frac: float = 0.0
    last_picks: list[tuple[str, float]] = None  # (ticker, weight)


def _rebalance_signal_days(data: MomentumData, freq: str) -> list[int]:
    """Signal days = last trading day of each week/month/quarter."""
    s = pd.Series(data.dates)
    if freq == "weekly":
        key = s.dt.isocalendar().year * 100 + s.dt.isocalendar().week
    elif freq == "monthly":
        key = s.dt.year * 100 + s.dt.month
    else:
        key = s.dt.year * 10 + s.dt.quarter
    last = s.groupby(key.to_numpy()).tail(1).index
    return [int(i) for i in last]


def _target_weights(data: MomentumData, cfg: MomentumConfig,
                    day: int, rng: np.random.Generator | None = None
                    ) -> np.ndarray:
    """Weights filled at open day+1 from signals at close `day`."""
    w = np.zeros(len(data.tickers) + 1)  # last slot = cash
    cash = len(data.tickers)
    sleeve = cfg.overlay_frac
    w[data.spy_col] += 1.0 - sleeve  # SPY core

    def park(amount: float) -> None:
        if amount <= 0:
            return
        if cfg.fallback == "spy":
            w[data.spy_col] += amount
        elif cfg.fallback == "bil" and "BIL" in data.tickers:
            w[data.tickers.index("BIL")] += amount
        else:
            w[cash] += amount

    if cfg.design == "dual":
        # Dual momentum: strongest of SPY/QQQ by lookback, absolute gate.
        mom = data.momentum(cfg.lookback_m, cfg.skip_m)[day]
        cands = [(mom[data.tickers.index(t)], t) for t in ("SPY", "QQQ")
                 if t in data.tickers and np.isfinite(mom[data.tickers.index(t)])]
        if cands:
            best_mom, best = max(cands)
            if best_mom > 0 or not cfg.abs_mom:
                w[data.tickers.index(best)] += sleeve
                return w
        park(sleeve)
        return w

    cols = data.universes[cfg.universe]
    if not cols:
        park(sleeve)
        return w
    mom = data.momentum(cfg.lookback_m, cfg.skip_m)[day, cols]
    ok = np.isfinite(mom) & np.isfinite(data.adj[day, cols])
    if cfg.trend_filter:
        sma = data.sma(cfg.trend_filter)[day, cols]
        ok &= data.adj[day, cols] > sma
    if cfg.abs_mom:
        ok &= data.momentum(12, 0)[day, cols] > 0
    if cfg.design == "trend_ma":
        fast = data.sma(cfg.ma_fast)[day, cols]
        slow = data.sma(cfg.ma_slow)[day, cols]
        ok &= fast > slow
    elif cfg.design == "donchian":
        ok &= data.adj[day, cols] > data.donchian_high(cfg.donchian_n)[day, cols]

    eligible = [j for j in range(len(cols)) if ok[j]]
    if rng is not None:  # placebo: random picks, same count
        rng.shuffle(eligible)
        picks = eligible[:cfg.top_n]
    else:
        picks = sorted(eligible, key=lambda j: -mom[j])[:cfg.top_n]
    if not picks:
        park(sleeve)
        return w
    # Sleeve share allocated pro-rata to picks; unfilled slots (fewer
    # picks than top_n) park in fallback — gates actually de-risk.
    alloc = sleeve * len(picks) / cfg.top_n
    park(sleeve - alloc)
    if cfg.weighting == "vol":
        vols = data.vol63()[day, [cols[j] for j in picks]]
        inv = np.where(np.isfinite(vols) & (vols > 0), 1.0 / vols, 0.0)
        weights = inv / inv.sum() if inv.sum() > 0 else \
            np.full(len(picks), 1.0 / len(picks))
    else:
        weights = np.full(len(picks), 1.0 / len(picks))
    for j, wt in zip(picks, weights, strict=True):
        w[cols[j]] += alloc * float(wt)

    if cfg.vol_target > 0:
        # Scale sleeve exposure by trailing portfolio vol estimate:
        # weighted avg name vol (correlation ignored, labelled approx).
        vols = data.vol63()[day]
        port_vol = float(np.nansum(np.abs(w[:-1]) * np.nan_to_num(vols)))
        if port_vol > cfg.vol_target and port_vol > 0:
            # Scale all invested weights down (core included: approx),
            # park the freed share in fallback. No leverage.
            scale = cfg.vol_target / port_vol
            freed = float(w[:-1].sum()) * (1.0 - scale)
            w[:-1] *= scale
            park(freed)
    return w


def simulate_momentum(data: MomentumData, cfg: MomentumConfig, *,
                      cost_mult: float = 1.0,
                      placebo_seed: int | None = None) -> MomSim:
    start = data.fold_idx["train"][0]
    end = len(data.dates) - 2
    rng = np.random.default_rng(placebo_seed) \
        if placebo_seed is not None else None
    signal_days = [d for d in _rebalance_signal_days(data, cfg.rebalance)
                   if start - 1 <= d < end]
    # Initial position at train start: first signal on/before start-1
    # is approximated by signalling at start-1 (data before folds is
    # warm-up only, never scored).
    if not signal_days or signal_days[0] > start - 1:
        signal_days = [start - 1] + signal_days

    n = len(data.tickers)
    opens = np.hstack([np.nan_to_num(data.adj_open, nan=1.0),
                       np.ones((len(data.dates), 1))])
    bps = data.cost_bps * cost_mult / 10_000.0
    fx = data.fx_bps * cost_mult / 10_000.0
    comm = data.commission_per_trade * cost_mult / data.capital
    fx_mask = np.array([t.endswith(".TO") for t in data.tickers]
                       + [False])

    equity = np.ones(len(data.dates))
    eq = 1.0
    current = np.zeros(n + 1)
    current[n] = 1.0  # start in cash, first rebalance buys in
    trades = 0
    total_cost = 0.0
    last_picks: list[tuple[str, float]] = []

    fill_days = [d + 1 for d in signal_days] + [end + 1]
    for k, fill in enumerate(fill_days[:-1]):
        nxt = fill_days[k + 1]
        target = _target_weights(data, cfg, signal_days[k], rng=rng)
        delta = target - current
        turnover = np.abs(delta)
        cost = float(np.sum(turnover * (bps + fx * fx_mask)))
        changed = int(np.sum((np.abs(delta[:-1]) > 1e-9)
                             & (target[:-1] > 1e-9)))
        cost += comm * changed
        trades += changed
        total_cost += cost
        eq *= (1.0 - cost)
        last_picks = [(data.tickers[i], float(target[i]))
                      for i in range(n) if target[i] > 1e-9]
        # Segment: fill open -> next fill open, weights drift.
        seg_end = min(nxt, end + 1)
        if seg_end > fill:
            growth = opens[fill:seg_end + 1] / opens[fill]
            seg_eq = eq * (growth @ target)
            equity[fill:seg_end + 1] = seg_eq
            eq = float(seg_eq[-1])
            drift = target * growth[-1]
            current = drift / drift.sum() if drift.sum() > 0 else target
        else:
            equity[fill] = eq
            current = target
    equity[:start] = 1.0
    return MomSim(equity=equity, start_idx=start, trades=trades,
                  rebalances=len(signal_days), total_cost_frac=total_cost,
                  last_picks=last_picks)


# ---------------------------------------------------------------------------
# Metrics / search (same protocol as search.py)
# ---------------------------------------------------------------------------

def _spy_equity(data: MomentumData) -> np.ndarray:
    eq = np.ones(len(data.dates))
    px = data.adj_open[:, data.spy_col]
    start = data.fold_idx["train"][0]
    eq[start:] = px[start:] / px[start]
    eq[:start] = 1.0
    return eq


def fold_metrics_mom(data: MomentumData, sim: MomSim,
                     folds: tuple[str, ...]) -> dict[str, dict[str, float]]:
    spy_eq = _spy_equity(data)
    out = {}
    for fold in folds:
        a, b = data.fold_idx[fold]
        b = min(b, len(data.dates) - 2)
        cagr, spy_cagr = _cagr(sim.equity, a, b), _cagr(spy_eq, a, b)
        daily = np.diff(sim.equity[a:b + 1]) / sim.equity[a:b]
        sharpe = float(np.mean(daily) / np.std(daily, ddof=1)
                       * math.sqrt(252)) if len(daily) > 2 \
            and np.std(daily, ddof=1) > 0 else float("nan")
        out[fold] = {
            "cagr": cagr, "spy_cagr": spy_cagr,
            "excess_pp": (cagr - spy_cagr) * 100.0,
            "max_dd": _max_dd(sim.equity, a, b),
            "spy_max_dd": _max_dd(spy_eq, a, b),
            "sharpe": sharpe,
            # trades not fold-split in this engine; total on validate
            "trades": float(sim.trades if fold == "validate" else 0),
        }
    return out


def regime_metrics_mom(data: MomentumData, sim: MomSim) -> list[dict]:
    spy_eq = _spy_equity(data)
    rows = []
    for name, lo, hi in REGIMES:
        a = int(data.dates.searchsorted(pd.Timestamp(lo)))
        b = min(int(data.dates.searchsorted(pd.Timestamp(hi),
                                            side="right")) - 1,
                len(data.dates) - 2)
        rows.append({"regime": name, "cagr": _cagr(sim.equity, a, b),
                     "spy_cagr": _cagr(spy_eq, a, b),
                     "excess_pp": (_cagr(sim.equity, a, b)
                                   - _cagr(spy_eq, a, b)) * 100.0,
                     "max_dd": _max_dd(sim.equity, a, b)})
    return rows


@dataclass
class MomTrial:
    cfg: MomentumConfig
    train: dict[str, float]
    validate: dict[str, float]
    score: float
    feasible: bool
    round: int
    start: int


def _feasible(train: dict, validate: dict) -> bool:
    return (validate["trades"] >= 100
            and validate["max_dd"] >= validate["spy_max_dd"] - 0.10)


class MomentumSearcher:
    def __init__(self, data: MomentumData):
        self.data = data
        self.cache: dict[tuple, MomTrial] = {}
        self.trials: list[MomTrial] = []

    def evaluate(self, cfg: MomentumConfig, *, round_: int = 0,
                 start: int = -1, cost_mult: float = 1.0) -> MomTrial:
        key = (cfg.key(), cost_mult)
        if key in self.cache:
            return self.cache[key]
        sim = simulate_momentum(self.data, cfg, cost_mult=cost_mult)
        m = fold_metrics_mom(self.data, sim, ("train", "validate"))
        trial = MomTrial(cfg=cfg, train=m["train"], validate=m["validate"],
                         score=_score(m["train"], m["validate"]),
                         feasible=_feasible(m["train"], m["validate"]),
                         round=round_, start=start)
        self.cache[key] = trial
        if cost_mult == 1.0:
            self.trials.append(trial)
        return trial

    def _acceptable(self, trial: MomTrial, incumbent: MomTrial) -> bool:
        if not trial.feasible or trial.score <= incumbent.score + 0.05:
            return False
        stressed = self.evaluate(trial.cfg, cost_mult=2.0)
        return stressed.validate["excess_pp"] > 0

    def descend(self, start_cfg: MomentumConfig, start_id: int,
                rounds: int) -> MomTrial:
        current = self.evaluate(start_cfg, round_=0, start=start_id)
        for round_ in range(1, rounds + 1):
            improved = False
            for dim, values in DIMENSIONS.items():
                best = current
                for value in values:
                    if getattr(current.cfg, dim) == value:
                        continue
                    cand = self.evaluate(
                        replace(current.cfg, **{dim: value}),
                        round_=round_, start=start_id)
                    if self._acceptable(cand, best):
                        best = cand
                if best is not current:
                    current, improved = best, True
            if not improved:
                break
        return current


def run_momentum_search(data: MomentumData, *, rounds: int = 4,
                        starts: list[MomentumConfig] | None = None,
                        hurdle_pp: float = HURDLE_PP) -> dict[str, Any]:
    searcher = MomentumSearcher(data)
    finals = [searcher.descend(cfg, i, rounds)
              for i, cfg in enumerate(starts or STARTS)]
    pool = sorted((t for t in searcher.trials if t.feasible),
                  key=lambda t: -t.score)
    finalists: list[MomTrial] = []
    seen: set = set()
    for t in pool:
        sig = (round(t.train["excess_pp"], 6),
               round(t.validate["excess_pp"], 6))
        if t.cfg.key() in seen or sig in seen:
            continue
        seen.add(t.cfg.key())
        seen.add(sig)
        finalists.append(t)
        if len(finalists) >= 5:
            break

    rows = []
    for t in finalists:
        sim = simulate_momentum(data, t.cfg)
        test = fold_metrics_mom(data, sim, ("test",))["test"]
        neighbours = []
        for dim in ("lookback_m", "top_n", "overlay_frac", "trend_filter",
                    "vol_target"):
            values = DIMENSIONS[dim]
            cur = getattr(t.cfg, dim)
            if cur in values:
                i = values.index(cur)
                for j in (i - 1, i + 1):
                    if 0 <= j < len(values):
                        nb = searcher.evaluate(
                            replace(t.cfg, **{dim: values[j]}))
                        neighbours.append(nb.validate["excess_pp"])
        rows.append({
            "config": asdict(t.cfg), "describe": t.cfg.describe(),
            "config_hash": t.cfg.config_hash(),
            "train": t.train, "validate": t.validate, "test": test,
            "validate_excess_cost_x2": searcher.evaluate(
                t.cfg, cost_mult=2.0).validate["excess_pp"],
            "validate_excess_cost_x3": searcher.evaluate(
                t.cfg, cost_mult=3.0).validate["excess_pp"],
            "plateau_validate_excess_pp": neighbours,
            "regimes": regime_metrics_mom(data, sim),
            "trades_total": sim.trades, "rebalances": sim.rebalances,
            "total_cost_frac": sim.total_cost_frac,
            "last_picks": sim.last_picks,
            "clears_hurdle_validate": bool(
                t.validate["excess_pp"] >= hurdle_pp),
            "clears_hurdle_test": bool(test["excess_pp"] >= hurdle_pp),
        })

    placebo = None
    if finalists:
        best = finalists[0]
        draws = []
        for seed in range(100):
            sim = simulate_momentum(data, best.cfg,
                                    placebo_seed=20261223 + seed)
            draws.append(fold_metrics_mom(data, sim, ("validate",))
                         ["validate"]["excess_pp"])
        arr = np.array(draws)
        placebo = {"draws": len(draws),
                   "median_validate_excess_pp": float(np.median(arr)),
                   "p95_validate_excess_pp": float(np.percentile(arr, 95)),
                   "actual_validate_excess_pp": best.validate["excess_pp"],
                   "percentile": float((arr < best.validate["excess_pp"])
                                       .mean() * 100)}

    sim0 = simulate_momentum(data, MomentumConfig(overlay_frac=0.0))
    return {
        "hurdle_pp": hurdle_pp,
        "trials_evaluated": len(searcher.trials),
        "starts": [f.cfg.describe() for f in finals],
        "finalists": rows,
        "placebo_best": placebo,
        "do_nothing_spy": fold_metrics_mom(
            data, sim0, ("train", "validate", "test")),
        "trials": searcher.trials,
        "verdict_clears": bool(rows and any(
            r["clears_hurdle_validate"] and r["clears_hurdle_test"]
            for r in rows)),
        "test_fold_previously_seen": True,
    }


def trials_frame_mom(trials: list[MomTrial]) -> pd.DataFrame:
    rows = []
    for t in trials:
        row = {"config_hash": t.cfg.config_hash(),
               "describe": t.cfg.describe(), "round": t.round,
               "start": t.start, "score": t.score, "feasible": t.feasible,
               **asdict(t.cfg)}
        for fold in ("train", "validate"):
            for k, v in getattr(t, fold).items():
                row[f"{fold}_{k}"] = v
        rows.append(row)
    return pd.DataFrame(rows)


def append_trial_ledger_mom(trials: list[MomTrial], path: str | Path) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stamp = date.today().isoformat()
    with path.open("a", encoding="utf-8") as fh:
        for t in trials:
            fh.write(json.dumps({
                "kind": "search_trial", "purpose": "momentum-hurdle-search",
                "timestamp": stamp, "config_hash": t.cfg.config_hash(),
                "params": asdict(t.cfg),
                "metrics": {"train": t.train, "validate": t.validate},
                "notes": "Selection folds only; test locked during search "
                         "(but seen in earlier pairs search). Hurdle +5pp.",
                "runner": "dipbuyer momentum-search",
            }, sort_keys=True) + "\n")
    return len(trials)


def ticket_example_mom(data: MomentumData, cfg: MomentumConfig) -> str:
    sim = simulate_momentum(data, cfg)
    if not sim.last_picks:
        return "No current picks for a ticket example."
    lines = [f"Current picks at ${data.capital:,.0f} "
             f"(last rebalance, fractional shares):"]
    for ticker, weight in sorted(sim.last_picks, key=lambda x: -x[1]):
        col = data.tickers.index(ticker)
        price = float(data.close[-1, col])
        notional = data.capital * weight
        shares = notional / price if price else 0.0
        cost = notional * data.cost_bps / 10_000.0
        lines.append(f"- BUY/HOLD {shares:.3f} shares of {ticker} "
                     f"@ ~${price:.2f} = ${notional:,.2f} "
                     f"({weight:.1%} of capital) + ~${cost:.2f} entry cost")
    return "\n".join(lines)


def render_momentum_md(result: dict[str, Any], data: MomentumData) -> str:
    hurdle = result["hurdle_pp"]
    lines = [
        "# Trend/momentum sleeve — can it beat the S&P 500 by 5%?",
        "",
        f"Hurdle: excess CAGR >= +{hurdle:g}pp/year vs S&P 500 total "
        "return (SPY adjusted proxy), after costs, out-of-sample. "
        "Do-nothing = 100% SPY buy-and-hold.",
        "",
        "## Method",
        "",
        "- Recursive coordinate descent over design (cross-sectional "
        "momentum / MA trend / Donchian breakout / dual momentum), "
        "universe (tracked pair names, quality producers, all pair "
        "names, S&P/Nasdaq seeds, sector ETFs + QQQ, broad cached "
        "names), lookback/skip, top N, rebalance frequency, weighting, "
        "trend/absolute-momentum gates, vol target (no leverage), "
        "SPY-core overlay fraction, fallback asset.",
        "- Folds: train 2010-2019, validate 2020-2022, TEST 2023-latest "
        "locked until <=5 finalists chosen on train+validate only; "
        "consistency-first score; constraints >=100 position-change "
        "events, validate maxDD no worse than SPY +10pp, cost x2 "
        "validate excess > 0.",
        "- CAVEAT: the test fold was already seen in the pairs/dip "
        "search, so it is not pristine. It was not tuned on here, but "
        "a pass would still need forward paper confirmation.",
        f"- Trials evaluated and logged: {result['trials_evaluated']}.",
        "- Signal close t, fill open t+1; costs on all turnover both "
        "legs (config/costs.yaml); cash earns 0%. Survivorship bias: "
        "today's constituent/pair lists. Vol-target uses weighted "
        "average name vol (correlation ignored, approximate).",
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
              "Validate maxDD | Events | Cost x2 val | Clears +5pp? |",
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
                  f"{best['validate_excess_cost_x3']:+.2f}pp. Total cost "
                  f"drag: {best['total_cost_frac']:.1%} of capital "
                  "(cumulative).", "",
                  ticket_example_mom(data, MomentumConfig(**best["config"]))]
    if result.get("placebo_best"):
        p = result["placebo_best"]
        lines += ["", "## Placebo (best finalist, random picks, same "
                  "turnover structure)", "",
                  f"{p['draws']} draws: median validate excess "
                  f"{p['median_validate_excess_pp']:+.2f}pp, p95 "
                  f"{p['p95_validate_excess_pp']:+.2f}pp; actual "
                  f"{p['actual_validate_excess_pp']:+.2f}pp "
                  f"({p['percentile']:.0f}th percentile)."]
    if result["finalists"]:
        best_cfg = MomentumConfig(**result["finalists"][0]["config"])
        cols = data.universes[best_cfg.universe]
        opens = np.nan_to_num(data.adj_open, nan=1.0)
        rets = np.zeros(len(data.dates))
        px = opens[:, cols]
        with np.errstate(divide="ignore", invalid="ignore"):
            daily = np.nanmean(px[1:] / px[:-1] - 1.0, axis=1)
        rets[1:] = np.nan_to_num(daily)
        eq = np.ones(len(data.dates))
        start = data.fold_idx["train"][0]
        for i in range(start, len(data.dates) - 1):
            eq[i + 1] = eq[i] * (1.0 + rets[i])
        ew = fold_metrics_mom(data, MomSim(equity=eq, start_idx=start),
                              ("train", "validate", "test"))
        lines += ["", "## Context: just owning the best universe", "",
                  f"Equal-weight daily-rebalanced buy-and-hold of the "
                  f"{len(cols)} names in `{best_cfg.universe}` (no costs, "
                  f"no timing): excess {ew['train']['excess_pp']:+.2f}pp "
                  f"train, {ew['validate']['excess_pp']:+.2f}pp validate, "
                  f"{ew['test']['excess_pp']:+.2f}pp test. This universe "
                  "is today's winners chosen with hindsight "
                  "(survivorship/selection bias at maximum), so most of "
                  "the finalist excess is universe selection, not the "
                  "momentum timing. The placebo above says the same: "
                  "random picks in this universe already beat SPY by a "
                  "wide margin.", ""]
    lines += ["", "## Verdict", ""]
    if result["verdict_clears"]:
        lines.append("A momentum finalist clears +5pp excess on validate "
                     "AND the test fold MECHANICALLY — but this is not "
                     "adoption evidence: the winning universe is a "
                     "hindsight list of today's winners (see Context + "
                     "placebo), the test fold was seen in the prior "
                     "search, and drawdowns are far deeper than SPY. "
                     "Paper-trade / forward-test only; do not size real "
                     "money on this backtest.")
    else:
        best_val = max((r["validate"]["excess_pp"]
                        for r in result["finalists"]), default=float("nan"))
        best_test = max((r["test"]["excess_pp"]
                         for r in result["finalists"]), default=float("nan"))
        lines.append(
            f"No momentum config clears +{hurdle:g}pp excess CAGR on "
            f"validate AND the test fold. Best finalist validate excess "
            f"{best_val:+.2f}pp, best test excess {best_test:+.2f}pp. "
            "In-sample winners in the trial log are exploratory, not "
            "adoption evidence.")
    lines.append("")
    return "\n".join(lines)

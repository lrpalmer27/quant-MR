"""Moonshot strategy studies: can anything beat S&P 500 by +10-20pp/yr?

Fixed published-style rules first, small labelled variants, every variant
logged.  Honest framing: +10-20pp sustained excess has only ever come
from leverage, concentration, or tail-risk selling — drawdowns of
-50% to -90% are part of the package.  Past decade flattered leveraged
equity (one long bull market, falling then low rates until 2022).

Accounting: target weights decided at close t, applied to return t+1
(adj-close total returns, dividends counted once).  Costs from
config/costs.yaml charged on turnover (sum |weight change| / 1, both
legs).  Cash earns 0%; BIL used where a study says T-bills.
Benchmark SPY total return.  Folds train 2010-19 / validate 2020-22 /
test 2023-latest (test already seen in earlier searches — labelled).
Research/paper only.  See docs/MOONSHOT.md for the research review.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from dipbuyer.costs import CostModel
from dipbuyer.search import FOLDS

MOONSHOT_BAR_PP = 10.0
TICKERS = ["SPY", "QQQ", "BIL", "UPRO", "TQQQ", "SSO", "QLD", "TMF",
           "TLT", "BTC-USD", "ETH-USD", "SVXY", "VIXY", "AVUV", "GLD"]
SECTOR_ETFS = ["XLK", "XLF", "XLE", "XLV", "XLP", "XLY", "XLI", "XLU",
               "XLB", "XLRE", "XLC", "QQQ"]


@dataclass
class MoonshotData:
    dates: pd.DatetimeIndex
    close: pd.DataFrame          # adj_close panel, columns=tickers
    ret: pd.DataFrame            # daily total returns
    cost_bps: float = 5.0
    capital: float = 1000.0


def prepare(prices: pd.DataFrame, cost_model: CostModel | None = None,
            capital: float = 1000.0) -> MoonshotData:
    panel = prices.pivot_table(index="date", columns="ticker",
                               values="adj_close", aggfunc="last")
    panel.index = pd.DatetimeIndex(panel.index)
    panel = panel.sort_index()
    # Trading-day calendar = SPY days; crypto trades weekends — its
    # weekend moves fold into the next SPY day via ffill alignment.
    spy_days = panel["SPY"].dropna().index
    panel = panel.reindex(spy_days).ffill()
    ret = panel.pct_change().fillna(0.0)
    bps = 5.0
    if cost_model is not None:
        cur = cost_model.current()
        bps = float(cur.spread_slippage_bps_per_leg_side
                    + cur.commission_bps)
    return MoonshotData(dates=spy_days, close=panel, ret=ret,
                        cost_bps=bps, capital=capital)


def simulate(data: MoonshotData, weights: pd.DataFrame) -> dict[str, Any]:
    """weights: target weights decided at close t (rows=dates).

    Applied to return t+1.  Turnover cost on |Δw| summed over legs.
    Returns equity series (starts 1.0), turnover, cost drag.
    """
    w = weights.reindex(data.dates).fillna(0.0)
    cols = [c for c in w.columns if c in data.ret.columns]
    w = w[cols]
    lagged = w.shift(1).fillna(0.0)
    gross = (lagged * data.ret[cols]).sum(axis=1)
    turnover = w.diff().abs().sum(axis=1)
    turnover.iloc[0] = w.abs().sum(axis=1).iloc[0]
    cost = turnover.shift(1).fillna(0.0) * data.cost_bps / 10_000.0
    net = gross - cost
    equity = (1.0 + net).cumprod()
    return {"equity": equity, "net_ret": net,
            "turnover_total": float(turnover.sum()),
            "cost_drag": float(cost.sum()),
            "final_weights": {c: float(w[c].iloc[-1]) for c in cols
                              if abs(w[c].iloc[-1]) > 1e-9}}


def _cagr(eq: pd.Series) -> float:
    eq = eq.dropna()
    if len(eq) < 2 or eq.iloc[0] <= 0:
        return float("nan")
    years = len(eq) / 252.0
    return float((eq.iloc[-1] / eq.iloc[0]) ** (1.0 / years) - 1.0)


def _max_dd(eq: pd.Series) -> float:
    peak = eq.cummax()
    return float((eq / peak - 1.0).min())


def _recovery_years(eq: pd.Series) -> float:
    """Longest peak-to-recovery span in years (inf if unrecovered)."""
    peak_val, peak_i, worst = -1.0, 0, 0.0
    vals = eq.to_numpy()
    for i, v in enumerate(vals):
        if v >= peak_val:
            worst = max(worst, (i - peak_i) / 252.0)
            peak_val, peak_i = v, i
    if vals[-1] < peak_val:
        return float("inf")
    return worst


def metrics(data: MoonshotData, sim: dict[str, Any],
            start: str = "2010-01-01") -> dict[str, Any]:
    eq = sim["equity"]
    spy_eq = (1.0 + data.ret["SPY"]).cumprod()
    out: dict[str, Any] = {}
    for fold, (a, b) in FOLDS.items():
        seg = eq.loc[a:b]
        sseg = spy_eq.loc[a:b]
        # Normalise fold start to the day before fold for CAGR base.
        out[fold] = {
            "cagr": _cagr(seg), "spy_cagr": _cagr(sseg),
            "excess_pp": (_cagr(seg) - _cagr(sseg)) * 100.0,
            "max_dd": _max_dd(seg),
        }
    full = eq.loc[start:]
    sfull = spy_eq.loc[start:]
    daily = sim["net_ret"].loc[start:]
    sharpe = float(daily.mean() / daily.std() * math.sqrt(252)) \
        if daily.std() > 0 else float("nan")
    yearly = full.resample("YE").last().pct_change()
    out["full"] = {
        "start": str(full.index[0].date()), "end": str(full.index[-1].date()),
        "cagr": _cagr(full), "spy_cagr": _cagr(sfull),
        "excess_pp": (_cagr(full) - _cagr(sfull)) * 100.0,
        "max_dd": _max_dd(full), "spy_max_dd": _max_dd(sfull),
        "worst_year": float(yearly.min()) if len(yearly.dropna()) else None,
        "sharpe": sharpe,
        "growth_1000": float(1000.0 * full.iloc[-1] / full.iloc[0]),
        "spy_growth_1000": float(1000.0 * sfull.iloc[-1] / sfull.iloc[0]),
        "recovery_years": _recovery_years(full),
        "turnover_total": sim["turnover_total"],
        "cost_drag": sim["cost_drag"],
    }
    return out


# ---------------------------------------------------------------------------
# Weight builders (signal at close t, no look-ahead)
# ---------------------------------------------------------------------------

def _sma_gate(data: MoonshotData, signal_ticker: str, n: int) -> pd.Series:
    px = data.close[signal_ticker]
    return (px > px.rolling(n).mean()).astype(float)


def w_lev_trend(data: MoonshotData, fund: str, signal: str, n: int = 200,
                frac: float = 1.0, defensive: str = "BIL") -> pd.DataFrame:
    gate = _sma_gate(data, signal, n)
    w = pd.DataFrame(0.0, index=data.dates, columns=[fund, defensive])
    w[fund] = gate * frac
    w[defensive] = 1.0 - gate * frac
    return w


def w_fixed_mix(data: MoonshotData, mix: dict[str, float],
                rebalance: str = "quarterly") -> pd.DataFrame:
    """Drifting weights reset to mix at rebalance dates (close)."""
    cols = list(mix)
    w = pd.DataFrame(0.0, index=data.dates, columns=cols)
    target = np.array([mix[c] for c in cols], dtype=float)
    cur = target.copy()
    freq = {"monthly": "ME", "quarterly": "QE", "yearly": "YE"}[rebalance]
    reset_days = set(data.dates.to_series().resample(freq).last().index)
    rets = data.ret[cols].to_numpy()
    for i, d in enumerate(data.dates):
        if i > 0:
            cur = cur * (1.0 + rets[i])
            total = cur.sum()
            if total > 0:
                cur = cur / total
        if d in reset_days or i == 0:
            cur = target.copy()
        w.iloc[i] = cur
    return w


def w_crypto(data: MoonshotData, mode: str = "btc200",
             vol_cap: float = 0.0) -> pd.DataFrame:
    if mode in ("btc200", "eth200"):
        coin = "BTC-USD" if mode == "btc200" else "ETH-USD"
        gate = _sma_gate(data, coin, 200)
        w = pd.DataFrame(0.0, index=data.dates, columns=[coin, "BIL"])
        frac = gate.copy()
        if vol_cap > 0:
            vol = data.ret[coin].rolling(60).std() * math.sqrt(252)
            frac = gate * (vol_cap / vol).clip(upper=1.0).fillna(0.0)
        w[coin] = frac
        w["BIL"] = 1.0 - frac
        return w
    # dual momentum: stronger 3m coin if above own SMA200 else BIL, monthly
    coins = ["BTC-USD", "ETH-USD"]
    mom = data.close[coins].pct_change(63)
    gate = pd.DataFrame({c: _sma_gate(data, c, 200) for c in coins})
    w = pd.DataFrame(0.0, index=data.dates, columns=coins + ["BIL"])
    month_ends = set(data.dates.to_series().resample("ME").last().index)
    cur = np.array([0.0, 0.0, 1.0])
    for i, d in enumerate(data.dates):
        if d in month_ends:
            m = mom.iloc[i]
            best = m.idxmax() if m.notna().all() else None
            if best is not None and gate[best].iloc[i] > 0 and m[best] > 0:
                cur = np.array([1.0 if c == best else 0.0 for c in coins]
                               + [0.0])
            else:
                cur = np.array([0.0, 0.0, 1.0])
        w.iloc[i] = cur
    return w


def w_top_momentum(data: MoonshotData, universe: list[str], top_n: int = 3,
                   lookback: int = 126) -> pd.DataFrame:
    cols = [c for c in universe if c in data.close.columns]
    mom = data.close[cols].pct_change(lookback)
    w = pd.DataFrame(0.0, index=data.dates, columns=cols + ["BIL"])
    month_ends = set(data.dates.to_series().resample("ME").last().index)
    cur = np.zeros(len(cols) + 1)
    cur[-1] = 1.0
    for i, d in enumerate(data.dates):
        if d in month_ends:
            m = mom.iloc[i].dropna()
            cur = np.zeros(len(cols) + 1)
            if len(m) >= top_n:
                picks = m.nlargest(top_n).index
                for p in picks:
                    cur[cols.index(p)] = 1.0 / top_n
            else:
                cur[-1] = 1.0
        w.iloc[i] = cur
    return w


def w_short_vol(data: MoonshotData, frac: float = 1.0,
                gate: bool = False) -> pd.DataFrame:
    w = pd.DataFrame(0.0, index=data.dates, columns=["SVXY", "BIL"])
    if gate:
        g = _sma_gate(data, "SPY", 200)
        w["SVXY"] = g * frac
    else:
        w["SVXY"] = frac
        # monthly rebalance back to frac: approximate with fixed mix
        return w_fixed_mix(data, {"SVXY": frac, "BIL": 1.0 - frac},
                           "monthly")
    w["BIL"] = 1.0 - w["SVXY"]
    return w


def w_vol_target_lev(data: MoonshotData, target_vol: float = 0.20,
                     max_lev: float = 2.0, gate: bool = True) -> pd.DataFrame:
    vol = data.ret["SPY"].rolling(20).std() * math.sqrt(252)
    lev = (target_vol / vol).clip(upper=max_lev).fillna(1.0)
    if gate:
        lev = lev.where(_sma_gate(data, "SPY", 200) > 0, 0.0)
    # lev in [0,2]: UPRO (3x) weight=(lev-1)/2 when lev>1 else SPY=lev
    upro = ((lev - 1.0) / 2.0).clip(lower=0.0)
    spy = (lev - 3.0 * upro).clip(lower=0.0)
    w = pd.DataFrame(0.0, index=data.dates, columns=["UPRO", "SPY", "BIL"])
    w["UPRO"], w["SPY"] = upro, spy
    w["BIL"] = (1.0 - upro - spy).clip(lower=0.0)
    return w


# ---------------------------------------------------------------------------
# Studies: fixed published-style rules + small labelled variants
# ---------------------------------------------------------------------------

@dataclass
class Variant:
    study: str
    name: str
    rules: str
    weights: Any = field(repr=False, default=None)
    start: str = "2010-01-01"


def build_variants(data: MoonshotData,
                   nasdaq_seed: list[str]) -> list[Variant]:
    v: list[Variant] = []
    add = v.append
    # 1. Leveraged ETF trend rotation (Gayed & Bilello LRS style)
    for fund, sig in [("TQQQ", "QQQ"), ("UPRO", "SPY"),
                      ("QLD", "QQQ"), ("SSO", "SPY")]:
        add(Variant("lev_trend", f"{fund} trend200",
                    f"Hold {fund} while {sig} > SMA200, else BIL. Daily check.",
                    w_lev_trend(data, fund, sig, 200)))
    add(Variant("lev_trend", "TQQQ trend150",
                "Hold TQQQ while QQQ > SMA150, else BIL.",
                w_lev_trend(data, "TQQQ", "QQQ", 150)))
    add(Variant("lev_trend", "TQQQ trend200 half-size",
                "50% TQQQ while QQQ > SMA200, else BIL (~1.5x exposure).",
                w_lev_trend(data, "TQQQ", "QQQ", 200, frac=0.5)))
    add(Variant("lev_trend", "TQQQ buy-hold (control)",
                "Hold TQQQ always. Ruin-risk control.",
                w_fixed_mix(data, {"TQQQ": 1.0}, "yearly")))
    # 2. HFEA leveraged risk parity
    add(Variant("hfea", "HFEA 55/45 UPRO/TMF quarterly",
                "55% UPRO + 45% TMF, reset quarterly (Hedgefundie).",
                w_fixed_mix(data, {"UPRO": 0.55, "TMF": 0.45})))
    add(Variant("hfea", "HFEA 70/30 quarterly",
                "70% UPRO + 30% TMF, reset quarterly.",
                w_fixed_mix(data, {"UPRO": 0.70, "TMF": 0.30})))
    add(Variant("hfea", "HFEA 55/45 monthly",
                "55% UPRO + 45% TMF, reset monthly.",
                w_fixed_mix(data, {"UPRO": 0.55, "TMF": 0.45}, "monthly")))
    # 3. Crypto trend
    add(Variant("crypto", "BTC 200DMA",
                "Hold BTC while > SMA200, else BIL.", w_crypto(data, "btc200"),
                start="2015-01-01"))
    add(Variant("crypto", "ETH 200DMA",
                "Hold ETH while > SMA200, else BIL.", w_crypto(data, "eth200"),
                start="2018-01-01"))
    add(Variant("crypto", "BTC/ETH dual momentum",
                "Monthly: stronger 3m coin if > SMA200, else BIL.",
                w_crypto(data, "dual"), start="2018-01-01"))
    add(Variant("crypto", "BTC 200DMA vol-cap 40%",
                "BTC trend, sized to 40% vol cap, rest BIL.",
                w_crypto(data, "btc200", vol_cap=0.40), start="2015-01-01"))
    add(Variant("crypto", "BTC buy-hold (control)",
                "Hold BTC always.", w_fixed_mix(data, {"BTC-USD": 1.0}, "yearly"),
                start="2015-01-01"))
    # 4. Concentrated momentum
    add(Variant("conc_momentum", "Sector ETF top3 6m (honest universe)",
                "Monthly top-3 sector ETFs/QQQ by 6m return, equal weight.",
                w_top_momentum(data, SECTOR_ETFS, 3, 126)))
    add(Variant("conc_momentum", "Sector ETF top5 12m (honest universe)",
                "Monthly top-5 sector ETFs/QQQ by 12m return.",
                w_top_momentum(data, SECTOR_ETFS, 5, 252)))
    add(Variant("conc_momentum", "Nasdaq-seed top3 6m (HINDSIGHT universe)",
                "Monthly top-3 of today's Nasdaq seed list — survivorship "
                "flattered, labelled.", w_top_momentum(data, nasdaq_seed, 3, 126)))
    # 5. Short vol
    add(Variant("short_vol", "SVXY buy-hold (control)",
                "Hold SVXY (-0.5x VIX futures) always. Tail-risk control.",
                w_fixed_mix(data, {"SVXY": 1.0}, "yearly"),
                start="2012-01-01"))
    add(Variant("short_vol", "25% SVXY / 75% BIL monthly",
                "Sized short-vol sleeve, monthly rebalance.",
                w_short_vol(data, 0.25), start="2012-01-01"))
    add(Variant("short_vol", "SVXY only when SPY > SMA200",
                "Full SVXY in uptrend, BIL otherwise.",
                w_short_vol(data, 1.0, gate=True), start="2012-01-01"))
    # 6. Vol-target leveraged SPY
    add(Variant("vol_target", "Vol-target 20% max 2x trend-gated",
                "Leverage = 20%/realized vol capped 2x via UPRO/SPY blend; "
                "BIL below SMA200.", w_vol_target_lev(data, 0.20, 2.0, True)))
    add(Variant("vol_target", "Vol-target 15% max 1.5x trend-gated",
                "Leverage = 15%/vol capped 1.5x; BIL below SMA200.",
                w_vol_target_lev(data, 0.15, 1.5, True)))
    add(Variant("vol_target", "Vol-target 25% max 3x ungated",
                "Leverage = 25%/vol capped 3x, no trend gate.",
                w_vol_target_lev(data, 0.25, 3.0, False)))
    return v


STUDY_INFO = {
    "lev_trend": ("Moonshot: leveraged ETF trend",
                  "3x fund in uptrend, T-bills in downtrend (Gayed LRS).",
                  "A 2000-02 or 2022-style grind: trend exits late, "
                  "whipsaws bleed, 3x decay in chop."),
    "hfea": ("Moonshot: HFEA leveraged risk parity",
             "55% 3x stocks + 45% 3x long bonds, quarterly reset.",
             "Stocks and long bonds falling together (2022: -64%)."),
    "crypto": ("Moonshot: crypto trend",
               "BTC/ETH only above their 200-day average.",
               "Late exits (-64% drawdown still), whipsaw, custody/venue risk."),
    "conc_momentum": ("Moonshot: concentrated momentum",
                      "Top 3-5 winners only, monthly rotation.",
                      "Momentum crash / regime flip; hindsight universes lie."),
    "short_vol": ("Moonshot: short volatility",
                  "Sell insurance: SVXY collects vol premium + roll.",
                  "Volmageddon: -90%+ in a day (XIV terminated 2018)."),
    "vol_target": ("Moonshot: vol-target leverage",
                   "Lever up when calm, de-lever when wild, trend-gated.",
                   "Gap crashes before vol reacts; financing costs."),
}


def run_studies(data: MoonshotData, nasdaq_seed: list[str]) -> dict[str, Any]:
    variants = build_variants(data, nasdaq_seed)
    results = []
    for var in variants:
        sim = simulate(data, var.weights)
        m = metrics(data, sim, start=var.start)
        ticket = []
        for ticker, wgt in sorted(sim["final_weights"].items()):
            price = float(data.close[ticker].iloc[-1])
            dollars = data.capital * wgt
            ticket.append({"ticker": ticker, "weight": wgt,
                           "shares": dollars / price if price else 0.0,
                           "dollars": dollars, "price": price})
        results.append({
            "study": var.study, "name": var.name, "rules": var.rules,
            "start": var.start, "metrics": m, "ticket": ticket,
            "clears_10pp_test": bool(m["test"]["excess_pp"] >= MOONSHOT_BAR_PP),
        })
    results.sort(key=lambda r: r["metrics"]["test"]["excess_pp"],
                 reverse=True)
    return {"bar_pp": MOONSHOT_BAR_PP, "capital": data.capital,
            "variants_logged": len(results), "results": results,
            "pead": "Skipped: earnings cache has dates but no surprise "
                    "(actual vs estimate) history; PEAD needs SUE. "
                    "Literature: drift decayed, costs eat 70-100% in "
                    "illiquid names where it lives."}


def render_md(result: dict[str, Any]) -> str:
    lines = [
        "# Moonshot studies — beat S&P 500 by +10-20pp/yr?",
        "",
        "Fixed published-style rules, small labelled variants, every "
        f"variant logged ({result['variants_logged']}). Bar: "
        f"+{result['bar_pp']:g}pp excess CAGR/yr vs SPY total return. "
        "Folds train 2010-19 / validate 2020-22 / test 2023-latest "
        "(test seen in earlier searches). Costs on turnover. "
        "Research/paper only.",
        "",
        "## Ranked by test-fold excess",
        "",
        "| Study | Variant | Train pp | Validate pp | TEST pp | Full CAGR "
        "| Max DD | Worst yr | $1k→ | Clears +10 test? |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in result["results"]:
        m = r["metrics"]
        lines.append(
            f"| {r['study']} | {r['name']} | {m['train']['excess_pp']:+.1f} "
            f"| {m['validate']['excess_pp']:+.1f} "
            f"| {m['test']['excess_pp']:+.1f} | {m['full']['cagr']:.1%} "
            f"| {m['full']['max_dd']:.0%} "
            f"| {(m['full']['worst_year'] or 0):.0%} "
            f"| ${m['full']['growth_1000']:,.0f} "
            f"| {'YES' if r['clears_10pp_test'] else 'no'} |")
    lines += ["", f"PEAD: {result['pead']}", ""]
    return "\n".join(lines)


def save_results(result: dict[str, Any], path: Path) -> None:
    def clean(obj: Any) -> Any:
        if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
            return None
        if isinstance(obj, dict):
            return {k: clean(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [clean(v) for v in obj]
        return obj
    path.write_text(json.dumps(clean(result), indent=1), encoding="utf-8")

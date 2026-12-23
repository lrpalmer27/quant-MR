"""Pair discovery for Mean Reversion Buyer — exploratory candidate proposer.

Phase 3 checks signals on the 30 pre-registered value-producer pairs.
This module answers the different question "are there *new* matched pairs
worth looking at?" — and it is built Skeptic-first, because scanning many
combinations is a multiple-testing machine: at a 5% false-positive rate,
hundreds of combinations manufacture convincing-looking pairs from noise.

So discovery here is deliberately constrained and self-incriminating:

- Only quality-producer screen **pass** names may be paired (watch names
  only behind an explicit flag, labelled), and only within the same
  economic grouping. No cross-group statistical marriages.
- The 30 pre-registered pairs are excluded from "new" output; overlap is
  reported separately as a sanity check.
- Every report prints its denominator (combinations tested / passed /
  pass rate), a date-shuffle placebo estimate of how many pairs chance
  alone would surface, and an EXPLORATORY banner.
- Every scan appends a trial-ledger-compatible JSONL entry recording how
  many combinations were tested — that count is the honest N any later
  multiple-testing correction (Skeptic DSR/PBO/SPA) must use.
- A discovered pair is a hypothesis, not a finding. It graduates only by
  re-qualifying on a later, untouched formation window and/or paper-signal
  tracking. Nothing here adds a pair to the tradable list.

Deterministic, local-first, numpy/pandas only. Returns plain dicts so the
CLI, viewer, and Pages snapshot can all render the same report
(one workflow, two speeds — nothing web-only).
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

EXPLORATORY_LABEL = "EXPLORATORY — discovered candidates are hypotheses, not findings"
SURVIVORSHIP_NOTE = (
    "Universe is today's quality-screen pass list; names that failed or "
    "delisted before today are absent (survivorship bias). Formation "
    "statistics describe the past window only."
)
CONFIRMATION_PROTOCOL = (
    "A candidate graduates only after re-qualifying on a later, untouched "
    "formation window (next quarterly re-formation) and/or paper-signal "
    "tracking. It is NOT added to the tradable/pre-registered pair list "
    "automatically."
)


@dataclass(frozen=True)
class DiscoveryConfig:
    """Frozen gates/weights. Changing these after seeing output makes the
    run exploratory-on-exploratory; the config hash in the log entry makes
    any change visible."""

    formation_days: int = 252
    min_obs: int = 200
    min_correlation: float = 0.4  # matches Phase 3 qualification gate
    half_life_min_days: float = 5.0  # matches Phase 3 gate
    half_life_max_days: float = 60.0
    beta_min: float = 0.5
    beta_max: float = 2.0
    variance_ratio_max: float = 1.1
    min_price: float = 5.0
    min_adv_dollars: float = 5_000_000.0
    adv_window_days: int = 60
    placebo_shuffles: int = 20
    placebo_max_combos: int = 200
    seed: int = 20261223
    # Composite score weights (must sum to 1). Current |z| is deliberately
    # NOT scored: ranking by stretch turns discovery into dip-chasing.
    weights: dict = field(
        default_factory=lambda: {
            "correlation": 0.30,
            "half_life": 0.20,
            "stationarity": 0.20,
            "beta": 0.10,
            "liquidity": 0.10,
            "stability": 0.10,
        }
    )

    def config_hash(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True).encode()
        return hashlib.sha256(payload).hexdigest()[:16]


def load_discovery_config(path: str | Path) -> DiscoveryConfig:
    """Load config/pair-discovery.yaml; missing file = frozen defaults."""
    path = Path(path)
    if not path.exists():
        return DiscoveryConfig()
    raw = yaml.safe_load(path.read_text()) or {}
    section = raw.get("pair_discovery", raw)
    known = {f for f in DiscoveryConfig.__dataclass_fields__}
    unknown = set(section) - known
    if unknown:
        raise ValueError(f"Unknown pair_discovery config keys: {sorted(unknown)}")
    config = DiscoveryConfig(**section)
    if abs(sum(config.weights.values()) - 1.0) > 1e-9:
        raise ValueError("pair_discovery weights must sum to 1")
    return config


def load_discovery_universe(path: str | Path) -> pd.DataFrame:
    """Quality-screen snapshot: ticker, group, verdict, score, as_of, ..."""
    frame = pd.read_csv(path)
    required = {"ticker", "group", "verdict"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Discovery universe missing columns: {sorted(missing)}")
    return frame


def load_preregistered_pairs(path: str | Path) -> set[frozenset]:
    """The 30 pre-registered pairs as unordered ticker sets."""
    frame = pd.read_csv(path)
    return {
        frozenset((str(a), str(b)))
        for a, b in zip(frame["ticker_a"], frame["ticker_b"], strict=True)
    }


# --------------------------------------------------------------------------
# Formation statistics (numpy/pandas only, no lookahead by construction:
# callers pass only data up to the formation end date)
# --------------------------------------------------------------------------


def half_life(spread: pd.Series) -> tuple[float, float]:
    """OU half-life (days) and AR(1) t-stat proxy from Δs = a + φ·s(-1).

    Returns (inf, nan) when φ >= 0 (no mean reversion) or data is thin.
    The t-stat is a stationarity proxy, not a formal ADF test.
    """
    s = spread.dropna().to_numpy(dtype=float)
    if len(s) < 30:
        return math.inf, math.nan
    lag, diff = s[:-1], np.diff(s)
    x = np.column_stack([np.ones_like(lag), lag])
    coef, *_ = np.linalg.lstsq(x, diff, rcond=None)
    phi = float(coef[1])
    resid = diff - x @ coef
    dof = max(len(diff) - 2, 1)
    sigma2 = float(resid @ resid) / dof
    xtx_inv = np.linalg.pinv(x.T @ x)
    se_phi = math.sqrt(max(sigma2 * xtx_inv[1, 1], 0.0))
    t_phi = phi / se_phi if se_phi > 0 else math.nan
    if phi >= 0 or phi <= -1:
        return math.inf, t_phi
    return -math.log(2) / math.log(1 + phi), t_phi


def _variance_ratio(spread: pd.Series, lag: int = 5) -> float:
    """VR(lag) < 1 suggests mean reversion; ~1 for a random walk."""
    s = spread.dropna().to_numpy(dtype=float)
    if len(s) < lag + 10:
        return math.nan
    var1 = np.var(np.diff(s), ddof=1)
    var_lag = np.var(s[lag:] - s[:-lag], ddof=1)
    if var1 <= 0:
        return math.nan
    return float(var_lag / (lag * var1))


def _pair_stats(
    log_a: pd.Series, log_b: pd.Series, config: DiscoveryConfig
) -> dict | None:
    """Formation stats for one pair on aligned log prices, or None if thin."""
    both = pd.concat([log_a, log_b], axis=1, join="inner").dropna()
    if len(both) < config.min_obs:
        return None
    a, b = both.iloc[:, 0], both.iloc[:, 1]
    ret_a, ret_b = a.diff().dropna(), b.diff().dropna()
    common = ret_a.index.intersection(ret_b.index)
    if len(common) < config.min_obs - 1:
        return None
    corr = float(np.corrcoef(ret_a.loc[common], ret_b.loc[common])[0, 1])
    var_b = float(np.var(ret_b.loc[common], ddof=1))
    beta = (
        float(np.cov(ret_a.loc[common], ret_b.loc[common], ddof=1)[0, 1] / var_b)
        if var_b > 0
        else math.nan
    )
    spread = a - b  # log ratio, matching Phase 3 spread definition
    hl, t_phi = half_life(spread)
    vr = _variance_ratio(spread)
    std = float(spread.std(ddof=1))
    z_now = float((spread.iloc[-1] - spread.mean()) / std) if std > 0 else math.nan
    return {
        "n_obs": int(len(both)),
        "correlation": corr,
        "beta_a_on_b": beta,
        "half_life_days": hl,
        "ar1_t": t_phi,
        "variance_ratio_5d": vr,
        "spread_std": std,
        "z_now": z_now,
    }


def _passes_gates(stats: dict, config: DiscoveryConfig) -> bool:
    return (
        stats["correlation"] > config.min_correlation
        and config.half_life_min_days <= stats["half_life_days"] <= config.half_life_max_days
        and config.beta_min <= stats["beta_a_on_b"] <= config.beta_max
        and stats["variance_ratio_5d"] <= config.variance_ratio_max
    )


def _subwindow_stable(
    log_a: pd.Series, log_b: pd.Series, config: DiscoveryConfig
) -> bool:
    """Qualify (corr + half-life) in both disjoint halves, else fragile."""
    half = len(log_a) // 2
    sub_config = DiscoveryConfig(
        **{**asdict(config), "min_obs": max(60, config.min_obs // 2)}
    )
    for sl in (slice(0, half), slice(half, None)):
        stats = _pair_stats(log_a.iloc[sl], log_b.iloc[sl], sub_config)
        if stats is None:
            return False
        if stats["correlation"] <= config.min_correlation:
            return False
        if not (
            config.half_life_min_days
            <= stats["half_life_days"]
            <= config.half_life_max_days
        ):
            return False
    return True


def _score(stats: dict, adv_thinner: float, stable: bool, config: DiscoveryConfig) -> dict:
    """Composite 0-100 with every component printed; z_now excluded."""
    corr_c = min(max((stats["correlation"] - config.min_correlation) / 0.6, 0.0), 1.0)
    # Half-life closeness to ~20d on a log scale (5 and 60 are the gates).
    hl = stats["half_life_days"]
    hl_c = max(0.0, 1.0 - abs(math.log(hl / 20.0)) / math.log(3.0)) if hl > 0 else 0.0
    stat_c = min(max(-stats["ar1_t"] / 4.0, 0.0), 1.0) if not math.isnan(stats["ar1_t"]) else 0.0
    beta_c = max(0.0, 1.0 - abs(math.log(stats["beta_a_on_b"])))
    liq_c = min(max(math.log10(max(adv_thinner, 1.0) / config.min_adv_dollars), 0.0), 1.0)
    stab_c = 1.0 if stable else 0.0
    components = {
        "correlation": corr_c,
        "half_life": hl_c,
        "stationarity": stat_c,
        "beta": beta_c,
        "liquidity": liq_c,
        "stability": stab_c,
    }
    total = 100.0 * sum(config.weights[k] * v for k, v in components.items())
    return {
        "score": round(total, 1),
        "score_components": {k: round(v, 3) for k, v in components.items()},
    }


# --------------------------------------------------------------------------
# Discovery scan
# --------------------------------------------------------------------------


def _price_panels(
    prices: pd.DataFrame, as_of: date, formation_days: int
) -> tuple[pd.DataFrame, pd.DataFrame, list]:
    """(log-price panel, dollar-volume panel, formation dates) up to as_of.

    Only rows dated <= as_of are used, and only the last ``formation_days``
    trading dates present in the data — no lookahead by construction.
    """
    frame = prices.copy()
    frame["date"] = pd.to_datetime(frame["date"]).dt.date
    frame = frame[frame["date"] <= as_of]
    if frame.empty:
        raise ValueError(f"No prices on or before {as_of}")
    price_col = "adj_close" if "adj_close" in frame.columns else "close"
    dates = sorted(frame["date"].unique())[-formation_days:]
    frame = frame[frame["date"].isin(dates)]
    log_panel = np.log(
        frame.pivot_table(index="date", columns="ticker", values=price_col, aggfunc="last")
    )
    if "volume" in frame.columns:
        dollar = frame.assign(dv=frame[price_col] * frame["volume"])
        dv_panel = dollar.pivot_table(
            index="date", columns="ticker", values="dv", aggfunc="last"
        )
    else:
        dv_panel = pd.DataFrame(index=log_panel.index, columns=log_panel.columns, dtype=float)
    return log_panel, dv_panel, dates


def _eligible_names(
    universe: pd.DataFrame,
    log_panel: pd.DataFrame,
    dv_panel: pd.DataFrame,
    config: DiscoveryConfig,
    include_watch: bool,
) -> tuple[pd.DataFrame, list[dict]]:
    """Screen-pass (optionally +watch) names passing history/liquidity gates."""
    verdicts = {"pass", "watch"} if include_watch else {"pass"}
    pool = universe[universe["verdict"].isin(verdicts)].copy()
    rows, rejected = [], []
    for _, row in pool.iterrows():
        ticker = str(row["ticker"])
        reason = None
        if ticker not in log_panel.columns:
            reason = "no price history in formation window"
        else:
            series = log_panel[ticker].dropna()
            if len(series) < config.min_obs:
                reason = f"only {len(series)} obs (< {config.min_obs})"
            elif float(np.exp(series.iloc[-1])) < config.min_price:
                reason = "price below floor"
        adv = math.nan
        if reason is None and ticker in dv_panel.columns:
            adv = float(dv_panel[ticker].tail(config.adv_window_days).mean())
            if math.isnan(adv) or adv < config.min_adv_dollars:
                reason = "thinner-leg liquidity below ADV floor"
        if reason:
            rejected.append({"ticker": ticker, "reason": reason})
        else:
            rows.append({**row.to_dict(), "ticker": ticker, "adv_dollars": adv})
    return pd.DataFrame(rows), rejected


def _scan_combos(
    eligible: pd.DataFrame,
    log_panel: pd.DataFrame,
    config: DiscoveryConfig,
    *,
    quick: bool = False,
) -> list[dict]:
    """Score every within-group combination; return gate-passers only."""
    passed = []
    by_ticker = {str(r["ticker"]): r for _, r in eligible.iterrows()}
    for group, members in eligible.groupby("group"):
        for ticker_a, ticker_b in itertools.combinations(sorted(members["ticker"]), 2):
            stats = _pair_stats(log_panel[ticker_a], log_panel[ticker_b], config)
            if stats is None or not _passes_gates(stats, config):
                continue
            stable = True if quick else _subwindow_stable(
                log_panel[ticker_a], log_panel[ticker_b], config
            )
            adv_thinner = min(
                by_ticker[ticker_a]["adv_dollars"], by_ticker[ticker_b]["adv_dollars"]
            )
            scored = _score(stats, adv_thinner, stable, config)
            z = stats["z_now"]
            laggard = ticker_b if z > 0 else ticker_a
            passed.append(
                {
                    "ticker_a": ticker_a,
                    "ticker_b": ticker_b,
                    "group": str(group),
                    "verdicts": (
                        f"{by_ticker[ticker_a]['verdict']}/"
                        f"{by_ticker[ticker_b]['verdict']}"
                    ),
                    "watch_included": "watch"
                    in (by_ticker[ticker_a]["verdict"], by_ticker[ticker_b]["verdict"]),
                    **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in stats.items()},
                    "adv_thinner_dollars": round(float(adv_thinner)),
                    "stable_both_halves": stable,
                    "fragile": not stable,
                    "laggard_now": laggard,
                    **scored,
                    "why": (
                        f"Same grouping ({group}); returns moved together "
                        f"(corr {stats['correlation']:.2f}) and the log-ratio "
                        f"spread mean-reverted with ~{stats['half_life_days']:.0f}d "
                        f"half-life over the formation window."
                        + (" Fragile: only qualifies in one sub-window." if not stable else "")
                    ),
                }
            )
    return sorted(passed, key=lambda c: -c["score"])


def _placebo_expected(
    eligible: pd.DataFrame, log_panel: pd.DataFrame, config: DiscoveryConfig, n_combos: int
) -> float | None:
    """Mean gate-passers when each name's returns are date-shuffled.

    Shuffling destroys genuine pair linkage while keeping each name's own
    return distribution — an estimate of how many 'pairs' chance surfaces.
    Skipped (None) when the combination count is too large to be cheap.
    """
    if n_combos == 0 or n_combos > config.placebo_max_combos or config.placebo_shuffles < 1:
        return None
    rng = np.random.default_rng(config.seed)
    returns = log_panel.diff()
    counts = []
    for _ in range(config.placebo_shuffles):
        shuffled = returns.copy()
        for col in shuffled.columns:
            values = shuffled[col].dropna().to_numpy()
            shuffled.loc[shuffled[col].notna(), col] = rng.permutation(values)
        fake_log = shuffled.fillna(0).cumsum() + log_panel.iloc[0]
        counts.append(len(_scan_combos(eligible, fake_log, config, quick=True)))
    return round(float(np.mean(counts)), 2)


def discover_pairs(
    prices: pd.DataFrame,
    universe: pd.DataFrame,
    preregistered: set[frozenset],
    config: DiscoveryConfig | None = None,
    *,
    as_of: date | None = None,
    include_watch: bool = False,
    top: int = 10,
    demo: bool = False,
) -> dict:
    """Run one discovery scan. Returns a plain-dict report (exploratory)."""
    config = config or DiscoveryConfig()
    if as_of is None:
        as_of = pd.to_datetime(prices["date"]).dt.date.max()
    log_panel, dv_panel, dates = _price_panels(prices, as_of, config.formation_days)
    eligible, rejected = _eligible_names(universe, log_panel, dv_panel, config, include_watch)

    combos = 0
    if not eligible.empty:
        combos = int(
            sum(len(m) * (len(m) - 1) // 2 for _, m in eligible.groupby("group"))
        )
    passed = _scan_combos(eligible, log_panel, config) if combos else []
    new = [c for c in passed if frozenset((c["ticker_a"], c["ticker_b"])) not in preregistered]
    overlap = [c for c in passed if frozenset((c["ticker_a"], c["ticker_b"])) in preregistered]
    placebo = _placebo_expected(eligible, log_panel, config, combos) if combos else None

    formation_end = dates[-1]
    earliest_confirmation = formation_end + timedelta(days=91)  # next quarterly re-formation
    return {
        "label": EXPLORATORY_LABEL,
        "demo": demo,
        "as_of": str(as_of),
        "formation_start": str(dates[0]),
        "formation_end": str(formation_end),
        "formation_days": len(dates),
        "include_watch": include_watch,
        "universe_screen_pass": int((universe["verdict"] == "pass").sum()),
        "eligible_names": int(len(eligible)),
        "rejected_names": rejected,
        "denominator": {
            "combinations_tested": combos,
            "passed_gates": len(passed),
            "new_candidates": len(new),
            "overlap_preregistered": len(overlap),
            "pass_rate": round(len(passed) / combos, 4) if combos else None,
            "placebo_expected_passers": placebo,
            "placebo_shuffles": config.placebo_shuffles if placebo is not None else 0,
        },
        "candidates": new[:top],
        "overlap": overlap,
        "config_hash": config.config_hash(),
        "gates": {
            "min_correlation": config.min_correlation,
            "half_life_days": [config.half_life_min_days, config.half_life_max_days],
            "beta_a_on_b": [config.beta_min, config.beta_max],
            "variance_ratio_max": config.variance_ratio_max,
            "min_adv_dollars": config.min_adv_dollars,
        },
        "confirmation_protocol": CONFIRMATION_PROTOCOL,
        "earliest_confirmation_date": str(earliest_confirmation),
        "survivorship_note": SURVIVORSHIP_NOTE,
    }


def append_discovery_log(path: str | Path, report: dict) -> dict:
    """Append a trial-ledger-compatible JSONL entry for this scan.

    Uses the Skeptic trial-ledger schema (kind="exploration", counted as
    a trial) and appends to data/trial_ledger.jsonl by default from the
    CLI. ``params.combinations_tested`` is the honest N for later
    multiple-testing corrections. Append-only; never rewrites history.
    """
    entry = {
        "timestamp": datetime.now(UTC).isoformat(),
        "kind": "exploration",
        "purpose": "pair_discovery_scan",
        "variant": "pair-discovery",
        "universe": "quality-producers",
        "runner": "cli-pairs-discover",
        "exploratory": True,
        "demo": report["demo"],
        "as_of": report["as_of"],
        "formation_start": report["formation_start"],
        "formation_end": report["formation_end"],
        "config_hash": report["config_hash"],
        "universe_size": report["eligible_names"],
        "combinations_tested": report["denominator"]["combinations_tested"],
        "candidates_surfaced": report["denominator"]["new_candidates"],
        "overlap_preregistered": report["denominator"]["overlap_preregistered"],
        "params": {
            "combinations_tested": report["denominator"]["combinations_tested"],
            "gates": report["gates"],
        },
        "include_watch": report["include_watch"],
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps(entry) + "\n")
    return entry


def format_report(report: dict) -> str:
    """Plain-English CLI rendering; denominator before candidates, always."""
    d = report["denominator"]
    lines = [
        f"Mean Reversion Buyer — pair discovery ({report['label']})",
        "DEMO / SYNTHETIC DATA" if report["demo"] else "Real cached/downloaded prices",
        f"Formation window: {report['formation_start']} to {report['formation_end']} "
        f"({report['formation_days']} trading days), as of {report['as_of']}",
        f"Eligible names: {report['eligible_names']} "
        f"(screen pass pool {report['universe_screen_pass']}"
        + (", watch included" if report["include_watch"] else "") + ")",
        f"Denominator: {d['combinations_tested']} combinations tested, "
        f"{d['passed_gates']} passed gates "
        f"(pass rate {d['pass_rate'] if d['pass_rate'] is not None else 'n/a'}), "
        f"{d['new_candidates']} new, {d['overlap_preregistered']} already pre-registered",
    ]
    if d["placebo_expected_passers"] is not None:
        lines.append(
            f"Placebo: date-shuffled returns surfaced ~{d['placebo_expected_passers']} "
            f"gate-passers on average ({d['placebo_shuffles']} shuffles) — "
            "read the candidate count against that, not against zero."
        )
    lines.append("")
    if not report["candidates"]:
        lines.append("No new candidates passed the gates. That is a valid result.")
    for rank, c in enumerate(report["candidates"], 1):
        lines.append(
            f"{rank}. {c['ticker_a']}/{c['ticker_b']} ({c['group']}) score {c['score']:.0f} — "
            f"corr {c['correlation']:.2f}, half-life {c['half_life_days']:.0f}d, "
            f"beta {c['beta_a_on_b']:.2f}, z now {c['z_now']:+.2f} "
            f"(laggard: {c['laggard_now']}), thinner ADV ${c['adv_thinner_dollars'] / 1e6:.0f}M"
            + (" [WATCH leg]" if c["watch_included"] else "")
            + (" [FRAGILE]" if c["fragile"] else "")
        )
        lines.append(f"   {c['why']}")
    if report["overlap"]:
        names = ", ".join(f"{c['ticker_a']}/{c['ticker_b']}" for c in report["overlap"])
        lines.append(f"\nSanity check — discovery re-found pre-registered pairs: {names}")
    lines += [
        "",
        report["confirmation_protocol"],
        f"Earliest confirmation date: {report['earliest_confirmation_date']}",
        report["survivorship_note"],
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Demo data: fictional names, one planted cointegrated pair, rest noise
# --------------------------------------------------------------------------


def make_demo_discovery_data(seed: int = 20261223, days: int = 400):
    """(prices, universe, preregistered) synthetic, labelled, offline.

    DEMOA/DEMOB share a common factor with an OU spread (planted pair);
    every other name is an independent random walk, so a confident long
    candidate list from this data would itself be a red flag.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end="2026-12-23", periods=days)
    groups = {
        "Demo beverages": ["DEMOA", "DEMOB", "DEMOC", "DEMOD"],
        "Demo waste": ["DEMOW", "DEMOX", "DEMOY"],
        "Demo rails": ["DEMOR", "DEMOS"],
    }
    factor = np.cumsum(rng.normal(0.0003, 0.011, days))
    spread = np.zeros(days)
    for t in range(1, days):  # OU, half-life ~14d
        spread[t] = spread[t - 1] * math.exp(-math.log(2) / 14) + rng.normal(0, 0.006)
    log_prices = {
        "DEMOA": math.log(80) + factor + spread / 2,
        "DEMOB": math.log(65) + factor - spread / 2,
    }
    for members in groups.values():
        for ticker in members:
            if ticker not in log_prices:
                log_prices[ticker] = math.log(rng.uniform(40, 150)) + np.cumsum(
                    rng.normal(0.0002, 0.013, days)
                )
    rows = []
    for ticker, series in log_prices.items():
        close = np.exp(series)
        volume = rng.uniform(400_000, 900_000, days)
        rows.append(
            pd.DataFrame(
                {
                    "date": dates.date,
                    "ticker": ticker,
                    "open": close,
                    "high": close * 1.01,
                    "low": close * 0.99,
                    "close": close,
                    "adj_close": close,
                    "volume": volume,
                }
            )
        )
    prices = pd.concat(rows, ignore_index=True)
    universe = pd.DataFrame(
        [
            {"ticker": t, "group": g, "verdict": "pass", "score": 80, "as_of": "2026-12-23"}
            for g, members in groups.items()
            for t in members
        ]
    )
    preregistered = {frozenset(("DEMOR", "DEMOS"))}
    return prices, universe, preregistered

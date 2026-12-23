"""Published matched pairs: sourced outside the app, validated inside it.

Logan's rule (2026-12-23): find matched pairs from published research /
online sources that explicitly call two companies a pair, closest peers,
or direct rivals -- not pairs the app's own discovery scan manufactures.
The app then *validates* them (correlation, half-life, beta, variance
ratio, current stretch) but does not eliminate them: every published pair
stays listed with its verdict, because a textbook pair that currently
trends (ADP/PAYX, DHI/LEN) is information, not a deletion.

Tiers in config/published-pairs.csv:
- ``watchlist``   definitely good: published twin AND passes the app's
                  formation gates on 2026-12-23. Also in watchlist.csv,
                  so tracked on the main Watchlist page.
- ``skeptic``     solid published pair, validation mixed/borderline.
                  Shown on Find new pairs under the skeptic check only.
- ``speculative`` published, but break risk is the point (share races,
                  quality-premium trends, vendor backtests).

Validation gates match pair discovery / Phase 3 qualification, frozen:
correlation > 0.4, OU half-life 5-60d, beta 0.5-2.0, variance ratio
(5d) <= 1.1, on the trailing 252 trading days.  A 756d read is shown
alongside because several pairs pass at 252d and trend at 756d.
Paper/research only -- the pairs sleeve is shelved for real money.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

TIERS = ("watchlist", "skeptic", "speculative")

# Frozen formation gates (same as pair_discovery / pairs qualification).
MIN_CORRELATION = 0.4
HALF_LIFE_MIN, HALF_LIFE_MAX = 5.0, 60.0
BETA_MIN, BETA_MAX = 0.5, 2.0
VARIANCE_RATIO_MAX = 1.1


@dataclass(frozen=True)
class PublishedPair:
    group: str
    ticker_a: str
    ticker_b: str
    tier: str
    why_matched: str = ""
    break_risk: str = ""
    source_title: str = ""
    source_url: str = ""
    date_added: str = ""

    @property
    def pair_id(self) -> str:
        return f"{self.ticker_a}/{self.ticker_b}"

    @property
    def key(self) -> frozenset:
        return frozenset((self.ticker_a, self.ticker_b))


def load_published_pairs(path: str | Path) -> list[PublishedPair]:
    """Load config/published-pairs.csv. Missing file -> empty list."""
    path = Path(path)
    if not path.exists():
        return []
    df = pd.read_csv(path, dtype=str).fillna("")
    pairs = []
    for row in df.to_dict("records"):
        a, b = str(row["ticker_a"]).strip(), str(row["ticker_b"]).strip()
        tier = str(row.get("tier", "skeptic")).strip() or "skeptic"
        if not a or not b:
            continue
        if tier not in TIERS:
            raise ValueError(f"Unknown published-pair tier {tier!r} for {a}/{b}")
        pairs.append(PublishedPair(
            group=str(row.get("group", "")).strip(), ticker_a=a, ticker_b=b,
            tier=tier,
            why_matched=str(row.get("why_matched", "")).strip(),
            break_risk=str(row.get("break_risk", "")).strip(),
            source_title=str(row.get("source_title", "")).strip(),
            source_url=str(row.get("source_url", "")).strip(),
            date_added=str(row.get("date_added", "")).strip(),
        ))
    return pairs


def _half_life(spread: pd.Series) -> float:
    """OU half-life in trading days (inf if the spread does not revert)."""
    s = spread.dropna().to_numpy(dtype=float)
    if len(s) < 60:
        return math.inf
    slope = float(np.polyfit(s[:-1], np.diff(s), 1)[0])
    phi = 1.0 + slope
    if not 0.0 < phi < 1.0:
        return math.inf
    return float(-math.log(2.0) / math.log(phi))


def _window_stats(close: pd.DataFrame, a: str, b: str, days: int) -> dict:
    """Formation stats for one pair on the trailing ``days`` rows."""
    nan = {"n": 0, "correlation": math.nan, "half_life_days": math.inf,
           "beta": math.nan, "z_now": math.nan, "variance_ratio_5d": math.nan}
    if a not in close.columns or b not in close.columns:
        return nan
    df = close[[a, b]].dropna().tail(days)
    if len(df) < max(60, int(days * 0.8)):
        return {**nan, "n": len(df)}
    log_a, log_b = np.log(df[a]), np.log(df[b])
    ret_a, ret_b = log_a.diff(), log_b.diff()
    spread = log_a - log_b
    var_b = float(ret_b.var(ddof=1))
    std = float(spread.std(ddof=1))
    return {
        "n": len(df),
        "correlation": float(ret_a.corr(ret_b)),
        "half_life_days": _half_life(spread),
        "beta": float(ret_a.cov(ret_b) / var_b) if var_b else math.nan,
        "z_now": float((spread.iloc[-1] - spread.mean()) / std) if std else math.nan,
        "variance_ratio_5d": float(
            spread.diff(5).var(ddof=1) / (5 * spread.diff().var(ddof=1))),
    }


def _gate_failures(stats: dict) -> list[str]:
    fails = []
    if not stats["correlation"] > MIN_CORRELATION:
        fails.append(f"corr {stats['correlation']:.2f} <= {MIN_CORRELATION}")
    if not HALF_LIFE_MIN <= stats["half_life_days"] <= HALF_LIFE_MAX:
        hl = stats["half_life_days"]
        fails.append("half-life "
                     + ("no reversion" if math.isinf(hl) else f"{hl:.0f}d")
                     + f" outside {HALF_LIFE_MIN:.0f}-{HALF_LIFE_MAX:.0f}d")
    if not BETA_MIN <= stats["beta"] <= BETA_MAX:
        fails.append(f"beta {stats['beta']:.2f} outside {BETA_MIN}-{BETA_MAX}")
    if not stats["variance_ratio_5d"] <= VARIANCE_RATIO_MAX:
        fails.append(f"variance ratio {stats['variance_ratio_5d']:.2f} "
                     f"> {VARIANCE_RATIO_MAX}")
    return fails


def validate_published_pairs(
    pairs: list[PublishedPair], close: pd.DataFrame,
) -> pd.DataFrame:
    """One row per published pair -- validation labels, never eliminates.

    ``close`` is a wide adjusted-close frame (dates x tickers), the same
    shape the price cache / discovery scan use.  Pairs with no cached
    prices come back as ``no data`` rows, still listed.
    """
    rows = []
    for pair in pairs:
        s252 = _window_stats(close, pair.ticker_a, pair.ticker_b, 252)
        s756 = _window_stats(close, pair.ticker_a, pair.ticker_b, 756)
        if s252["n"] == 0 or math.isnan(s252["correlation"]):
            verdict, fails = "no data", ["no cached prices"]
        else:
            fails = _gate_failures(s252)
            verdict = "passes gates" if not fails else "fails gates"
        rows.append({
            "pair": pair.pair_id, "group": pair.group, "tier": pair.tier,
            "ticker_a": pair.ticker_a, "ticker_b": pair.ticker_b,
            "why_matched": pair.why_matched, "break_risk": pair.break_risk,
            "source_title": pair.source_title, "source_url": pair.source_url,
            "verdict": verdict, "gate_failures": "; ".join(fails),
            "correlation_252d": s252["correlation"],
            "half_life_252d": s252["half_life_days"],
            "beta_252d": s252["beta"], "z_now": s252["z_now"],
            "variance_ratio_5d": s252["variance_ratio_5d"],
            "correlation_756d": s756["correlation"],
            "half_life_756d": s756["half_life_days"],
        })
    frame = pd.DataFrame(rows)
    if len(frame):
        tier_rank = {t: i for i, t in enumerate(TIERS)}
        frame = frame.sort_values(
            ["tier", "correlation_252d"],
            key=lambda s: s.map(tier_rank) if s.name == "tier" else s,
            ascending=[True, False]).reset_index(drop=True)
    return frame


def render_published_pairs_section(config_dir: Path, data_dir: Path,
                                   *, demo: bool = False) -> None:
    """Skeptic-check section for the Find new pairs page.

    Lists every published pair with its source and validation verdict.
    Watchlist-tier pairs are already tracked on the main page; the rest
    can be promoted from here with one click (user's choice, not the
    app's -- validation informs, it does not eliminate or promote).
    """
    import streamlit as st

    from dipbuyer.data.cache import PriceCache
    from dipbuyer.watchlist import add_to_watchlist, demote, load_watchlist, promote

    pairs = load_published_pairs(config_dir / "published-pairs.csv")
    if not pairs:
        return
    st.subheader("Published pairs — skeptic check")
    st.write(
        f"{len(pairs)} matched pairs from published research / competitor "
        "sources (not found by this app). The app validates each one; "
        "failing a gate labels it, it does not remove it. "
        "Definitely-good pairs are already on the Watchlist.")
    tickers = sorted({p.ticker_a for p in pairs} | {p.ticker_b for p in pairs})
    prices = pd.DataFrame() if demo else PriceCache(data_dir / "cache").load(tickers)
    close = prices.pivot_table(index="date", columns="ticker",
                               values="adj_close") if len(prices) else prices
    frame = validate_published_pairs(pairs, close)
    watched = {e.key for e in load_watchlist(config_dir / "watchlist.csv")
               if getattr(e, "status", "tracked") == "tracked"}
    labels = {"watchlist": "On Watchlist", "skeptic": "Skeptic check",
              "speculative": "Speculative"}
    for _, row in frame.iterrows():
        key = frozenset((row["ticker_a"], row["ticker_b"]))
        if pd.notna(row["correlation_252d"]):
            hl = row["half_life_252d"]
            stats = (f"move together {row['correlation_252d']:.2f}, "
                     + ("no snap-back" if math.isinf(hl)
                        else f"snaps back in ~{hl:.0f} days")
                     + f", z {row['z_now']:+.1f} — {row['verdict']}"
                     + (f" ({row['gate_failures']})"
                        if row["gate_failures"] else ""))
        else:
            stats = "no cached prices yet — download data to validate"
        left, right = st.columns([4, 1])
        left.write(
            f"**{row['pair']}** ({row['group']}, {labels[row['tier']]}) — "
            f"{row['why_matched']}. {stats}. "
            f"Break risk: {row['break_risk']}. "
            f"Source: [{row['source_title']}]({row['source_url']})")
        if key in watched:
            right.write("✓ On main tracker")
            if right.button("Remove",
                            key=f"remove_pub_{row['ticker_a']}_{row['ticker_b']}",
                            disabled=demo):
                demote(config_dir / "watchlist.csv", row["pair"])
                st.toast(f"{row['pair']} moved back to Explore.")
                st.rerun()
        elif right.button("＋ Track on main page",
                          key=f"add_pub_{row['ticker_a']}_{row['ticker_b']}",
                          disabled=demo):
            existing = {e.key for e in
                        load_watchlist(config_dir / "watchlist.csv")}
            if key in existing:
                entry = promote(config_dir / "watchlist.csv", row["pair"])
            else:
                entry, _added = add_to_watchlist(
                    config_dir / "watchlist.csv", group=row["group"],
                    ticker_a=row["ticker_a"], ticker_b=row["ticker_b"],
                    source="published-research", status="tracked",
                    note=f"published pair ({row['tier']}): "
                         f"{row['source_title']}")
            st.toast(f"{entry.pair_id} now tracked on the main page.")
            st.rerun()

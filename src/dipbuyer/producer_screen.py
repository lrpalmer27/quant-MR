"""Quality-producer universe screen (Phase 3).

"Producer" = a business that makes/sells something people repeatedly buy,
with pricing power and cash conversion (Coca-Cola, Walmart, P&G,
franchisors, waste routes, rails, card-network tolls). The candidate list
(``config/quality-producers.csv``, 77 names grouped by shared cash-flow
driver, not GICS sector) and the 0-100 scoring rubric are the
pre-registered design from 2026-12-23 (first run: 48 pass / 21 watch /
8 fail). Pass means "eligible for pair matching" — not cheap, not a buy.

Data discipline, same as Phase 2:

- Fundamentals come through the point-in-time provider: a record is only
  visible on/after its ``as_of`` date. ``lag_days`` can push visibility
  further back (e.g. 45 days to mimic filing availability when a record's
  ``as_of`` is a quarter-end rather than a usable-from date).
- Unknown stays unknown. A missing component scores 0 for that component
  (the v1 rubric, kept exactly) and is named in ``unknown_components``;
  if both FCF yield and ROE are unknown the verdict is ``unknown``, never
  a guessed pass/watch/fail.
- Statement-based ROIC and 3-5y FCF consistency are **not** implemented:
  the Phase 2 provider carries current-snapshot ``Ticker.info`` fields
  only, no financial statements, so ROIC/FCF-history would be fabricated
  from insufficient inputs. The v1 rubric stands until a statement
  provider exists. This is stated in the README limitations too.

Screen snapshots are stored immutably (see ``storage.save_screen_snapshot``)
with as-of date and config hash, so score migration (pass -> watch) can
become a deterioration signal instead of rewritten history.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from dipbuyer.data.provider import FundamentalsRecord

# Groups where leverage is structural; judge on coverage, not debt/EBITDA.
LEVERAGE_EXCEPTION_GROUPS = {
    "Fast food franchisors", "Pipelines", "Utilities",
    "Canadian banks", "P&C insurance", "Payments tolls",
}

PASS_SCORE = 65
WATCH_SCORE = 50

# The rubric, as data, so the config hash covers the exact scoring rules.
RUBRIC = {
    "fcf_yield_30": [[5.0, 30], [3.5, 24], [2.0, 15], [0.0, 7]],
    "roe_15": [[20.0, 15], [12.0, 11], [6.0, 6]],
    "operating_margin_15": [[20.0, 15], [12.0, 11], [6.0, 7], [0.0, 3]],
    "net_debt_ebitda_20": [[1.5, 20], [2.5, 15], [3.5, 8]],
    "leverage_exception_points": 12,
    "dividend_10": {"payout_le_70": 10, "payout_le_90": 6, "payout_other": 3,
                    "no_dividend": 5},
    "revenue_growth_10": {"2_to_15": 10, "0_to_2": 6, "over_15": 6, "negative": 0},
    "pass_score": PASS_SCORE,
    "watch_score": WATCH_SCORE,
    "version": "v1-2026-12-23",
}


@dataclass(frozen=True)
class ScreenResult:
    ticker: str
    group: str
    score: int
    verdict: str  # pass | watch | fail | unknown
    reasons: str
    unknown_components: str
    metrics: dict[str, float | None]
    as_of: date
    fundamentals_as_of: date | None


def load_candidates(path: str | Path) -> dict[str, str]:
    """ticker -> value grouping, from config/quality-producers.csv."""
    df = pd.read_csv(path, dtype=str).fillna("")
    return {str(r.ticker).strip(): str(r.group).strip()
            for r in df.itertuples() if str(r.ticker).strip()}


def screen_config_hash(candidates: dict[str, str]) -> str:
    payload = json.dumps({"rubric": RUBRIC, "candidates": candidates},
                         sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _band(value: float, bands: list[list[float]]) -> int:
    for threshold, points in bands:
        if value >= threshold:
            return int(points)
    return 0


def score_record(
    record: FundamentalsRecord | None, group: str, *, ticker: str, as_of: date
) -> ScreenResult:
    """Score one ticker from one point-in-time record (v1 rubric, exact).

    Percentages in reasons; fractions in the record. Missing fields score
    0 for their component and are listed as unknown — never filled.
    """
    reasons: list[str] = []
    unknown: list[str] = []
    m: dict[str, float | None] = {
        "fcf_yield_pct": None, "net_debt_ebitda": None, "roe_pct": None,
        "operating_margin_pct": None, "gross_margin_pct": None,
        "dividend_yield_pct": None, "payout_ratio_pct": None,
        "revenue_growth_pct": None, "ev_ebitda": None,
    }
    if record is not None:
        if record.free_cash_flow is not None and record.market_cap:
            m["fcf_yield_pct"] = record.free_cash_flow / record.market_cap * 100
        if record.total_debt is not None and record.ebitda:
            m["net_debt_ebitda"] = (
                (record.total_debt - (record.total_cash or 0.0)) / record.ebitda
            )
        if record.roe is not None:
            m["roe_pct"] = record.roe * 100
        if record.operating_margin is not None:
            m["operating_margin_pct"] = record.operating_margin * 100
        if record.gross_margin is not None:
            m["gross_margin_pct"] = record.gross_margin * 100
        if record.dividend_yield is not None:
            m["dividend_yield_pct"] = record.dividend_yield * 100
        if record.payout_ratio is not None:
            m["payout_ratio_pct"] = record.payout_ratio * 100
        if record.revenue_growth is not None:
            m["revenue_growth_pct"] = record.revenue_growth * 100
        m["ev_ebitda"] = record.ev_ebitda

    pts = 0
    fy = m["fcf_yield_pct"]
    if fy is None:
        reasons.append("FCF yield unknown")
        unknown.append("fcf_yield")
    elif fy > 0:
        pts += _band(fy, RUBRIC["fcf_yield_30"])
        label = ("strong" if fy >= 5 else "ok" if fy >= 3.5
                 else "thin (quality premium?)" if fy >= 2 else "expensive")
        reasons.append(f"FCF yield {fy:.1f}% {label}")
    else:
        reasons.append("FCF negative")

    roe, om = m["roe_pct"], m["operating_margin_pct"]
    if roe is not None:
        pts += _band(roe, RUBRIC["roe_15"])
        reasons.append(f"ROE {roe:.0f}%")
    else:
        reasons.append("ROE unknown")
        unknown.append("roe")
    if om is not None:
        pts += _band(om, RUBRIC["operating_margin_15"]) if om > 0 else 0
        reasons.append(f"operating margin {om:.0f}%")
    else:
        reasons.append("operating margin unknown")
        unknown.append("operating_margin")

    nd = m["net_debt_ebitda"]
    if group in LEVERAGE_EXCEPTION_GROUPS:
        pts += RUBRIC["leverage_exception_points"]
        reasons.append("leverage structural for group; check coverage manually")
    elif nd is None:
        reasons.append("net debt/EBITDA unknown")
        unknown.append("net_debt_ebitda")
    else:
        # Lower is better: first band whose ceiling the value fits under.
        pts += 20 if nd <= 1.5 else 15 if nd <= 2.5 else 8 if nd <= 3.5 else 0
        suffix = " elevated" if 2.5 < nd <= 3.5 else " high" if nd > 3.5 else ""
        reasons.append(f"net debt/EBITDA {nd:.1f}x{suffix}")

    dy, pr = m["dividend_yield_pct"], m["payout_ratio_pct"]
    if dy and dy > 0:
        if pr is not None and pr <= 70:
            pts += 10
            reasons.append(f"dividend {dy:.1f}% payout {pr:.0f}%")
        elif pr is not None and pr <= 90:
            pts += 6
            reasons.append(f"dividend {dy:.1f}% payout {pr:.0f}% stretched")
        else:
            pts += 3
            reasons.append(f"dividend {dy:.1f}% payout "
                           f"{'unknown' if pr is None else f'{pr:.0f}%'} check cover")
            if pr is None:
                unknown.append("payout_ratio")
    elif dy is None:
        # No dividend data at all is unknown, not "no dividend".
        pts += 5
        reasons.append("dividend unknown (partial credit, verify)")
        unknown.append("dividend_yield")
    else:
        pts += 5
        reasons.append("no dividend (buyback/growth case must carry it)")

    rg = m["revenue_growth_pct"]
    if rg is None:
        reasons.append("revenue growth unknown")
        unknown.append("revenue_growth")
    elif 2 <= rg <= 15:
        pts += 10
        reasons.append(f"revenue growth {rg:.0f}%")
    elif 0 <= rg < 2:
        pts += 6
        reasons.append(f"revenue growth {rg:.0f}% slow")
    elif rg > 15:
        pts += 6
        reasons.append(f"revenue growth {rg:.0f}% fast (check price paid)")
    else:
        reasons.append(f"revenue shrinking {rg:.0f}%")

    if fy is None and roe is None:
        verdict = "unknown"
    elif pts >= PASS_SCORE:
        verdict = "pass"
    elif pts >= WATCH_SCORE:
        verdict = "watch"
    else:
        verdict = "fail"
    return ScreenResult(
        ticker=ticker, group=group, score=int(pts), verdict=verdict,
        reasons="; ".join(reasons), unknown_components=", ".join(unknown),
        metrics=m, as_of=as_of,
        fundamentals_as_of=record.as_of if record is not None else None,
    )


def run_screen(
    candidates: dict[str, str],
    fundamentals_provider,
    *,
    as_of: date,
    lag_days: int = 0,
) -> pd.DataFrame:
    """Score every candidate as of a date. Point-in-time via the provider.

    ``lag_days`` queries the provider as of ``as_of - lag_days`` so a
    record dated quarter-end only becomes visible after a filing lag.
    """
    visible_from = as_of - timedelta(days=lag_days)
    rows = []
    for ticker, group in candidates.items():
        record = fundamentals_provider.get_fundamentals(ticker, visible_from)
        result = score_record(record, group, ticker=ticker, as_of=as_of)
        row = {
            "ticker": ticker, "group": group, "score": result.score,
            "verdict": result.verdict,
            **{k: (round(v, 2) if isinstance(v, float) else v)
               for k, v in result.metrics.items()},
            "reasons": result.reasons,
            "unknown_components": result.unknown_components,
            "as_of": as_of.isoformat(),
            "fundamentals_as_of": (
                result.fundamentals_as_of.isoformat()
                if result.fundamentals_as_of else ""
            ),
        }
        rows.append(row)
    frame = pd.DataFrame(rows)
    if len(frame):
        frame = frame.sort_values(
            ["score", "ticker"], ascending=[False, True]
        ).reset_index(drop=True)
    return frame

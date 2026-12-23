"""Fundamentals quality assessment: pass / fail / unknown, plus a score.

The quality filter is a falling-knife guardrail, not a stock picker. It
asks four plain questions of the latest point-in-time fundamentals:

- Is the business profitable? (profit margin, return on equity)
- Is it drowning in debt? (debt/equity)
- Does it generate cash? (free cash flow > 0)

Rules for honesty:

- A check only applies when that field is known. Missing data never
  fails a stock by itself.
- Too few known checks (``quality_min_known_checks``) => status
  ``"unknown"``. Variant G (``require_quality``) treats unknown as not
  buyable — we do not guess — but the scan output says "unknown", not
  "bad", so a human can tell the difference.
- Thresholds live in ``StrategyConfig`` / variants.yaml, not here.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from dipbuyer.config import StrategyConfig
from dipbuyer.data.provider import FundamentalsRecord


@dataclass(frozen=True)
class QualityAssessment:
    status: str  # "pass" | "fail" | "unknown"
    score: float | None  # 0..1 for ranking, None when nothing is known
    reasons: list[str] = field(default_factory=list)
    known_checks: int = 0


def _clip01(value: float, low: float, high: float) -> float:
    if high == low:
        return 0.5
    return max(0.0, min(1.0, (value - low) / (high - low)))


def quality_score_from_record(record: FundamentalsRecord | None) -> float | None:
    """0..1 ranking score from whatever fields are known; None if none are.

    Components are clipped to sensible ranges so one extreme ratio
    (e.g. ROE of 300% from buyback-shrunk equity) cannot dominate.
    """
    if record is None:
        return None
    parts: list[float] = []
    if record.roe is not None:
        parts.append(_clip01(record.roe, -0.10, 0.30))
    if record.roa is not None:
        parts.append(_clip01(record.roa, -0.05, 0.15))
    if record.profit_margin is not None:
        parts.append(_clip01(record.profit_margin, -0.10, 0.30))
    if record.debt_to_equity is not None:
        parts.append(1.0 - _clip01(record.debt_to_equity, 0.0, 3.0))
    if record.free_cash_flow is not None:
        parts.append(1.0 if record.free_cash_flow > 0 else 0.0)
    if record.revenue_growth is not None:
        parts.append(_clip01(record.revenue_growth, -0.20, 0.30))
    if not parts:
        return None
    return sum(parts) / len(parts)


def assess_quality(
    record: FundamentalsRecord | None, config: StrategyConfig
) -> QualityAssessment:
    """Apply the configured veto thresholds to one fundamentals record."""
    if record is None:
        return QualityAssessment(
            status="unknown", score=None,
            reasons=["no point-in-time fundamentals on/before decision date"],
            known_checks=0,
        )

    failures: list[str] = []
    known = 0

    if record.profit_margin is not None:
        known += 1
        if record.profit_margin < config.quality_min_profit_margin:
            failures.append(
                f"profit margin {record.profit_margin:.1%} below "
                f"{config.quality_min_profit_margin:.0%} floor"
            )
    if record.roe is not None:
        known += 1
        if record.roe < config.quality_min_roe:
            failures.append(
                f"ROE {record.roe:.1%} below {config.quality_min_roe:.0%} floor"
            )
    if record.debt_to_equity is not None:
        known += 1
        if record.debt_to_equity > config.quality_max_debt_to_equity:
            failures.append(
                f"debt/equity {record.debt_to_equity:.2f} above "
                f"{config.quality_max_debt_to_equity:.1f} cap"
            )
    if record.free_cash_flow is not None:
        known += 1
        if config.quality_require_positive_fcf and record.free_cash_flow <= 0:
            failures.append("free cash flow not positive")

    score = quality_score_from_record(record)
    if known < config.quality_min_known_checks:
        return QualityAssessment(
            status="unknown", score=score,
            reasons=[f"only {known} quality check(s) known, need "
                     f"{config.quality_min_known_checks}"],
            known_checks=known,
        )
    if failures:
        return QualityAssessment(
            status="fail", score=score, reasons=failures, known_checks=known
        )
    return QualityAssessment(
        status="pass", score=score,
        reasons=[f"quality pass ({known} checks, fundamentals as of "
                 f"{record.as_of.isoformat()})"],
        known_checks=known,
    )

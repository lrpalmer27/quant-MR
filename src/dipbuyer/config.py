"""Typed strategy configuration, loaded from YAML variant definitions.

A *variant* is one complete set of strategy rules (entry, exit, sizing,
costs). Variants live in ``config/variants.yaml`` so friends can each own
one and compare them honestly. Every backtest/scan records the config and
its hash, so a result can always be traced back to the exact rules used.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import yaml

EXIT_MODES = ("sma5", "rsi", "fixed")
DISASTER_STOP_MODES = ("pct", "atr", "none")


@dataclass(frozen=True)
class StrategyConfig:
    """All knobs for one Dip Buyer variant. Defaults = variant C (v1)."""

    name: str = "C"
    description: str = "Default v1: RSI(2) + z-score + momentum filter + disaster stop."

    # Entry trigger
    rsi_period: int = 2
    rsi_entry: float = 10.0  # buy when RSI(period) closes below this
    require_zscore: bool = True
    zscore_entry: float = -1.5  # buy when z vs 20-day mean is below this
    require_momentum: bool = True  # positive 6-1 month momentum
    use_boosters_in_rank: bool = False  # IBS / volume / streak affect ranking

    # Universe filters
    min_price: float = 10.0
    # None -> use the universe default (US$20M US, C$5M TSX).
    min_dollar_volume: float | None = None
    require_quality: bool = False  # variant G: fundamentals quality filter
    earnings_veto: bool = False  # variant H: earnings calendar veto
    earnings_veto_days: int = 5  # veto entries with earnings within N calendar days
    earnings_exit_within_days: int = 1  # exit open positions this close to earnings

    # Quality veto thresholds (see dipbuyer.quality). A check only applies
    # when that field is known; unknown fields never fail a stock by
    # themselves, but too few known checks => quality "unknown".
    quality_min_profit_margin: float = 0.0  # profit margin must be >= this
    quality_min_roe: float = 0.0  # return on equity must be >= this
    quality_max_debt_to_equity: float = 3.0  # debt/equity ratio must be <= this
    quality_require_positive_fcf: bool = True  # free cash flow must be > 0
    quality_min_known_checks: int = 2  # fewer known checks than this => unknown

    # Portfolio
    max_positions: int = 10
    sector_cap: float = 0.30  # max fraction of positions in one sector
    max_position_weight: float = 0.15
    regime_scaling: bool = True  # halve exposure when benchmark < 200-day SMA
    regime_exposure: float = 0.5

    # Exits
    exit_mode: str = "sma5"  # sma5 | rsi | fixed
    rsi_exit: float = 70.0
    time_stop_days: int = 5  # hard max 10, enforced in __post_init__
    disaster_stop_mode: str = "pct"  # pct | atr | none
    disaster_stop_pct: float = 0.08
    disaster_atr_mult: float = 2.5

    # Costs / simulation
    entry_delay_days: int = 0  # extra trading days before a queued buy fills
    initial_cash: float = 100_000.0
    commission_bps: float = 0.0  # per side, basis points of notional
    slippage_bps: float = 5.0  # per side, basis points vs the open

    def __post_init__(self) -> None:
        if self.exit_mode not in EXIT_MODES:
            raise ValueError(f"exit_mode must be one of {EXIT_MODES}, got {self.exit_mode!r}")
        if self.disaster_stop_mode not in DISASTER_STOP_MODES:
            raise ValueError(
                f"disaster_stop_mode must be one of {DISASTER_STOP_MODES}, "
                f"got {self.disaster_stop_mode!r}"
            )
        if not 1 <= self.time_stop_days <= 10:
            raise ValueError("time_stop_days must be between 1 and 10 (short holds only)")
        if self.max_positions < 1:
            raise ValueError("max_positions must be >= 1")
        if not 0 < self.sector_cap <= 1:
            raise ValueError("sector_cap must be in (0, 1]")
        if not 0 < self.max_position_weight <= 1:
            raise ValueError("max_position_weight must be in (0, 1]")
        if self.earnings_veto_days < 0 or self.earnings_exit_within_days < 0:
            raise ValueError("earnings veto/exit windows must be >= 0 days")
        if self.quality_min_known_checks < 1:
            raise ValueError("quality_min_known_checks must be >= 1")
        if self.entry_delay_days < 0:
            raise ValueError("entry_delay_days must be >= 0")
        if self.quality_max_debt_to_equity < 0:
            raise ValueError("quality_max_debt_to_equity must be >= 0")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def config_hash(self) -> str:
        """Stable short hash of the full rule set, for run provenance."""
        payload = json.dumps(self.to_dict(), sort_keys=True, default=str)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _config_from_mapping(name: str, mapping: dict[str, Any]) -> StrategyConfig:
    known = {f.name for f in fields(StrategyConfig)}
    unknown = set(mapping) - known
    if unknown:
        raise ValueError(f"Variant {name!r} has unknown config keys: {sorted(unknown)}")
    return StrategyConfig(name=name, **mapping)


def load_variants(path: str | Path) -> dict[str, StrategyConfig]:
    """Load all variants from a YAML file with a top-level ``variants:`` map."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Variants file not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    variants_raw = raw.get("variants")
    if not isinstance(variants_raw, dict) or not variants_raw:
        raise ValueError(f"{path} must contain a non-empty 'variants:' mapping")
    return {
        str(name): _config_from_mapping(str(name), dict(mapping or {}))
        for name, mapping in variants_raw.items()
    }


def get_variant(path: str | Path, name: str) -> StrategyConfig:
    variants = load_variants(path)
    if name not in variants:
        raise KeyError(f"Unknown variant {name!r}. Available: {sorted(variants)}")
    return variants[name]


def default_config_dir() -> Path:
    """Find the repo ``config/`` directory from the cwd or the package location."""
    cwd_config = Path.cwd() / "config"
    if (cwd_config / "variants.yaml").exists():
        return cwd_config
    # src/dipbuyer/config.py -> repo root is three levels up in an editable install.
    repo_config = Path(__file__).resolve().parents[2] / "config"
    if (repo_config / "variants.yaml").exists():
        return repo_config
    return cwd_config

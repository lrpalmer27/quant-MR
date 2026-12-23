"""Versioned, effective-dated trade-cost model.

Costs are data, not code: edit ``config/costs.yaml`` when a broker,
spread, borrow rate, or FX charge changes.  A backtest asks this module
for the schedule entry effective on each trade date, so one run can span
a cost change without any code change.  Every result records the model
version and hash.

The shipped defaults reproduce the pre-registered Phase 3 primary
scenario exactly: 5 bps spread/slippage per leg per side and
50 bps/year borrow, with no commission or FX charge.  Other values are
sensitivity/exploratory unless Logan deliberately adopts a new schedule.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, replace
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from dipbuyer.metrics import sharpe_ratio

COST_FIELDS = (
    "commission_per_trade",
    "commission_per_share",
    "commission_bps",
    "spread_slippage_bps_per_leg_side",
    "borrow_bps_per_year",
    "fx_bps",
)


@dataclass(frozen=True)
class CostScheduleEntry:
    effective_from: date = date(2010, 1, 1)
    label: str = "pre-registered primary"
    commission_per_trade: float = 0.0
    commission_per_share: float = 0.0
    commission_bps: float = 0.0
    spread_slippage_bps_per_leg_side: float = 5.0
    borrow_bps_per_year: float = 50.0
    fx_bps: float = 0.0

    def __post_init__(self) -> None:
        for field_name in COST_FIELDS:
            value = float(getattr(self, field_name))
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{field_name} must be finite and >= 0")

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["effective_from"] = self.effective_from.isoformat()
        return out

    def trade_cost(
        self,
        notional: float,
        *,
        shares: float = 0.0,
        fx_applies: bool = False,
    ) -> float:
        """All-in cost for one leg on one side.

        ``notional`` and ``shares`` are absolute values.  Spread/slippage
        is charged on notional, as in the original engines; commission can
        be fixed, per-share, bps of notional, or any combination.
        """
        notional = abs(float(notional))
        shares = abs(float(shares))
        bps = (
            self.commission_bps
            + self.spread_slippage_bps_per_leg_side
            + (self.fx_bps if fx_applies else 0.0)
        )
        return (
            self.commission_per_trade
            + self.commission_per_share * shares
            + notional * bps / 10_000.0
        )

    def spread_slippage_cost(self, notional: float) -> float:
        return abs(float(notional)) * (
            self.spread_slippage_bps_per_leg_side / 10_000.0
        )

    def borrow_cost(self, marked_short_notional: float, *, days: float = 1.0) -> float:
        return (
            abs(float(marked_short_notional))
            * self.borrow_bps_per_year
            / 10_000.0
            / 252.0
            * float(days)
        )


@dataclass(frozen=True)
class CostLookup:
    entry: CostScheduleEntry
    fallback: str  # "effective", "before_first", or "session_override"


@dataclass(frozen=True)
class CostModel:
    version: str = "1.0.0"
    currency: str = "USD"
    schedule: tuple[CostScheduleEntry, ...] = (CostScheduleEntry(),)
    source: str = "built-in defaults"

    def __post_init__(self) -> None:
        if not self.schedule:
            raise ValueError("Cost model needs at least one schedule entry")
        dates = [entry.effective_from for entry in self.schedule]
        if dates != sorted(dates):
            raise ValueError("Cost schedule must be sorted by effective_from")
        if len(set(dates)) != len(dates):
            raise ValueError("Cost schedule effective_from dates must be unique")

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "currency": self.currency,
            "schedule": [entry.to_dict() for entry in self.schedule],
        }

    def config_hash(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, default=str)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    @property
    def label(self) -> str:
        return f"costs v{self.version} ({self.config_hash()})"

    def for_date(self, on: date | pd.Timestamp | str) -> CostLookup:
        """Entry effective on ``on``.

        Dates before the first entry use that earliest entry and are
        labelled ``before_first``.  Dates after the last entry use the
        latest entry, which remains effective until superseded.
        """
        day = pd.Timestamp(on).date()
        chosen = self.schedule[0]
        if day < chosen.effective_from:
            return CostLookup(chosen, "before_first")
        for entry in self.schedule:
            if entry.effective_from <= day:
                chosen = entry
            else:
                break
        return CostLookup(chosen, "effective")

    def current(self, on: date | None = None) -> CostScheduleEntry:
        return self.for_date(on or date.today()).entry

    def with_session_override(
        self, *, effective_from: date | None = None, **changes: float
    ) -> CostModel:
        """One-entry session-only model; never writes the config file."""
        unknown = set(changes) - set(COST_FIELDS)
        if unknown:
            raise ValueError(f"Unknown cost fields: {sorted(unknown)}")
        base = self.current(effective_from)
        entry = replace(
            base,
            effective_from=date(1900, 1, 1),
            label="session override (not saved)",
            **{key: float(value) for key, value in changes.items()},
        )
        return CostModel(
            version=f"{self.version}-session",
            currency=self.currency,
            schedule=(entry,),
            source="session override (not saved)",
        )

    def stressed(
        self,
        *,
        spread_slippage_bps_per_leg_side: float = 10.0,
        borrow_bps_per_year: float = 200.0,
    ) -> CostModel:
        """Pre-registered stress values on the current schedule shape."""
        entries = tuple(
            replace(
                entry,
                label=f"{entry.label} — stress",
                spread_slippage_bps_per_leg_side=spread_slippage_bps_per_leg_side,
                borrow_bps_per_year=borrow_bps_per_year,
            )
            for entry in self.schedule
        )
        return CostModel(
            version=f"{self.version}-stress",
            currency=self.currency,
            schedule=entries,
            source="stress sensitivity",
        )


def default_cost_model() -> CostModel:
    return CostModel()


def _parse_entry(raw: dict[str, Any]) -> CostScheduleEntry:
    effective = raw.get("effective_from", "2010-01-01")
    if isinstance(effective, date):
        effective_date = effective
    else:
        effective_date = date.fromisoformat(str(effective)[:10])
    values = {
        field_name: float(raw.get(field_name, getattr(CostScheduleEntry(), field_name)))
        for field_name in COST_FIELDS
    }
    return CostScheduleEntry(
        effective_from=effective_date,
        label=str(raw.get("label", "")),
        **values,
    )


def load_cost_model(path: str | Path | None = None) -> CostModel:
    """Load ``config/costs.yaml``; missing file means shipped defaults."""
    if path is None:
        from dipbuyer.config import default_config_dir

        path = default_config_dir() / "costs.yaml"
    path = Path(path)
    if not path.exists():
        return default_cost_model()
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    schedule_raw = raw.get("schedule") or []
    if not schedule_raw:
        raise ValueError(f"{path} must contain a non-empty schedule")
    entries = tuple(sorted((_parse_entry(item) for item in schedule_raw),
                             key=lambda entry: entry.effective_from))
    return CostModel(
        version=str(raw.get("version", "1.0.0")),
        currency=str(raw.get("currency", "USD")),
        schedule=entries,
        source=str(path),
    )


def save_cost_model(model: CostModel, path: str | Path) -> None:
    """Persist a model.  Only CLI/config editing should call this."""
    path = Path(path)
    header = (
        "# Mean Reversion Buyer trade-cost model.\n"
        "# Add a new schedule entry when costs change; do not rewrite old\n"
        "# entries if old backtests must stay reproducible.\n"
    )
    path.write_text(
        header + yaml.safe_dump(model.to_dict(), sort_keys=False),
        encoding="utf-8",
    )


def update_cost_model(
    path: str | Path,
    changes: dict[str, float],
    *,
    effective_from: date,
    version: str | None = None,
    label: str = "updated costs",
) -> CostModel:
    """Append/replace one effective-dated entry and save the config."""
    unknown = set(changes) - set(COST_FIELDS)
    if unknown:
        raise ValueError(f"Unknown cost fields: {sorted(unknown)}")
    model = load_cost_model(path)
    base = model.for_date(effective_from).entry
    entry = replace(
        base,
        effective_from=effective_from,
        label=label,
        **{key: float(value) for key, value in changes.items()},
    )
    entries = [item for item in model.schedule
               if item.effective_from != effective_from]
    entries.append(entry)
    entries.sort(key=lambda item: item.effective_from)
    updated = CostModel(
        version=version or _bump_version(model.version),
        currency=model.currency,
        schedule=tuple(entries),
        source=str(path),
    )
    save_cost_model(updated, path)
    return updated


def _bump_version(version: str) -> str:
    parts = version.split(".")
    if len(parts) == 3 and all(part.isdigit() for part in parts):
        return f"{parts[0]}.{parts[1]}.{int(parts[2]) + 1}"
    return f"{version}.1"


def cost_drag_summary(
    trades: pd.DataFrame,
    equity: pd.DataFrame,
    *,
    initial_cash: float,
    cost_column: str = "costs_paid",
    borrow_column: str = "borrow_paid",
) -> dict[str, float]:
    """Quantify what trading friction consumed.

    Gross P&L is net P&L plus recorded trading costs and borrow.  Gross
    expectancy uses each trade's recorded notional/cost basis.  Gross
    Sharpe uses ``equity_no_cost_approx`` when present, otherwise equity
    plus cumulative recorded costs; it is labelled approximate in reports
    because saved costs would themselves have compounded.
    """
    trading_costs = 0.0
    borrow_costs = 0.0
    gross_pnl = float("nan")
    gross_expectancy = float("nan")
    net_expectancy = float("nan")
    avg_cost = float("nan")
    if trades is not None and len(trades):
        if cost_column in trades:
            trading_costs = float(trades[cost_column].fillna(0).sum())
        if borrow_column in trades:
            borrow_costs = float(trades[borrow_column].fillna(0).sum())
        if "pnl" in trades:
            gross_pnl = float(trades["pnl"].fillna(0).sum()
                              + trading_costs + borrow_costs)
        if "return_pct" in trades:
            net_expectancy = float(trades["return_pct"].astype(float).mean())
            notional = None
            for candidate in ("long_notional", "cost_basis", "notional"):
                if candidate in trades:
                    notional = trades[candidate].astype(float)
                    break
            if notional is None and "shares" in trades and "entry_price" in trades:
                notional = trades["shares"].astype(float).abs() * trades[
                    "entry_price"].astype(float).abs()
            if notional is not None and "pnl" in trades:
                costs = (
                    trades[cost_column].fillna(0) if cost_column in trades else 0.0
                ) + (
                    trades[borrow_column].fillna(0)
                    if borrow_column in trades else 0.0
                )
                gross_returns = (trades["pnl"].astype(float) + costs) / notional
                gross_expectancy = float(gross_returns.replace(
                    [np.inf, -np.inf], np.nan).mean())
        avg_cost = (trading_costs + borrow_costs) / len(trades)

    total_costs = trading_costs + borrow_costs
    # Buy-and-hold / no-closed-trade runs record entry costs only in the
    # equity curve's cumulative-cost column.
    if equity is not None and len(equity) and "cumulative_costs" in equity:
        cumulative = float(equity["cumulative_costs"].fillna(0).max())
        if cumulative > total_costs:
            trading_costs += cumulative - total_costs
            total_costs = cumulative
    if not np.isfinite(gross_pnl) and equity is not None and len(equity) \
            and "equity" in equity:
        series = equity["equity"].astype(float)
        gross_pnl = float(series.iloc[-1] - series.iloc[0] + total_costs)
    avg_capital = float("nan")
    gross_sharpe = float("nan")
    net_sharpe = float("nan")
    if equity is not None and len(equity) and "equity" in equity:
        frame = equity.copy()
        if "date" in frame:
            frame = frame.sort_values("date").set_index("date")
        series = frame["equity"].astype(float)
        avg_capital = float(series.mean())
        net_sharpe = sharpe_ratio(series.pct_change())
        if "equity_no_cost_approx" in frame:
            gross_series = frame["equity_no_cost_approx"].astype(float)
        elif "cumulative_costs" in frame:
            gross_series = series + frame["cumulative_costs"].astype(float)
        else:
            gross_series = series
        gross_sharpe = sharpe_ratio(gross_series.pct_change())

    return {
        "total_costs": float(total_costs),
        "trading_costs": float(trading_costs),
        "borrow_costs": float(borrow_costs),
        "costs_bps_of_initial_capital": (
            total_costs / initial_cash * 10_000.0 if initial_cash else float("nan")
        ),
        "costs_bps_of_avg_capital": (
            total_costs / avg_capital * 10_000.0
            if np.isfinite(avg_capital) and avg_capital else float("nan")
        ),
        "avg_cost_per_trade": float(avg_cost),
        "gross_pnl_before_costs": float(gross_pnl),
        "pct_gross_profit_consumed": (
            total_costs / gross_pnl
            if np.isfinite(gross_pnl) and gross_pnl > 0 else float("nan")
        ),
        "gross_expectancy_per_trade": float(gross_expectancy),
        "net_expectancy_per_trade": float(net_expectancy),
        "gross_sharpe_approx": float(gross_sharpe),
        "net_sharpe": float(net_sharpe),
    }

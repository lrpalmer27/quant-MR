"""Trade ticket math: volume, purchase cost, break-even, scenarios.

Pure functions, hand-checkable.  Answers, for one opportunity:
"BUY 142 shares of KO @ ~$63.10 = $8,960 + $6.20 costs.  Needs
+0.14% to break even; full convergence ≈ +$412 net (+4.6%)."

Costs are round-trip unless labelled entry-only: commission (fixed +
per-share + bps), spread/slippage bps per side, FX bps (CAD legs),
borrow bps/year x hold days (shorts).  A cost multiplier and a shares
override let the user see how much worse a deal gets with higher
purchase costs or lower volume (fixed commission bites small tickets).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TicketInputs:
    price: float
    capital: float = 100_000.0
    weight: float = 0.10  # fraction of capital (10% LO, 5%/leg neutral)
    shares_override: float | None = None
    side: str = "buy"  # buy | sell (short)
    spread_slippage_bps: float = 5.0  # per side
    commission_per_trade: float = 0.0
    commission_per_share: float = 0.0
    commission_bps: float = 0.0
    fx_bps: float = 0.0
    borrow_bps_per_year: float = 50.0  # shorts only
    hold_days: int = 10
    cost_multiplier: float = 1.0
    entry_offset_bps: float = 0.0  # limit vs last close, + = pay up
    avg_daily_volume: float | None = None  # shares/day, liquidity check


@dataclass(frozen=True)
class Ticket:
    shares: float
    whole_shares: int
    entry_price: float
    notional: float
    entry_cost: float
    exit_cost: float
    borrow_cost: float
    round_trip_cost: float
    cost_pct_of_position: float
    break_even_pct: float  # move needed, fraction
    break_even_per_share: float
    adv_pct: float | None  # shares as % of avg daily volume
    headline: str

    def scenario(self, relative_move: float) -> dict:
        """Net P&L if the leg moves `relative_move` in our favour."""
        gross = self.notional * relative_move
        net = gross - self.round_trip_cost
        return {"move_pct": relative_move, "gross": gross, "net": net,
                "net_pct": net / self.notional if self.notional else 0.0}

    def gain_needed(self, target_dollars: float) -> float:
        """Relative move (fraction) needed to net `target_dollars`."""
        if not self.notional:
            return float("inf")
        return (target_dollars + self.round_trip_cost) / self.notional


def _side_cost(notional: float, shares: float, inp: TicketInputs) -> float:
    bps = (inp.spread_slippage_bps + inp.commission_bps + inp.fx_bps)
    return (inp.commission_per_trade
            + inp.commission_per_share * shares
            + notional * bps / 10_000.0) * inp.cost_multiplier


def make_ticket(inp: TicketInputs, *, ticker: str = "",
                convergence_move: float | None = None) -> Ticket:
    entry_price = inp.price * (1 + inp.entry_offset_bps / 10_000.0)
    if inp.shares_override is not None:
        shares = float(inp.shares_override)
    else:
        shares = inp.capital * inp.weight / entry_price if entry_price else 0.0
    notional = shares * entry_price
    entry_cost = _side_cost(notional, shares, inp)
    exit_cost = _side_cost(notional, shares, inp)
    borrow_cost = (notional * inp.borrow_bps_per_year / 10_000.0
                   * inp.hold_days / 365.0 * inp.cost_multiplier
                   if inp.side == "sell" else 0.0)
    round_trip = entry_cost + exit_cost + borrow_cost
    break_even = round_trip / notional if notional else 0.0
    verb = "BUY" if inp.side == "buy" else "SELL (short)"
    headline = (
        f"{verb} {shares:,.0f} shares of {ticker} @ ~${entry_price:,.2f} "
        f"= ${notional:,.0f} + ${entry_cost:,.2f} entry costs. "
        f"Needs {break_even * 100:+.2f}% to break even "
        f"(round-trip costs ${round_trip:,.2f}).")
    ticket = Ticket(
        shares=shares, whole_shares=int(shares), entry_price=entry_price,
        notional=notional, entry_cost=entry_cost, exit_cost=exit_cost,
        borrow_cost=borrow_cost, round_trip_cost=round_trip,
        cost_pct_of_position=break_even,
        break_even_pct=break_even,
        break_even_per_share=round_trip / shares if shares else 0.0,
        adv_pct=(shares / inp.avg_daily_volume * 100.0
                 if inp.avg_daily_volume else None),
        headline=headline)
    if convergence_move is not None:
        s = ticket.scenario(convergence_move)
        headline += (f" Full convergence ≈ ${s['net']:+,.0f} net "
                     f"({s['net_pct'] * 100:+.1f}%).")
        ticket = Ticket(**{**ticket.__dict__, "headline": headline})
    return ticket


def convergence_move(z_now: float, z_exit: float, spread_std: float) -> float:
    """Relative move if z reverts from z_now to the exit band.

    spread_std is the trailing std of the log-ratio spread, so the
    log move to exit is (|z_now| - z_exit) * spread_std.
    """
    import math

    return math.expm1(max(0.0, abs(z_now) - z_exit) * spread_std)


def sensitivity(inp: TicketInputs, *, ticker: str = "",
                move: float = 0.02) -> list[dict]:
    """Net gain at a fixed favourable move vs worse costs / less volume.

    Rows: current, cost x2, cost x3, volume 1/2, volume 1/4 — each with
    net $, cost % of position, and how much worse than current.
    """
    from dataclasses import replace

    base_shares = make_ticket(inp, ticker=ticker).shares
    variants = [
        ("Current", inp),
        ("Costs x2", replace(inp, cost_multiplier=inp.cost_multiplier * 2)),
        ("Costs x3", replace(inp, cost_multiplier=inp.cost_multiplier * 3)),
        ("Volume 1/2", replace(inp, shares_override=base_shares / 2)),
        ("Volume 1/4", replace(inp, shares_override=base_shares / 4)),
    ]
    rows = []
    current_net = None
    for label, variant in variants:
        ticket = make_ticket(variant, ticker=ticker)
        net = ticket.scenario(move)["net"]
        if current_net is None:
            current_net = net
        rows.append({
            "scenario": label, "shares": ticket.shares,
            "notional": ticket.notional,
            "round_trip_cost": ticket.round_trip_cost,
            "cost_pct": ticket.cost_pct_of_position * 100,
            "net_at_move": net,
            "worse_than_current": net - current_net,
        })
    return rows

"""Trade ticket math, hand-checked."""

from dipbuyer.sizing import TicketInputs, convergence_move, make_ticket, sensitivity


def test_shares_notional_break_even_hand_checked():
    # $100k x 10% / $50 = 200 shares, $10,000 notional.
    # 5 bps/side spread => $5 entry + $5 exit = $10 round trip.
    t = make_ticket(TicketInputs(price=50.0, capital=100_000, weight=0.10,
                                 spread_slippage_bps=5.0), ticker="KO")
    assert t.shares == 200 and t.notional == 10_000
    assert t.entry_cost == 5.0 and t.round_trip_cost == 10.0
    assert abs(t.break_even_pct - 0.001) < 1e-12  # +0.10%
    assert abs(t.break_even_per_share - 0.05) < 1e-12
    assert "BUY 200 shares of KO" in t.headline
    s = t.scenario(0.02)
    assert s["gross"] == 200 and s["net"] == 190


def test_fixed_commission_punishes_low_volume():
    base = TicketInputs(price=50.0, capital=100_000, weight=0.10,
                        spread_slippage_bps=5.0, commission_per_trade=5.0)
    rows = {r["scenario"]: r for r in sensitivity(base, move=0.02)}
    # Round trip: 2x($5 commission + $5 spread) = $20 on $10k = 0.20%.
    assert rows["Current"]["round_trip_cost"] == 20.0
    # Quarter volume: 2x($5 + $1.25) = $12.50 on $2.5k = 0.50% — worse %.
    assert rows["Volume 1/4"]["cost_pct"] > rows["Current"]["cost_pct"]
    assert rows["Costs x3"]["round_trip_cost"] == 60.0
    assert rows["Costs x3"]["worse_than_current"] < 0


def test_short_borrow_and_gain_needed():
    t = make_ticket(TicketInputs(price=100.0, capital=100_000, weight=0.05,
                                 side="sell", spread_slippage_bps=5.0,
                                 borrow_bps_per_year=365.0, hold_days=10),
                    ticker="PEP")
    # Borrow: $5,000 x 3.65% x 10/365 = $5.00.
    assert abs(t.borrow_cost - 5.0) < 1e-9
    assert "SELL (short) 50 shares of PEP" in t.headline
    # Net $95 needs gross $95 + costs.
    assert abs(t.gain_needed(95.0) * t.notional
               - (95.0 + t.round_trip_cost)) < 1e-9


def test_convergence_move_and_liquidity():
    # z 2.5 -> exit 0.5, spread std 2% => log move 4% => ~4.08%.
    assert abs(convergence_move(2.5, 0.5, 0.02) - 0.0408) < 0.001
    t = make_ticket(TicketInputs(price=10.0, shares_override=2000,
                                 avg_daily_volume=100_000), ticker="X")
    assert t.adv_pct == 2.0  # >1% ADV warning territory

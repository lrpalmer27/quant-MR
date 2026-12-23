import numpy as np
import pandas as pd
import pytest

from dipbuyer.config import StrategyConfig, load_variants
from dipbuyer.portfolio import allocate_weights, regime_exposure, target_weights
from dipbuyer.scoring import ranked_candidates, score_snapshot, select_candidates
from dipbuyer.signals import compute_indicator_frame, snapshot_for_date
from dipbuyer.strategy import booster_count, entry_trigger, exit_reason, passes_filters

MIN_DV = 20_000_000.0


def _row(**overrides) -> pd.Series:
    base = {
        "ticker": "AAA", "sector": "Tech", "close": 100.0, "adj_close": 100.0,
        "sma5": 101.0, "sma200": 90.0, "above_sma200": True, "rsi": 4.0,
        "zscore20": -2.0, "momentum_6_1": 0.15, "avg_dollar_volume": 50_000_000.0,
        "ibs": 0.1, "volume_ratio": 2.0, "down_streak": 3, "atr14": 2.0,
        "atr_pct": 0.02, "ret5": -0.08, "realized_vol": 0.25, "dist_sma200": 0.11,
        "beta": 1.0,
    }
    base.update(overrides)
    return pd.Series(base)


def test_entry_trigger_variant_c_requires_rsi_and_zscore():
    cfg = StrategyConfig()  # variant C defaults
    assert entry_trigger(_row(), cfg)
    assert not entry_trigger(_row(rsi=25.0), cfg)
    assert not entry_trigger(_row(zscore20=-0.5), cfg)


def test_entry_trigger_variant_a_ignores_zscore():
    cfg = StrategyConfig(require_zscore=False, require_momentum=False)
    assert entry_trigger(_row(zscore20=0.5), cfg)


def test_passes_filters_rejects_downtrend_illiquid_and_negative_momentum():
    cfg = StrategyConfig()
    assert passes_filters(_row(), cfg, MIN_DV)[0]
    assert not passes_filters(_row(above_sma200=False), cfg, MIN_DV)[0]
    assert not passes_filters(_row(avg_dollar_volume=1_000_000.0), cfg, MIN_DV)[0]
    assert not passes_filters(_row(momentum_6_1=-0.05), cfg, MIN_DV)[0]
    assert not passes_filters(_row(close=5.0), cfg, MIN_DV)[0]


def test_booster_count():
    assert booster_count(_row()) == 3
    assert booster_count(_row(ibs=0.6, volume_ratio=1.0, down_streak=1)) == 0


def test_exit_close_above_sma5():
    cfg = StrategyConfig()
    row = _row(adj_close=102.0, sma5=101.0)
    assert exit_reason(row, cfg, entry_price=100.0, entry_atr=2.0, hold_days=2) \
        == "close_above_sma5"


def test_exit_time_stop():
    cfg = StrategyConfig()
    row = _row(adj_close=99.0, sma5=101.0)  # no bounce
    assert exit_reason(row, cfg, entry_price=100.0, entry_atr=2.0, hold_days=5) \
        == "time_stop"
    assert exit_reason(row, cfg, entry_price=100.0, entry_atr=2.0, hold_days=4) is None


def test_exit_disaster_stop_pct_and_atr_and_none():
    row = _row(close=91.0, adj_close=91.0, sma5=101.0)
    cfg_pct = StrategyConfig(disaster_stop_mode="pct", disaster_stop_pct=0.08)
    assert exit_reason(row, cfg_pct, entry_price=100.0, entry_atr=2.0, hold_days=1) \
        == "disaster_stop_pct"
    cfg_atr = StrategyConfig(disaster_stop_mode="atr", disaster_atr_mult=2.5)
    # 100 - 2.5*2 = 95; close 91 is through it.
    assert exit_reason(row, cfg_atr, entry_price=100.0, entry_atr=2.0, hold_days=1) \
        == "disaster_stop_atr"
    cfg_none = StrategyConfig(disaster_stop_mode="none")
    assert exit_reason(row, cfg_none, entry_price=100.0, entry_atr=2.0, hold_days=1) is None


def test_exit_rsi_and_fixed_modes():
    cfg_rsi = StrategyConfig(exit_mode="rsi", rsi_exit=70.0)
    assert exit_reason(_row(rsi=75.0), cfg_rsi, entry_price=100.0,
                       entry_atr=2.0, hold_days=1) == "rsi_recovered"
    cfg_fixed = StrategyConfig(exit_mode="fixed", time_stop_days=3)
    assert exit_reason(_row(), cfg_fixed, entry_price=100.0,
                       entry_atr=2.0, hold_days=3) == "fixed_hold_complete"


def _snapshot_frame() -> pd.DataFrame:
    rows = []
    for i in range(10):
        rows.append({
            "ticker": f"T{i}", "sector": "Tech" if i < 8 else "Energy",
            "close": 100.0, "adj_close": 100.0, "sma5": 101.0, "sma200": 90.0,
            "above_sma200": True, "rsi": 1.0 + 0.5 * i, "zscore20": -2.5 + 0.05 * i,
            "momentum_6_1": 0.2, "avg_dollar_volume": 50_000_000.0,
            "ibs": 0.1, "volume_ratio": 2.0, "down_streak": 3, "atr14": 2.0,
            "atr_pct": 0.02, "ret5": -0.08 + 0.005 * i, "realized_vol": 0.25,
            "dist_sma200": 0.11, "beta": 1.0,
        })
    return pd.DataFrame(rows)


def test_scoring_ranks_most_oversold_first_and_sector_cap_applies():
    from dipbuyer.scoring import mark_eligibility

    cfg = StrategyConfig()  # max 10 positions, 30% sector cap -> max 3 per sector
    scored = mark_eligibility(score_snapshot(_snapshot_frame(), cfg), cfg, MIN_DV)
    candidates = ranked_candidates(scored)
    assert len(candidates) == 10
    assert candidates.iloc[0]["ticker"] == "T0"  # lowest RSI / z / ret5
    selected = select_candidates(candidates, cfg, slots=10)
    # 3 Tech (cap) + 2 Energy = 5, even though 10 slots were available.
    assert len(selected) == 5
    assert (selected["sector"] == "Tech").sum() == 3


def test_allocate_weights_inverse_atr_and_cap():
    candidates = pd.DataFrame({"atr_pct": [0.01, 0.02, 0.04]})
    weights = allocate_weights(candidates, total_weight=0.30, max_position_weight=0.15)
    assert weights.sum() == pytest.approx(0.30)
    assert weights.iloc[0] > weights.iloc[1] > weights.iloc[2]
    assert (weights <= 0.15 + 1e-9).all()
    # Cap binds: one candidate can never exceed max_position_weight.
    single = allocate_weights(candidates.iloc[[0]], 1.0, 0.15)
    assert single.iloc[0] == pytest.approx(0.15)


def test_target_weights_leaves_cash_when_book_not_full():
    cfg = StrategyConfig(max_positions=10)
    candidates = pd.DataFrame({"atr_pct": [0.02] * 5})
    weights = target_weights(candidates, cfg, exposure=1.0)
    assert weights.sum() == pytest.approx(0.5)  # 5 of 10 slots -> ~50% invested
    halved = target_weights(candidates, cfg, exposure=0.5)
    assert halved.sum() == pytest.approx(0.25)


def test_regime_exposure_halves_below_200dma():
    cfg = StrategyConfig()
    up = pd.Series(np.linspace(50, 150, 300))
    down = pd.Series(np.linspace(150, 50, 300))
    assert regime_exposure(up, cfg) == 1.0
    assert regime_exposure(down, cfg) == pytest.approx(0.5)
    assert regime_exposure(pd.Series([100.0] * 10), cfg) == 1.0  # unknown -> full


def test_snapshot_pipeline_finds_the_dip(dip_prices, benchmark_prices, constituents):
    cfg = StrategyConfig()
    indicators = compute_indicator_frame(dip_prices, benchmark_prices, cfg.rsi_period)
    # Snapshot on the last dip day (3 dip days, then 6 bounce days at the end).
    dates = sorted(dip_prices["date"].unique())
    dip_day = dates[-7]
    snapshot = snapshot_for_date(indicators, constituents, cfg, MIN_DV, as_of=dip_day)
    candidates = ranked_candidates(snapshot)
    assert "AAA" in candidates["ticker"].tolist()
    aaa = snapshot[snapshot["ticker"] == "AAA"].iloc[0]
    assert "RSI(2)" in aaa["explanations"]
    assert aaa["eligible"]


def test_variants_yaml_loads_a_through_f():
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "config" / "variants.yaml"
    variants = load_variants(path)
    assert {"A", "B", "C", "D", "E", "F"} <= set(variants)
    assert variants["A"].require_zscore is False
    assert variants["C"].require_momentum is True
    assert variants["E"].disaster_stop_mode == "none"
    assert variants["F"].exit_mode == "fixed"
    assert variants["C"].config_hash() != variants["E"].config_hash()

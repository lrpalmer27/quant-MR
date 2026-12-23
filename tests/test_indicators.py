import numpy as np
import pandas as pd
import pytest

from dipbuyer import indicators as ind


def test_sma_known_values():
    s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    out = ind.sma(s, 3)
    assert np.isnan(out.iloc[1])
    assert out.iloc[2] == pytest.approx(2.0)
    assert out.iloc[4] == pytest.approx(4.0)


def test_rsi_all_gains_is_100_all_losses_is_0_flat_is_50():
    up = pd.Series(np.arange(1.0, 30.0))
    down = pd.Series(np.arange(30.0, 1.0, -1.0))
    flat = pd.Series([10.0] * 30)
    assert ind.rsi_wilder(up, 2).iloc[-1] == pytest.approx(100.0)
    assert ind.rsi_wilder(down, 2).iloc[-1] == pytest.approx(0.0)
    assert ind.rsi_wilder(flat, 2).iloc[-1] == pytest.approx(50.0)


def test_rsi2_crashes_after_two_hard_down_days():
    closes = pd.Series([100.0] * 20 + [97.0, 94.0])
    assert ind.rsi_wilder(closes, 2).iloc[-1] < 10


def test_zscore_negative_when_far_below_mean():
    closes = pd.Series([100.0] * 19 + [90.0])
    z = ind.zscore_vs_sma(closes, 20).iloc[-1]
    assert z < -1.5


def test_ibs_bounds_and_flat_day():
    high = pd.Series([10.0, 10.0, 10.0])
    low = pd.Series([8.0, 8.0, 10.0])
    close = pd.Series([8.2, 9.8, 10.0])
    out = ind.ibs(high, low, close)
    assert out.iloc[0] == pytest.approx(0.1)
    assert out.iloc[1] == pytest.approx(0.9)
    assert out.iloc[2] == pytest.approx(0.5)  # high == low -> neutral


def test_atr_positive_and_scales_with_range():
    n = 40
    close = pd.Series([100.0] * n)
    calm = ind.atr(close + 0.5, close - 0.5, close, 14).iloc[-1]
    wild = ind.atr(close + 5.0, close - 5.0, close, 14).iloc[-1]
    assert calm == pytest.approx(1.0, abs=0.05)
    assert wild == pytest.approx(10.0, abs=0.5)


def test_momentum_6_1_skips_recent_month():
    # Flat, then +10% ending 21 days ago, then a crash in the skipped month.
    closes = np.concatenate([
        np.full(105, 100.0), np.full(21, 110.0), np.full(21, 80.0),
    ])
    mom = ind.momentum_6_1(pd.Series(closes)).iloc[-1]
    assert mom == pytest.approx(0.10, abs=1e-9)  # crash is in the skipped window


def test_volume_ratio_and_dollar_volume():
    volume = pd.Series([100.0] * 20 + [300.0])
    assert ind.volume_ratio(volume, 20).iloc[-1] == pytest.approx(3.0)
    close = pd.Series([10.0] * 20)
    adv = ind.avg_dollar_volume(close, pd.Series([1_000_000.0] * 20), 20)
    assert adv.iloc[-1] == pytest.approx(10_000_000.0)


def test_consecutive_down_days():
    close = pd.Series([10.0, 9.0, 8.0, 8.5, 8.0, 7.0, 6.0])
    assert ind.consecutive_down_days(close).tolist() == [0, 1, 2, 0, 1, 2, 3]


def test_beta_of_double_amplitude_series_is_two():
    rng = np.random.default_rng(7)
    bench_ret = rng.normal(0, 0.01, 300)
    bench = pd.Series(100 * np.cumprod(1 + bench_ret))
    stock = pd.Series(100 * np.cumprod(1 + 2 * bench_ret))
    assert ind.beta(stock, bench) == pytest.approx(2.0, abs=0.05)


def test_realized_volatility_zero_for_flat_prices():
    close = pd.Series([50.0] * 40)
    assert ind.realized_volatility(close, 20).iloc[-1] == pytest.approx(0.0)

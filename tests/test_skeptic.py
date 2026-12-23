"""Skeptic V1 tests: gates, ledger, placebo, synthetic noise vs planted edge.

The two verdict tests are the point of the module: a pure-noise strategy
must come out RED/AMBER, and a planted-edge strategy must be able to
reach GREEN. If either breaks, the demon is broken.
"""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dipbuyer.backtest import BacktestResult, run_backtest
from dipbuyer.config import StrategyConfig, load_variants
from dipbuyer.skeptic import (
    SkepticEvidence,
    SkepticThresholds,
    TrialLedger,
    audit_result,
    concentration,
    effective_bets,
    evaluate_gates,
    hac_tstat,
    load_thresholds,
    naive_tstat,
    placebo_test,
    plateau_configs,
    plateau_ratio,
    verdict_from_gates,
)

REPO = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Thresholds frozen in config
# ---------------------------------------------------------------------------


def test_thresholds_yaml_matches_spec_defaults():
    assert load_thresholds(REPO / "config" / "skeptic.yaml") == SkepticThresholds()
    assert load_thresholds(None) == SkepticThresholds()
    with pytest.raises(ValueError):
        load_thresholds(_write_tmp_yaml())


def _write_tmp_yaml() -> Path:
    path = Path("/tmp/skeptic_bad_thresholds.yaml")
    path.write_text("skeptic:\n  not_a_threshold: 1\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# HAC vs naive
# ---------------------------------------------------------------------------


def test_hac_deflates_overlapping_returns():
    rng = np.random.default_rng(7)
    # 5-day overlapping sums of iid noise: naive t pretends 5x the evidence.
    daily = rng.normal(0.0004, 0.01, 1500)
    overlapping = pd.Series(daily).rolling(5).sum().dropna().to_numpy()
    naive = naive_tstat(overlapping)
    hac = hac_tstat(overlapping, lag=4)
    assert abs(hac) < abs(naive)
    assert hac == pytest.approx(naive / math.sqrt(5), rel=0.35)


def test_hac_handles_short_and_constant_series():
    assert math.isnan(hac_tstat([0.01, 0.02], lag=4))
    assert math.isnan(naive_tstat([0.01, 0.01, 0.01]))


# ---------------------------------------------------------------------------
# Trial ledger
# ---------------------------------------------------------------------------


def test_ledger_append_peek_and_effective_trials(tmp_path):
    ledger = TrialLedger(tmp_path / "ledger.jsonl")
    cfg = StrategyConfig()
    for name, params in [
        ("C", cfg.to_dict()),
        ("C", cfg.to_dict()),  # exact duplicate: one effective trial
        ("C-neighbour", replace(cfg, rsi_entry=9.0).to_dict()),  # near-duplicate
        ("E", replace(cfg, disaster_stop_mode="none").to_dict()),
    ]:
        ledger.append({
            "kind": "backtest", "variant": name, "universe": "sp500",
            "config_hash": "x", "params": params, "metrics": {"sharpe": 1.0},
        })
    ledger.record_peek("lockbox-2026", runner="test")
    ledger.record_peek("lockbox-2026", runner="test")
    assert ledger.trial_count() == 4
    assert ledger.peek_count() == 2
    assert ledger.effective_trials() == 2  # C-cluster + E
    with pytest.raises(ValueError):
        ledger.append({"kind": "delete_history"})


def test_backfill_ledger_is_honest():
    ledger = TrialLedger(
        Path("/tmp/does-not-exist-ledger.jsonl"),
        backfill_path=REPO / "config" / "trial_ledger_backfill.jsonl",
    )
    entries = ledger.entries()
    variants = load_variants(REPO / "config" / "variants.yaml")
    assert {e["variant"] for e in entries} == set(variants)
    assert ledger.trial_count() == len(variants) == 10
    for entry in entries:
        assert entry["backfilled"] is True
        assert entry["metrics"] is None  # unknown, never invented
        assert entry["config_hash"] == variants[entry["variant"]].config_hash()


# ---------------------------------------------------------------------------
# Concentration / breadth / plateau arithmetic
# ---------------------------------------------------------------------------


def _trades(pnls, tickers=None, exit_dates=None, signal_dates=None):
    n = len(pnls)
    return pd.DataFrame({
        "ticker": tickers or [f"T{i % 7}" for i in range(n)],
        "pnl": pnls,
        "return_pct": np.asarray(pnls) / 1000.0,
        "exit_date": exit_dates or pd.bdate_range("2024-01-02", periods=n),
        "entry_signal_date": signal_dates or pd.bdate_range("2024-01-02", periods=n),
        "weight": [0.1] * n,
    })


def test_concentration_top5_and_loo_flip():
    trades = _trades([100, 90, 80, 70, 60] + [-10] * 20)
    conc = concentration(trades)
    assert conc["total_pnl"] == pytest.approx(200)
    assert conc["top5_share"] == pytest.approx(2.0)
    assert conc["loo_flip"] is True


def test_effective_bets_clusters_same_day():
    same_day = _trades([1] * 40, signal_dates=[pd.Timestamp("2024-01-02")] * 40)
    spread = _trades([1] * 40)
    assert effective_bets(same_day) == pytest.approx(1.0)
    assert effective_bets(spread) == pytest.approx(40.0)


def test_plateau_ratio_spike_vs_plateau():
    assert plateau_ratio(1.0, [0.9, 0.85, 0.95]) == pytest.approx(0.9)
    assert plateau_ratio(1.0, [0.1, -0.2, 0.0]) < 0.4
    assert math.isnan(plateau_ratio(-1.0, [-0.5, -0.2]))


def test_plateau_configs_perturb_each_knob():
    labels = [label for label, _ in plateau_configs(StrategyConfig())]
    assert any("rsi_entry" in label for label in labels)
    assert any("zscore" in label for label in labels)
    assert any("time_stop" in label for label in labels)
    assert any("stop" in label for label in labels)


# ---------------------------------------------------------------------------
# Verdicts: synthetic noise must fail, planted edge must be able to pass
# ---------------------------------------------------------------------------


def _verdict(evidence: SkepticEvidence) -> str:
    return verdict_from_gates(evaluate_gates(evidence))


def test_pure_noise_strategy_is_red():
    rng = np.random.default_rng(11)
    noise_excess = rng.normal(0.0, 0.01, 750)  # zero true edge
    evidence = SkepticEvidence(
        hac_t=hac_tstat(noise_excess, lag=4),
        naive_t=naive_tstat(noise_excess),
        placebo_percentile=52.0,
        inverted_mean=0.004,
        real_slot_mean=0.003,
        plateau_ratio=0.15,
        top5_share=1.4,
        total_pnl=100.0,
        loo_flip=True,
        base_sharpe=0.8,
        cost2_sharpe=-0.1,
        cost3_sharpe=-0.4,
        delay_sharpe=0.1,
        is_sharpe=1.1,
        oos_sharpe=-0.3,
        effective_bets=60,
        num_trades=210,
        years_positive=1,
        years_total=3,
        regimes_positive=1,
        regimes_total=2,
        mechanism=None,
        survivorship_warning=True,
        trial_count=37,
        effective_trials=24,
        holdout_peeks=2,
    )
    assert _verdict(evidence) == "RED"


def test_planted_edge_strategy_can_reach_green():
    rng = np.random.default_rng(3)
    planted_excess = rng.normal(0.0012, 0.006, 1500)  # strong true edge
    evidence = SkepticEvidence(
        hac_t=hac_tstat(planted_excess, lag=4),
        naive_t=naive_tstat(planted_excess),
        placebo_percentile=99.1,
        inverted_mean=-0.002,
        real_slot_mean=0.011,
        plateau_ratio=0.82,
        top5_share=0.31,
        total_pnl=50_000.0,
        loo_flip=False,
        base_sharpe=1.6,
        cost2_sharpe=1.3,
        cost3_sharpe=1.0,
        delay_sharpe=1.2,
        is_sharpe=1.7,
        oos_sharpe=1.4,
        effective_bets=340,
        num_trades=520,
        years_positive=5,
        years_total=6,
        regimes_positive=2,
        regimes_total=2,
        mechanism="forced sellers overshoot; liquidity providers earn the bounce",
        trial_count=12,
        effective_trials=10,
        holdout_peeks=0,
    )
    assert evidence.hac_t >= 3.0
    assert _verdict(evidence) == "GREEN"


def test_unknown_gates_cap_at_amber():
    evidence = SkepticEvidence(
        hac_t=4.0, naive_t=5.0, placebo_percentile=None,  # not run
        plateau_ratio=0.9, top5_share=0.2, total_pnl=1000.0, loo_flip=False,
        base_sharpe=1.5, cost2_sharpe=1.2, cost3_sharpe=1.0, delay_sharpe=1.1,
        is_sharpe=1.5, oos_sharpe=1.3, effective_bets=300, num_trades=400,
        years_positive=4, years_total=5, regimes_positive=2, regimes_total=2,
        mechanism="stated",
    )
    assert _verdict(evidence) == "AMBER"


# ---------------------------------------------------------------------------
# Audit orchestration with a stub rerun (no network, fast)
# ---------------------------------------------------------------------------


def _synthetic_result() -> BacktestResult:
    rng = np.random.default_rng(5)
    dates = pd.bdate_range("2022-01-03", periods=500)
    bench = 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.008, 500)))
    strat = 100 * np.exp(np.cumsum(rng.normal(0.0007, 0.006, 500)))
    equity = pd.DataFrame({
        "date": dates, "equity": strat, "benchmark_equity": bench,
        "cash": 0.0, "exposure": 0.8, "holdings": 5, "turnover": 0.1,
        "costs": 0.0, "cumulative_costs": 0.0,
        "equity_no_cost_approx": strat,
    })
    trades = _trades(list(rng.normal(120, 300, 160)))
    trades["entry_date"] = trades["entry_signal_date"] + pd.offsets.BDay(1)
    trades["sector"] = "Tech"
    trades["hold_days"] = 4
    return BacktestResult(
        config=StrategyConfig(), universe_name="synthetic",
        benchmark_ticker="SPY", equity=equity, trades=trades,
        metrics={"sharpe": 1.2, "num_trades": 160.0, "total_return": 0.4},
        warnings=[],
    )


def test_audit_result_stub_rerun_and_ledger(tmp_path):
    result = _synthetic_result()
    ledger = TrialLedger(tmp_path / "ledger.jsonl")

    def stub_rerun(config, purpose):
        sharpe = 1.0 if purpose.startswith("plateau") else 0.9
        return replace(result, config=config, metrics={"sharpe": sharpe})

    report = audit_result(
        result, rerun=stub_rerun, ledger=ledger,
        mechanism="panic overshoot", do_placebo=False,
    )
    assert report.verdict in {"RED", "AMBER", "GREEN"}
    assert len(report.counter_reasons) == 3
    text = report.render_text()
    assert text.index("Why this might be luck") < text.index("Gates:")
    assert report.planning_sharpe is not None
    payload = json.loads(json.dumps(report.to_dict(), default=str))
    assert payload["verdict"] == report.verdict
    # Base + plateau neighbours + 3 stress runs all hit the ledger.
    assert ledger.trial_count() == 1 + len(plateau_configs(result.config)) + 3
    assert report.evidence.trial_count == ledger.trial_count()


def test_audit_without_rerun_cannot_be_green():
    report = audit_result(_synthetic_result(), do_placebo=False,
                          mechanism="panic overshoot")
    assert report.verdict != "GREEN"
    unknown = {g.name for g in report.gates if g.status == "unknown"}
    assert {"plateau", "cost_stress", "entry_delay", "placebo"} <= unknown


# ---------------------------------------------------------------------------
# Placebo on demo data + entry-delay engine hook
# ---------------------------------------------------------------------------


def test_placebo_on_demo_data_is_deterministic_and_sane():
    from dipbuyer.demo import make_demo_data

    demo = make_demo_data()
    config = load_variants(REPO / "config" / "variants.yaml")["C"]
    dates = sorted(demo.prices["date"].unique())
    result = run_backtest(
        demo.prices, demo.constituents, config,
        universe_name="demo", benchmark_prices=demo.benchmark_prices,
        min_dollar_volume=demo.min_dollar_volume,
        start=pd.Timestamp(dates[400]).date(),
        fundamentals_provider=demo.fundamentals_provider,
        earnings_provider=demo.earnings_provider,
    )
    assert len(result.trades) > 20
    kwargs = dict(
        benchmark_prices=demo.benchmark_prices,
        min_dollar_volume=demo.min_dollar_volume, runs=200, seed=99,
        fundamentals_provider=demo.fundamentals_provider,
        earnings_provider=demo.earnings_provider,
    )
    first = placebo_test(demo.prices, demo.constituents, config,
                         result.trades, **kwargs)
    second = placebo_test(demo.prices, demo.constituents, config,
                          result.trades, **kwargs)
    assert first["status"] == "ok"
    assert first["percentile"] == second["percentile"]
    assert 0.0 <= first["percentile"] <= 100.0
    # Slot simulation reproduces the backtester's own weighted expectancy.
    weighted = float(
        (result.trades["weight"] * result.trades["return_pct"]).sum()
        / result.trades["weight"].sum()
    )
    assert first["real_slot_mean_return"] == pytest.approx(weighted, abs=1e-9)
    assert math.isfinite(first["inverted_slot_mean_return"])


def test_entry_delay_shifts_fills(dip_prices, constituents, benchmark_prices):
    base = StrategyConfig(
        name="T", require_zscore=False, require_momentum=False,
        disaster_stop_mode="none",
    )
    delayed = replace(base, entry_delay_days=2)
    kwargs = dict(universe_name="test", benchmark_prices=benchmark_prices,
                  min_dollar_volume=1_000_000.0)
    on_time = run_backtest(dip_prices, constituents, base, **kwargs)
    late = run_backtest(dip_prices, constituents, delayed, **kwargs)
    assert len(on_time.trades) >= 1 and len(late.trades) >= 1
    gap = (
        pd.Timestamp(late.trades.iloc[0]["entry_date"])
        - pd.Timestamp(on_time.trades.iloc[0]["entry_date"])
    )
    assert gap >= pd.Timedelta(days=2)


def test_cli_skeptic_parser_defaults():
    from dipbuyer.cli import build_parser

    args = build_parser().parse_args(["skeptic", "--demo", "--variants", "C", "GH"])
    assert args.demo and args.variants == ["C", "GH"]
    assert args.placebo_runs == 1000

"""Pair discovery: planted pair found, noise stays quiet, gates enforced."""

import json
import math
from datetime import date

import numpy as np
import pandas as pd
import pytest

from dipbuyer.pair_discovery import (
    DiscoveryConfig,
    append_discovery_log,
    discover_pairs,
    format_report,
    half_life,
    load_discovery_config,
    make_demo_discovery_data,
)


def _prices(series: dict[str, np.ndarray], days: int = 400) -> pd.DataFrame:
    dates = pd.bdate_range(end="2026-12-23", periods=days)
    rows = []
    for ticker, log_price in series.items():
        close = np.exp(log_price)
        rows.append(
            pd.DataFrame(
                {
                    "date": dates.date,
                    "ticker": ticker,
                    "open": close,
                    "high": close,
                    "low": close,
                    "close": close,
                    "adj_close": close,
                    "volume": 600_000.0,
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def _universe(members: dict[str, list[str]], verdict: str = "pass") -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"ticker": t, "group": g, "verdict": verdict, "score": 80}
            for g, tickers in members.items()
            for t in tickers
        ]
    )


def test_demo_planted_pair_discovered_top_and_preregistered_excluded():
    prices, universe, preregistered = make_demo_discovery_data()
    report = discover_pairs(prices, universe, preregistered, demo=True)
    assert report["demo"] is True
    assert "EXPLORATORY" in report["label"]
    assert report["candidates"], "planted DEMOA/DEMOB pair should surface"
    top = report["candidates"][0]
    assert {top["ticker_a"], top["ticker_b"]} == {"DEMOA", "DEMOB"}
    assert top["correlation"] > 0.4
    assert 5 <= top["half_life_days"] <= 60
    # DEMOR/DEMOS is pre-registered in the demo: never in "new" output.
    for cand in report["candidates"]:
        assert {cand["ticker_a"], cand["ticker_b"]} != {"DEMOR", "DEMOS"}
    d = report["denominator"]
    assert d["combinations_tested"] == 10  # C(4,2)+C(3,2)+C(2,2)
    assert d["pass_rate"] is not None
    assert d["placebo_expected_passers"] is not None
    assert report["earliest_confirmation_date"] > report["formation_end"]


def test_independent_random_walks_surface_few_or_none():
    rng = np.random.default_rng(7)
    days = 400
    names = [f"RW{i}" for i in range(8)]
    series = {
        t: math.log(100) + np.cumsum(rng.normal(0, 0.013, days)) for t in names
    }
    report = discover_pairs(
        _prices(series, days), _universe({"Noise": names}), set()
    )
    d = report["denominator"]
    assert d["combinations_tested"] == 28
    # Noise must not produce a confident list.
    assert d["new_candidates"] <= 2
    assert "Denominator: 28 combinations tested" in format_report(report)


def test_no_lookahead_future_data_does_not_change_scores():
    prices, universe, preregistered = make_demo_discovery_data()
    as_of = date(2026, 9, 30)
    before = discover_pairs(prices, universe, preregistered, as_of=as_of, demo=True)
    mutated = prices.copy()
    future = pd.to_datetime(mutated["date"]).dt.date > as_of
    mutated.loc[future, ["close", "adj_close"]] *= 3.0
    after = discover_pairs(mutated, universe, preregistered, as_of=as_of, demo=True)
    assert before["candidates"] == after["candidates"]
    assert before["denominator"] == after["denominator"]


def test_grouping_and_verdict_gates_enforced():
    prices, universe, preregistered = make_demo_discovery_data()
    # Put DEMOB in a different group: the planted pair must not be tested.
    universe.loc[universe["ticker"] == "DEMOB", "group"] = "Other group"
    report = discover_pairs(prices, universe, preregistered, demo=True)
    for cand in report["candidates"]:
        assert {cand["ticker_a"], cand["ticker_b"]} != {"DEMOA", "DEMOB"}
    # Watch names excluded unless flagged.
    prices, universe, preregistered = make_demo_discovery_data()
    universe.loc[universe["ticker"] == "DEMOB", "verdict"] = "watch"
    report = discover_pairs(prices, universe, preregistered, demo=True)
    assert all("DEMOB" not in (c["ticker_a"], c["ticker_b"]) for c in report["candidates"])
    report = discover_pairs(
        prices, universe, preregistered, demo=True, include_watch=True
    )
    assert any(c["watch_included"] for c in report["candidates"])


def test_liquidity_gate_rejects_thin_names():
    prices, universe, preregistered = make_demo_discovery_data()
    prices.loc[prices["ticker"] == "DEMOB", "volume"] = 100.0
    report = discover_pairs(prices, universe, preregistered, demo=True)
    assert all("DEMOB" not in (c["ticker_a"], c["ticker_b"]) for c in report["candidates"])
    assert any(r["ticker"] == "DEMOB" for r in report["rejected_names"])


def test_deterministic_and_log_entry_counts_combinations(tmp_path):
    prices, universe, preregistered = make_demo_discovery_data()
    first = discover_pairs(prices, universe, preregistered, demo=True)
    second = discover_pairs(prices, universe, preregistered, demo=True)
    assert first["candidates"] == second["candidates"]
    log = tmp_path / "trial_ledger.jsonl"
    entry = append_discovery_log(log, first)
    append_discovery_log(log, second)
    lines = log.read_text().strip().splitlines()
    assert len(lines) == 2  # append-only
    saved = json.loads(lines[0])
    assert saved["kind"] == "exploration"
    assert saved["purpose"] == "pair_discovery_scan"
    assert saved["exploratory"] is True
    assert saved["combinations_tested"] == entry["combinations_tested"] == 10
    assert saved["config_hash"] == first["config_hash"]


def test_half_life_known_ou_and_random_walk():
    rng = np.random.default_rng(3)
    spread = np.zeros(2000)
    for t in range(1, 2000):
        spread[t] = spread[t - 1] * math.exp(-math.log(2) / 10) + rng.normal(0, 0.01)
    hl, t_stat = half_life(pd.Series(spread))
    assert 6 < hl < 16
    assert t_stat < -3
    hl_rw, _ = half_life(pd.Series(np.cumsum(rng.normal(0, 0.01, 2000))))
    assert hl_rw > 60 or math.isinf(hl_rw)


def test_config_weights_must_sum_to_one(tmp_path):
    bad = tmp_path / "pair-discovery.yaml"
    bad.write_text("pair_discovery:\n  weights: {correlation: 0.5}\n")
    with pytest.raises(ValueError, match="sum to 1"):
        load_discovery_config(bad)
    assert DiscoveryConfig().config_hash() == DiscoveryConfig().config_hash()

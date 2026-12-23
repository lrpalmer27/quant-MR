"""Recursive hurdle search: determinism, fold isolation, overlay math."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dipbuyer.config import default_config_dir
from dipbuyer.search import (
    SearchConfig,
    Searcher,
    fold_metrics,
    load_hurdle,
    prepare_data,
    run_search,
    simulate,
    trials_frame,
)


def _synthetic_prices(seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2008-01-01", "2026-12-18")
    rows = []
    # SPY drifts up; KO/PEP share a factor with a mean-reverting spread.
    spy = 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.01, len(dates))))
    factor = np.cumsum(rng.normal(0.0003, 0.008, len(dates)))
    spread = np.zeros(len(dates))
    for i in range(1, len(dates)):
        spread[i] = 0.97 * spread[i - 1] + rng.normal(0, 0.01)
    series = {
        "SPY": spy,
        "KO": 60 * np.exp(factor + spread / 2),
        "PEP": 60 * np.exp(factor - spread / 2),
        "PG": 80 * np.exp(factor + spread / 3),
        "CL": 80 * np.exp(factor - spread / 3),
    }
    for ticker, px in series.items():
        rows.append(pd.DataFrame({
            "date": dates, "ticker": ticker, "open": px, "high": px,
            "low": px, "close": px, "adj_close": px,
            "volume": 5_000_000.0,
        }))
    return pd.concat(rows, ignore_index=True)


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    cfg_dir = tmp_path_factory.mktemp("cfg")
    src = default_config_dir()
    for name in ("value-pairs.yaml", "costs.yaml", "watchlist.csv",
                 "candidate-pairs.csv", "preregistered-pairs.csv",
                 "quality-producers.csv", "hurdle.yaml"):
        if (src / name).exists():
            shutil.copy(src / name, cfg_dir / name)
    return prepare_data(_synthetic_prices(), cfg_dir)


def test_hurdle_config():
    assert load_hurdle(default_config_dir() / "hurdle.yaml") == 5.0
    assert load_hurdle(Path("/nonexistent/hurdle.yaml")) == 5.0


def test_do_nothing_overlay_is_exactly_spy(data):
    sim = simulate(data, SearchConfig(overlay_frac=0.0))
    m = fold_metrics(data, sim, ("train", "validate", "test"))
    for fold in m.values():
        assert fold["excess_pp"] == pytest.approx(0.0, abs=1e-9)
        assert fold["trades"] == 0


def test_overlay_accounting_costs_on_switches(data):
    cfg = SearchConfig(pair_set="prereg30", weight=0.10, max_positions=5)
    free = simulate(data, cfg, cost_mult=0.0)
    paid = simulate(data, cfg, cost_mult=1.0)
    assert len(paid.trades) > 0
    assert paid.total_cost_frac > 0
    # Costs can only hurt, and overlay pays both legs vs plain one leg.
    assert paid.equity[-2] < free.equity[-2]
    plain = simulate(data, SearchConfig(
        pair_set="prereg30", weight=0.10, max_positions=5, mode="plain"))
    assert paid.total_cost_frac > plain.total_cost_frac


def test_search_deterministic_and_fold_isolation(data):
    starts = [SearchConfig(pair_set="prereg30"),
              SearchConfig(pair_set="prereg30", mode="plain")]
    r1 = run_search(data, rounds=1, starts=starts)
    r2 = run_search(data, rounds=1, starts=starts)
    assert r1["trials_evaluated"] == r2["trials_evaluated"] > 10
    assert [f["describe"] for f in r1["finalists"]] == \
        [f["describe"] for f in r2["finalists"]]
    # Trial log carries selection folds only — no test metrics anywhere.
    frame = trials_frame(r1["trials"])
    assert not any(c.startswith("test_") for c in frame.columns)
    assert {"train_excess_pp", "validate_excess_pp"} <= set(frame.columns)
    # Finalists were chosen on train+validate score, test read afterwards.
    for f in r1["finalists"]:
        assert "test" in f and "excess_pp" in f["test"]


def test_evaluate_cache_and_score(data):
    searcher = Searcher(data)
    cfg = SearchConfig(pair_set="prereg30")
    a = searcher.evaluate(cfg)
    b = searcher.evaluate(cfg)
    assert a is b
    assert a.score == pytest.approx(
        min(a.train["excess_pp"], a.validate["excess_pp"])
        + 0.1 * (a.train["excess_pp"] + a.validate["excess_pp"]))

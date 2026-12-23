"""Published pairs: sourced outside the app, validated, never eliminated."""

from __future__ import annotations

import numpy as np
import pandas as pd

from dipbuyer.published_pairs import (
    TIERS,
    load_published_pairs,
    validate_published_pairs,
)
from dipbuyer.watchlist import load_watchlist

CONFIG_DIR = __file__.rsplit("/tests/", 1)[0] + "/config"


def test_shipped_published_pairs_shape_and_tiers():
    pairs = load_published_pairs(f"{CONFIG_DIR}/published-pairs.csv")
    assert len(pairs) == 45
    assert len({p.key for p in pairs}) == 45  # no duplicates
    assert all(p.tier in TIERS for p in pairs)
    assert all(p.source_url.startswith("https://") for p in pairs)
    assert all(p.why_matched and p.break_risk for p in pairs)
    watchlist_tier = [p for p in pairs if p.tier == "watchlist"]
    assert len(watchlist_tier) == 12  # at least 10 definitely-good pairs


def test_published_pairs_do_not_duplicate_preregistered_30():
    pairs = load_published_pairs(f"{CONFIG_DIR}/published-pairs.csv")
    # pairs.csv may not exist on every base; read it as plain CSV so
    # this test also runs before the Phase 3 pairs module lands.
    import csv as _csv
    with open(f"{CONFIG_DIR}/pairs.csv") as fh:
        preregistered = {frozenset((r["ticker_a"], r["ticker_b"]))
                         for r in _csv.DictReader(fh)}
    assert not ({p.key for p in pairs} & preregistered)


def test_only_watchlist_tier_is_tracked_rest_in_candidate_pool():
    pairs = load_published_pairs(f"{CONFIG_DIR}/published-pairs.csv")
    entries = load_watchlist(f"{CONFIG_DIR}/watchlist.csv")
    tracked = {e.key for e in entries
               if getattr(e, "status", "tracked") == "tracked"}
    candidates = load_watchlist(f"{CONFIG_DIR}/candidate-pairs.csv")
    explore = {e.key for e in candidates}
    assert len(candidates) == 33
    assert all(e.source == "published-research" for e in candidates)
    for pair in pairs:
        if pair.tier == "watchlist":
            assert pair.key in tracked, pair.pair_id
            assert pair.key not in explore, pair.pair_id
        else:
            assert pair.key in explore, pair.pair_id
            assert pair.key not in tracked, pair.pair_id


def _synthetic_close(pairs, days=800, seed=7):
    rng = np.random.default_rng(seed)
    tickers = sorted({p.ticker_a for p in pairs} | {p.ticker_b for p in pairs})
    # One shared factor per pair-group would be ideal; a single market
    # factor + idiosyncratic noise is enough to exercise the validator.
    market = rng.normal(0, 0.01, days)
    data = {}
    for ticker in tickers:
        steps = 0.8 * market + rng.normal(0, 0.008, days)
        data[ticker] = 100 * np.exp(np.cumsum(steps))
    return pd.DataFrame(data, index=pd.bdate_range("2023-01-02", periods=days))


def test_validation_labels_every_pair_and_eliminates_none():
    pairs = load_published_pairs(f"{CONFIG_DIR}/published-pairs.csv")
    frame = validate_published_pairs(pairs, _synthetic_close(pairs))
    assert len(frame) == len(pairs)
    assert set(frame["pair"]) == {p.pair_id for p in pairs}
    assert set(frame["verdict"]) <= {"passes gates", "fails gates", "no data"}
    failing = frame[frame["verdict"] == "fails gates"]
    assert (failing["gate_failures"] != "").all()  # reasons, not removal


def test_validation_with_no_prices_still_lists_pairs():
    pairs = load_published_pairs(f"{CONFIG_DIR}/published-pairs.csv")
    frame = validate_published_pairs(pairs, pd.DataFrame())
    assert len(frame) == len(pairs)
    assert (frame["verdict"] == "no data").all()

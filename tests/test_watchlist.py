"""Master watchlist: load/add/dedupe, scan-all status, explore add flow."""

from __future__ import annotations

import pandas as pd

from dipbuyer.pairs import PairsConfig, load_pairs, make_demo_pair_data, pairs_scan
from dipbuyer.watchlist import (
    WatchlistEntry,
    add_to_watchlist,
    classify_watchlist,
    load_watchlist,
    seed_watchlist,
)

CONFIG_DIR = __file__.rsplit("/tests/", 1)[0] + "/config"


def test_shipped_watchlist_seeded_with_30_preregistered():
    entries = load_watchlist(f"{CONFIG_DIR}/watchlist.csv")
    tracked = [e for e in entries if e.status == "tracked"]
    assert len(tracked) == 42  # 30 pre-registered + 12 published-research
    prereg = [e for e in entries if e.source == "preregistered"]
    assert len(prereg) == 30
    assert {e.key for e in prereg} == {
        frozenset(p.names) for p in load_pairs(f"{CONFIG_DIR}/pairs.csv")}
    from dipbuyer.watchlist import load_candidate_pool

    assert len(load_candidate_pool(CONFIG_DIR)) == 33  # explore pool


def test_seed_add_dedupe(tmp_path):
    path = tmp_path / "watchlist.csv"
    pairs = load_pairs(f"{CONFIG_DIR}/pairs.csv")
    seeded = seed_watchlist(path, pairs)
    assert len(seeded) == 30
    assert len(seed_watchlist(path, pairs)) == 30  # idempotent

    entry, added = add_to_watchlist(
        path, group="Waste", ticker_a="WCN", ticker_b="WM",
        source="discovery", date_added="2026-12-23",
        exploratory_until="2027-03-24")
    assert added and entry.source == "discovery"
    # Same pair reversed dedupes, file unchanged.
    again, added_again = add_to_watchlist(
        path, group="Waste", ticker_a="WM", ticker_b="WCN",
        source="discovery")
    assert not added_again and again.pair_id == "WCN/WM"
    loaded = load_watchlist(path)
    assert len(loaded) == 31
    assert loaded[-1].exploratory_until == "2027-03-24"


def test_scan_all_status_classification():
    scan = pd.DataFrame([
        {"pair": "KO/PEP", "group": "Beverages", "as_of": "2026-12-23",
         "qualified": True, "qualification": "ok", "z": -2.3,
         "laggard": "KO", "leader": "PEP", "signal": True,
         "status": "confirmed"},
        {"pair": "WM/RSG", "group": "Waste", "as_of": "2026-12-23",
         "qualified": True, "qualification": "ok", "z": 2.6,
         "laggard": "RSG", "leader": "WM", "signal": False, "status": ""},
        {"pair": "V/MA", "group": "Payments", "as_of": "2026-12-23",
         "qualified": True, "qualification": "ok", "z": 0.4,
         "laggard": "MA", "leader": "V", "signal": False, "status": ""},
        {"pair": "DG/DLTR", "group": "Dollar", "as_of": "2026-12-23",
         "qualified": False, "qualification": "correlation 0.21 <= 0.4",
         "z": -3.0, "laggard": "DG", "leader": "DLTR",
         "signal": False, "status": ""},
    ])
    entries = [WatchlistEntry(r.group, *r.pair.split("/"))
               for r in scan.itertuples()]
    out = classify_watchlist(scan, entries)
    assert len(out) == 4  # all watched pairs checked
    first = out.iloc[0]  # opportunities first
    assert first["pair"] == "KO/PEP"
    assert first["plain_status"] == "OPPORTUNITY"
    assert first["action"] == "Buy KO (laggard) / sell PEP (leader)"
    assert "2.3σ cheap" in first["why"]
    by_pair = out.set_index("pair")["plain_status"].to_dict()
    assert by_pair["WM/RSG"].startswith("Watching")
    assert by_pair["V/MA"] == "No signal"
    assert by_pair["DG/DLTR"] == "Not qualified"


def test_demo_scan_all_pairs_fresh_cross_only():
    prices, pairs, fundamentals = make_demo_pair_data()
    scan = pairs_scan(prices, pairs, PairsConfig(),
                      fundamentals_provider=fundamentals)
    assert len(scan) == len(pairs)
    # Opportunity definition: signal implies fresh cross past 2 sigma.
    assert (scan.loc[scan["signal"], "fresh_cross"]).all()
    assert (scan.loc[scan["signal"], "z"].abs() >= 2.0).all()
    entries = [WatchlistEntry(p.group, p.ticker_a, p.ticker_b) for p in pairs]
    out = classify_watchlist(scan, entries)
    assert len(out) == len(pairs)
    assert set(out["plain_status"]) <= {
        "OPPORTUNITY", "Watching — stretched, not fresh",
        "Watching — getting stretched", "No signal", "Not qualified"}


def test_explore_add_flow(tmp_path):
    """Discovery candidate -> add -> appears on watchlist, deduped."""
    from dipbuyer.pair_discovery import discover_pairs, make_demo_discovery_data

    prices, universe, preregistered = make_demo_discovery_data()
    report = discover_pairs(prices, universe, preregistered, demo=True)
    path = tmp_path / "watchlist.csv"
    seed_watchlist(path, load_pairs(f"{CONFIG_DIR}/pairs.csv"))
    for cand in report["candidates"]:
        entry, added = add_to_watchlist(
            path, group=cand["group"], ticker_a=cand["ticker_a"],
            ticker_b=cand["ticker_b"], source="discovery",
            exploratory_until=report["earliest_confirmation_date"])
        assert added and entry.exploratory_until
    watched = {e.key for e in load_watchlist(path)}
    assert all(frozenset((c["ticker_a"], c["ticker_b"])) in watched
               for c in report["candidates"])


def test_promote_demote_bulk_round_trip(tmp_path):
    from dipbuyer.watchlist import demote, promote, set_status_many

    path = tmp_path / "watchlist.csv"
    seed_watchlist(path, load_pairs(f"{CONFIG_DIR}/pairs.csv"))
    # Demote keeps the row in the explore pool (reversible, not deleted).
    entry = demote(path, "KO/PEP")
    assert entry.status == "explore"
    assert len(load_watchlist(path)) == 30
    entry = promote(path, "PEP/KO")  # order-insensitive
    assert entry.status == "tracked" and entry.date_promoted
    # Bulk move persists in one write; survives reload (restart).
    set_status_many(path, ["KO/PEP", "WM/RSG", "V/MA"], "explore")
    by_id = {e.pair_id: e.status for e in load_watchlist(path)}
    assert by_id["KO/PEP"] == by_id["WM/RSG"] == by_id["V/MA"] == "explore"
    set_status_many(path, ["KO/PEP", "WM/RSG"], "tracked")
    by_id = {e.pair_id: e.status for e in load_watchlist(path)}
    assert by_id["KO/PEP"] == "tracked" and by_id["V/MA"] == "explore"


def test_candidate_pool_file_drops_in(tmp_path):
    from dipbuyer.watchlist import load_candidate_pool, tracked_entries

    seed_watchlist(tmp_path / "watchlist.csv",
                   load_pairs(f"{CONFIG_DIR}/pairs.csv"))
    (tmp_path / "candidate-pairs.csv").write_text(
        "group,ticker_a,ticker_b,status,source,date_added,date_promoted,"
        "exploratory_until,note\n"
        "Waste,WCN,WM,explore,research,2026-12-23,,,published pair\n"
        "Beverages,KO,PEP,explore,research,,,,already tracked wins\n")
    pool = load_candidate_pool(tmp_path)
    assert [e.pair_id for e in pool] == ["WCN/WM"]
    assert pool[0].source == "research"
    assert len(tracked_entries(tmp_path)) == 30


def test_app_move_buttons_present_demo():
    import pytest

    streamlit_testing = pytest.importorskip("streamlit.testing.v1")
    app = f"{CONFIG_DIR}/../src/dipbuyer/app.py"
    at = streamlit_testing.AppTest.from_file(app, default_timeout=300)
    at.session_state["demo"] = True
    at.session_state["page"] = "Watchlist"
    at.run()
    assert not at.exception
    labels = [b.label for b in at.button]
    assert any("Move back to Explore" in label for label in labels)
    at2 = streamlit_testing.AppTest.from_file(app, default_timeout=300)
    at2.session_state["demo"] = True
    at2.session_state["page"] = "Find new pairs"
    at2.run()
    assert not at2.exception
    assert any("Run discovery scan" in b.label for b in at2.button)

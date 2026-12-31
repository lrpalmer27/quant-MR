"""scripts/rerun_all.py orchestration — heavy steps stubbed, no network."""

from __future__ import annotations

import importlib.util
import json
import sys
from datetime import date
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "rerun_all", ROOT / "scripts" / "rerun_all.py")
rerun = importlib.util.module_from_spec(_spec)
sys.modules["rerun_all"] = rerun
_spec.loader.exec_module(rerun)

MOONSHOT = {
    "bar_pp": 10.0, "capital": 1000, "variants_logged": 2,
    "results": [
        {"study": "lev_trend", "name": "TQQQ trend200", "rules": "",
         "start": "2010-01-04", "clears_10pp_test": True,
         "metrics": {f: {"excess_pp": 17.5, "cagr": 0.275,
                         "max_dd": -0.56, "worst_year": -0.43,
                         "sharpe": 0.76, "growth_1000": 61653}
                     for f in ("train", "validate", "test", "full")},
         "ticket": [{"ticker": "BIL", "weight": 1.0, "shares": 10.948,
                     "dollars": 1000.0, "price": 91.34}]},
        {"study": "crypto", "name": "BTC 200DMA", "rules": "",
         "start": "2015-01-01", "clears_10pp_test": False,
         "metrics": {f: {"excess_pp": 9.9, "cagr": 0.61,
                         "max_dd": -0.64, "worst_year": -0.48,
                         "sharpe": 1.16, "growth_1000": 298446}
                     for f in ("train", "validate", "test", "full")},
         "ticket": [{"ticker": "BIL", "weight": 1.0, "shares": 10.948,
                     "dollars": 1000.0, "price": 91.34}]},
    ],
    "pead": "skipped",
}


def test_collect_tickers_covers_all_studies():
    tickers = rerun.collect_tickers(ROOT / "config")
    for expected in ("SPY", "XLP", "TQQQ", "BTC-USD", "KO", "PEP",
                     "XOM", "CVX", "RY.TO", "AAPL", "XLK", "BIL"):
        assert expected in tickers
    assert tickers == sorted(set(tickers))
    assert len(tickers) > 150


def test_replace_marked_block_and_missing_markers():
    text = "a\n<!-- rerun:x:start -->\nold\n<!-- rerun:x:end -->\nb\n"
    assert rerun.replace_marked_block(text, "x", "new") == \
        "a\n<!-- rerun:x:start -->\nnew\n<!-- rerun:x:end -->\nb\n"
    with pytest.raises(rerun.RerunError):
        rerun.replace_marked_block("no markers", "x", "new")


def test_stamp_rerun_line_replaces_old():
    md = "# T\n\nHurdle: +5pp\nRe-run 2026-12-29 old stamp\n\n## Method\n"
    out = rerun.stamp_rerun_line(md, run_date=date(2027, 1, 5),
                                 data_as_of="2027-01-04")
    assert out.count("Re-run ") == 1
    assert "Re-run 2027-01-05" in out and "2027-01-04" in out
    with pytest.raises(rerun.RerunError):
        rerun.stamp_rerun_line("# no hurdle\n", run_date=date(2027, 1, 5),
                               data_as_of="2027-01-04")


def test_moonshot_and_readme_blocks_from_results():
    block = rerun.moonshot_block(MOONSHOT, run_date=date(2026, 12, 29),
                                 data_as_of="2026-12-28")
    assert "TQQQ trend200" in block and "+17.5" in block
    assert "Clear +10pp on test" in block
    assert "BTC 200DMA is at +9.9pp" in block
    assert "gate OFF" in block and "10.948 sh BIL" in block
    readme = rerun.readme_verdict_block(
        {"verdict_clears": False,
         "finalists": [{"test": {"excess_pp": -8.5}}]},
        {"verdict_clears": True,
         "finalists": [{"test": {"excess_pp": 23.0}}]},
        MOONSHOT, run_date=date(2026, 12, 29), data_as_of="2026-12-28")
    assert "best test -8.5pp" in readme
    assert "best finalist test +23.0pp" in readme
    assert "BTC trend test +9.9pp" in readme
    # Quick mode: no search/momentum paragraphs, moonshot still there.
    quick = rerun.readme_verdict_block(None, None, MOONSHOT,
                                       run_date=date(2026, 12, 29),
                                       data_as_of="2026-12-28")
    assert "Hurdle-search verdict" not in quick
    assert "Moonshot studies" in quick


def test_format_summary():
    text = rerun.format_summary({
        "mode": "full", "run_date": "2026-12-29",
        "data_as_of": "2026-12-28", "tickers": "197/197",
        "opportunities": [{"pair": "XOM/CVX", "action": "Buy XOM",
                           "why": "2.2σ cheap", "z": -2.21}],
        "verdicts": {"Pairs (Phase 3)": "shelve it"},
        "gates": {"TQQQ trend200": "OFF — in BIL"},
        "site": "results/index.html"})
    assert "XOM/CVX" in text and "shelve it" in text
    assert "OFF" in text and "2026-12-28" in text
    empty = rerun.format_summary({"mode": "quick", "run_date": "x",
                                  "data_as_of": "y", "opportunities": []})
    assert "None today" in empty


def _stub_root(tmp_path: Path) -> Path:
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "moonshot-results.json").write_text(
        json.dumps(MOONSHOT))
    (tmp_path / "config" / "search-results.json").write_text(json.dumps(
        {"verdict_clears": False, "finalists": []}))
    (tmp_path / "config" / "momentum-results.json").write_text(json.dumps(
        {"verdict_clears": True, "finalists": []}))
    return tmp_path


def test_orchestration_full_and_quick_order(tmp_path, monkeypatch):
    root = _stub_root(tmp_path)
    calls: list[str] = []

    def stub(name, value=None):
        def _run(*_a, **_k):
            calls.append(name)
            return value
        return _run

    steps = {
        "download": stub("download", {"tickers": "1/1",
                                      "data_as_of": "2026-12-28"}),
        "watchlist": stub("watchlist", []),
        "pairs": stub("pairs", "Verdict: shelve it\n"),
        "search": stub("search"), "momentum": stub("momentum"),
        "moonshot": stub("moonshot"), "docs": stub("docs"),
        "site": stub("site", "results/index.html"),
    }
    summary_file = tmp_path / "step-summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary_file))
    summary = rerun.run_rerun(root=root, out=tmp_path / "results",
                              today=date(2026, 12, 29), steps=steps)
    assert calls == ["download", "watchlist", "pairs", "search",
                     "momentum", "moonshot", "docs", "site"]
    assert summary["verdicts"]["Pairs (Phase 3)"] == "shelve it"
    assert summary["gates"]["TQQQ trend200"].startswith("OFF")
    assert (tmp_path / "results" / "rerun-summary.md").exists()
    assert "re-run summary" in summary_file.read_text()

    calls.clear()
    rerun.run_rerun(root=root, quick=True, skip_download=True,
                    out=tmp_path / "results", today=date(2026, 12, 29),
                    steps={**steps,
                           "data_as_of": stub("data_as_of", "2026-12-28")})
    assert calls == ["data_as_of", "watchlist", "moonshot", "docs",
                     "site"]


def test_workflow_yaml_parses_and_matches_commit_files():
    path = ROOT / "docs" / "rerun-studies.workflow.yaml"
    text = path.read_text(encoding="utf-8")
    doc = yaml.safe_load(text)
    # PyYAML parses the bare key `on` as boolean True.
    triggers = doc.get("on", doc.get(True))
    assert "workflow_dispatch" in triggers
    assert triggers["workflow_dispatch"]["inputs"]["mode"]["options"] == \
        ["full", "quick"]
    assert doc["permissions"] == {"contents": "write", "pages": "write"}
    assert doc["concurrency"]["group"] == "publish-site"
    job = doc["jobs"]["rerun"]
    assert job["timeout-minutes"] == 120
    # Commit-back list in YAML == COMMIT_FILES in code (no drift).
    for fname in rerun.COMMIT_FILES:
        assert fname in text, fname
    assert "[skip ci]" in text and "github-actions[bot]" in text
    assert "scripts/rerun_all.py" in text
    assert "gh-pages" in text and ".nojekyll" in text
    # The paste-target must NOT live under .github/ in this repo copy.
    assert not (ROOT / ".github" / "workflows"
                / "rerun-studies.yaml").exists()


def test_docs_have_markers():
    assert "<!-- rerun:verdicts:start -->" in \
        (ROOT / "README.md").read_text(encoding="utf-8")
    assert "<!-- rerun:moonshot:start -->" in \
        (ROOT / "docs" / "MOONSHOT.md").read_text(encoding="utf-8")
    assert (ROOT / "docs" / "RERUN.md").exists()

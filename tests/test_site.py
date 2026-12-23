"""Static snapshot site: demo honesty, rendering safety, publish shape.

No network. Real mode is exercised against a synthetic on-disk cache in
a tmp dir, the same way CI runs it after download-data.
"""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from dipbuyer.data.cache import PriceCache
from dipbuyer.site import (
    SCHEMA_VERSION,
    SiteBuildError,
    build_demo_snapshot,
    build_real_snapshot,
    render_html,
    write_site,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXED_TIME = "2026-12-23T00:00:00Z"


@pytest.fixture(scope="module")
def demo() -> dict:
    return build_demo_snapshot(generated_at=FIXED_TIME, source_commit="abc1234")


def test_demo_is_deterministic_and_labelled(demo):
    again = build_demo_snapshot(generated_at=FIXED_TIME, source_commit="abc1234")
    assert demo == again
    assert render_html(demo) == render_html(again)

    prov = demo["provenance"]
    assert prov["mode"] == "demo"
    assert prov["source_commit"] == "abc1234"
    assert "synthetic" in prov["source_note"].lower()
    assert all(c["ticker"].startswith("DEMO-") for c in demo["candidates"])

    page = render_html(demo)
    assert "<title>DEMO" in page
    assert "DEMO — synthetic data" in page
    assert "Snapshot, not live" in page


def test_provenance_fields_present(demo):
    assert demo["schema_version"] == SCHEMA_VERSION
    for field in (
        "mode", "generated_at", "source_commit", "data_as_of", "universe",
        "universe_size", "benchmark", "variant", "config_hash",
        "backtest_start", "backtest_end", "compare_variants", "warnings",
    ):
        assert field in demo["provenance"], field
    # Variant C row in the compare table matches the tear sheet.
    c_row = next(v for v in demo["variants"] if v["variant"] == "C")
    assert c_row["metrics"]["cagr"] == demo["backtest"]["metrics"]["cagr"]


def test_html_has_no_external_or_absolute_references(demo):
    page = render_html(demo)
    assert "http://" not in page
    assert "https://" not in page
    assert "<script" not in page.lower()
    assert not re.search(r'(?:href|src)="/', page)
    assert "url(" not in page
    assert 'href="snapshot.json"' in page  # relative: project-site safe
    assert len(page) < 500_000  # phone-friendly single file


def test_html_escapes_candidate_text(demo):
    evil = copy.deepcopy(demo)
    evil["candidates"][0]["ticker"] = 'DEMO-<script>alert("x")</script>'
    evil["candidates"][0]["name"] = "A & B <b>bold</b>"
    evil["candidates"][0]["reasons"] = ["<img src=x onerror=alert(1)>"]
    page = render_html(evil)
    assert "<script>alert" not in page
    assert "&lt;script&gt;" in page
    assert "A &amp; B &lt;b&gt;bold&lt;/b&gt;" in page
    assert "<img src=x" not in page


def test_write_site_writes_only_webpage_files(demo, tmp_path):
    keep = tmp_path / "keep.txt"
    keep.write_text("do not delete", encoding="utf-8")
    written = write_site(demo, tmp_path)
    assert sorted(p.name for p in written) == [
        ".nojekyll", "index.html", "snapshot.json",
    ]
    assert keep.read_text(encoding="utf-8") == "do not delete"
    assert (tmp_path / ".nojekyll").read_text(encoding="utf-8") == ""
    payload = json.loads((tmp_path / "snapshot.json").read_text(encoding="utf-8"))
    assert payload["schema_version"] == SCHEMA_VERSION
    assert payload["provenance"]["mode"] == "demo"
    # A clean output folder (what CI pushes to gh-pages) has exactly
    # the three webpage files and nothing else.
    clean = tmp_path / "clean"
    write_site(demo, clean)
    assert sorted(p.name for p in clean.iterdir()) == [
        ".nojekyll", "index.html", "snapshot.json",
    ]


def test_real_mode_fails_loudly_without_cache(tmp_path):
    with pytest.raises(SiteBuildError, match="download-data"):
        build_real_snapshot(
            config_dir=REPO_ROOT / "config",
            data_dir=tmp_path / "data",
            universe_name="sp500",
        )


def _synthetic_prices(ticker: str, seed: int, days: int = 620) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=days)
    returns = rng.normal(0.0009, 0.011, days)
    # Periodic sharp dips so the scanner/backtester have something to do.
    returns[::47] -= 0.045
    returns[1::47] -= 0.03
    closes = 120.0 * np.cumprod(1.0 + returns)
    opens = np.concatenate([[closes[0]], closes[:-1] * 0.999])
    return pd.DataFrame(
        {
            "date": dates,
            "ticker": ticker,
            "open": opens,
            "high": np.maximum(opens, closes) * 1.01,
            "low": np.minimum(opens, closes) * 0.99,
            "close": closes,
            "adj_close": closes,
            "volume": 3_000_000.0,
        }
    )


def test_real_mode_builds_from_cache_and_labels_seed_universe(tmp_path):
    config_dir = tmp_path / "config"
    (config_dir / "universes").mkdir(parents=True)
    (config_dir / "variants.yaml").write_text(
        "variants:\n  C:\n    description: test variant\n", encoding="utf-8"
    )
    constituents = pd.DataFrame(
        [
            {"ticker": t, "name": f"{t} Corp", "sector": "Tech",
             "exchange": "NASDAQ", "currency": "USD", "as_of": "2026-12-23",
             "effective_from": "", "effective_to": ""}
            for t in ("AAA", "BBB", "CCC")
        ]
    )
    constituents.to_csv(config_dir / "universes" / "sp500.csv", index=False)

    data_dir = tmp_path / "data"
    cache = PriceCache(data_dir / "cache")
    for i, ticker in enumerate(("AAA", "BBB", "CCC", "SPY")):
        cache.save(_synthetic_prices(ticker, seed=10 + i))

    snapshot = build_real_snapshot(
        config_dir=config_dir,
        data_dir=data_dir,
        universe_name="sp500",
        variant_name="C",
        compare_variants=["C"],
        generated_at=FIXED_TIME,
        source_commit="deadbee",
    )
    prov = snapshot["provenance"]
    assert prov["mode"] == "real"
    assert prov["source_commit"] == "deadbee"
    assert prov["universe_size"] == 3
    assert any("Seed universe" in w for w in prov["warnings"])
    assert snapshot["backtest"]["equity"]["dates"]
    assert snapshot["backtest"]["monthly_returns"]
    assert isinstance(snapshot["candidates"], list)

    page = render_html(snapshot)
    assert "Seed universe" in page
    assert "DEMO — synthetic data" not in page
    assert "http://" not in page and "https://" not in page


def test_publish_workflow_shape():
    workflow = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "publish-site.yml").read_text(
            encoding="utf-8"
        )
    )
    # PyYAML (YAML 1.1) parses the `on:` key as boolean True.
    triggers = workflow.get("on", workflow.get(True))
    assert set(triggers) == {"push", "workflow_dispatch"}
    assert triggers["push"]["branches"] == ["main"]
    inputs = triggers["workflow_dispatch"]["inputs"]
    assert inputs["mode"]["default"] == "real"
    assert workflow["permissions"] == {"contents": "write", "pages": "write"}
    assert workflow["concurrency"]["group"] == "publish-site"
    assert workflow["concurrency"]["cancel-in-progress"] is True

    text = (REPO_ROOT / ".github" / "workflows" / "publish-site.yml").read_text(
        encoding="utf-8"
    )
    # Publishes only to gh-pages, never back to main (no self-trigger),
    # and uses no third-party deploy action / artifact deploy flow.
    assert "gh-pages" in text
    assert "git push --force" in text
    assert "upload-pages-artifact" not in text
    assert "deploy-pages" not in text
    assert "peaceiris" not in text


def test_results_folder_convention():
    gitignore = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "\nresults/\n" in gitignore
    assert not (REPO_ROOT / "results" / ".gitkeep").exists()

    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "build_site", REPO_ROOT / "scripts" / "build_site.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    args = module.build_parser().parse_args(["--demo"])
    assert args.out == Path("results")

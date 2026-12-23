"""Deterministic synthetic DEMO dataset for exploring the viewer offline.

Everything here is fabricated on purpose and labelled as such: fictional
tickers/names, seeded random-walk prices with occasional panic drops that
partially bounce (so the dip-buying pattern actually appears), quarterly
fundamentals snapshots, and a synthetic earnings calendar. It exists so
every viewer page can be explored before any real data is downloaded —
and so tests/app smoke runs never touch the network.

Demo data must never be mixed with real caches. The viewer keeps the
two modes fully separate and banners DEMO mode on every page.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

import numpy as np
import pandas as pd

from dipbuyer.config import StrategyConfig
from dipbuyer.data.provider import (
    EarningsRecord,
    FundamentalsRecord,
    RecordEarningsProvider,
    RecordFundamentalsProvider,
)

DEMO_LABEL = "DEMO / SYNTHETIC DATA — fictional companies, simulated prices"
DEMO_SEED = 20261227  # chosen so first open shows candidates + breadth
DEMO_BENCHMARK = "DIDX"

_SECTORS = {
    "Technology": ["NWND", "QBIT", "HELX", "VCTR", "ORBT", "PXEL"],
    "Energy": ["SOLR", "GEOT", "HYDR", "WIND", "FLRE", "CRBN"],
    "Financials": ["BNKO", "LNDR", "INSU", "PAYX", "CRDT", "ASST"],
    "Health Care": ["MEDX", "GENE", "CARE", "PHRM", "DIAG", "SURJ"],
    "Consumer": ["SHOP", "FOOD", "TRVL", "HOME", "WEAR", "PLAY"],
    "Materials": ["MINE", "STLZ", "LMBR", "CHEM", "GOLD", "COPR"],
}
_NAMES = {
    "NWND": "Northwind Systems", "QBIT": "Qubit Labs", "HELX": "Helix Cloud",
    "VCTR": "Vector Chips", "ORBT": "Orbital Networks", "PXEL": "Pixel Works",
    "SOLR": "Solaris Energy", "GEOT": "Geothermal Co", "HYDR": "Hydro Power",
    "WIND": "Windward Renewables", "FLRE": "Flare Gas", "CRBN": "Carbon Capture",
    "BNKO": "Banko Financial", "LNDR": "Lender Group", "INSU": "Insure Mutual",
    "PAYX": "PayExchange", "CRDT": "Credit Union Co", "ASST": "Asset Managers",
    "MEDX": "Medex Devices", "GENE": "Geneworks", "CARE": "Care Hospitals",
    "PHRM": "Pharma Nova", "DIAG": "Diagnostics Inc", "SURJ": "Surgical Robotics",
    "SHOP": "Shopfront Retail", "FOOD": "Foodbasket", "TRVL": "Travelio",
    "HOME": "Homestead Living", "WEAR": "Wearables Co", "PLAY": "Playtime Games",
    "MINE": "Minecorp", "STLZ": "Steelz", "LMBR": "Lumberline",
    "CHEM": "Chemworks", "GOLD": "Goldridge Mining", "COPR": "Copperline",
}


@dataclass
class DemoData:
    prices: pd.DataFrame
    benchmark_prices: pd.DataFrame
    constituents: pd.DataFrame
    fundamentals_provider: RecordFundamentalsProvider
    earnings_provider: RecordEarningsProvider
    label: str = DEMO_LABEL
    benchmark_ticker: str = DEMO_BENCHMARK
    universe_name: str = "demo"
    min_dollar_volume: float = 1_000_000.0


def _price_frame(
    ticker: str, dates: pd.DatetimeIndex, closes: np.ndarray,
    rng: np.random.Generator, base_volume: float,
) -> pd.DataFrame:
    gaps = 1.0 + rng.normal(0, 0.001, len(closes) - 1)
    opens = np.concatenate([[closes[0]], closes[:-1] * gaps])
    spread = np.abs(rng.normal(0.006, 0.003, len(closes)))
    high = np.maximum(opens, closes) * (1.0 + spread)
    low = np.minimum(opens, closes) * (1.0 - spread)
    # Weak closes on down days (IBS < 0.5) and strong closes on up days,
    # like real capitulation/bounce days.
    down = closes < opens
    low = np.where(down, np.minimum(low, closes * (1.0 - spread * 0.25)), low)
    high = np.where(~down, np.maximum(high, closes * (1.0 + spread * 0.25)), high)
    volume = base_volume * np.exp(rng.normal(0, 0.35, len(closes)))
    volume = np.where(np.abs(np.diff(np.concatenate([[closes[0]], closes]))) / closes > 0.03,
                      volume * 1.9, volume)  # capitulation volume spikes
    return pd.DataFrame({
        "date": dates, "ticker": ticker, "open": opens, "high": high,
        "low": low, "close": closes, "adj_close": closes, "volume": volume,
    })


def make_demo_data(seed: int = DEMO_SEED, days: int = 650) -> DemoData:
    """Seeded synthetic universe: 36 fictional stocks + a demo index."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end=pd.Timestamp("2026-12-22"), periods=days)

    market = rng.normal(0.0008, 0.009, days)
    # One broad drawdown episode so regime scaling / drawdowns show up.
    crash_start = days - 430
    market[crash_start:crash_start + 25] += rng.normal(-0.004, 0.012, 25)
    bench_close = 400.0 * np.exp(np.cumsum(market))
    benchmark = _price_frame(DEMO_BENCHMARK, dates, bench_close, rng, 80_000_000)

    frames: list[pd.DataFrame] = []
    constituents: list[dict] = []
    fundamentals: list[FundamentalsRecord] = []
    earnings: list[EarningsRecord] = []
    tickers = [t for group in _SECTORS.values() for t in group]
    for i, ticker in enumerate(tickers):
        sector = next(s for s, group in _SECTORS.items() if ticker in group)
        # A few falling knives (negative drift) and a few quality names.
        quality_tier = i % 6  # 0 = weakest ... 5 = strongest, per sector slot
        drift = -0.0002 + 0.00035 * quality_tier + rng.normal(0, 0.00015)
        vol = rng.uniform(0.011, 0.024)
        beta = rng.uniform(0.6, 1.5)
        sector_shock = rng.normal(0, 0.004, days)
        rets = drift + beta * market + sector_shock + rng.normal(0, vol, days)
        # Panic episodes: 2-day drops, then a partial bounce over ~4 days.
        # Stronger companies bounce more — the pattern the strategy trades.
        n_panics = int(rng.integers(6, 13))
        panic_starts = [int(rng.integers(230, days - 12)) for _ in range(n_panics)]
        for start in panic_starts:
            drop = rng.uniform(0.04, 0.07)
            rets[start] -= drop * 0.6
            if start + 1 < days:
                rets[start + 1] -= drop * 0.4
            bounce = drop * rng.uniform(0.3, 0.5 + 0.09 * quality_tier)
            for k in range(4):
                if start + 2 + k < days:
                    rets[start + 2 + k] += bounce / 4.0
        # Stage fresh panics ending today in one strong name per sector
        # (slot 4) so the Today page has live candidates on first open;
        # two of them panicked 2 days ago and are already bouncing
        # (near misses / exit examples). Forced returns, not nudges, so
        # the staging survives the random noise around them.
        if ticker in {"ORBT", "CRBN", "CRDT", "DIAG"}:
            rets[-2] = -0.045
            rets[-1] = -0.035
        elif ticker in {"WEAR", "GOLD"}:
            rets[-4] = -0.045
            rets[-3] = -0.035
            rets[-2] = 0.02
            rets[-1] = 0.015
        start_price = float(rng.uniform(25, 320))
        closes = start_price * np.exp(np.cumsum(rets))
        base_volume = float(rng.uniform(400_000, 6_000_000))
        frames.append(_price_frame(ticker, dates, closes, rng, base_volume))
        constituents.append({
            "ticker": ticker, "name": f"{_NAMES[ticker]} (DEMO)",
            "sector": sector, "exchange": "DEMO", "currency": "USD",
            "as_of": str(dates[-1].date()), "effective_from": "", "effective_to": "",
        })
        # Quarterly fundamentals snapshots (point-in-time as_of dates).
        # Weakest tier in each sector has no records: quality unknown.
        if quality_tier > 0:
            for q in range(200, days, 63):
                as_of = dates[q].date()
                fundamentals.append(FundamentalsRecord(
                    ticker=ticker, as_of=as_of, fetched_at=as_of,
                    roe=float(-0.04 + 0.05 * quality_tier + rng.normal(0, 0.02)),
                    roa=float(-0.02 + 0.025 * quality_tier + rng.normal(0, 0.01)),
                    profit_margin=float(-0.03 + 0.045 * quality_tier
                                        + rng.normal(0, 0.015)),
                    debt_to_equity=float(max(0.1, 3.4 - 0.55 * quality_tier
                                             + rng.normal(0, 0.3))),
                    free_cash_flow=float((quality_tier - 1.5) * 2.5e8
                                         + rng.normal(0, 8e7)),
                    revenue_growth=float(-0.05 + 0.04 * quality_tier
                                         + rng.normal(0, 0.03)),
                    source="demo-synthetic",
                ))
        # Quarterly earnings, announced ~3 weeks ahead.
        offset = int(rng.integers(0, 63))
        for q in range(210 + offset, days + 63, 63):
            earnings_day = dates[min(q, days - 1)].date() + timedelta(
                days=max(0, q - (days - 1))
            )
            earnings.append(EarningsRecord(
                ticker=ticker, earnings_date=earnings_day,
                fetched_at=earnings_day - timedelta(days=21),
                known_from=earnings_day - timedelta(days=21),
                source="demo-synthetic",
            ))

    return DemoData(
        prices=pd.concat(frames, ignore_index=True),
        benchmark_prices=benchmark,
        constituents=pd.DataFrame(constituents),
        fundamentals_provider=RecordFundamentalsProvider(fundamentals),
        earnings_provider=RecordEarningsProvider(earnings),
    )


def demo_snapshot_history(
    demo: DemoData,
    config: StrategyConfig,
    *,
    every: int = 5,
    lookback_days: int = 320,
) -> pd.DataFrame:
    """Historical demo snapshots (for Signal Lab) under one variant.

    Snapshots are computed with only data available on each date
    (indicators are causal; fundamentals/earnings providers enforce
    point-in-time), exactly like saved real snapshots.
    """
    from dipbuyer.signals import compute_indicator_frame, snapshot_for_date

    indicators = compute_indicator_frame(
        demo.prices, demo.benchmark_prices, config.rsi_period
    )
    all_dates = pd.DatetimeIndex(sorted(demo.prices["date"].unique()))
    sample_dates = all_dates[-lookback_days::every]
    frames = []
    for day in sample_dates:
        snapshot = snapshot_for_date(
            indicators, demo.constituents, config, demo.min_dollar_volume,
            as_of=day,
            fundamentals_provider=demo.fundamentals_provider,
            earnings_provider=demo.earnings_provider,
            light=True,
        )
        snapshot["snapshot_as_of"] = str(pd.Timestamp(day).date())
        snapshot["snapshot_variant"] = config.name
        snapshot["snapshot_universe"] = "demo"
        frames.append(snapshot)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def synthetic_path(
    *,
    drop_pct: float = 0.09,
    trend_pct_per_day: float = 0.0015,
    volatility: float = 0.012,
    seed: int = 7,
    days: int = 300,
    dip_start_offset: int = 12,
) -> pd.DataFrame:
    """One fictional stock: uptrend, sharp dip near the end, then bounce.

    Powers the Learn playground sliders. Deterministic for a given seed.
    """
    rng = np.random.default_rng(seed)
    rets = rng.normal(trend_pct_per_day, volatility, days)
    dip_start = days - dip_start_offset
    rets[dip_start] -= drop_pct * 0.6
    rets[dip_start + 1] -= drop_pct * 0.4
    for k in range(5):
        if dip_start + 2 + k < days:
            rets[dip_start + 2 + k] += drop_pct * 0.16
    closes = 100.0 * np.exp(np.cumsum(rets))
    dates = pd.bdate_range(end=pd.Timestamp("2026-12-22"), periods=days)
    return _price_frame("DEMO", dates, closes, rng, 2_000_000)

"""Master watchlist of matched pairs + plain-English opportunity status.

The watchlist (config/watchlist.csv, tracked and user-editable) is the
app's centre: every watched pair is checked on every scan, not one pair
at a time.  Seeded with the 30 pre-registered pairs; new pairs found on
the Explore page (pair discovery) can be added, marked exploratory until
their confirmation date.

Opportunity definition (same everywhere — app, CLI, site): the pair is
qualified (formation gates) AND the spread z-score has freshly crossed
|z| >= 2.0.  Action wording is buy the laggard / sell the leader
(long-only primary; market-neutral was shelved for real money).
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd

from dipbuyer.pairs import PairDef

WATCHLIST_COLUMNS = ["group", "ticker_a", "ticker_b", "status", "source",
                     "date_added", "date_promoted", "exploratory_until",
                     "note"]
# status: "tracked" = main Watchlist page; "explore" = candidate pool
# (Find new pairs page).  Moves between them are one click in the local
# app and persist here immediately.  A parallel research PR may also
# drop pairs into config/candidate-pairs.csv (same columns, status
# ignored) — they appear in the Explore pool with no code change.

SHELVED_NOTE = ("Paper/research signals only — the pairs sleeve is "
                "shelved for real money (see Phase 3 verdict).")


@dataclass(frozen=True)
class WatchlistEntry:
    group: str
    ticker_a: str
    ticker_b: str
    source: str = "preregistered"  # preregistered | discovery | manual | research
    date_added: str = ""
    exploratory_until: str = ""
    note: str = ""
    status: str = "tracked"  # tracked (main page) | explore (candidate pool)
    date_promoted: str = ""

    @property
    def pair_id(self) -> str:
        return f"{self.ticker_a}/{self.ticker_b}"

    @property
    def key(self) -> frozenset:
        return frozenset((self.ticker_a, self.ticker_b))

    def to_pair_def(self) -> PairDef:
        return PairDef(group=self.group, ticker_a=self.ticker_a,
                       ticker_b=self.ticker_b, mode=self.source)


def load_watchlist(path: str | Path) -> list[WatchlistEntry]:
    """Load config/watchlist.csv. Missing file -> empty list (caller seeds)."""
    path = Path(path)
    if not path.exists():
        return []
    df = pd.read_csv(path, dtype=str).fillna("")
    entries = []
    for row in df.to_dict("records"):
        a = str(row.get("ticker_a", "")).strip()
        b = str(row.get("ticker_b", "")).strip()
        if not a or not b:
            continue
        entries.append(WatchlistEntry(
            group=str(row.get("group", "")).strip(), ticker_a=a, ticker_b=b,
            source=str(row.get("source", "manual")).strip() or "manual",
            date_added=str(row.get("date_added", "")).strip(),
            exploratory_until=str(row.get("exploratory_until", "")).strip(),
            note=str(row.get("note", "")).strip(),
            status=(str(row.get("status", "")).strip() or "tracked"),
            date_promoted=str(row.get("date_promoted", "")).strip(),
        ))
    return entries


def seed_watchlist(path: str | Path, pairs: list[PairDef],
                   *, date_added: str = "2026-12-23") -> list[WatchlistEntry]:
    """Write the seeded watchlist (30 pre-registered pairs) if absent."""
    path = Path(path)
    existing = load_watchlist(path)
    if existing:
        return existing
    entries = [WatchlistEntry(group=p.group, ticker_a=p.ticker_a,
                              ticker_b=p.ticker_b, source="preregistered",
                              date_added=date_added, status="tracked",
                              date_promoted=date_added) for p in pairs]
    _write_watchlist(path, entries)
    return entries


def _write_watchlist(path: Path, entries: list[WatchlistEntry]) -> None:
    """Atomic write (temp file + replace): a crash never truncates the
    user's tracked choices; the result stays plain git-diffable CSV."""
    import os
    import tempfile

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=WATCHLIST_COLUMNS)
            writer.writeheader()
            for e in entries:
                writer.writerow({c: getattr(e, c) for c in WATCHLIST_COLUMNS})
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def add_to_watchlist(path: str | Path, *, group: str, ticker_a: str,
                     ticker_b: str, source: str = "discovery",
                     date_added: str | None = None,
                     exploratory_until: str = "",
                     note: str = "",
                     status: str = "tracked") -> tuple[WatchlistEntry, bool]:
    """Append a pair; dedupes on the unordered ticker pair.

    Returns (entry, added).  If already watched, returns the existing
    entry and False — the file is left unchanged.
    """
    entries = load_watchlist(path)
    key = frozenset((ticker_a, ticker_b))
    for entry in entries:
        if entry.key == key:
            return entry, False
    today = date_added or date.today().isoformat()
    entry = WatchlistEntry(
        group=group, ticker_a=ticker_a, ticker_b=ticker_b, source=source,
        date_added=today, exploratory_until=exploratory_until, note=note,
        status=status,
        date_promoted=today if status == "tracked" else "")
    entries.append(entry)
    _write_watchlist(Path(path), entries)
    return entry, True


def classify_watchlist(scan: pd.DataFrame,
                       entries: list[WatchlistEntry]) -> pd.DataFrame:
    """Add plain status/action/why to a pairs_scan frame, sorted with
    opportunities first.  One row per watched pair — all checked."""
    by_pair = {e.pair_id: e for e in entries}
    by_key = {e.key: e for e in entries}
    rows = []
    for _, row in scan.iterrows():
        entry = by_pair.get(row["pair"]) or by_key.get(
            frozenset(str(row["pair"]).split("/")))
        z = row.get("z")
        z_ok = z is not None and pd.notna(z)
        laggard, leader = row.get("laggard", ""), row.get("leader", "")
        if row.get("signal"):
            rank, status = 0, "OPPORTUNITY"
            action = f"Buy {laggard} (laggard) / sell {leader} (leader)"
            why = (f"{laggard} is {abs(z):.1f}σ cheap vs {leader} — fresh "
                   f"cross past 2σ in a qualified pair"
                   + (f"; {row['status']}" if row.get("status") else ""))
        elif not row.get("qualified"):
            rank, status, action = 3, "Not qualified", "No action"
            why = str(row.get("qualification", "formation gates failed"))
        elif z_ok and abs(z) >= 2.0:
            rank, status, action = 1, "Watching — stretched, not fresh", "Wait"
            why = (f"{laggard} is {abs(z):.1f}σ cheap vs {leader}, but the "
                   "cross is not fresh (stale extreme)")
        elif z_ok and abs(z) >= 1.5:
            rank, status, action = 1, "Watching — getting stretched", "Wait"
            why = f"{laggard} is {abs(z):.1f}σ cheap vs {leader}"
        else:
            rank, status, action = 2, "No signal", "No action"
            why = (f"Relative price near normal (z={z:+.2f})" if z_ok
                   else "No price data cached")
        rows.append({
            **row.to_dict(), "rank": rank, "plain_status": status,
            "action": action, "why": why,
            "source": entry.source if entry else "",
            "exploratory_until": entry.exploratory_until if entry else "",
            "last_checked": row.get("as_of", ""),
        })
    frame = pd.DataFrame(rows)
    if len(frame):
        frame = frame.sort_values(
            ["rank", "z"], key=lambda s: s.abs() if s.name == "z" else s,
            ascending=[True, False]).reset_index(drop=True)
    return frame


def _find(entries: list[WatchlistEntry], pair: str) -> WatchlistEntry:
    key = frozenset(pair.replace("-", "/").split("/"))
    for entry in entries:
        if entry.key == key:
            return entry
    raise KeyError(f"Pair {pair!r} is not in the watchlist/candidate pool")


def set_status(path: str | Path, pair: str, status: str,
               *, on: str | None = None) -> WatchlistEntry:
    """Promote (tracked) or demote (explore) one pair, persisted now.

    Demoting keeps the row (history/source/notes) in the candidate
    pool — nothing is deleted, so moves are reversible both ways.
    """
    if status not in ("tracked", "explore"):
        raise ValueError(f"status must be tracked|explore, got {status!r}")
    from dataclasses import replace

    entries = load_watchlist(path)
    current = _find(entries, pair)
    updated = replace(
        current, status=status,
        date_promoted=(on or date.today().isoformat())
        if status == "tracked" else current.date_promoted)
    entries = [updated if e.key == current.key else e for e in entries]
    _write_watchlist(Path(path), entries)
    return updated


def promote(path: str | Path, pair: str, **kw) -> WatchlistEntry:
    """Move a candidate onto the main tracker page."""
    return set_status(path, pair, "tracked", **kw)


def demote(path: str | Path, pair: str, **kw) -> WatchlistEntry:
    """Move a tracked pair back to the Explore candidate pool."""
    return set_status(path, pair, "explore", **kw)


def set_status_many(path: str | Path, pairs: list[str],
                    status: str) -> list[WatchlistEntry]:
    """Bulk promote/demote in one atomic write."""
    from dataclasses import replace

    entries = load_watchlist(path)
    keys = {frozenset(p.split("/")) for p in pairs}
    today = date.today().isoformat()
    out = []
    new_entries = []
    for e in entries:
        if e.key in keys:
            e = replace(e, status=status,
                        date_promoted=today if status == "tracked"
                        else e.date_promoted)
            out.append(e)
        new_entries.append(e)
    if len(out) != len(keys):
        missing = keys - {e.key for e in out}
        raise KeyError(f"Pairs not in watchlist: {sorted(missing)}")
    _write_watchlist(Path(path), new_entries)
    return out


def load_candidate_pool(config_dir: str | Path) -> list[WatchlistEntry]:
    """Explore pool = watchlist rows status=explore PLUS any pairs in
    config/candidate-pairs.csv (research drops; no code change needed).
    Watchlist rows win on duplicates (they carry Logan's move history).
    """
    config_dir = Path(config_dir)
    entries = load_watchlist(config_dir / "watchlist.csv")
    pool = [e for e in entries if e.status == "explore"]
    seen = {e.key for e in entries}
    extra = config_dir / "candidate-pairs.csv"
    if extra.exists():
        for entry in load_watchlist(extra):
            if entry.key not in seen:
                from dataclasses import replace

                pool.append(replace(entry, status="explore",
                                    source=entry.source or "research"))
                seen.add(entry.key)
    return pool


def tracked_entries(config_dir: str | Path) -> list[WatchlistEntry]:
    return [e for e in load_watchlist(Path(config_dir) / "watchlist.csv")
            if e.status == "tracked"]

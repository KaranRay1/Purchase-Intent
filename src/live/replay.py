"""Streams real REES46 test-period visits back as live background shoppers.

The visits come from ``results/demo/<mode>/replay_sessions.parquet`` (``scripts/live_build_replay.py``):
whole visits from the test period, which the models never trained on, with their real outcome.

* New visits start at ``sessions_per_minute``; the file is cycled when it runs out.
* Clicks are *delivered* faster than they happened (``speed``, at most ``max_gap_sec`` apart) so
  the store stays lively, but the model sees each visit's **real timing**: its event times are
  the original ones moved forward by whole weeks, which keeps the weekday, the hour and every gap
  as in the data. Live scores therefore match what the model would have said at the time.
* A purchase in the data ends the visit as a purchase (feedback ``true``); a visit that runs out
  of clicks ends without one (feedback ``false``).

``tick(now)`` does one step and is what the tests drive; ``run()`` is the asyncio loop the API
starts in the background.
"""

from __future__ import annotations

import asyncio
import heapq
import itertools
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping

import polars as pl

from src.live.tracker import VisitTracker

WEEK = timedelta(days=7)


class Replayer:
    def __init__(self, sessions: pl.DataFrame, tracker: VisitTracker, sessions_per_minute: float = 12,
                 speed: float = 6, max_gap_sec: float = 20, wall_start: datetime | None = None) -> None:
        self.tracker = tracker
        self.interval = 60.0 / max(sessions_per_minute, 1e-6)
        self.speed, self.max_gap = max(speed, 1e-6), max_gap_sec
        self.sessions = [g.sort("event_time").to_dicts() for _, g in
                         sessions.group_by("user_session", maintain_order=True)]
        if not self.sessions:
            raise ValueError("no sessions to replay")
        self._order = itertools.cycle(range(len(self.sessions)))
        self._queue: list[tuple[float, int, str, dict[str, Any], datetime]] = []   # (due, n, visit, event, model_time)
        self._tie = itertools.count()
        self._next_start: float | None = None
        self._cycle = 0
        self._started = 0
        self.wall_start = wall_start
        self.running = False
        self._finished: set[str] = set()                     # visits that bought: later clicks are ignored

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any], tracker: VisitTracker) -> "Replayer | None":
        from src.serving.results import demo_dir

        rc = ((cfg.get("live") or {}).get("replay") or {})
        path = Path(demo_dir(cfg)) / "replay_sessions.parquet"
        if not rc.get("enabled", True) or not path.exists():
            return None
        return cls(pl.read_parquet(path), tracker, rc.get("sessions_per_minute", 12), rc.get("speed", 6),
                   rc.get("max_gap_sec", 20))

    # ------------------------------------------------------------------ scheduling
    def _start_one(self, now: float) -> None:
        i = next(self._order)
        if i == 0:
            self._cycle += 1
        events = self.sessions[i]
        vid = f"replay-{self._cycle}-{events[0]['user_session'][:12]}"
        t0: datetime = events[0]["event_time"]
        wall = self.wall_start or datetime.now(timezone.utc)
        shift = WEEK * max(0, (wall - t0) // WEEK)            # whole weeks: weekday, hour and gaps unchanged
        due, prev = now, t0
        for e in events:
            gap = (e["event_time"] - prev).total_seconds()
            due += min(gap / self.speed, self.max_gap)
            prev = e["event_time"]
            heapq.heappush(self._queue, (due, next(self._tie), vid, e, e["event_time"] + shift))
        heapq.heappush(self._queue, (due + 0.001, next(self._tie), vid, {"event_type": "_end"}, t0))
        self._started += 1

    def tick(self, now: float | None = None) -> int:
        """Start the visits that are due and deliver the clicks that are due; returns clicks delivered."""
        now = time.monotonic() if now is None else now
        if self._next_start is None:
            self._next_start = now
        while self._next_start <= now:
            self._start_one(self._next_start)
            self._next_start += self.interval
        done = 0
        while self._queue and self._queue[0][0] <= now:
            _, _, vid, e, model_time = heapq.heappop(self._queue)
            done += self._deliver(vid, e, model_time)
        return done

    def _deliver(self, vid: str, e: dict[str, Any], model_time: datetime) -> int:
        kind = e["event_type"]
        v = self.tracker.get(vid)
        if kind == "_end":
            if v is not None and not v.purchased:
                self.tracker.end(vid)
            self._finished.discard(vid)
            return 0
        if v is not None and v.purchased:
            return 0
        if kind == "purchase":
            self._finished.add(vid)                           # nothing after a purchase is scored
            if v is None:                                     # bought before any click: not a scorable visit
                return 0
            self.tracker.purchase(vid, value=float(e["price"]), source="replay")
            return 1
        if vid in self._finished:
            return 0
        self.tracker.click(vid, kind, e, source="replay", event_time=model_time)
        return 1

    # ------------------------------------------------------------------ background loop
    async def run(self, step: float = 0.25) -> None:
        self.running = True
        try:
            while self.running:
                await asyncio.to_thread(self.tick)
                await asyncio.sleep(step)
        finally:
            self.running = False

    def stop(self) -> None:
        self.running = False

    def status(self) -> dict[str, Any]:
        return {"running": self.running, "sessions_in_file": len(self.sessions), "started": self._started,
                "cycle": self._cycle, "sessions_per_minute": round(60 / self.interval, 2), "speed": self.speed,
                "queued_clicks": len(self._queue)}

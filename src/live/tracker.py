"""Follows every visit click by click and scores it the moment it reaches K clicks.

A visit is the REES46 ``user_session``: the clicks of one browser until it is idle for
``live.visit_timeout_min``. Views and add-to-carts are the model's input; a purchase ends the
scoring (as in training, the prediction is about a purchase *after* the first K clicks).

* At K = 3, 5 and 10 clicks (``live.ks``) the visit is scored by that K's registered champion
  through the API's own scoring path, so it is logged with its features like any API call.
* When the visit buys, every score it received is reported back as ``purchased = true``; when it
  ends without buying, as ``false``. That is the labelled live data the monitor needs.
* Every scored visit and every purchase goes into a numbered feed that the live operations page
  streams (Server-Sent Events), and into running counters, including conversion by intent level
  once visits have ended: the live check that "high intent" visits really buy more.

State is in memory (one process). A multi-server deployment would keep the same structure in
Redis; only this class would change.
"""

from __future__ import annotations

import threading
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable

Scorer = Callable[[int, list[dict[str, Any]], str], "dict[str, Any] | None"]
Feedback = Callable[[str, bool], None]
LEVELS = ("high", "warm", "browsing")


def _now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class Visit:
    id: str
    source: str                                          # "web" (a real visitor) or "replay"
    started: datetime
    last_seen: float                                     # time.monotonic() of the last click
    events: list[dict[str, Any]] = field(default_factory=list)     # view / cart clicks: the model input
    scores: dict[int, dict[str, Any]] = field(default_factory=dict)  # K -> score response
    cart: dict[int, dict[str, Any]] = field(default_factory=dict)    # product_id -> {product, qty} (web)
    purchased: bool = False
    ended: bool = False
    order_value: float = 0.0

    @property
    def latest(self) -> dict[str, Any] | None:
        return self.scores[max(self.scores)] if self.scores else None

    def summary(self, ks: tuple[int, ...]) -> dict[str, Any]:
        nxt = next((k for k in ks if k > len(self.events)), None)
        return {"visit_id": self.id, "clicks": len(self.events), "next_k": None if self.purchased else nxt,
                "score": self.latest, "purchased": self.purchased,
                "cart": [{"product_id": pid, "qty": it["qty"], **{k: it["product"].get(k) for k in
                          ("name", "price", "category_code", "brand")}} for pid, it in self.cart.items()],
                "cart_value": round(sum(it["qty"] * it["product"]["price"] for it in self.cart.values()), 2)}


class VisitTracker:
    """Thread-safe: called from API worker threads (website) and the replay loop."""

    def __init__(self, scorer: Scorer, feedback: Feedback | None = None, ks: tuple[int, ...] = (3, 5, 10),
                 timeout_sec: float = 1800, max_events: int = 200, feed_size: int = 500,
                 max_visits: int = 100_000) -> None:
        self.scorer, self.feedback = scorer, feedback
        self.ks, self.timeout, self.max_events, self.max_visits = tuple(sorted(ks)), timeout_sec, max_events, max_visits
        self.visits: dict[str, Visit] = {}
        self.feed: deque[dict[str, Any]] = deque(maxlen=feed_size)
        self.seq = 0
        self.counts: Counter = Counter()
        self.by_intent: dict[str, Counter] = {lvl: Counter() for lvl in LEVELS}   # ended visits: n, bought
        self.started_at = _now()
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ visits
    def visit(self, visit_id: str, source: str = "web") -> Visit:
        with self._lock:
            v = self.visits.get(visit_id)
            if v is None:
                if len(self.visits) >= self.max_visits:
                    self.sweep(force_oldest=len(self.visits) - self.max_visits + 1)
                v = Visit(visit_id, source, _now(), time.monotonic())
                self.visits[visit_id] = v
                self.counts[f"visits_{source}"] += 1
            return v

    def get(self, visit_id: str) -> Visit | None:
        return self.visits.get(visit_id)

    # ------------------------------------------------------------------ clicks
    def click(self, visit_id: str, event_type: str, product: dict[str, Any], source: str = "web",
              event_time: datetime | None = None) -> dict[str, Any]:
        """Record a view or cart click; score the visit if it just reached a K. Returns the visit summary."""
        if event_type not in ("view", "cart"):
            raise ValueError("clicks are 'view' or 'cart'; use purchase() for an order")
        with self._lock:
            v = self.visit(visit_id, source)
            v.last_seen = time.monotonic()
            if v.ended or len(v.events) >= self.max_events:
                return v.summary(self.ks)
            v.events.append({"event_time": (event_time or _now()).isoformat(), "event_type": event_type,
                             "product_id": int(product["product_id"]), "category_id": int(product.get("category_id") or 0),
                             "category_code": product.get("category_code") or "unknown",
                             "brand": product.get("brand") or "unknown", "price": float(product["price"])})
            if event_type == "cart" and source == "web":
                item = v.cart.setdefault(int(product["product_id"]), {"product": product, "qty": 0})
                item["qty"] += 1
            self.counts[f"clicks_{source}"] += 1
            n = len(v.events)
            due = n in self.ks and n not in v.scores and not v.purchased
            snapshot = list(v.events)
        if due:
            res = self.scorer(n, snapshot, source)               # outside the lock: ~5 ms of model time
            if res is not None:
                with self._lock:
                    v.scores[n] = res
                    self.counts[f"scored_{source}"] += 1
                    self.counts[f"flagged_{source}"] += int(bool(res.get("buyer")))
                    self._publish("scored", v, k=n, score=res)
        with self._lock:
            return v.summary(self.ks)

    def remove_from_cart(self, visit_id: str, product_id: int) -> dict[str, Any]:
        with self._lock:
            v = self.visit(visit_id)
            v.cart.pop(int(product_id), None)
            return v.summary(self.ks)

    def purchase(self, visit_id: str, value: float | None = None, source: str = "web") -> dict[str, Any]:
        """The visit bought: report ``purchased = true`` for every score it got, and end it."""
        with self._lock:
            v = self.visit(visit_id, source)
            if v.purchased:
                return v.summary(self.ks)
            v.purchased, v.last_seen = True, time.monotonic()
            v.order_value = float(value if value is not None else sum(
                it["qty"] * it["product"]["price"] for it in v.cart.values()))
            self.counts[f"purchases_{source}"] += 1
            self.counts[f"revenue_{source}"] += v.order_value
            self._publish("purchase", v, value=round(v.order_value, 2))
            ids = [s["request_id"] for s in v.scores.values() if s.get("request_id")]
            summary = v.summary(self.ks)
        self._send_feedback(ids, True)
        self.end(visit_id)
        return summary

    def end(self, visit_id: str) -> None:
        """End a visit; without a purchase its scores are reported as ``purchased = false``."""
        with self._lock:
            v = self.visits.pop(visit_id, None)
            if v is None or v.ended:
                return
            v.ended = True
            ids = [] if v.purchased else [s["request_id"] for s in v.scores.values() if s.get("request_id")]
            if v.latest is not None:
                c = self.by_intent[v.latest["intent"]]
                c["visits"] += 1
                c["bought"] += int(v.purchased)
                c[f"visits_{v.source}"] += 1
                c[f"bought_{v.source}"] += int(v.purchased)
        self._send_feedback(ids, False)

    def sweep(self, now: float | None = None, force_oldest: int = 0) -> int:
        """End visits idle for longer than the timeout (and, if asked, the ``force_oldest`` oldest ones)."""
        now = time.monotonic() if now is None else now
        with self._lock:
            idle = [vid for vid, v in self.visits.items() if now - v.last_seen > self.timeout]
            if force_oldest:
                rest = sorted((v.last_seen, vid) for vid, v in self.visits.items() if vid not in idle)
                idle += [vid for _, vid in rest[:force_oldest]]
        for vid in idle:
            self.end(vid)
        return len(idle)

    def _send_feedback(self, request_ids: list[str], purchased: bool) -> None:
        if self.feedback is None:
            return
        for rid in request_ids:
            try:
                self.feedback(rid, purchased)
            except Exception:                                  # feedback must never break a visit
                pass

    # ------------------------------------------------------------------ feed + stats
    def _publish(self, kind: str, v: Visit, **data: Any) -> None:
        self.seq += 1
        last = v.events[-1] if v.events else {}
        self.feed.append({"seq": self.seq, "ts": _now().isoformat(timespec="seconds"), "kind": kind,
                          "visit": v.id[-8:], "source": v.source, "clicks": len(v.events),
                          "product": {k: last.get(k) for k in ("category_code", "brand", "price")}, **data})

    def since(self, seq: int) -> list[dict[str, Any]]:
        with self._lock:
            return [x for x in self.feed if x["seq"] > seq]

    def stats(self) -> dict[str, Any]:
        with self._lock:
            c = self.counts
            active = Counter(v.source for v in self.visits.values())
            intents = Counter(v.latest["intent"] for v in self.visits.values() if v.latest is not None)
            conv = []
            for lvl in LEVELS:
                b = self.by_intent[lvl]
                conv.append({"intent": lvl, "visits": b["visits"], "bought": b["bought"],
                             "rate": b["bought"] / b["visits"] if b["visits"] else None})
            src = {s: {"visits": c[f"visits_{s}"], "clicks": c[f"clicks_{s}"], "scored": c[f"scored_{s}"],
                       "flagged": c[f"flagged_{s}"], "purchases": c[f"purchases_{s}"],
                       "revenue": round(c[f"revenue_{s}"], 2), "active": active.get(s, 0)} for s in ("web", "replay")}
            return {"since": self.started_at.isoformat(timespec="seconds"), "seq": self.seq,
                    "active": len(self.visits), "active_by_intent": dict(intents), "sources": src,
                    "conversion_by_intent": conv}

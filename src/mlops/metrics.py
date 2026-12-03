"""Prometheus metrics for the API (``GET /metrics``).

* ``pie_requests_total{endpoint,status}`` and ``pie_request_seconds{endpoint}``: traffic, errors, latency;
* ``pie_scores_total{k,model,decision}`` and ``pie_score{k,model}``: how many visits were flagged as
  buyers and the score distribution (a shift here is the first sign of drift);
* ``pie_model_info{k,model,version,run_id}``: which model version serves each K;
* ``pie_feedback_total{purchased}``: labels coming back from the shop.

Without ``prometheus_client`` installed every function is a no-op and ``/metrics`` says so.
"""

from __future__ import annotations

from typing import Any

try:
    from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Gauge, Histogram, generate_latest

    AVAILABLE = True
except ImportError:                                     # pragma: no cover - optional dependency
    AVAILABLE = False

REGISTRY: Any = None
_M: dict[str, Any] = {}
_INFO: dict[int, tuple[str, ...]] = {}


def _init() -> None:
    global REGISTRY
    if not AVAILABLE or REGISTRY is not None:
        return
    REGISTRY = CollectorRegistry()
    _M["requests"] = Counter("pie_requests", "API requests", ["endpoint", "status"], registry=REGISTRY)
    _M["seconds"] = Histogram("pie_request_seconds", "API request latency (s)", ["endpoint"], registry=REGISTRY,
                              buckets=(0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1, 2.5))
    _M["scores"] = Counter("pie_scores", "Scored visits", ["k", "model", "decision"], registry=REGISTRY)
    _M["score"] = Histogram("pie_score", "Model score", ["k", "model"], registry=REGISTRY,
                            buckets=tuple(i / 10 for i in range(1, 11)))
    _M["info"] = Gauge("pie_model_info", "Serving model version (value 1)", ["k", "model", "version", "run_id"],
                       registry=REGISTRY)
    _M["feedback"] = Counter("pie_feedback", "Outcomes reported back", ["purchased"], registry=REGISTRY)


def request(endpoint: str, status: int, seconds: float) -> None:
    _init()
    if AVAILABLE:
        _M["requests"].labels(endpoint, str(status)).inc()
        _M["seconds"].labels(endpoint).observe(seconds)


def score(k: int, model: str, value: float, buyer: bool) -> None:
    _init()
    if AVAILABLE:
        _M["scores"].labels(str(k), model, "buyer" if buyer else "not_buyer").inc()
        _M["score"].labels(str(k), model).observe(value)


def model_info(k: int, model: str, version: Any, run_id: str) -> None:
    _init()
    if AVAILABLE:
        labels = (str(k), model, str(version), run_id)
        old = _INFO.get(k)
        if old is not None and old != labels:
            _M["info"].remove(*old)
        _M["info"].labels(*labels).set(1)
        _INFO[k] = labels


def feedback(purchased: bool) -> None:
    _init()
    if AVAILABLE:
        _M["feedback"].labels(str(bool(purchased)).lower()).inc()


def exposition() -> tuple[bytes, str]:
    _init()
    if not AVAILABLE:
        return b"# prometheus_client is not installed\n", "text/plain"
    return generate_latest(REGISTRY), CONTENT_TYPE_LATEST

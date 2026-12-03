"""What the API scored, and what happened afterwards.

Two append-only JSON-lines streams per data mode, one file per UTC day, under
``results/mlops/prediction_log/<mode>/``:

* ``predictions-YYYY-MM-DD.jsonl``: one line per scored visit: ``request_id``, ``ts``, ``k``,
  ``model``, ``run_id``, ``model_version``, ``score``, ``probability``, ``buyer``,
  ``latency_ms`` and the visit's tabular ``features`` (the monitor's drift input);
* ``feedback-YYYY-MM-DD.jsonl``: ``request_id``, ``ts``, ``purchased`` sent later by the shop
  (``POST /feedback``), which turns the log into labelled data for live accuracy.

JSON lines keep writes cheap and safe from several threads; :func:`load_predictions` reads
them back into polars. In a large deployment the same records would go to a message queue
or a warehouse table; the readers below are the only place that would change.
"""

from __future__ import annotations

import json
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping

import polars as pl

from src.mlops.settings import mlops_dir


def log_dir(cfg: Mapping[str, Any], mode: str | None = None) -> Path:
    return mlops_dir(cfg) / "prediction_log" / (mode or cfg["data"]["mode"])


class PredictionLog:
    """Thread-safe appender for the two streams."""

    def __init__(self, directory: str | Path) -> None:
        self.dir = Path(directory)
        self._lock = threading.Lock()

    def _append(self, stream: str, record: Mapping[str, Any]) -> None:
        day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        line = json.dumps(record, default=str, separators=(",", ":")) + "\n"
        with self._lock:
            self.dir.mkdir(parents=True, exist_ok=True)
            with open(self.dir / f"{stream}-{day}.jsonl", "a", encoding="utf-8") as f:
                f.write(line)

    def prediction(self, record: Mapping[str, Any]) -> None:
        self._append("predictions", {"ts": _now(), **record})

    def feedback(self, request_id: str, purchased: bool) -> None:
        self._append("feedback", {"ts": _now(), "request_id": request_id, "purchased": bool(purchased)})


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _read(directory: Path, stream: str, since: datetime | None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    first_day = since.strftime("%Y-%m-%d") if since else ""
    for path in sorted(Path(directory).glob(f"{stream}-*.jsonl")):
        if path.stem.split("-", 1)[1] < first_day:
            continue
        with open(path, encoding="utf-8") as f:
            rows += [json.loads(line) for line in f if line.strip()]
    return rows


def load_predictions(directory: str | Path, since: datetime | None = None, days: float | None = None,
                     k: int | None = None) -> pl.DataFrame:
    """Logged predictions (features as ``f_<name>`` columns) joined with feedback (``purchased``, null if none).

    ``days``: only the last ``days`` days (``since`` wins when both are given).
    """
    if since is None and days is not None:
        since = datetime.now(timezone.utc) - timedelta(days=days)
    preds = _read(Path(directory), "predictions", since)
    if not preds:
        return pl.DataFrame()
    flat = [{**{k_: v for k_, v in r.items() if k_ != "features"},
             **{f"f_{n}": v for n, v in (r.get("features") or {}).items()}} for r in preds]
    df = pl.DataFrame(flat, infer_schema_length=None).with_columns(
        pl.col("ts").str.to_datetime(time_zone="UTC"))
    if since is not None:
        df = df.filter(pl.col("ts") >= since)
    if k is not None and "k" in df.columns:
        df = df.filter(pl.col("k") == k)
    fb = _read(Path(directory), "feedback", None)
    if fb:
        f = (pl.DataFrame(fb).select("request_id", "purchased")
             .unique("request_id", keep="last"))
        df = df.join(f, on="request_id", how="left")
    else:
        df = df.with_columns(purchased=pl.lit(None, pl.Boolean))
    return df

"""Build the replay sample for the live store: whole REES46 visits from the test period.

The live website (``src/live``) streams these visits back in real time, shifted to "now", as
background shoppers next to the real visitors. Only visits that start in the test period
(after ``split_cutoffs.json → test_start``) are used, so the models never saw them in training.
Every event of a visit is kept (views, carts and the purchase, if any) so the replay knows the
real outcome and can report it back as feedback.

Writes ``results/demo/<mode>/replay_sessions.parquet`` (a few MB, shipped with the demo bundle).

Example::

    python scripts/live_build_replay.py --mode full --sessions 25000
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import polars as pl  # noqa: E402
from _common import base_parser, setup  # noqa: E402

from src.config import resolve_path  # noqa: E402
from src.data.loader import cleaned_events_path  # noqa: E402
from src.serving.results import demo_dir  # noqa: E402

COLUMNS = ["user_session", "event_time", "event_type", "product_id", "category_id", "category_code", "brand", "price"]


def build(cfg, n_sessions: int, min_events: int = 2, max_events: int = 40, seed: int = 0) -> pl.DataFrame:
    ev = pl.scan_parquet(cleaned_events_path(cfg))
    cut = resolve_path(cfg, "processed_dir") / "split_cutoffs.json"
    test_start = json.loads(cut.read_text())["test_start"] if cut.exists() else None
    starts = ev.group_by("user_session").agg(start=pl.col("event_time").min(), n=pl.len())
    if test_start:
        starts = starts.filter(pl.col("start") >= pl.lit(test_start).str.to_datetime(time_zone="UTC"))
    starts = starts.filter(pl.col("n").is_between(min_events, max_events)).collect(engine="streaming")
    pick = starts.sample(min(n_sessions, starts.height), seed=seed)["user_session"]
    out = (ev.filter(pl.col("user_session").is_in(pick.implode()))
           .select(COLUMNS)
           .with_columns(pl.col("event_type").cast(pl.String))
           .filter(pl.col("event_type").is_in(["view", "cart", "purchase"]))
           .sort("user_session", "event_time")
           .collect(engine="streaming"))
    return out


def main(argv: list[str] | None = None) -> None:
    p = base_parser(__doc__.split("\n")[0])
    p.add_argument("--sessions", type=int, default=25_000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    cfg = setup(args)
    out = build(cfg, args.sessions, seed=args.seed)
    path = demo_dir(cfg) / "replay_sessions.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(path, compression="zstd", compression_level=19)
    buyers = out.filter(pl.col("event_type") == "purchase")["user_session"].n_unique()
    print(f"{out['user_session'].n_unique():,} visits, {out.height:,} events, {buyers:,} with a purchase "
          f"({out['event_time'].min()} – {out['event_time'].max()}) -> {path} ({path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()

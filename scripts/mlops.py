"""MLOps command line: registry, MLflow, live monitoring, retraining and a traffic simulator.

Not a research step: it runs the trained study models as a service would. Every command takes
the usual ``--mode`` and ``--set`` options (default mode: ``full``)::

    python scripts/mlops.py register [--mlflow]       # study's recommended model -> champion v1 per K
    python scripts/mlops.py sync                      # mirror all runs of the mode into MLflow
    python scripts/mlops.py status                    # champions, versions, last monitor report
    python scripts/mlops.py simulate --k 5 --n 500    # replay test-period visits through the API (+ feedback)
    python scripts/mlops.py monitor --k 5             # drift + live accuracy; exit code 3 on an alert
    python scripts/mlops.py monitor --every 3600 --retrain-on-alert   # the scheduled loop
    python scripts/mlops.py retrain --k 5 [--model lightgbm] [--no-promote]
    python scripts/mlops.py rollback --k 5 [--version 1]
    mlflow ui --backend-store-uri sqlite:///results/mlops/mlflow.db   # browse MLflow

Without trained runs on the machine (a fresh clone), ``register``/``status``/``monitor``/``simulate``
use the demo bundle in ``results/demo`` like the dashboard and the API do; ``retrain`` needs the
processed data (scripts 01-02).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from _common import print_table  # noqa: E402

from src.config import load_config, processed_dir_for_k  # noqa: E402
from src.mlops import lifecycle, monitor  # noqa: E402
from src.mlops.registry import Registry  # noqa: E402
from src.serving.results import demo_overrides  # noqa: E402

ALERT_EXIT = 3


def _config(args: argparse.Namespace) -> dict[str, Any]:
    ov = [f"data.mode={args.mode}", *args.overrides]
    cfg = load_config(args.config, overrides=ov)
    demo = [] if getattr(args, "no_demo", False) else demo_overrides(cfg)
    return load_config(args.config, overrides=ov + demo) if demo else cfg


# --------------------------------------------------------------------------- commands
def cmd_register(cfg, args) -> int:
    done = lifecycle.register_initial(cfg, args.k or None, use_mlflow=args.mlflow, force=args.force)
    if not done:
        print("Every K already has a champion (use --force to register again).")
    for v in done:
        print(f"K={v['k']}: champion v{v['version']} "
              f"{v['model']} (test PR-AUC {v.get('pr_auc') or float('nan'):.3f})  {v['reason']}")
    return 0


def cmd_sync(cfg, args) -> int:
    from src.mlops import tracking
    from src.mlops.settings import tracking_uri

    def progress(i, n):
        if i % 25 == 0 or i == n:
            print(f"   {i}/{n} runs", flush=True)

    r = tracking.sync(cfg, args.experiments or None, progress)
    print(f"Mirrored {r['mirrored']} of {r['runs']} runs to {tracking_uri(cfg)}")
    return 0


def cmd_status(cfg, args) -> int:
    reg = Registry(cfg)
    if not reg.ks():
        print(f"No champions registered for mode {cfg['data']['mode']!r}; run `mlops.py register`.")
        return 0
    for k in reg.ks():
        print(f"\nK = {k}")
        print_table([{"version": v["version"], "stage": v["stage"], "model": v["model"],
                      "test_pr_auc": v.get("pr_auc"), "registered": v["registered_at"][:16],
                      "mlflow": v.get("mlflow_version", "")} for v in reg.versions(k)])
        rep = monitor.latest_report(cfg, k)
        if rep:
            print(f"   last check {rep['checked_at'][:16]}: {rep['status']}, {rep['requests']} visits, "
                  f"{len(rep['alerts'])} alert(s)")
    return 0


def _check(cfg, args) -> int:
    worst = 0
    for k in args.k or Registry(cfg).ks():
        rep = monitor.check(cfg, k, args.days)
        acc = rep.get("accuracy", {})
        svc = rep.get("service", {})
        print(f"\nK={k}: {rep['status'].upper()}  ({rep['requests']} visits in the last {rep['window_days']:g} days)")
        if svc:
            print(f"   latency p50 {svc['latency_p50_ms']:.1f} ms, p95 {svc['latency_p95_ms']:.1f} ms; "
                  f"flagged as buyers {svc['buyer_share']:.1%}")
        if acc.get("pr_auc") is not None:
            ref = acc.get("reference_pr_auc")
            print(f"   live PR-AUC {acc['pr_auc']:.3f} (95% CI {acc['pr_auc_low']:.3f}-{acc['pr_auc_high']:.3f}) "
                  f"on {acc['labelled']} visits with feedback "
                  f"({acc['buyers']} buyers)" + (f"; champion's test PR-AUC {ref:.3f}" if ref else ""))
        if rep["drift"]:
            print_table([{"feature": r["feature"], "psi": round(r["psi"], 4), "status": r["status"]}
                         for r in rep["drift"][:8]])
        for a in rep["alerts"]:
            print(f"   [{a['level'].upper()}] {a['kind']}: {a['message']}")
        if rep["status"] == "alert":
            worst = ALERT_EXIT
            if args.retrain_on_alert:
                d = lifecycle.retrain(cfg, k, promote=True, use_mlflow=args.mlflow, reason="monitor alert")
                print(f"   retrained: challenger v{d['challenger']} {'PROMOTED' if d['promoted'] else 'rejected'} "
                      f"(gain {d['gain']:+.4f}, CI [{d['lower']:+.4f}, {d['upper']:+.4f}])")
    return worst


def cmd_monitor(cfg, args) -> int:
    if not args.every:
        return _check(cfg, args)
    while True:                                            # simple scheduler; cron/Airflow can call without --every
        _check(cfg, args)
        time.sleep(args.every)


def cmd_retrain(cfg, args) -> int:
    for k in args.k or Registry(cfg).ks():
        print(f"\nK={k}: training a {args.model or 'default'} challenger on the newer data ...", flush=True)
        d = lifecycle.retrain(cfg, k, args.model, promote=not args.no_promote, use_mlflow=args.mlflow,
                              reason=args.reason, n_resamples=args.n_resamples)
        word = "PROMOTED to champion" if d["promoted"] else ("passed (not promoted)" if d["passed"] else "rejected")
        print(f"   challenger v{d['challenger']} {d['model']}: PR-AUC {d['challenger_pr_auc']:.4f} vs champion "
              f"v{d['champion_before']} {d['champion_pr_auc']:.4f}; gain {d['gain']:+.4f} "
              f"[95% CI {d['lower']:+.4f}, {d['upper']:+.4f}] on {d['n']:,} test visits -> {word}")
    return 0


def cmd_rollback(cfg, args) -> int:
    for k in args.k:
        v = lifecycle.rollback(cfg, k, args.version, use_mlflow=args.mlflow)
        print(f"K={k}: champion is now v{v['version']} ({v['model']}). Call POST /admin/reload on the API.")
    return 0


# --------------------------------------------------------------------------- simulator
def _visits(cfg, k: int, n: int, seed: int) -> list[tuple[list[dict], bool]]:
    """``n`` test-period visits (first K events, outcome); synthetic visits when the data is not here."""
    d = processed_dir_for_k(cfg, k)
    if (d / "prefix_events.parquet").exists():
        lab = (pl.read_parquet(d / "splits.parquet").filter(pl.col("split") == "test")
               .join(pl.read_parquet(d / "sessions.parquet", columns=["user_session", "target_purchase"]), on="user_session"))
        lab = lab.sample(min(n, lab.height), seed=seed)
        ev = pl.read_parquet(d / "prefix_events.parquet").filter(pl.col("user_session").is_in(lab["user_session"].implode()))
        y = dict(zip(lab["user_session"], lab["target_purchase"]))
    else:
        from src.data.synthetic import generate_synthetic_events

        raw = generate_synthetic_events(n_sessions=n * 3, seed=seed, start_date="2020-04-05", n_days=20)
        raw = raw.sort("user_session", "event_time").with_columns(pos=pl.int_range(1, pl.len() + 1).over("user_session"))
        bought = raw.filter((pl.col("event_type") == "purchase") & (pl.col("pos") > k))["user_session"].unique()
        early = raw.filter((pl.col("event_type") == "purchase") & (pl.col("pos") <= k))["user_session"].unique()
        many = raw.group_by("user_session").len().filter(pl.col("len") > k)["user_session"]
        keep = [s for s in many.to_list() if s not in set(early.to_list())][:n]
        ev = raw.filter(pl.col("user_session").is_in(pl.Series(keep).implode()) & (pl.col("pos") <= k))
        y = {s: int(s in set(bought.to_list())) for s in keep}
    out = []
    for (s,), g in ev.sort("event_time").group_by("user_session", maintain_order=True):
        rows = [{"event_time": r["event_time"].isoformat(), "event_type": str(r["event_type"]),
                 "product_id": int(r["product_id"]), "category_id": int(r["category_id"] or 0),
                 "category_code": r["category_code"] or "unknown", "brand": r["brand"] or "unknown",
                 "price": float(r["price"])} for r in g.head(k).iter_rows(named=True)]
        if len(rows) == k and all(r["event_type"] in ("view", "cart") and r["price"] > 0 for r in rows):
            out.append((rows, bool(y[s])))
    return out


def cmd_simulate(cfg, args) -> int:
    rng = np.random.default_rng(args.seed)
    visits = _visits(cfg, args.k, args.n, args.seed)
    if args.price_shift != 1.0:                             # simulate a shift (e.g. a sale or inflation): drift demo
        for ev, _ in visits:
            for e in ev:
                e["price"] = round(e["price"] * args.price_shift, 2)
    headers = {"X-API-Key": args.api_key} if args.api_key else {}
    if args.url:
        import httpx

        client = httpx.Client(base_url=args.url, headers=headers, timeout=30)
    else:                                                   # in-process API on this mode's models
        import os

        from fastapi.testclient import TestClient

        import src.api.app as api

        os.environ["PIE_MODE"] = cfg["data"]["mode"]
        api.config = lambda: cfg
        api.reload()
        client = TestClient(api.app, headers=headers)
    sent = fb = errors = 0
    for ev, bought in visits:
        r = client.post("/score", json={"k": args.k, "events": ev})
        if r.status_code != 200:
            errors += 1
            continue
        sent += 1
        if rng.random() < args.feedback_share:
            client.post("/feedback", json={"request_id": r.json()["request_id"], "purchased": bought})
            fb += 1
    print(f"Scored {sent} visits ({errors} errors), sent {fb} outcomes"
          + (f", prices x{args.price_shift}" if args.price_shift != 1.0 else ""))
    return 0 if sent else 1


# --------------------------------------------------------------------------- main
def parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--mode", choices=["synthetic", "dev", "full"], default="full")
    common.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    common.add_argument("--config", type=Path, default=None)
    common.add_argument("--k", type=int, nargs="+", default=[], help="prefix lengths (default: every registered K)")
    common.add_argument("--mlflow", action="store_true", help="also mirror registry changes to MLflow")
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("register", parents=[common], help="register the study's recommended model per K")
    s.add_argument("--force", action="store_true")
    s = sub.add_parser("sync", parents=[common], help="mirror runs into MLflow")
    s.add_argument("--experiments", nargs="*")
    sub.add_parser("status", parents=[common], help="registry and last monitor report")
    s = sub.add_parser("monitor", parents=[common], help="drift + live accuracy check")
    s.add_argument("--days", type=float, default=None)
    s.add_argument("--every", type=float, default=0, help="repeat every N seconds")
    s.add_argument("--retrain-on-alert", action="store_true")
    s = sub.add_parser("retrain", parents=[common], help="champion/challenger round")
    s.add_argument("--model", default=None)
    s.add_argument("--no-promote", action="store_true")
    s.add_argument("--reason", default="manual")
    s.add_argument("--n-resamples", type=int, default=None)
    s.add_argument("--no-demo", action="store_true", help=argparse.SUPPRESS)
    s = sub.add_parser("rollback", parents=[common], help="re-promote an earlier version")
    s.add_argument("--version", type=int, default=None)
    s = sub.add_parser("simulate", parents=[common], help="replay visits through the API")
    s.add_argument("--n", type=int, default=500)
    s.add_argument("--url", default=None, help="running API (default: in-process)")
    s.add_argument("--api-key", default=None)
    s.add_argument("--feedback-share", type=float, default=1.0)
    s.add_argument("--price-shift", type=float, default=1.0)
    s.add_argument("--seed", type=int, default=0)
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.command in ("rollback",) and not args.k:
        raise SystemExit("rollback needs --k")
    if args.command == "simulate" and not args.k:
        args.k = 5
    elif args.command == "simulate":
        args.k = args.k[0]
    cfg = _config(args)
    cmd = globals()[f"cmd_{args.command}"]
    return cmd(cfg, args) or 0


if __name__ == "__main__":
    sys.exit(main())

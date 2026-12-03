"""Live monitoring of the served model: input drift, score drift, accuracy and latency.

A **reference profile** is saved when a model becomes champion (:func:`build_reference`): the
training-period distribution of every tabular feature (10 quantile bins, or category shares)
and of the champion's own scores on its held-out visits. :func:`check` compares the API's
logged traffic of the last ``mlops.monitor.window_days`` with it:

* **drift**: Population Stability Index per feature and for the score
  (< 0.10 stable, 0.10-0.25 moderate, > 0.25 major; the same rule as ``scripts/07_monitor.py``);
* **accuracy**: once enough visits have feedback (``purchased``), live PR-AUC against the
  champion's test PR-AUC; an alert when it falls more than ``max_pr_auc_drop`` (relative);
* **service**: request count, buyer share and p50/p95 latency.

The report is written to ``results/mlops/monitor/`` and every alert is appended to
``results/mlops/alerts.jsonl``; ``scripts/mlops.py monitor`` exits with code 3 on an alert so a
scheduler (cron, Airflow, GitHub Actions) can trigger retraining.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import polars as pl

from src.evaluation.metrics import pr_auc
from src.evaluation.monitoring import drift_status
from src.evaluation.statistics import bootstrap_ci
from src.mlops.prediction_log import load_predictions, log_dir
from src.mlops.registry import Registry
from src.mlops.settings import mlops_dir, settings

_EPS = 1e-4
BINS = 10


# --------------------------------------------------------------------------- reference profile
def numeric_profile(values: np.ndarray, bins: int = BINS) -> dict[str, Any]:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    edges = np.unique(np.quantile(v, np.linspace(0, 1, bins + 1))) if len(v) else np.array([])
    if len(edges) < 2:
        return {"kind": "constant", "value": float(v[0]) if len(v) else None}
    inner = edges[1:-1]
    p = np.bincount(np.searchsorted(inner, v, side="right"), minlength=len(inner) + 1) / len(v)
    return {"kind": "numeric", "cuts": inner.tolist(), "p": p.tolist()}


def categorical_profile(values: Any) -> dict[str, Any]:
    s = pl.Series([str(x) for x in values])
    vc = s.value_counts(normalize=True, name="p")
    return {"kind": "categorical", "p": dict(zip(vc[vc.columns[0]].to_list(), vc["p"].to_list()))}


def profile_psi(profile: Mapping[str, Any], actual: Any) -> float:
    """PSI of ``actual`` against one saved profile."""
    if profile["kind"] == "categorical":
        a = categorical_profile(actual)["p"] if len(actual) else {}
        keys = set(profile["p"]) | set(a)
        e = np.clip([profile["p"].get(c, 0.0) for c in keys], _EPS, None)
        q = np.clip([a.get(c, 0.0) for c in keys], _EPS, None)
        return float(np.sum((q - e) * np.log(q / e)))
    v = np.asarray(actual, dtype=float)
    v = v[np.isfinite(v)]
    if not len(v):
        return float("nan")
    if profile["kind"] == "constant":
        same = float(np.mean(v == profile["value"]))
        e, q = np.array([1.0, _EPS]), np.clip([same, 1 - same], _EPS, None)
        return float(np.sum((q - e) * np.log(q / e)))
    cuts = np.asarray(profile["cuts"])
    q = np.bincount(np.searchsorted(cuts, v, side="right"), minlength=len(cuts) + 1) / len(v)
    e, q = np.clip(profile["p"], _EPS, None), np.clip(q, _EPS, None)
    return float(np.sum((q - e) * np.log(q / e)))


def feature_names(cfg: Mapping[str, Any]) -> list[str]:
    return [f for g in cfg["features"]["groups"].values() for f in g]


def build_reference(cfg: Mapping[str, Any], k: int, features: pl.DataFrame | None, scores: np.ndarray,
                    run_id: str, sample: int = 200_000, seed: int = 0) -> dict[str, Any]:
    """Profile of the training features (``features``: train-split rows, may be None) and the champion's scores."""
    cat = set(cfg["features"]["categorical"])
    feats: dict[str, Any] = {}
    if features is not None and features.height:
        if features.height > sample:
            features = features.sample(sample, seed=seed)
        for f in feature_names(cfg):
            if f in features.columns:
                col = features[f]
                feats[f] = categorical_profile(col.to_list()) if f in cat else numeric_profile(
                    col.cast(pl.Float64).to_numpy())
    return {"k": k, "run_id": run_id, "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "n_features_rows": 0 if features is None else features.height, "features": feats,
            "score": numeric_profile(np.asarray(scores, dtype=float), 20), "n_scores": int(len(scores))}


def reference_path(cfg: Mapping[str, Any], k: int, mode: str | None = None) -> Path:
    return mlops_dir(cfg) / "reference" / f"{mode or cfg['data']['mode']}_k{k}.json"


def save_reference(cfg: Mapping[str, Any], ref: Mapping[str, Any]) -> Path:
    path = reference_path(cfg, ref["k"])
    path.parent.mkdir(parents=True, exist_ok=True)
    old = json.loads(path.read_text()) if path.exists() else {}
    if not ref["features"] and old.get("features"):        # keep the feature profile when no data is on this machine
        ref = {**ref, "features": old["features"], "n_features_rows": old.get("n_features_rows", 0)}
    path.write_text(json.dumps(ref, indent=1))
    return path


def load_reference(cfg: Mapping[str, Any], k: int) -> dict[str, Any] | None:
    p = reference_path(cfg, k)
    return json.loads(p.read_text()) if p.exists() else None


# --------------------------------------------------------------------------- live check
def check(cfg: Mapping[str, Any], k: int, days: float | None = None, write: bool = True) -> dict[str, Any]:
    """Monitor report for K over the last ``days`` (default ``mlops.monitor.window_days``)."""
    ms = settings(cfg)["monitor"]
    days = float(days if days is not None else ms["window_days"])
    champ = Registry(cfg).champion(k)
    ref = load_reference(cfg, k)
    log = load_predictions(log_dir(cfg), days=days, k=k)
    report: dict[str, Any] = {
        "mode": cfg["data"]["mode"], "k": k, "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "window_days": days, "champion": champ, "requests": log.height, "alerts": [], "drift": [],
    }
    alerts = report["alerts"]
    if champ is None:
        alerts.append(_alert("warn", "registry", f"No champion registered for K={k}; run `mlops.py register`."))
    if log.height == 0:
        report["status"] = "no traffic"
        return _finish(cfg, report, write)

    lat = log["latency_ms"].drop_nulls().to_numpy()
    report["service"] = {
        "requests": log.height, "first": str(log["ts"].min()), "last": str(log["ts"].max()),
        "buyer_share": float(log["buyer"].mean()) if "buyer" in log.columns else None,
        "latency_p50_ms": float(np.percentile(lat, 50)) if len(lat) else None,
        "latency_p95_ms": float(np.percentile(lat, 95)) if len(lat) else None,
        "models": log.group_by("model").len().sort("len", descending=True).to_dicts(),
    }

    # ---- drift
    enough = log.height >= ms["min_requests"]
    report["drift_judged"] = enough
    if ref is not None:
        rows = []
        for name, prof in ref["features"].items():
            col = f"f_{name}"
            if col in log.columns:
                vals = log[col].drop_nulls()
                v = profile_psi(prof, vals.to_list() if prof["kind"] == "categorical" else vals.cast(pl.Float64).to_numpy())
                rows.append({"feature": name, "psi": v, "status": drift_status(v)})
        champ_log = log.filter(pl.col("run_id") == ref["run_id"]) if "run_id" in log.columns else log
        if champ_log.height:
            v = profile_psi(ref["score"], champ_log["score"].to_numpy())
            rows.append({"feature": "(model score)", "psi": v, "status": drift_status(v)})
        report["drift"] = sorted(rows, key=lambda r: -(r["psi"] if np.isfinite(r["psi"]) else -1))
        if enough:
            major = [r["feature"] for r in rows if np.isfinite(r["psi"]) and r["psi"] > ms["psi_alert"]]
            moderate = [r["feature"] for r in rows if np.isfinite(r["psi"]) and ms["psi_warn"] < r["psi"] <= ms["psi_alert"]]
            if major:
                alerts.append(_alert("alert", "drift", f"Major drift (PSI > {ms['psi_alert']}) in: {', '.join(major)}"))
            if moderate:
                alerts.append(_alert("warn", "drift", f"Moderate drift in: {', '.join(moderate)}"))
    else:
        alerts.append(_alert("warn", "reference", f"No reference profile for K={k}; drift cannot be checked."))

    # ---- accuracy from feedback
    lab = log.filter(pl.col("purchased").is_not_null()) if "purchased" in log.columns else log.clear()
    acc: dict[str, Any] = {"labelled": lab.height, "buyers": int(lab["purchased"].sum()) if lab.height else 0}
    if lab.height and 0 < acc["buyers"] < lab.height:
        y = lab["purchased"].cast(pl.Int8).to_numpy()
        s = lab["score"].to_numpy()
        live = pr_auc(y, s)
        ci = bootstrap_ci(y, s, "pr_auc", n_resamples=300, seed=0)
        acc.update(pr_auc=live, pr_auc_low=ci["lower"], pr_auc_high=ci["upper"], base_rate=float(y.mean()),
                   lift=live / float(y.mean()))
        ref_auc = (champ or {}).get("pr_auc")
        if ref_auc:
            floor = (1 - ms["max_pr_auc_drop"]) * ref_auc
            acc.update(reference_pr_auc=ref_auc, relative_change=live / ref_auc - 1, alert_below=floor)
            # alert only when the whole 95 % CI is under the floor: a few dozen buyers are noisy
            if acc["buyers"] >= ms["min_buyers"] and ci["upper"] < floor:
                alerts.append(_alert("alert", "accuracy",
                                     f"Live PR-AUC {live:.3f} (95% CI {ci['lower']:.3f}-{ci['upper']:.3f}) is below "
                                     f"{floor:.3f}, i.e. more than {ms['max_pr_auc_drop']:.0%} under the champion's "
                                     f"test PR-AUC {ref_auc:.3f} ({acc['buyers']} buyers)."))
            elif acc["buyers"] >= ms["min_buyers"] and live < floor:
                alerts.append(_alert("warn", "accuracy",
                                     f"Live PR-AUC {live:.3f} is under {floor:.3f}, but its 95% CI reaches "
                                     f"{ci['upper']:.3f}: watch, not yet significant ({acc['buyers']} buyers)."))
    report["accuracy"] = acc
    report["status"] = "alert" if any(a["level"] == "alert" for a in alerts) else (
        "warn" if alerts else "ok")
    return _finish(cfg, report, write)


def _alert(level: str, kind: str, message: str) -> dict[str, str]:
    return {"level": level, "kind": kind, "message": message}


def _finish(cfg: Mapping[str, Any], report: dict[str, Any], write: bool) -> dict[str, Any]:
    report.setdefault("status", "ok")
    if write:
        d = mlops_dir(cfg) / "monitor"
        d.mkdir(parents=True, exist_ok=True)
        text = json.dumps(report, default=str)
        (d / f"{report['mode']}_k{report['k']}_latest.json").write_text(json.dumps(report, default=str, indent=1))
        with open(d / f"{report['mode']}_history.jsonl", "a") as f:
            f.write(text + "\n")
        if report["alerts"]:
            with open(mlops_dir(cfg) / "alerts.jsonl", "a") as f:
                for a in report["alerts"]:
                    f.write(json.dumps({"ts": report["checked_at"], "mode": report["mode"], "k": report["k"], **a}) + "\n")
    return report


def latest_report(cfg: Mapping[str, Any], k: int) -> dict[str, Any] | None:
    p = mlops_dir(cfg) / "monitor" / f"{cfg['data']['mode']}_k{k}_latest.json"
    return json.loads(p.read_text()) if p.exists() else None

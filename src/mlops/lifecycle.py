"""Model lifecycle: first registration, challenger retraining, promotion and rollback.

* :func:`register_initial` makes the study's recommended model the version-1 champion for each K
  (the fastest model statistically tied with the most accurate one, ``src.serving.recommend``).
* :func:`retrain` is the champion/challenger loop a scheduler runs after a drift or accuracy
  alert. The challenger is trained on **fresher data**: the old training and validation weeks
  together (the newest ``val_fraction`` of them for early stopping and the threshold), so it has
  seen up to the start of the test period, while the champion stopped earlier. Both are scored
  on the same test visits and a paired bootstrap decides: the challenger is promoted when its
  PR-AUC gain is at least ``min_gain`` and the 95 % CI lower bound of the gain is above
  ``-max_loss`` (not worse beyond a small margin). Otherwise it is kept as ``rejected``.
* :func:`rollback` re-promotes an earlier version.

Every promotion refreshes the drift reference profile and, when MLflow is enabled, mirrors the
version to MLflow's registry (alias ``champion``).
"""

from __future__ import annotations

import copy
import json
from datetime import datetime, timezone
from typing import Any, Mapping

import numpy as np
import polars as pl

from src.config import processed_dir_for_k, resolve_path, set_seed
from src.evaluation.efficiency import fit_with_memory
from src.evaluation.metrics import tune_and_evaluate
from src.evaluation.statistics import paired_bootstrap
from src.features.build_features import load_feature_table
from src.features.preprocessing import prepare_splits
from src.mlops import monitor
from src.mlops.registry import Registry
from src.mlops.settings import mlops_dir, settings
from src.models.base import build_model
from src.serving.predictor import available_runs
from src.serving.recommend import recommended
from src.serving.results import ResultStore
from src.utils.results_logger import load_predictions, start_run

EXPERIMENT = "mlops_challenger"
SEQUENCE_MODELS = ("gru", "transformer")


# --------------------------------------------------------------------------- helpers
def _run_metrics(cfg: Mapping[str, Any], run_id: str) -> dict[str, Any]:
    p = resolve_path(cfg, "runs_dir") / run_id / "metrics.json"
    if not p.exists():
        return {}
    m = json.loads(p.read_text())
    t = m.get("test", {})
    return {"pr_auc": t.get("pr_auc"), "roc_auc": t.get("roc_auc"), "f1": t.get("f1"), "threshold": m.get("threshold")}


def _scores(cfg: Mapping[str, Any], run_id: str, split: str) -> pl.DataFrame | None:
    p = resolve_path(cfg, "runs_dir") / run_id
    return load_predictions(p, split) if (p / "predictions.parquet").exists() else None


def refresh_reference(cfg: Mapping[str, Any], k: int, run_id: str, model: str) -> dict[str, Any]:
    """Save the drift reference for a champion: training features (if on this machine) and its scores."""
    feats = None
    if (processed_dir_for_k(cfg, k) / "features.parquet").exists():
        feats = load_feature_table(cfg, k, "train")
    scores = None
    for split in ("val", "test"):
        s = _scores(cfg, run_id, split)
        if s is not None and s.height:
            scores = s["score"].to_numpy()
            break
    if scores is None:                                           # demo bundle: shipped test scores per model
        from src.serving.results import test_predictions

        tp = test_predictions(cfg, k, model)
        scores = tp["score"].to_numpy() if tp is not None else np.array([])
    ref = monitor.build_reference(cfg, k, feats, scores, run_id)
    monitor.save_reference(cfg, ref)
    return ref


def _mirror(cfg: Mapping[str, Any], k: int, version: Mapping[str, Any], use_mlflow: bool) -> None:
    if not use_mlflow:
        return
    from src.mlops import tracking

    mv = tracking.mirror_version(cfg, k, version)
    Registry(cfg).annotate(k, version["version"], mlflow_version=mv)


# --------------------------------------------------------------------------- initial registration
def register_initial(cfg: Mapping[str, Any], ks: list[int] | None = None, use_mlflow: bool = False,
                     force: bool = False) -> list[dict[str, Any]]:
    """Register the recommended study model as champion for each K that has none yet."""
    reg = Registry(cfg)
    runs = available_runs(cfg)
    if runs.height == 0:
        raise FileNotFoundError("No trained rq1_models runs for this mode; train first (scripts 01-03).")
    store = ResultStore(cfg)
    rq1, pairs, eff = store.csv("rq1_model_comparison"), store.csv("rq1_pairwise_tests"), store.csv("rq4_efficiency")
    out = []
    for k in ks or sorted(set(runs["k"].to_list())):
        if reg.champion(k) is not None and not force:
            continue
        part = runs.filter(pl.col("k") == k)
        if rq1 is not None and rq1.filter(pl.col("k") == k).height:
            model, tied = recommended(rq1, pairs, eff, k)
            why = f"initial: fastest of the models tied with the most accurate at K={k} ({', '.join(tied)})"
        else:
            model, why = part["model"][-1], "initial: no comparison table, last trained model"
        if model not in set(part["model"].to_list()):
            continue
        run_id = part.filter(pl.col("model") == model)["run_id"][0]
        v = reg.register(k, model, run_id, _run_metrics(cfg, run_id), stage="champion", reason=why,
                         experiment="rq1_models")
        refresh_reference(cfg, k, run_id, model)
        _mirror(cfg, k, v, use_mlflow)
        out.append({**(Registry(cfg).champion(k) or {}), "k": k})
    return out


# --------------------------------------------------------------------------- challenger
def challenger_table(cfg: Mapping[str, Any], k: int, val_fraction: float) -> pl.DataFrame:
    """Feature table re-split for retraining: train+val weeks become train (+ newest share as val); test unchanged."""
    table = load_feature_table(cfg, k)
    starts = pl.read_parquet(processed_dir_for_k(cfg, k) / "sessions.parquet", columns=["user_session", "session_start"])
    table = table.join(starts, on="user_session", how="left")
    old = table.filter(pl.col("split") != "test").sort("session_start", "user_session")
    cut = int(round(old.height * (1 - val_fraction)))
    old = old.with_columns(split=pl.when(pl.int_range(pl.len()) < cut).then(pl.lit("train")).otherwise(pl.lit("val")))
    test = table.filter(pl.col("split") == "test").with_columns(pl.col("split").cast(pl.String))
    return pl.concat([old.with_columns(pl.col("split").cast(pl.String)), test]).drop("session_start")


def challenger_config(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """``cfg`` with the run table moved to ``results/mlops/challenger_runs.csv``.

    Challenger run folders sit with the other runs (so the API can load them), but their rows
    stay out of the study's ``all_runs.csv``.
    """
    out = copy.deepcopy(dict(cfg))
    out["paths"] = {**out["paths"], "all_runs_csv": str(mlops_dir(cfg) / "challenger_runs.csv")}
    return out


def train_challenger(cfg: Mapping[str, Any], k: int, model_name: str, seed: int | None = None) -> str:
    """Train and log one challenger run (experiment ``mlops_challenger``); returns its run id."""
    if model_name in SEQUENCE_MODELS:
        raise ValueError("Challengers are tabular models (the GRU needs the sequence pipeline).")
    seed = cfg["project"]["seeds"][0] if seed is None else seed
    rs = settings(cfg)["retrain"]
    table = challenger_table(cfg, k, float(rs["val_fraction"]))
    data, pre = prepare_splits(cfg, k, model_name, table=table)
    set_seed(seed)
    extra = {"cat_dims": pre.categorical_dims()} if model_name == "tabnet" else {}
    model = build_model(model_name, cfg, seed=seed, columns=pre.output_columns, **extra)
    tr, va, te = data["train"], data["val"], data["test"]
    with start_run(challenger_config(cfg), EXPERIMENT, model_name, k=k, seed=seed, feature_set="all",
                   tag="retrain") as run:
        mem = fit_with_memory(model, tr.X, tr.y, va.X, va.y)
        res = tune_and_evaluate(model, va, te, cfg)
        run.log_params({**model.get_params(), "train_scheme": f"train+val weeks, newest {rs['val_fraction']:.0%} as val"})
        run.log_metrics({"threshold": res["threshold"], "val": res["val"], "test": res["test"],
                         "training": {"train_time_sec": model.train_time_sec, "train_peak_memory_mb": mem,
                                      "n_train": int(len(tr.y))}})
        run.log_predictions("val", va.session_ids, va.y, res["val_scores"], model.threshold)
        run.log_predictions("test", te.session_ids, te.y, res["test_scores"], model.threshold)
        run.log_model(model)
        run.log_artifact("preprocessor", pre)
    return run.run_id


def compare(cfg: Mapping[str, Any], champion_run: str, challenger_run: str, n_resamples: int | None = None,
            seed: int = 0) -> dict[str, Any]:
    """Paired bootstrap of challenger − champion test PR-AUC on the visits both scored."""
    a, b = _scores(cfg, challenger_run, "test"), _scores(cfg, champion_run, "test")
    if a is None or b is None:
        raise FileNotFoundError("Both runs need saved test predictions.")
    j = a.select("user_session", "y_true", ch="score").join(b.select("user_session", cp="score"), on="user_session")
    n = int(n_resamples or cfg["evaluation"]["bootstrap"]["n_resamples"])
    r = paired_bootstrap(j["y_true"].to_numpy(), j["ch"].to_numpy(), j["cp"].to_numpy(), "pr_auc", n_resamples=n, seed=seed)
    return {"n": j.height, "challenger_pr_auc": r["a"], "champion_pr_auc": r["b"], "gain": r["diff"],
            "lower": r["lower"], "upper": r["upper"], "p_value": r["p_value"]}


def retrain(cfg: Mapping[str, Any], k: int, model_name: str | None = None, promote: bool = True,
            use_mlflow: bool = False, reason: str = "scheduled", n_resamples: int | None = None) -> dict[str, Any]:
    """Champion/challenger round for K; returns the decision (also appended to ``results/mlops/retrain_log.jsonl``)."""
    rs = settings(cfg)["retrain"]
    reg = Registry(cfg)
    champ = reg.champion(k)
    if champ is None:
        raise RuntimeError(f"No champion for K={k}; run `mlops.py register` first.")
    model_name = model_name or rs["model"]
    run_id = train_challenger(cfg, k, model_name)
    cmp = compare(cfg, champ["run_id"], run_id, n_resamples)
    passed = cmp["gain"] >= rs["min_gain"] and cmp["lower"] > -rs["max_loss"]
    verdict = (f"gain {cmp['gain']:+.4f} PR-AUC [95% CI {cmp['lower']:+.4f}, {cmp['upper']:+.4f}] vs champion "
               f"v{champ['version']} ({champ['model']})")
    v = reg.register(k, model_name, run_id, _run_metrics(cfg, run_id), stage="challenger",
                     reason=f"{reason}: {verdict}", experiment=EXPERIMENT, comparison=cmp)
    promoted = bool(passed and promote)
    if promoted:
        v = reg.promote(k, v["version"], f"{reason}: promoted, {verdict}")
        refresh_reference(cfg, k, run_id, model_name)
    elif not passed:
        reg.set_stage(k, v["version"], "rejected", f"{reason}: rejected, {verdict}")
    v = next(x for x in Registry(cfg).versions(k) if x["version"] == v["version"])
    _mirror(cfg, k, v, use_mlflow)
    decision = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "mode": cfg["data"]["mode"], "k": k,
                "champion_before": champ["version"], "challenger": v["version"], "model": model_name, "run_id": run_id,
                "passed": bool(passed), "promoted": promoted, "reason": reason, **cmp}
    path = mlops_dir(cfg) / "retrain_log.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(decision) + "\n")
    return decision


def rollback(cfg: Mapping[str, Any], k: int, version: int | None = None, use_mlflow: bool = False) -> dict[str, Any]:
    """Re-promote ``version`` (default: the most recent earlier champion)."""
    reg = Registry(cfg)
    champ = reg.champion(k)
    if version is None:
        earlier = [v for v in reg.versions(k) if v.get("promoted_at") and champ and v["version"] != champ["version"]]
        if not earlier:
            raise RuntimeError(f"No earlier champion to roll back to at K={k}.")
        version = max(earlier, key=lambda v: v["promoted_at"])["version"]
    v = reg.promote(k, version, f"rollback from v{champ['version'] if champ else '?'}")
    refresh_reference(cfg, k, v["run_id"], v["model"])
    if use_mlflow and v.get("mlflow_version"):
        from src.mlops import tracking

        tracking.set_champion_alias(cfg, k, v["mlflow_version"])
    return v

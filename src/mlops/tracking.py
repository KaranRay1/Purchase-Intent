"""MLflow tracking and model registry, fed from the file-based runs.

Every training script logs to ``results/runs/<run_id>/`` (``src.utils.results_logger``). This
module mirrors those folders into MLflow instead of changing the scripts:

* :func:`sync` copies every completed run of the current data mode (tags, parameters, metrics,
  and the small JSON/YAML files) into the MLflow experiment ``<prefix>/<experiment>``;
* :func:`mirror_version` uploads a registered run's whole folder (model, preprocessor,
  calibration) and creates a version of the registered model ``purchase-intent-k<K>``, with the
  alias ``champion`` on the serving version.

Re-running is safe: a run already mirrored (tag ``pie.run_id``) is reused, not duplicated.
The tracking URI comes from ``src.mlops.settings.tracking_uri`` (a local SQLite file unless an
MLflow server is configured).
"""

from __future__ import annotations

import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.config import resolve_path
from src.mlops.settings import mlops_dir, registered_model_name, settings, tracking_uri
from src.utils.results_logger import flatten, load_runs

SMALL_FILES = ("run.json", "params.json", "metrics.json", "config_snapshot.yaml", "calibration.json")
MODEL_PATH = "model"
TAG = "pie.run_id"


def client(cfg: Mapping[str, Any]):
    from mlflow.tracking import MlflowClient

    return MlflowClient(tracking_uri=tracking_uri(cfg))


def _experiment_id(cfg: Mapping[str, Any], mlc, experiment: str) -> str:
    name = f"{settings(cfg)['experiment_prefix']}/{experiment}"
    exp = mlc.get_experiment_by_name(name)
    if exp is not None:
        return exp.experiment_id
    location = None
    if not tracking_uri(cfg).startswith(("http://", "https://", "databricks")):
        location = (mlops_dir(cfg) / "mlartifacts" / experiment).resolve().as_uri()
    return mlc.create_experiment(name, artifact_location=location)


def _ms(iso: str | None) -> int | None:
    return int(datetime.fromisoformat(iso).timestamp() * 1000) if iso else None


def _metrics(metrics: Mapping[str, Any]) -> dict[str, float]:
    out = {}
    for key, v in flatten(metrics).items():
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            continue
        out[key.replace("@", "_at_")[:250]] = float(v)
    return out


def _params(params: Mapping[str, Any]) -> dict[str, str]:
    out = {}
    for key, v in params.items():
        text = json.dumps(v) if isinstance(v, (list, dict)) else str(v)
        out[str(key)[:250]] = text[:6000]
    return out


def find_run(cfg: Mapping[str, Any], run_id: str, mlc=None):
    """The MLflow run mirroring ``run_id``, or ``None``."""
    mlc = mlc or client(cfg)
    found = mlc.search_runs(experiment_ids=[e.experiment_id for e in mlc.search_experiments()],
                            filter_string=f"tags.`{TAG}` = '{run_id}'", max_results=1)
    return found[0] if found else None


def mirror_run(cfg: Mapping[str, Any], run_dir: str | Path, mlc=None, with_model: bool = False) -> str:
    """Copy one run folder to MLflow; returns the MLflow run id. ``with_model`` also uploads every file."""
    from mlflow.entities import Metric, Param, RunTag

    mlc = mlc or client(cfg)
    run_dir = Path(run_dir)
    info = json.loads((run_dir / "run.json").read_text())
    existing = find_run(cfg, info["run_id"], mlc)
    if existing is not None:
        mlrun = existing.info.run_id
    else:
        exp_id = _experiment_id(cfg, mlc, info["experiment"])
        tags = {TAG: info["run_id"], "mlflow.runName": info["run_id"],
                **{f"pie.{k}": str(info.get(k)) for k in ("model", "k", "seed", "feature_set", "data_mode", "tag")},
                "mlflow.source.git.commit": str(info.get("git_commit") or "")}
        run = mlc.create_run(exp_id, start_time=_ms(info.get("started_at")),
                             tags={k: v for k, v in tags.items() if v not in ("None", "")})
        mlrun = run.info.run_id
        params = _params(json.loads((run_dir / "params.json").read_text())) if (run_dir / "params.json").exists() else {}
        metrics = _metrics(json.loads((run_dir / "metrics.json").read_text())) if (run_dir / "metrics.json").exists() else {}
        ts = _ms(info.get("started_at")) or 0
        items = list(params.items())
        for i in range(0, len(items), 100):
            mlc.log_batch(mlrun, params=[Param(k, v) for k, v in items[i:i + 100]])
        mitems = list(metrics.items())
        for i in range(0, len(mitems), 500):
            mlc.log_batch(mlrun, metrics=[Metric(k, v, ts, 0) for k, v in mitems[i:i + 500]])
        mlc.log_batch(mlrun, tags=[RunTag("pie.status", str(info.get("status")))])
        for name in SMALL_FILES:
            if (run_dir / name).exists():
                mlc.log_artifact(mlrun, str(run_dir / name), "run_files")
        end = (ts + int(float(info.get("duration_sec") or 0) * 1000)) if ts else None
        mlc.set_terminated(mlrun, "FINISHED" if info.get("status") == "completed" else "FAILED", end_time=end)
    if with_model and not any(a.path == MODEL_PATH for a in mlc.list_artifacts(mlrun)):
        mlc.log_artifacts(mlrun, str(run_dir), MODEL_PATH)
    return mlrun


def sync(cfg: Mapping[str, Any], experiments: Sequence[str] | None = None, progress=None) -> dict[str, int]:
    """Mirror every completed run of the current mode (optionally only ``experiments``)."""
    runs = load_runs(cfg)
    if runs.height == 0:
        return {"runs": 0, "mirrored": 0}
    runs = runs.filter(runs["data_mode"] == cfg["data"]["mode"])
    if experiments:
        runs = runs.filter(runs["experiment"].is_in(list(experiments)))
    runs_dir = resolve_path(cfg, "runs_dir")
    mlc = client(cfg)
    done = 0
    for i, rid in enumerate(runs["run_id"].to_list()):
        if (runs_dir / rid / "run.json").exists():
            mirror_run(cfg, runs_dir / rid, mlc)
            done += 1
        if progress:
            progress(i + 1, runs.height)
    return {"runs": runs.height, "mirrored": done}


def mirror_version(cfg: Mapping[str, Any], k: int, version: Mapping[str, Any]) -> str:
    """Create the MLflow model version for a registry entry; returns the MLflow version number."""
    from mlflow.exceptions import MlflowException

    mlc = client(cfg)
    run_dir = resolve_path(cfg, "runs_dir") / version["run_id"]
    mlrun = mirror_run(cfg, run_dir, mlc, with_model=True)
    name = registered_model_name(cfg, k)
    try:
        mlc.create_registered_model(name, description=f"Purchase-intent scorer after the first {k} clicks of a visit "
                                                      "(REES46). Alias 'champion' = the version the API serves.")
    except MlflowException:
        pass                                                   # already exists
    source = f"{mlc.get_run(mlrun).info.artifact_uri}/{MODEL_PATH}"
    tags = {"model": version["model"], "pie.run_id": version["run_id"], "pie.version": str(version["version"]),
            "stage": version["stage"]}
    mv = mlc.create_model_version(name, source, run_id=mlrun, tags=tags, description=version.get("reason") or None)
    if version["stage"] == "champion":
        mlc.set_registered_model_alias(name, "champion", mv.version)
    return str(mv.version)


def set_champion_alias(cfg: Mapping[str, Any], k: int, mlflow_version: str) -> None:
    client(cfg).set_registered_model_alias(registered_model_name(cfg, k), "champion", mlflow_version)

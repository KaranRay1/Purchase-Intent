"""The ``mlops`` config section, with defaults, and where MLOps files live."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping

from src.config import resolve_path

DEFAULTS: dict[str, Any] = {
    "tracking_uri": None,
    "experiment_prefix": "rees46",
    "registered_model_prefix": "purchase-intent",
    "prediction_log": True,
    "monitor": {"window_days": 7, "min_requests": 200, "min_buyers": 30, "psi_warn": 0.10, "psi_alert": 0.25,
                "max_pr_auc_drop": 0.15},
    "retrain": {"model": "lightgbm", "val_fraction": 0.15, "min_gain": 0.0, "max_loss": 0.005},
}


def settings(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """``cfg["mlops"]`` merged over the defaults (a config without the section still works)."""
    own = cfg.get("mlops") or {}
    out = {**DEFAULTS, **own}
    for key in ("monitor", "retrain"):
        out[key] = {**DEFAULTS[key], **(own.get(key) or {})}
    return out


def mlops_dir(cfg: Mapping[str, Any]) -> Path:
    """``results/mlops`` (next to ``results/tables``, so tests with temporary tables stay isolated)."""
    env = os.environ.get("PIE_MLOPS_DIR")
    return Path(env) if env else resolve_path(cfg, "tables_dir").parent / "mlops"


def tracking_uri(cfg: Mapping[str, Any]) -> str:
    """MLflow tracking URI: ``MLFLOW_TRACKING_URI``, else ``mlops.tracking_uri``, else a local SQLite file."""
    uri = os.environ.get("MLFLOW_TRACKING_URI") or settings(cfg)["tracking_uri"]
    if uri:
        return str(uri)
    d = mlops_dir(cfg)
    d.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{d / 'mlflow.db'}"


def registered_model_name(cfg: Mapping[str, Any], k: int) -> str:
    return f"{settings(cfg)['registered_model_prefix']}-k{k}"

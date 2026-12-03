"""Model registry: which trained run serves each K, with every earlier version kept.

The registry is one JSON file per data mode (``results/mlops/registry_<mode>.json``)::

    {"k5": {"champion": 2,
            "versions": [{"version": 1, "model": "gru", "run_id": "...", "pr_auc": 0.41,
                          "stage": "archived", "registered_at": "...", "reason": "initial: ..."},
                         {"version": 2, "model": "lightgbm", "run_id": "...", "stage": "champion", ...}]}}

It is the source of truth for serving: the API loads the champion's run folder. When MLflow is
enabled the same versions are mirrored to MLflow's model registry (``tracking.mirror_version``),
with the alias ``champion`` on the serving version, so both views agree.
A rollback is a promotion of an older version.
"""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from typing import Any, Mapping

from src.mlops.settings import mlops_dir

STAGES = ("champion", "challenger", "archived", "rejected")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Registry:
    """Versions per K for one data mode."""

    def __init__(self, cfg: Mapping[str, Any], mode: str | None = None) -> None:
        self.mode = mode or cfg["data"]["mode"]
        self.path = mlops_dir(cfg) / f"registry_{self.mode}.json"

    # ------------------------------------------------------------------ io
    def load(self) -> dict[str, Any]:
        if not self.path.exists():
            return {}
        return json.loads(self.path.read_text())

    def _save(self, data: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp")
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, self.path)

    # ------------------------------------------------------------------ queries
    def versions(self, k: int) -> list[dict[str, Any]]:
        return list(self.load().get(f"k{k}", {}).get("versions", []))

    def champion(self, k: int) -> dict[str, Any] | None:
        entry = self.load().get(f"k{k}")
        if not entry or entry.get("champion") is None:
            return None
        return next((v for v in entry["versions"] if v["version"] == entry["champion"]), None)

    def ks(self) -> list[int]:
        return sorted(int(key[1:]) for key, e in self.load().items() if e.get("champion") is not None)

    # ------------------------------------------------------------------ changes
    def register(self, k: int, model: str, run_id: str, metrics: Mapping[str, Any] | None = None,
                 stage: str = "challenger", reason: str = "", **extra: Any) -> dict[str, Any]:
        """Add a version (``stage`` champion makes it serve at once and archives the old champion)."""
        if stage not in STAGES:
            raise ValueError(f"stage must be one of {STAGES}")
        data = self.load()
        entry = data.setdefault(f"k{k}", {"champion": None, "versions": []})
        version = {"version": len(entry["versions"]) + 1, "model": model, "run_id": run_id, "stage": stage,
                   "registered_at": _now(), "reason": reason, **dict(metrics or {}), **extra}
        entry["versions"].append(version)
        if stage == "champion":
            self._make_champion(entry, version["version"])
        self._save(data)
        return version

    def promote(self, k: int, version: int, reason: str = "") -> dict[str, Any]:
        """Make an existing version the champion (also how a rollback is done)."""
        data = self.load()
        entry = data.get(f"k{k}")
        if not entry or not any(v["version"] == version for v in entry["versions"]):
            raise KeyError(f"No version {version} registered for K={k}")
        self._make_champion(entry, version, reason)
        self._save(data)
        return next(v for v in entry["versions"] if v["version"] == version)

    def set_stage(self, k: int, version: int, stage: str, reason: str = "") -> None:
        data = self.load()
        for v in data[f"k{k}"]["versions"]:
            if v["version"] == version:
                v["stage"] = stage
                if reason:
                    v["reason"] = reason
        self._save(data)

    def annotate(self, k: int, version: int, **fields: Any) -> None:
        data = self.load()
        for v in data[f"k{k}"]["versions"]:
            if v["version"] == version:
                v.update(fields)
        self._save(data)

    @staticmethod
    def _make_champion(entry: dict[str, Any], version: int, reason: str = "") -> None:
        for v in entry["versions"]:
            if v["version"] == version:
                v["stage"] = "champion"
                v["promoted_at"] = _now()
                if reason:
                    v["reason"] = reason
            elif v["stage"] == "champion":
                v["stage"] = "archived"
        entry["champion"] = version

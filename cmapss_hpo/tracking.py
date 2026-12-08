"""Protocol fingerprints, run metadata and Weights & Biases helpers.
Optuna decides; W&B records."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from . import config

WANDB_MODES = ("online", "offline", "disabled")
# Everything that changes what a CV score means. Studies and baselines store the
# fingerprint of these settings and refuse to be combined with a different one.
STUDY_KEYS = ("protocol_version", "subset", "rul_cap", "window", "sensors", "cv",
              "model_seed", "nn_training")


def study_fingerprint(exp: dict | None = None) -> str:
    exp = exp or config.experiment()
    folds = json.loads(config.resolve(exp["cv"]["folds_file"]).read_text(encoding="utf-8"))["folds"]
    payload = {
        **{k: exp[k] for k in STUDY_KEYS},
        "n_startup_trials": exp["hpo"]["n_startup_trials"],
        "baselines": config.baselines(),
        "search_spaces": config.search_spaces(),
        "folds": folds,
        "data_sha256": config.DATA_SHA256.get(exp["subset"]),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def protocol(exp: dict) -> dict:
    """Human-readable protocol summary for W&B run configs."""
    return {"subset": exp["subset"], "rul_cap": exp["rul_cap"], "window": exp["window"],
            "n_sensors": len(exp["sensors"]), "n_folds": exp["cv"]["n_folds"],
            "protocol_version": exp["protocol_version"], "study_fingerprint": study_fingerprint(exp)}


# ----------------------------------------------------------------------------- metadata
def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", *args], cwd=config.ROOT, capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except Exception:
        return None


def versions() -> dict:
    out = {"python": platform.python_version()}
    for mod in ("numpy", "pandas", "scipy", "sklearn", "xgboost", "optuna", "torch", "wandb"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:
            out[mod] = None
    return out


def hardware() -> dict:
    out = {"platform": platform.platform(), "machine": platform.machine(),
           "processor": platform.processor() or None, "cpu_count": os.cpu_count(), "gpu": None}
    try:
        import torch
        if torch.cuda.is_available():
            out["gpu"] = torch.cuda.get_device_name(0)
            out["cuda"] = torch.version.cuda
    except Exception:
        pass
    return out


def stamp() -> dict:
    """When, on which code and on which machine a result was produced. git_dirty is True when
    a tracked file differs from the commit (new result files do not count)."""
    status = _git("status", "--porcelain", "--untracked-files=no")
    return {"utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "git_commit": _git("rev-parse", "--short", "HEAD"),
            "git_dirty": bool(status) if status is not None else None,
            "versions": versions(), "hardware": hardware()}


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=float), encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------- W&B
def resolve_wandb_mode(cli_value: str | None, fallback: str = "online") -> str:
    """--wandb-mode wins; otherwise the WANDB_MODE environment variable; otherwise `fallback`."""
    mode = cli_value or os.environ.get("WANDB_MODE") or fallback
    if mode not in WANDB_MODES:
        raise SystemExit(f"W&B mode must be one of {WANDB_MODES}, got {mode!r}")
    return mode


def init_run(mode: str, exp: dict, **kwargs):
    """A W&B run usable as a context manager."""
    import wandb
    w = exp.get("wandb", {}) or {}
    return wandb.init(project=w.get("project", "cmapss-hpo"), entity=w.get("entity"),
                      mode=mode, **kwargs)


class NullRun:
    """Stand-in for a W&B run when nothing is logged (no wandb import, no overhead)."""

    def __init__(self):
        self.summary = {}

    def log(self, *args, **kwargs) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> bool:
        return False

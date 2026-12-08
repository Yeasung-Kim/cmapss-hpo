"""Paths, YAML configuration, the model registry and study naming."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
# The two overrides exist for rehearsals and tests: they point the code at a scratch copy
# of the configs and a scratch results folder without touching the real ones.
CONFIG_DIR = Path(os.environ.get("CMAPSS_HPO_CONFIG_DIR") or ROOT / "configs")
RESULTS_DIR = Path(os.environ.get("CMAPSS_HPO_RESULTS_DIR") or ROOT / "results")

TREE_MODELS = ("rf", "xgb")
NN_MODELS = ("cnn", "lstm")
MODELS = TREE_MODELS + NN_MODELS                           # the main protocol
EXTENSIONS = {"cnn_phys": "cnn", "lstm_phys": "lstm"}      # optional: base network + consistency loss
SAMPLERS = ("tpe", "random")
PRUNERS = ("none", "median")

# NASA release of C-MAPSS (CMAPSSData.zip), verified 2026-11-09.
DATA_SHA256 = {
    "FD001": {
        "train_FD001.txt": "963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8",
        "test_FD001.txt": "3cda7109ce17bafb5443f2ac926cfcf88154b941b8c4cf95eb55d1ddd6f52851",
        "RUL_FD001.txt": "a19c8ec94931949d0485bdc35118206e9c81c4547b422efb9cf86f4ceddbceca",
    },
}


def load_yaml(name: str) -> dict[str, Any]:
    with open(CONFIG_DIR / name, encoding="utf-8") as f:
        return yaml.safe_load(f)


def experiment() -> dict[str, Any]:
    return load_yaml("experiment.yaml")


def baselines() -> dict[str, Any]:
    return load_yaml("baselines.yaml")


def search_spaces() -> dict[str, Any]:
    return load_yaml("search_spaces.yaml")


def resolve(path: str | Path) -> Path:
    """Resolve a path from the configs relative to the repository root."""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def all_models() -> tuple[str, ...]:
    return MODELS + tuple(EXTENSIONS)


def base_model(model: str) -> str:
    """'cnn_phys' -> 'cnn'; main models map to themselves."""
    return EXTENSIONS.get(model, model)


def is_nn(model: str) -> bool:
    return base_model(model) in NN_MODELS


def study_name(model: str, sampler: str, seed: int, subset: str | None = None,
               pruner: str = "none") -> str:
    subset = subset or experiment()["subset"]
    name = f"{subset.lower()}-{model}-{sampler}-s{seed}"
    return name if pruner == "none" else f"{name}-{pruner}"


def study_path(name: str) -> Path:
    """One SQLite file per study: no lock contention between parallel studies, and
    studies run on different machines are combined by copying files."""
    return RESULTS_DIR / "studies" / f"{name}.db"


def storage_url(name: str) -> str:
    return "sqlite:///" + study_path(name).resolve().as_posix()


def sampler_checkpoint_path(name: str) -> Path:
    return RESULTS_DIR / "studies" / f"{name}.sampler.pkl"


def setup_console() -> None:
    """Make printing safe on consoles whose encoding cannot show every character."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

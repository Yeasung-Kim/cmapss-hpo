"""Shared fixtures: a tiny synthetic data bundle (no C-MAPSS files needed) and a scratch
results folder so tests never touch real results."""
import numpy as np
import pytest

from cmapss_hpo import config, data


def make_tiny(n_engines: int = 10, life: int = 40, window: int = 8, n_sensors: int = 3,
              cap: float = 20.0, seed: int = 0) -> data.Prepared:
    """Engines whose sensors drift toward failure, with 5 engine-level folds."""
    rng = np.random.default_rng(seed)
    sensors = [f"s{i + 1}" for i in range(n_sensors)]
    rows, row_units, xs, ys, yt, units, ends = [], [], [], [], [], [], []
    for u in range(1, n_engines + 1):
        t = np.arange(1, life + 1)
        vals = (0.05 * t[:, None] * np.arange(1, n_sensors + 1) + rng.normal(0, 0.3, (life, n_sensors))
                + 100.0 * np.arange(n_sensors)).astype(np.float32)
        rows.append(vals)
        row_units.append(np.full(life, u))
        for end in range(window, life + 1):
            xs.append(vals[end - window:end])
            yt.append(float(life - end))
            ys.append(min(float(life - end), cap))
            units.append(u)
            ends.append(end)
    X = np.stack(xs)
    X_tab, names = data.window_features(X, sensors)
    folds = data.make_folds(np.arange(1, n_engines + 1), 5, 0)
    return data.Prepared("TINY", sensors, window, cap, X, X_tab, names, np.array(ys), np.array(yt),
                         np.array(units), np.array(ends), np.concatenate(rows), np.concatenate(row_units), folds)


@pytest.fixture(scope="session")
def tiny() -> data.Prepared:
    return make_tiny()


@pytest.fixture
def scratch_results(tmp_path, monkeypatch):
    """Point the package at an empty results folder for the duration of a test."""
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path / "results")
    return tmp_path / "results"

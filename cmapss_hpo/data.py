"""C-MAPSS loading, RUL labels, causal windows, tree features and engine-level folds.

Only `prepare_test` touches the official test set; it is called by evaluate.py alone.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

COLUMNS = ["unit", "cycle", "set1", "set2", "set3"] + [f"s{i}" for i in range(1, 22)]
STATS = ("last", "mean", "std", "slope")
_KNOWN_HASHES = {name: digest for files in config.DATA_SHA256.values() for name, digest in files.items()}


# ----------------------------------------------------------------------------- raw files
def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_file(path: str | Path) -> None:
    """Refuse a data file that is not byte-identical to the NASA release."""
    path = Path(path)
    expected = _KNOWN_HASHES.get(path.name)
    if expected is not None and file_sha256(path) != expected:
        raise ValueError(f"{path} does not match the NASA release (SHA-256 mismatch). "
                         "Run scripts/download_data.py to fetch it again.")


def read_cmapss(path: str | Path, verify: bool = True) -> pd.DataFrame:
    """Read one C-MAPSS text file. Whitespace separation avoids the empty columns
    that trailing spaces create with sep=' '."""
    if verify:
        verify_file(path)
    df = pd.read_csv(path, sep=r"\s+", header=None)
    if df.shape[1] != len(COLUMNS):
        raise ValueError(f"{path}: expected {len(COLUMNS)} columns, got {df.shape[1]}")
    df.columns = COLUMNS
    df["unit"] = df["unit"].astype(int)
    df["cycle"] = df["cycle"].astype(int)
    return df.sort_values(["unit", "cycle"]).reset_index(drop=True)


def load_train(data_dir: str | Path, subset: str = "FD001", verify: bool = True) -> pd.DataFrame:
    return read_cmapss(Path(data_dir) / f"train_{subset}.txt", verify)


def load_test(data_dir: str | Path, subset: str = "FD001",
              verify: bool = True) -> tuple[pd.DataFrame, np.ndarray]:
    """Test trajectories plus the true RUL at each test engine's last observed cycle.
    Line i of RUL_FDxxx.txt belongs to test unit i."""
    data_dir = Path(data_dir)
    test = read_cmapss(data_dir / f"test_{subset}.txt", verify)
    rul_path = data_dir / f"RUL_{subset}.txt"
    if verify:
        verify_file(rul_path)
    rul = pd.read_csv(rul_path, sep=r"\s+", header=None).iloc[:, 0].to_numpy(dtype=float)
    units = np.sort(test["unit"].unique())
    if len(rul) != len(units) or not np.array_equal(units, np.arange(1, len(units) + 1)):
        raise ValueError("RUL file does not line up with test units 1..N")
    return test, rul


# ----------------------------------------------------------------------------- labels
def add_rul(train: pd.DataFrame, cap: float) -> pd.DataFrame:
    """True RUL = T_end - cycle (0 at the last cycle); training target = min(true RUL, cap)."""
    out = train.copy()
    t_end = out.groupby("unit")["cycle"].transform("max")
    out["rul_true"] = (t_end - out["cycle"]).astype(float)
    out["rul"] = np.minimum(out["rul_true"], float(cap))
    return out


def find_constant_columns(train: pd.DataFrame, max_unique: int = 2) -> list[str]:
    """Settings/sensors with at most `max_unique` distinct values on the training data."""
    return [c for c in COLUMNS[2:] if train[c].nunique() <= max_unique]


# ----------------------------------------------------------------------------- windows
def make_windows(df: pd.DataFrame, sensors: list[str], window: int,
                 label_cols: tuple[str, ...] = ("rul", "rul_true")):
    """Stride-1 causal windows per engine.

    Returns X (N, window, F), labels {col: (N,)}, unit (N,), end_cycle (N,).
    The window ending at cycle t contains cycles t-window+1 ... t only."""
    xs, units, ends = [], [], []
    labels = {c: [] for c in label_cols}
    for unit, g in df.groupby("unit", sort=True):
        vals = g[sensors].to_numpy(dtype=np.float32)
        n = len(vals)
        if n < window:
            raise ValueError(f"unit {unit}: {n} cycles < window {window}")
        win = np.lib.stride_tricks.sliding_window_view(vals, window, axis=0)  # (n-w+1, F, w)
        xs.append(np.ascontiguousarray(win.transpose(0, 2, 1)))
        units.append(np.full(n - window + 1, unit, dtype=int))
        ends.append(g["cycle"].to_numpy()[window - 1:])
        for c in label_cols:
            labels[c].append(g[c].to_numpy(dtype=float)[window - 1:])
    return (np.concatenate(xs), {c: np.concatenate(v) for c, v in labels.items()},
            np.concatenate(units), np.concatenate(ends))


def last_windows(df: pd.DataFrame, sensors: list[str], window: int):
    """One window per engine: its last `window` observed cycles."""
    xs, units, n_cycles = [], [], []
    for unit, g in df.groupby("unit", sort=True):
        vals = g[sensors].to_numpy(dtype=np.float32)
        if len(vals) < window:
            raise ValueError(f"unit {unit}: {len(vals)} cycles < window {window}")
        xs.append(vals[-window:])
        units.append(unit)
        n_cycles.append(len(vals))
    return np.stack(xs), np.array(units), np.array(n_cycles)


def window_features(X: np.ndarray, sensors: list[str]) -> tuple[np.ndarray, list[str]]:
    """Per sensor: last value, mean, std and least-squares slope over the window -> (N, 4F).
    The trees read these statistics unscaled."""
    Xd = X.astype(np.float64)
    w = Xd.shape[1]
    t = np.arange(w, dtype=np.float64)
    tc = t - t.mean()
    mean = Xd.mean(axis=1)
    feats = np.concatenate([
        Xd[:, -1, :],
        mean,
        Xd.std(axis=1),
        np.einsum("w,nwf->nf", tc, Xd - mean[:, None, :]) / float((tc ** 2).sum()),
    ], axis=1)
    names = [f"{s}_{k}" for k in STATS for s in sensors]
    return feats.astype(np.float32), names


# ----------------------------------------------------------------------------- folds
def make_folds(units, n_folds: int, seed: int) -> list[list[int]]:
    """Random, equal-size engine groups: no engine appears in two folds."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(np.sort(np.unique(units)))
    return [sorted(int(u) for u in perm[k::n_folds]) for k in range(n_folds)]


def load_or_create_folds(path: str | Path, units, n_folds: int, seed: int, subset: str):
    path = Path(path)
    all_units = sorted(int(u) for u in np.unique(units))
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        folds = saved["folds"]
        if (saved.get("subset") != subset or len(folds) != n_folds
                or saved.get("seed") != seed or sorted(sum(folds, [])) != all_units):
            raise ValueError(f"{path} does not match the experiment config; "
                             "delete it only if you have not started any study yet")
        return folds
    folds = make_folds(all_units, n_folds, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"subset": subset, "n_folds": n_folds, "seed": seed,
                                "folds": folds}, indent=1), encoding="utf-8")
    return folds


# ----------------------------------------------------------------------------- scaling
@dataclass
class Standardizer:
    """z-score per sensor. Statistics are accumulated in float64: sensors such as s8 and
    s13 (values near 2388, std near 0.07) lose most of their variance to rounding when
    20,000 float32 values are summed naively."""
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, rows: np.ndarray) -> "Standardizer":
        mean = rows.mean(axis=0, dtype=np.float64)
        std = rows.std(axis=0, dtype=np.float64)
        std[std == 0] = 1.0
        return cls(mean, std)

    def transform(self, X: np.ndarray) -> np.ndarray:
        return ((X.astype(np.float64) - self.mean) / self.std).astype(np.float32)


# ----------------------------------------------------------------------------- bundles
@dataclass
class Prepared:
    """Everything the CV loop needs, built from the training engines only."""
    subset: str
    sensors: list[str]
    window: int
    cap: float
    X_seq: np.ndarray        # (N, W, F) raw sensor windows
    X_tab: np.ndarray        # (N, 4F) window statistics
    tab_names: list[str]
    y: np.ndarray            # capped RUL at the window end (training target)
    y_true: np.ndarray       # uncapped RUL at the window end
    units: np.ndarray        # engine id of each window (windows are sorted by engine, cycle)
    end_cycle: np.ndarray
    rows: np.ndarray         # raw sensor rows of all training engines (for scalers)
    row_units: np.ndarray
    folds: list[list[int]]

    def fold_indices(self, k: int) -> tuple[np.ndarray, np.ndarray]:
        val = np.isin(self.units, self.folds[k])
        return np.flatnonzero(~val), np.flatnonzero(val)

    def scaler_for(self, window_idx: np.ndarray) -> Standardizer:
        """Fit a scaler on the raw rows of the engines behind these windows only."""
        units = np.unique(self.units[window_idx])
        return Standardizer.fit(self.rows[np.isin(self.row_units, units)])

    def next_positions(self, window_idx: np.ndarray) -> np.ndarray:
        """For each window in `window_idx` (ascending), the position inside `window_idx` of
        the same engine's window one cycle later, or -1 if there is none."""
        u, c = self.units[window_idx], self.end_cycle[window_idx]
        nxt = np.full(len(window_idx), -1, dtype=np.int64)
        follows = (u[1:] == u[:-1]) & (c[1:] == c[:-1] + 1)
        nxt[:-1][follows] = np.arange(1, len(window_idx))[follows]
        return nxt


@dataclass
class Trajectories:
    """Every window of every test engine, in engine and cycle order: the inputs for the RUL
    prediction a model would have made at each observed cycle from cycle `window` on."""
    X_seq: np.ndarray        # (M, W, F)
    X_tab: np.ndarray        # (M, 4F)
    units: np.ndarray        # (M,) engine id of each window
    end_cycle: np.ndarray    # (M,) last cycle of each window
    rul_true: np.ndarray     # (M,) true RUL at that cycle (uncapped)

    def step_mask(self) -> np.ndarray:
        """mask[i] is True when window i+1 is the same engine one cycle later (length M-1)."""
        return (self.units[1:] == self.units[:-1]) & (self.end_cycle[1:] == self.end_cycle[:-1] + 1)


@dataclass
class TestSet:
    X_seq: np.ndarray        # (n_engines, W, F) last window of each test engine
    X_tab: np.ndarray
    units: np.ndarray
    rul_true: np.ndarray     # truth at the last observed cycle (uncapped)
    n_cycles: np.ndarray     # observed cycles per test engine
    traj: Trajectories | None = None   # all windows of the same engines (secondary analyses)


def prepare(exp: dict | None = None) -> Prepared:
    exp = exp or config.experiment()
    subset, window, cap = exp["subset"], int(exp["window"]), float(exp["rul_cap"])
    sensors = list(exp["sensors"])
    train = add_rul(load_train(config.resolve(exp["data_dir"]), subset), cap)
    X, labels, units, ends = make_windows(train, sensors, window)
    X_tab, names = window_features(X, sensors)
    cv = exp["cv"]
    folds = load_or_create_folds(config.resolve(cv["folds_file"]), train["unit"],
                                 int(cv["n_folds"]), int(cv["fold_seed"]), subset)
    return Prepared(subset, sensors, window, cap, X, X_tab, names, labels["rul"],
                    labels["rul_true"], units, ends,
                    train[sensors].to_numpy(dtype=np.float32), train["unit"].to_numpy(), folds)


def prepare_test(exp: dict | None = None) -> TestSet:
    """The official test set. Only evaluate.py (after Freeze 2) should call this."""
    exp = exp or config.experiment()
    sensors, window = list(exp["sensors"]), int(exp["window"])
    test, rul = load_test(config.resolve(exp["data_dir"]), exp["subset"])
    X, units, n_cycles = last_windows(test, sensors, window)
    X_tab, _ = window_features(X, sensors)
    return TestSet(X, X_tab, units, rul[units - 1], n_cycles, trajectory_windows(test, rul, sensors, window))


def trajectory_windows(test: pd.DataFrame, rul_at_end: np.ndarray, sensors: list[str],
                       window: int) -> Trajectories:
    """All windows of the test engines. The true RUL at an observed cycle is the RUL at the
    engine's last observed cycle (line `unit` of the RUL file) plus the cycles observed after it."""
    df = test.copy()
    last = df.groupby("unit")["cycle"].transform("max")
    df["rul_true"] = np.asarray(rul_at_end, dtype=float)[df["unit"].to_numpy() - 1] + (last - df["cycle"]).to_numpy()
    X, labels, units, ends = make_windows(df, sensors, window, label_cols=("rul_true",))
    X_tab, _ = window_features(X, sensors)
    return Trajectories(X, X_tab, units, ends, labels["rul_true"])


def rehearsal_split(data: Prepared, fold: int = 0, seed: int = 123,
                    rul_range: tuple[int, int] = (10, 150)):
    """Stand-in for the test set built from training engines, so evaluate.py can be
    exercised before the freeze without touching the real test set.

    Each engine of `fold` is cut so that its remaining life is drawn uniformly from
    `rul_range`, the truncation range Saxena et al. (2008) describe for the C-MAPSS
    challenge test sets (10-150 cycles); the other engines form the training pool.
    Rehearsal numbers check the code path; they are not performance estimates."""
    rng = np.random.default_rng(seed)
    held = np.isin(data.units, data.folds[fold])
    xs, units, truths, n_cyc, observed = [], [], [], [], []
    for u in data.folds[fold]:
        idx = np.flatnonzero(data.units == u)          # windows of this engine, in order
        ruls = data.y_true[idx]
        target = rng.integers(rul_range[0], int(min(rul_range[1], ruls.max())) + 1)
        cut = int(np.argmin(np.abs(ruls - target)))    # truncation point with that RUL
        pick = idx[cut]
        xs.append(data.X_seq[pick])
        units.append(u)
        truths.append(data.y_true[pick])
        n_cyc.append(int(data.end_cycle[pick]))
        observed.append(idx[:cut + 1])                 # the windows seen up to the truncation
    X = np.stack(xs)
    X_tab, _ = window_features(X, data.sensors)
    seen = np.concatenate(observed)
    traj = Trajectories(data.X_seq[seen], data.X_tab[seen], data.units[seen], data.end_cycle[seen],
                        data.y_true[seen])
    pseudo_test = TestSet(X, X_tab, np.array(units), np.array(truths), np.array(n_cyc), traj)
    return np.flatnonzero(~held), pseudo_test

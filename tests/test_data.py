"""Leakage, label and scaling checks. Tests marked `real` use the FD001 training file and
are skipped if it has not been downloaded; the official test files are never read here."""
import numpy as np
import pytest

from cmapss_hpo import config, data

EXP = config.experiment()
DATA_DIR = config.resolve(EXP["data_dir"])
real = pytest.mark.skipif(not (DATA_DIR / "train_FD001.txt").exists(),
                          reason="run scripts/download_data.py first")


@pytest.fixture(scope="module")
def train():
    return data.add_rul(data.load_train(DATA_DIR, EXP["subset"]), EXP["rul_cap"])


@pytest.fixture(scope="module")
def prepared():
    return data.prepare(EXP)


@real
def test_raw_shapes(train):
    assert train.shape[0] == 20631
    assert train["unit"].nunique() == 100
    lives = train.groupby("unit")["cycle"].max()
    assert (lives.min(), lives.max()) == (128, 362)


@real
def test_labels(train):
    last = train.groupby("unit").tail(1)
    assert (last["rul_true"] == 0).all()                       # 0 at the failure cycle
    assert train["rul"].max() == EXP["rul_cap"]
    assert (train["rul"] <= train["rul_true"]).all()
    diffs = train.groupby("unit")["rul_true"].diff().dropna()
    assert (diffs == -1).all()                                 # one cycle per row


@real
def test_dropped_sensors_are_constant(train):
    constant = set(data.find_constant_columns(train))
    constant_sensors = {c for c in constant if not c.startswith("set")}
    assert constant_sensors == set(EXP["dropped_sensors"])     # exactly the 7 flat sensors
    assert not constant & set(EXP["sensors"])                  # nothing informative dropped


@real
def test_windows_are_causal(train, prepared):
    assert prepared.X_seq.shape == (17731, EXP["window"], len(EXP["sensors"]))
    rng = np.random.default_rng(0)
    for i in rng.integers(0, len(prepared.y), 25):
        unit, end = prepared.units[i], prepared.end_cycle[i]
        g = train[train["unit"] == unit].set_index("cycle")
        expected = g.loc[end - EXP["window"] + 1:end, EXP["sensors"]].to_numpy(np.float32)
        assert np.array_equal(prepared.X_seq[i], expected)    # only past and current cycles
        assert prepared.y[i] == g.loc[end, "rul"]


@real
def test_folds_split_by_engine(prepared):
    folds = prepared.folds
    assert len(folds) == 5 and all(len(f) == 20 for f in folds)
    assert sorted(sum(folds, [])) == list(range(1, 101))
    for k in range(5):
        tr, va = prepared.fold_indices(k)
        assert not set(prepared.units[tr]) & set(prepared.units[va])
        assert len(tr) + len(va) == len(prepared.y)


@real
def test_scaler_matches_float64_reference(prepared):
    """Regression test: float32 accumulation overstated the std of s8 and s13 by about 60%."""
    for idx in (prepared.fold_indices(0)[0], np.arange(len(prepared.y))):
        sc = prepared.scaler_for(idx)
        rows = prepared.rows[np.isin(prepared.row_units, np.unique(prepared.units[idx]))].astype(np.float64)
        np.testing.assert_allclose(sc.mean, rows.mean(axis=0), rtol=1e-9)
        np.testing.assert_allclose(sc.std, rows.std(axis=0), rtol=1e-7)
        z = sc.transform(rows.astype(np.float32))
        assert np.abs(z.mean(axis=0)).max() < 1e-3 and np.abs(z.std(axis=0) - 1).max() < 1e-3


@real
def test_scaler_uses_training_engines_only(prepared):
    tr, _ = prepared.fold_indices(0)
    sc = prepared.scaler_for(tr)
    everything = prepared.rows.astype(np.float64).mean(axis=0)
    assert not np.allclose(sc.mean, everything, rtol=1e-9)


@real
def test_rehearsal_split_uses_training_engines(prepared):
    pool, pseudo = data.rehearsal_split(prepared, fold=0)
    assert set(pseudo.units) == set(prepared.folds[0])
    assert not set(prepared.units[pool]) & set(prepared.folds[0])
    assert pseudo.rul_true.min() >= 10 and pseudo.rul_true.max() <= 150   # test-like truncation
    traj = pseudo.traj                                  # the cycles observed before the truncation
    assert traj.step_mask().sum() == len(traj.units) - len(pseudo.units)
    for i, u in enumerate(pseudo.units):
        w = np.flatnonzero(traj.units == u)
        assert traj.end_cycle[w][0] == EXP["window"] and traj.end_cycle[w][-1] == pseudo.n_cycles[i]
        assert traj.rul_true[w][-1] == pseudo.rul_true[i] and np.all(np.diff(traj.rul_true[w]) == -1)
        assert np.array_equal(traj.X_seq[w[-1]], pseudo.X_seq[i])


def test_data_hash_is_checked(tmp_path):
    fake = tmp_path / "train_FD001.txt"
    fake.write_text("1 1 " + " ".join(["0.0"] * 24) + "\n")
    with pytest.raises(ValueError, match="SHA-256"):
        data.load_train(tmp_path, "FD001")


def test_window_features():
    t = np.arange(30, dtype=np.float32)
    X = np.stack([np.stack([2 * t + 1, np.full(30, 5.0, np.float32)], axis=1)])
    feats, names = data.window_features(X, ["a", "b"])
    f = dict(zip(names, feats[0]))
    assert len(names) == 8
    assert f["a_last"] == 59 and f["a_mean"] == pytest.approx(30.0)
    assert f["a_slope"] == pytest.approx(2.0) and f["b_slope"] == pytest.approx(0.0)
    assert f["b_std"] == pytest.approx(0.0)


def test_next_positions(tiny):
    tr, _ = tiny.fold_indices(0)
    nxt = tiny.next_positions(tr)
    ok = nxt >= 0
    assert ok.sum() == len(tr) - len(np.unique(tiny.units[tr]))        # all but each engine's last window
    assert np.all(tiny.units[tr][nxt[ok]] == tiny.units[tr][ok])
    assert np.all(tiny.end_cycle[tr][nxt[ok]] == tiny.end_cycle[tr][ok] + 1)


def test_test_units_and_uncapped_truth_align(tmp_path):
    """Synthetic test files written in shuffled order: truth i must meet the last window of unit i."""
    rng = np.random.default_rng(0)
    lengths = {1: 12, 2: 9, 3: 15}
    lines = []
    for u, n in lengths.items():
        for c in range(1, n + 1):
            lines.append([u, c] + [0.0] * 3 + [100 * u + c] * 21)
    order = rng.permutation(len(lines))
    (tmp_path / "test_FDXXX.txt").write_text("\n".join(" ".join(str(v) for v in lines[i]) + " " for i in order))
    (tmp_path / "RUL_FDXXX.txt").write_text("140 \n7 \n33 \n")
    test, rul = data.load_test(tmp_path, "FDXXX", verify=False)
    X, units, n_cycles = data.last_windows(test, ["s2"], 5)
    assert list(units) == [1, 2, 3] and list(n_cycles) == [12, 9, 15]
    assert list(rul[units - 1]) == [140.0, 7.0, 33.0]                   # uncapped, in unit order
    for i, u in enumerate(units):
        assert list(X[i, :, 0]) == [100 * u + c for c in range(lengths[u] - 4, lengths[u] + 1)]
    # Every window of every engine: the truth at an earlier cycle is the file value plus the cycles left.
    traj = data.trajectory_windows(test, rul, ["s2"], 5)
    assert len(traj.units) == (12 - 4) + (9 - 4) + (15 - 4)
    first = traj.units == 1
    assert list(traj.end_cycle[first]) == list(range(5, 13))
    assert list(traj.rul_true[first]) == [140.0 + (12 - c) for c in range(5, 13)]
    assert traj.step_mask().sum() == len(traj.units) - 3               # no step from one engine to the next
    for i, u in enumerate(units):
        last = np.flatnonzero(traj.units == u)[-1]                      # the window the headline score uses
        assert np.array_equal(traj.X_seq[last], X[i]) and traj.rul_true[last] == rul[u - 1]

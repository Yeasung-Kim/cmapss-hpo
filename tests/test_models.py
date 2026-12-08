"""Model and training-loop checks on tiny synthetic data (no C-MAPSS files needed)."""
import numpy as np
import pytest

from cmapss_hpo import config
from cmapss_hpo.cv import run_cv
from cmapss_hpo.models import build_tree

torch = pytest.importorskip("torch")
from cmapss_hpo import nn as nn_mod  # noqa: E402
from cmapss_hpo.nn import build_model, consistency_penalty, predict_nn, train_nn  # noqa: E402

BASE = config.baselines()
NN_CFG = {"max_epochs": 3, "patience": 2, "grad_clip": 5.0}


def tiny_xy(n=64, w=30, f=14, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, w, f)).astype(np.float32)
    y = np.clip(60 + 30 * X[:, -1, 0], 0, 125)
    return X, y


@pytest.mark.parametrize("layers,kernel", [(1, 3), (4, 9)])
def test_cnn_output_shape(layers, kernel):
    params = {**BASE["cnn"], "n_conv_layers": layers, "kernel_size": kernel}
    assert build_model("cnn", params, 14, 30)(torch.zeros(5, 30, 14)).shape == (5,)


@pytest.mark.parametrize("layers,bidirectional", [(1, False), (3, False), (2, True)])
def test_lstm_output_shape(layers, bidirectional):
    params = {**BASE["lstm"], "n_layers": layers, "bidirectional": bidirectional}
    assert build_model("lstm", params, 14, 30)(torch.zeros(5, 30, 14)).shape == (5,)


def test_every_architecture_in_the_search_spaces_trains():
    """A configuration that cannot be built would fail again on every retry of its trial, so
    every combination of the structural hyperparameters gets one forward and backward pass."""
    import itertools
    spaces = config.search_spaces()
    x, y = torch.randn(4, 30, 14), torch.rand(4)
    count = 0
    for kind in ("cnn", "lstm"):
        grids = {}
        for name, spec in spaces[kind].items():
            if name in ("dropout", "learning_rate", "batch_size"):
                continue
            assert spec["type"] in ("int", "categorical"), name
            grids[name] = spec["choices"] if spec["type"] == "categorical" else range(spec["low"], spec["high"] + 1)
        for combo in itertools.product(*grids.values()):
            net = build_model(kind, {**BASE[kind], **dict(zip(grids, combo))}, 14, 30)
            loss = torch.nn.functional.mse_loss(net(x), y)
            loss.backward()
            assert torch.isfinite(loss), (kind, combo)
            count += 1
    assert count == 4 * 3 * 4 * 3 + 3 * 3 * 2 * 3


def test_bidirectional_lstm_reads_the_whole_window():
    """The summary must depend on the first cycle of the window, not only on the last ones."""
    torch.manual_seed(0)
    net = build_model("lstm", {**BASE["lstm"], "n_layers": 1, "bidirectional": True, "dropout": 0.0}, 3, 10).eval()
    x = torch.zeros(1, 10, 3)
    x2 = x.clone()
    x2[0, 0, :] = 5.0
    assert not torch.allclose(net(x), net(x2))


@pytest.mark.parametrize("kind", ["cnn", "lstm"])
def test_training_modes_and_seeding(kind):
    X, y = tiny_xy()
    params = {**BASE[kind], "batch_size": 16}
    net, info = train_nn(kind, X[:48], y[:48], params, cap=125, X_va=X[48:], y_va=y[48:],
                         max_epochs=4, patience=2)
    assert 1 <= info["best_epoch"] <= 4 and info["epochs_run"] <= 4 and not info["diverged"]
    pred = predict_nn(net, X[48:], 125)
    assert pred.shape == (16,) and pred.min() >= 0 and pred.max() <= 125
    runs = [predict_nn(train_nn(kind, X, y, params, cap=125, epochs=2, seed=7)[0], X, 125) for _ in range(2)]
    assert np.array_equal(runs[0], runs[1])                       # same seed, same result (CPU)
    assert train_nn(kind, X, y, params, cap=125, epochs=3)[1]["epochs_run"] == 3


def test_consistency_penalty_admissible_range():
    cap = 125.0
    pred = torch.tensor([50.0, 50.0, 50.0, 50.0, 50.0]) / cap
    nxt = torch.tensor([49.0, 50.0, 49.5, 52.0, 47.0]) / cap     # -1, 0, -0.5 allowed; +2 and -3 violate
    per_pair = [float(consistency_penalty(pred[i:i + 1], nxt[i:i + 1], cap)) * cap ** 2 for i in range(5)]
    assert per_pair[:3] == pytest.approx([0.0, 0.0, 0.0], abs=1e-6)
    assert per_pair[3] == pytest.approx(4.0, rel=1e-4)            # 2 cycles of increase, squared
    assert per_pair[4] == pytest.approx(4.0, rel=1e-4)            # 2 cycles beyond the -1 limit, squared


@pytest.mark.parametrize("kind", ["cnn", "lstm"])
def test_consistency_weight_zero_is_the_base_model(kind, tiny):
    tr, _ = tiny.fold_indices(0)
    X = tiny.scaler_for(tr).transform(tiny.X_seq[tr])
    params = {**BASE[kind], "batch_size": 32}
    kw = dict(cap=tiny.cap, epochs=2, seed=0)
    base = predict_nn(train_nn(kind, X, tiny.y[tr], params, **kw)[0], X, tiny.cap)
    zero = predict_nn(train_nn(kind, X, tiny.y[tr], {**params, "consistency_weight": 0.0},
                               next_idx=tiny.next_positions(tr), **kw)[0], X, tiny.cap)
    assert np.array_equal(base, zero)
    net, info = train_nn(kind, X, tiny.y[tr], {**params, "consistency_weight": 10.0},
                         next_idx=tiny.next_positions(tr), **kw)
    strong = predict_nn(net, X, tiny.cap)
    assert np.all(np.isfinite(strong)) and not np.array_equal(base, strong)
    with pytest.raises(ValueError):
        train_nn(kind, X, tiny.y[tr], {**params, "consistency_weight": 1.0}, **kw)   # needs next_idx


def test_permutation_importance_finds_the_sensor_a_model_uses():
    from cmapss_hpo.evaluate import permutation_importance
    rng = np.random.default_rng(0)
    order = rng.permutation(200)
    X_seq = rng.normal(size=(200, 6, 3))                       # raw windows: 3 sensors
    truth = np.clip(50 + 20 * X_seq[:, -1, 1], 0, 125)
    out = permutation_importance(lambda X: 50 + 20 * X[:, -1, 1], X_seq, 3, truth, 125.0, order)
    assert out[1] > 5 and out[0] == 0 and out[2] == 0          # only sensor 2 carries the signal
    X_tab = rng.normal(size=(200, 12))                         # window statistics: 4 columns per sensor
    truth = np.clip(60 + 10 * X_tab[:, 0] + 10 * X_tab[:, 9], 0, 125)      # sensor 1 (columns 0, 3, 6, 9)
    out = permutation_importance(lambda X: 60 + 10 * X[:, 0] + 10 * X[:, 9], X_tab, 3, truth, 125.0, order)
    assert out[0] > 5 and out[1] == 0 and out[2] == 0
    from cmapss_hpo.data import window_features                # the column layout the shuffle relies on
    names = window_features(X_seq.astype(np.float32), ["a", "b", "c"])[1]
    assert [names[c] for c in 1 + 3 * np.arange(4)] == ["b_last", "b_mean", "b_std", "b_slope"]


@pytest.mark.parametrize("name", ["rf", "xgb"])
def test_tree_baselines_fit(name):
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(200, 56)).astype(np.float32), rng.uniform(0, 125, 200)
    model = build_tree(name, BASE[name], seed=0, n_jobs=1).fit(X, y)
    assert model.predict(X).shape == (200,)


@pytest.mark.parametrize("model", ["xgb", "cnn", "lstm", "cnn_phys"])
def test_run_cv_on_tiny_data(model, tiny):
    params = dict(BASE[config.base_model(model)])
    if model == "xgb":
        params["n_estimators"] = 20
    if model == "cnn_phys":
        params["consistency_weight"] = 1.0
    res = run_cv(model, params, tiny, n_jobs=1, nn_cfg=NN_CFG)
    assert len(res.fold_rmse) == 5 and np.all(np.isfinite(res.fold_rmse))
    assert np.all(np.isfinite(res.oof)) and res.oof.min() >= 0 and res.oof.max() <= tiny.cap
    if config.is_nn(model):
        assert len(res.best_epochs) == 5 and min(res.best_epochs) >= 1


def test_diverged_fold_scores_as_constant_predictor(tiny, monkeypatch):
    """A network whose predictions are not finite gets the training-mean prediction, so the
    trial keeps a finite value and counts toward the budget."""
    monkeypatch.setattr(nn_mod, "predict_nn", lambda net, X, cap, batch_size=4096: np.full(len(X), np.nan))
    res = run_cv("cnn", BASE["cnn"], tiny, nn_cfg={"max_epochs": 1, "patience": 1, "grad_clip": 5.0})
    assert res.diverged_folds == [0, 1, 2, 3, 4] and np.all(np.isfinite(res.fold_rmse))
    tr, va = tiny.fold_indices(0)
    expected = np.sqrt(np.mean((tiny.y[va] - tiny.y[tr].mean()) ** 2))
    assert res.fold_rmse[0] == pytest.approx(expected)
    assert res.summary()["n_diverged_folds"] == 5

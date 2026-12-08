"""Search bookkeeping: exact resume, protocol fingerprint, pruning guard, naming."""
import copy

import optuna
import pytest
from optuna.trial import TrialState

from cmapss_hpo import config, hpo, tracking
from cmapss_hpo.cv import run_cv

optuna.logging.set_verbosity(optuna.logging.WARNING)


def toy_objective(t):
    x = t.suggest_float("x", 0, 1)
    y = t.suggest_int("y", 1, 32, log=True)
    c = t.suggest_categorical("c", [16, 32, 64])
    return (x - 0.3) ** 2 + 0.01 * y + (0.05 if c == 16 else 0.0)


def sequence(study):
    return [(round(t.params["x"], 9), t.params["y"], t.params["c"])
            for t in study.trials if t.state == TrialState.COMPLETE]


def session(tmp_path, tag, kind, n, kill=False):
    """One process lifetime of a study, using the same helpers as hpo.main."""
    ckpt = tmp_path / f"{tag}.pkl"
    study = optuna.create_study(storage=f"sqlite:///{(tmp_path / (tag + '.db')).as_posix()}", study_name="s",
                                sampler=hpo.make_sampler(kind, 42, 10), load_if_exists=True)
    hpo.fail_stale_trials(study)
    hpo.restore_sampler(study, ckpt)
    study.optimize(toy_objective, n_trials=n, callbacks=[hpo.checkpoint_callback(ckpt)])
    if kill:                                   # a trial that was sampled but never finished
        toy_objective(study.ask())
    return study


@pytest.mark.parametrize("kind", ["tpe", "random"])
def test_resume_matches_uninterrupted_search(tmp_path, kind):
    """Regression test: a fresh seeded sampler on resume replayed the first trials."""
    reference = sequence(session(tmp_path, "ref", kind, 25))
    for n in (3, 4, 9):
        session(tmp_path, "cut", kind, n)
    resumed = sequence(session(tmp_path, "cut", kind, 9))
    assert resumed == reference and len(set(resumed)) == 25


def test_resume_after_a_killed_trial(tmp_path):
    reference = sequence(session(tmp_path, "ref", "tpe", 25))
    session(tmp_path, "kill", "tpe", 12, kill=True)
    study = session(tmp_path, "kill", "tpe", 13)
    states = [t.state for t in study.trials]
    assert states.count(TrialState.FAIL) == 1 and TrialState.RUNNING not in states
    assert sequence(study) == reference


def test_resume_refuses_a_missing_or_stale_checkpoint(tmp_path):
    session(tmp_path, "a", "tpe", 3)
    (tmp_path / "a.pkl").unlink()
    with pytest.raises(SystemExit, match="--restart"):
        session(tmp_path, "a", "tpe", 1)
    session(tmp_path, "b", "tpe", 3)
    stale = (tmp_path / "b.pkl").read_bytes()
    session(tmp_path, "b", "tpe", 2)
    (tmp_path / "b.pkl").write_bytes(stale)          # checkpoint older than the database
    with pytest.raises(SystemExit, match="disagree"):
        session(tmp_path, "b", "tpe", 1)


def test_fingerprint_reacts_to_every_protocol_change(monkeypatch):
    exp = config.experiment()
    base = tracking.study_fingerprint(exp)
    assert base == tracking.study_fingerprint(copy.deepcopy(exp))
    changes = {
        "sensor swapped": lambda e: e["sensors"].__setitem__(0, "s1"),
        "cap": lambda e: e.__setitem__("rul_cap", 130),
        "window": lambda e: e.__setitem__("window", 40),
        "patience": lambda e: e["nn_training"].__setitem__("patience", 5),
        "model seed": lambda e: e.__setitem__("model_seed", 1),
        "startup trials": lambda e: e["hpo"].__setitem__("n_startup_trials", 5),
    }
    for label, change in changes.items():
        e = copy.deepcopy(exp)
        change(e)
        assert tracking.study_fingerprint(e) != base, label
    for label, change in {"budget": lambda e: e["hpo"].__setitem__("n_trials", 100),
                          "fewer searches": lambda e: e["hpo"].__setitem__("sampler_seeds", [0, 1, 2]),
                          "analysis rule": lambda e: e["final_eval"].__setitem__("n_bootstrap", 500),
                          "wandb": lambda e: e["wandb"].__setitem__("entity", "someone")}.items():
        e = copy.deepcopy(exp)
        change(e)
        assert tracking.study_fingerprint(e) == base, label      # these do not change what a CV score means
    spaces, defaults = config.search_spaces(), config.baselines()
    spaces["rf"]["max_depth"]["high"] = 40
    monkeypatch.setattr(config, "search_spaces", lambda: spaces)
    assert tracking.study_fingerprint(exp) != base
    monkeypatch.undo()
    defaults["cnn"]["dropout"] = 0.3
    monkeypatch.setattr(config, "baselines", lambda: defaults)
    assert tracking.study_fingerprint(exp) != base


def test_defaults_lie_inside_the_search_spaces():
    spaces, defaults = config.search_spaces(), config.baselines()
    for model in config.MODELS:
        assert set(spaces[model]) == set(defaults[model]), model
        for name, s in spaces[model].items():
            value = defaults[model][name]
            if s["type"] == "categorical":
                assert value in s["choices"], (model, name)
            elif value is not None:                      # rf max_depth: None means no limit (= top of range)
                assert s["low"] <= value <= s["high"], (model, name)
    for ext, base in config.EXTENSIONS.items():
        assert set(spaces[ext]) == set(spaces[base]) | {"consistency_weight"}


@pytest.mark.parametrize("model", config.all_models())
def test_sampled_configurations_are_accepted_by_the_model(model):
    """Every name and value the search can propose must be usable by the model builder."""
    import numpy as np
    space, kind = config.search_spaces()[model], config.base_model(model)
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    rng = np.random.default_rng(0)
    for _ in range(3):
        trial = study.ask()
        params = hpo.suggest(trial, space)
        assert set(params) == set(space)
        if kind in config.TREE_MODELS:
            from cmapss_hpo.models import fit_tree
            fit_tree(kind, params, rng.normal(size=(60, 8)).astype("float32"), rng.uniform(0, 125, 60), n_jobs=1)
        else:
            pytest.importorskip("torch")
            from cmapss_hpo.nn import build_model
            build_model(kind, params, 14, 30)
        study.tell(trial, 0.0)


class StubTrial:
    def __init__(self, prune_at):
        self.prune_at, self.steps = prune_at, []

    def report(self, value, step):
        self.steps.append(step)

    def should_prune(self):
        return self.steps[-1] in self.prune_at


def test_no_pruning_after_the_last_fold(tiny):
    params = {**config.baselines()["xgb"], "n_estimators": 10}
    last = StubTrial(prune_at={4})
    res = run_cv("xgb", params, tiny, n_jobs=1, trial=last)
    assert last.steps == [0, 1, 2, 3, 4] and len(res.fold_rmse) == 5      # fully evaluated, not pruned
    early = StubTrial(prune_at={1})
    with pytest.raises(optuna.TrialPruned):
        run_cv("xgb", params, tiny, n_jobs=1, trial=early)
    assert early.steps == [0, 1]


def test_names_storage_and_wandb_mode(monkeypatch, scratch_results):
    assert config.study_name("cnn", "tpe", 3, "FD001") == "fd001-cnn-tpe-s3"
    assert config.study_name("cnn", "tpe", 3, "FD001", "median") == "fd001-cnn-tpe-s3-median"
    assert config.base_model("lstm_phys") == "lstm" and config.is_nn("cnn_phys") and not config.is_nn("rf")
    url = config.storage_url("fd001-rf-random-s0")
    assert url.startswith("sqlite:///") and url.endswith("/results/studies/fd001-rf-random-s0.db")
    monkeypatch.delenv("WANDB_MODE", raising=False)
    assert tracking.resolve_wandb_mode(None) == "online"
    monkeypatch.setenv("WANDB_MODE", "offline")
    assert tracking.resolve_wandb_mode(None) == "offline"                 # environment is honoured
    assert tracking.resolve_wandb_mode("disabled") == "disabled"          # the flag wins
    monkeypatch.setenv("WANDB_MODE", "nonsense")
    with pytest.raises(SystemExit):
        tracking.resolve_wandb_mode(None)

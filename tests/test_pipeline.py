"""End-to-end run of the whole pipeline on tiny synthetic data: baselines, a small grid of
resumed studies, the evaluation with its preflight checks and lock, the figures and the report pack.
The official test files are never read: prepare_test is replaced by a stand-in."""
import copy
import shutil
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import pytest
from PIL import Image

from cmapss_hpo import (baseline, config, data, evaluate, figures, gate, hpo, plotstyle, report, run_all, studies,
                        tracking)
from conftest import make_tiny

pytest.importorskip("torch")
MODELS = ["xgb", "cnn"]


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """Scratch results folder holding baselines, 8 tiny studies (2 models x 2 samplers x 2 seeds)
    and 2 studies of the CNN with the consistency loss (extension E)."""
    mp = pytest.MonkeyPatch()
    tiny = make_tiny()
    exp = copy.deepcopy(config.experiment())
    exp["hpo"].update({"n_trials": 3, "sampler_seeds": [0, 1]})
    exp["nn_training"]["max_epochs"] = 3
    exp["final_eval"].update({"refit_seeds": [0, 1], "n_bootstrap": 50, "rul_bins": [0, 10, 20, 1000]})
    spaces = config.search_spaces()                       # small XGBoost models keep the test fast
    spaces["xgb"]["n_estimators"] = {"type": "int", "low": 10, "high": 60, "log": True}
    defaults = config.baselines()
    defaults["xgb"]["n_estimators"] = 20
    results = tmp_path_factory.mktemp("results")
    mp.setattr(config, "RESULTS_DIR", results)
    mp.setattr(config, "experiment", lambda: exp)
    mp.setattr(config, "search_spaces", lambda: copy.deepcopy(spaces))
    mp.setattr(config, "baselines", lambda: copy.deepcopy(defaults))
    for module in (baseline, hpo, evaluate):
        mp.setattr(module, "prepare", lambda exp=None: tiny)
    mp.setenv("WANDB_MODE", "disabled")
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    baseline.main(["--model", *MODELS, "--device", "cpu", "--n-jobs", "1"])
    for model in MODELS:
        for sampler in ("tpe", "random"):
            for seed in (0, 1):
                args = ["--model", model, "--sampler", sampler, "--seed", str(seed), "--device", "cpu", "--n-jobs", "1"]
                if (model, sampler, seed) == ("xgb", "tpe", 0):      # this study is stopped after 1 trial ...
                    exp["hpo"]["n_trials"] = 1
                    hpo.main(args)
                    exp["hpo"]["n_trials"] = 3
                hpo.main(args)                                       # ... and continued here
    for seed in (0, 1):
        hpo.main(["--model", "cnn_phys", "--sampler", "tpe", "--seed", str(seed), "--device", "cpu", "--n-jobs", "1"])
    yield {"exp": exp, "tiny": tiny, "results": results, "mp": mp}
    mp.undo()


def forbid_test_read(mp):
    def boom(exp=None):
        raise AssertionError("the official test set was read")
    mp.setattr(evaluate, "prepare_test", boom)


def test_studies_are_complete_and_resumed_exactly(world):
    exp = world["exp"]
    for model in MODELS:
        for sampler in ("tpe", "random"):
            mat, seeds = studies.curves(model, sampler, exp)
            assert seeds == [0, 1] and mat.shape == (2, 3) and np.all(np.isfinite(mat[:, -1]))
    resumed = studies.load("fd001-xgb-tpe-s0")
    assert resumed.user_attrs["study_fingerprint"] == tracking.study_fingerprint(exp)
    # The interrupted study must equal an uninterrupted run of the same sampler and seed.
    world["mp"].setattr(config, "RESULTS_DIR", world["results"] / "reference")
    hpo.main(["--model", "xgb", "--sampler", "tpe", "--seed", "0", "--n-jobs", "1"])
    reference = studies.load("fd001-xgb-tpe-s0")
    world["mp"].setattr(config, "RESULTS_DIR", world["results"])
    assert [t.params for t in resumed.trials] == [t.params for t in reference.trials]
    assert [t.value for t in resumed.trials] == pytest.approx([t.value for t in reference.trials])


def test_grid_status(world, capsys):
    args = ["--models", *MODELS, "--seeds", "0", "1", "--status"]
    assert run_all.main(args) == 0
    assert "8/8 studies complete, 0 to run" in capsys.readouterr().out
    assert run_all.main(args + ["--wandb-mode", "offline"]) == 0      # none of them was logged to W&B
    assert "8/8 studies complete, 0 to run, 8 complete but not yet logged to W&B" in capsys.readouterr().out


def test_wandb_outage_neither_stops_nor_changes_a_search(world, capsys):
    """W&B records, Optuna decides: with W&B unreachable the study must run the same trials,
    and its study-level run is logged later from the database (even without the checkpoint)."""
    mp, name = world["mp"], "fd001-xgb-random-s0"
    reference = [t.params for t in studies.load(name).trials]
    args = ["--model", "xgb", "--sampler", "random", "--seed", "0", "--n-jobs", "1", "--wandb-mode", "offline"]
    with mp.context() as m:
        m.setattr(config, "RESULTS_DIR", world["results"] / "outage")

        def down(*a, **k):
            raise RuntimeError("network is down")

        m.setattr(tracking, "init_run", down)
        hpo.main(args)
        out = capsys.readouterr().out
        assert out.count("W&B run could not be started") == 3 and "could not be logged" in out
        study = studies.load(name)
        assert [t.params for t in study.trials] == reference
        assert "wandb_study_run" not in study.user_attrs

        logged = []

        class FakeRun(tracking.NullRun):
            def define_metric(self, *a, **k):
                pass

            def log(self, row, *a, **k):
                logged.append(row)

        m.setattr(tracking, "init_run", lambda mode, exp, **kw: FakeRun())
        config.sampler_checkpoint_path(name).unlink()
        hpo.main(args)                                               # the outage is over
        study = studies.load(name)
        assert study.user_attrs["wandb_study_run"] == "offline" and len(study.trials) == 3
        assert [row["trial"] for row in logged] == [1, 2, 3]
        assert logged[-1]["best_cv_rmse"] == pytest.approx(study.best_value)
        logged.clear()
        hpo.main(args)                                               # already logged: nothing is sent twice
        assert logged == []


def test_study_refuses_a_changed_protocol(world):
    exp = world["exp"]
    exp["rul_cap"] += 1
    try:
        with pytest.raises(SystemExit, match="different protocol"):
            hpo.main(["--model", "xgb", "--sampler", "tpe", "--seed", "0", "--n-jobs", "1"])
    finally:
        exp["rul_cap"] -= 1


def test_preflight_runs_before_the_test_set_is_read(world):
    mp, exp = world["mp"], world["exp"]
    with mp.context() as m:
        forbid_test_read(m)
        with pytest.raises(SystemExit, match="rf: baseline CV missing"):          # a model that was never run
            evaluate.main(["--confirm-freeze", "--models", "rf", "xgb", "--device", "cpu"])
        exp["hpo"]["n_trials"] = 50                                                # budget not reached
        try:
            with pytest.raises(SystemExit, match="3 finished trials, 50 registered"):
                evaluate.main(["--confirm-freeze", "--models", *MODELS, "--device", "cpu"])
        finally:
            exp["hpo"]["n_trials"] = 3
        defaults = config.baselines()
        defaults["xgb"]["n_estimators"] = 200                                      # defaults edited after baseline CV
        m.setattr(config, "baselines", lambda: defaults)
        with pytest.raises(SystemExit, match="Not ready"):
            evaluate.main(["--confirm-freeze", "--models", *MODELS, "--device", "cpu"])
    assert not (world["results"] / "test_eval").exists()                           # nothing was started


def test_official_evaluation_lock_resume_and_outputs(world):
    mp, results, tiny = world["mp"], world["results"], world["tiny"]
    _, stand_in = data.rehearsal_split(tiny, fold=0)
    args = ["--confirm-freeze", "--models", *MODELS, "--device", "cpu", "--n-jobs", "1"]
    out = results / "test_eval"
    with mp.context() as m:
        m.setattr(evaluate, "prepare_test", lambda exp=None: stand_in)
        real_fit, calls = evaluate.fit_predict, []

        def failing(c, *a, **k):
            calls.append(c.key)
            if len(calls) == 4:
                raise RuntimeError("simulated crash")
            return real_fit(c, *a, **k)

        m.setattr(evaluate, "fit_predict", failing)
        with pytest.raises(RuntimeError):
            evaluate.main(args)
        lock = tracking.read_json(out / "LOCK.json")
        assert lock["status"] == "started" and len(list((out / "fits").glob("*.npz"))) == 3
        with pytest.raises(SystemExit, match="--resume"):                           # no silent second start
            evaluate.main(args)

        calls.clear()
        m.setattr(evaluate, "fit_predict", lambda c, *a, **k: (calls.append(c.key), real_fit(c, *a, **k))[1])
        evaluate.main(args + ["--resume"])
        assert len(calls) == 2 * 5 * 2 - 3                                          # only the missing fits ran
        lock = tracking.read_json(out / "LOCK.json")
        assert lock["status"] == "completed" and len(lock["attempts"]) == 2

        with pytest.raises(SystemExit, match="already evaluated"):
            evaluate.main(args)
        calls.clear()
        evaluate.main(args + ["--resume"])                                          # re-tabulate, no new fits
        assert calls == []

    table = pd.read_csv(out / "table1.csv")
    assert list(table["Config"]) == ["default", "TPE", "Random"] * 2
    summary = tracking.read_json(out / "summary.json")
    assert summary["diverged_fits"] == [] and summary["mode"] == "official"
    xgb = summary["models"]["xgb"]
    pred = pd.read_csv(out / "predictions.csv")
    truth = pred.drop_duplicates("unit").sort_values("unit").rul_true.to_numpy()

    def mean_rmse(group):
        q = pred[(pred.model == "xgb") & (pred.group == group)]
        P = q.pivot_table(index=["cfg_id", "refit_seed"], columns="unit", values="pred").to_numpy()
        return np.sqrt(((P - truth) ** 2).mean(axis=1)).mean()

    cmp = xgb["comparisons"]["default_vs_tpe"]
    assert cmp["delta"] == pytest.approx(mean_rmse("default") - mean_rmse("tpe"))   # Table 1's own estimand
    assert cmp["ci_low"] <= cmp["delta"] <= cmp["ci_high"] and cmp["n"] == 2
    assert xgb["groups"]["tpe"]["mean"]["rmse"] == pytest.approx(mean_rmse("tpe"))
    assert set(xgb["comparisons"]) == {"default_vs_tpe", "default_vs_random", "random_vs_tpe"}

    # Secondary analyses on the predictions at every observed cycle of the test engines.
    index = pd.read_csv(out / "trajectory_index.csv")
    fits = [np.load(out / "fits" / f"xgb__default__r{r}.npz") for r in (0, 1)]
    assert len(index) == summary["n_trajectory_windows"] == len(fits[0]["traj"])
    # Sensor importance: one value per sensor and fit; the table holds the mean over the fits of a group.
    sensors = pd.read_csv(out / "sensor_importance.csv")
    assert set(sensors.sensor) == set(tiny.sensors) and len(sensors) == 2 * 3 * len(tiny.sensors)
    mine = sensors[(sensors.model == "xgb") & (sensors.group == "default")].set_index("sensor").rmse_increase_mean
    expected_importance = np.mean([f["sensor_importance"] for f in fits], axis=0)
    assert mine.reindex(tiny.sensors).to_numpy() == pytest.approx(expected_importance)
    assert expected_importance.max() > 0                                             # the model uses its inputs
    ends = index.groupby("unit", sort=False).tail(1).index.to_numpy()
    assert np.allclose(fits[0]["traj"][ends], fits[0]["pred"], atol=1e-4)           # last cycle = headline prediction
    capped = np.minimum(index.rul_true.to_numpy(), tiny.cap)
    expected = np.mean([np.sqrt(np.mean((f["traj"].astype(float) - capped) ** 2)) for f in fits])
    assert xgb["groups"]["default"]["mean"]["traj_rmse_capped"] == pytest.approx(expected)
    step = index.unit.to_numpy()[1:] == index.unit.to_numpy()[:-1]
    assert summary["n_trajectory_steps"] == step.sum()

    def rms_violation(fit):                                  # steps outside the admissible range [-1, 0]
        d = np.diff(fit["traj"].astype(float))[step]
        return np.sqrt(np.mean((np.maximum(d, 0) + np.maximum(-d - 1, 0)) ** 2))

    searches = pd.read_csv(out / "searches.csv")
    row = searches[(searches.model == "xgb") & (searches.cfg_id == "default")].iloc[0]
    assert row.test_rms_violation == pytest.approx(np.mean([rms_violation(f) for f in fits]))


def test_rehearsal_and_figures(world):
    mp, results = world["mp"], world["results"]
    marks, real_save = {}, plotstyle.save

    def save(fig, path):                                  # which mark each figure is saved with
        marks[Path(path).name] = plotstyle._watermark
        real_save(fig, path)

    with mp.context() as m:
        forbid_test_read(m)
        evaluate.main(["--rehearsal", "--models", *MODELS, "cnn_phys", "--refit-seeds", "0",
                       "--device", "cpu", "--n-jobs", "1"])
        summary = tracking.read_json(results / "rehearsal" / "summary.json")
        assert summary["mode"] == "rehearsal" and summary["violation_threshold"] == 1.0
        (results / "figures").mkdir(exist_ok=True)
        (results / "figures" / "fig_landscape.png").write_bytes(b"")     # a figure of an earlier version
        m.setattr(plotstyle, "save", save)
        figures.main(["--source", "rehearsal", "--models", *MODELS])
    made = {p.name for p in (results / "figures").iterdir()}
    assert "fig_landscape.png" not in made                            # replaced figures do not stay behind
    # Journal format: every figure has the width of the text block, and a figure drawn from a
    # rehearsal says so on the figure itself (it has no title that could).
    assert {Image.open(p).size[0] for p in (results / "figures").glob("*.png")} == {round(plotstyle.WIDTH * plotstyle.DPI)}
    assert marks["fig_convergence"] is None and marks["fig_consistency_weight"] is None    # search figures: no evaluation
    assert marks["fig_gain"] == marks["fig_rul_map_xgb"] == "REHEARSAL: not results"
    assert plotstyle._watermark is None
    for name in ("fig_convergence.png", "fig_random_configs.png", "fig_gain.png", "fig_error_by_rul.png",
                 "fig_cv_vs_test.png", "fig_pred_vs_true.png", "hpo_summary.csv",
                 "fig_consistency.png", "fig_consistency_weight.png", "fig_consistency_sweep.png",
                 "fig_rul_map_xgb.png", "fig_rul_map_cnn.png", "fig_rul_map_consistency.png",
                 "fig_sensor_importance.png"):
        assert name in made, name
    table = pd.read_csv(results / "figures" / "hpo_summary.csv")
    assert set(table.model) == set(MODELS) and (table.n_searches == 2).all()

    # Extension E: the tuned CNN with the consistency loss against the tuned CNN.
    cmp = summary["models"]["cnn_phys"]["comparisons"]["base_vs_consistency"]
    assert set(cmp["tests"]) == set(evaluate.EXT_TESTED) and cmp["n"] == 2
    assert len(summary["models"]["cnn_phys"]["tuned_weights"]) == 2
    ext = pd.read_csv(results / "rehearsal" / "table_consistency.csv", keep_default_na=False)
    assert list(ext.Model.unique()) == ["CNN"] and len(ext) == len(evaluate.EXT_TESTED) + 2
    assert ext.Default.iloc[0] != "" and "±" in ext.Tuned.iloc[0] and "[" in ext["Tuned + consistency loss"].iloc[-1]
    phys = summary["models"]["cnn_phys"]["groups"]["tpe"]["mean"]
    assert 0 <= phys["large_violation_share"] <= 1 and phys["rms_violation"] >= 0
    assert "cv_traj_spearman" in summary["models"]["cnn"]

    # Sweep: the two tuned CNN configurations again, with fixed weights of the loss.
    sweep = pd.read_csv(results / "rehearsal" / "sweep.csv")
    weights = evaluate.sweep_weights(world["exp"]["final_eval"])
    assert list(sweep.model.unique()) == ["cnn"] and list(sweep.weight) == [0.0, *weights]
    assert (sweep.n_configs == 2).all() and sweep.rms_violation_mean.notna().all()
    tuned = summary["models"]["cnn"]["groups"]["tpe"]["mean"]
    assert sweep.rmse_mean.iloc[0] == pytest.approx(tuned["rmse"])                 # weight 0 is the tuned network
    lock = tracking.read_json(results / "rehearsal" / "LOCK.json")
    assert sum("-w" in key for key in lock["manifest"]["configs"]) == 2 * len(weights)
    one = lock["manifest"]["configs"]["cnn__tpe-s0-w10"]
    base = lock["manifest"]["configs"]["cnn__tpe-s0"]
    assert one["params"] == {**base["params"], "consistency_weight": 10.0} and one["epochs"] == base["epochs"]
    assert "xgb__tpe-s0-w10" not in lock["manifest"]["configs"]                    # networks of the extension only


class FakeGit:
    """Scripted answers to the git commands the gates run (the tests need no repository)."""

    def __init__(self, head="1a2b3c4d5e6f", status="", tags=None, ancestor=True, configs_unchanged=True):
        self.head, self.status, self.ancestor, self.configs_unchanged = head, status, ancestor, configs_unchanged
        self.tags = {"freeze-1": "0f0f0f0f0f0f", "freeze-2": head} if tags is None else tags

    def __call__(self, *args):
        if args == ("rev-parse", "HEAD"):
            return 0, self.head
        if args[0] == "status":
            return 0, self.status
        if args[0] == "rev-list":
            return (0, self.tags[args[-1]]) if args[-1] in self.tags else (128, "")
        if args[0] == "merge-base":
            return (0 if self.ancestor else 1), ""
        if args[0] == "diff":
            return (0 if self.configs_unchanged else 1), ""
        raise AssertionError(f"unexpected git command {args}")


def test_gates_read_the_saved_outputs(world, capsys):
    """Runs after the two evaluation tests above: a finished rehearsal and a finished official
    run are on disk, and the figures in results/figures are the rehearsal's."""
    mp, results = world["mp"], world["results"]
    everything = [*MODELS, "cnn_phys"]

    assert gate.main(["studies", "--models", *everything]) == 0
    out = capsys.readouterr().out
    assert "PASS  10 studies with 3 finished trials each and 2 default baselines" in out
    assert "22 configurations x 2 refit seeds = 44 fits" in out and "[gate] studies: PASS" in out
    assert gate.main(["studies", "--models", "rf", "xgb"]) == 1                       # rf was never run
    out = capsys.readouterr().out
    assert "FAIL  rf: baseline CV missing" in out and "[gate] studies: FAIL" in out

    assert gate.main(["rehearsal", "--models", *everything]) == 1
    out = capsys.readouterr().out
    assert "run python -m cmapss_hpo.eda" in out                                      # the EDA map is not drawn yet
    assert "FAIL  every mean RMSE is below" in out and "cnn default" in out           # 3 epochs: a useless CNN
    (results / "eda").mkdir()
    (results / "eda" / "fig_eda_sensor_map.png").write_bytes(b"")
    mp.setattr(gate, "CONSTANT_FACTOR", 2.0)                                          # tiny data, tiny training
    assert gate.main(["rehearsal", "--models", *everything]) == 0
    out = capsys.readouterr().out
    assert "PASS  all 22 fits are on disk (22 configurations x 1 refit seeds)" in out
    assert "PASS  no fit diverged" in out and "[gate] rehearsal: PASS" in out
    assert gate.main(["rehearsal", "--models", *everything, "lstm"]) == 1             # a model it did not cover
    assert "missing lstm" in capsys.readouterr().out

    summary_path = results / "test_eval" / "summary.json"
    summary = tracking.read_json(summary_path)
    tracking.write_json(summary_path, {**summary, "git_commit": "1a2b3c4", "git_dirty": False})
    with mp.context() as m:
        m.setattr(gate, "_git", FakeGit())
        assert gate.main(["final", "--models", *MODELS]) == 1                          # rehearsal figures on disk
        assert "they were drawn from rehearsal; run cmapss_hpo.figures" in capsys.readouterr().out
        figures.main(["--models", *MODELS])
        capsys.readouterr()
        assert gate.main(["final", "--models", *MODELS]) == 0
        out = capsys.readouterr().out
        assert "PASS  all 20 fits are on disk (10 configurations x 2 refit seeds)" in out
        assert "PASS  it ran on the commit tagged freeze-2" in out and "continued with --resume 2 time(s)" in out
        assert "lowest tuned test RMSE:" in out and "[gate] final: PASS" in out
        m.setattr(gate, "_git", FakeGit(head="9z9z9z9z9z9z"))                         # evaluated on another commit
        assert gate.main(["final", "--models", *MODELS]) == 1
        assert "it ran on 1a2b3c4, freeze-2 marks 9z9z9z9" in capsys.readouterr().out
        m.setattr(gate, "_git", lambda *args: (None, ""))                              # no git at all
        assert gate.main(["final", "--models", *MODELS]) == 1
        capsys.readouterr()
        lock = tracking.read_json(results / "test_eval" / "LOCK.json")
        tracking.write_json(results / "test_eval" / "LOCK.json", {**lock, "superseded": 1})   # a forced rerun
        m.setattr(gate, "_git", FakeGit())
        assert gate.main(["final", "--models", *MODELS]) == 1
        assert "FAIL  the test set was evaluated once" in capsys.readouterr().out
        tracking.write_json(results / "test_eval" / "LOCK.json", lock)
    tracking.write_json(summary_path, summary)


def test_report_pack_is_built_from_the_test_evaluation_only(world, capsys):
    """Runs after the gate test above: the figures in results/figures are those of the official run."""
    results = world["results"]
    with pytest.raises(SystemExit, match="nothing was written"):          # the schematics are not drawn here
        report.main([])
    assert "results/diagrams/diagram_problem.png" in capsys.readouterr().out and not (results / "report").exists()
    assert report.main(["--partial"]) == 0
    out = results / "report"
    contents = pd.read_csv(out / "contents.csv")
    assert list(contents.file[:4]) == ["Fig03_convergence.png", "Fig04_gain.png", "Fig06_error_by_rul.png",
                                       "FigA01_cv_vs_test.png"]
    assert all((out / name).exists() for name in contents.file)
    drawn = contents[contents.source.str.startswith("results/figures/")].file     # the EDA map here is a stand-in file
    assert len(drawn) >= 8 and all((out / name).with_suffix(".pdf").exists() for name in drawn)
    best = figures.best_tuned_model(tracking.read_json(results / "test_eval" / "summary.json"))
    assert f"FigS04_rul_map_{best}.png" in set(contents.file) and "FigS06_sensor_importance.png" in set(contents.file)
    captions = (out / "captions.md").read_text(encoding="utf-8")
    assert "**Figure 3.** Search progress" in captions and "mean of 2 searches" in captions      # numbers of this run
    assert "## Appendix" in captions and "## Supplementary figures" in captions
    assert "**Figure S6.** Permutation importance" in captions and "Figure 1." not in captions   # only what was copied
    page = (out / "tables.html").read_text(encoding="utf-8")
    table = report.table_results(tracking.read_json(results / "test_eval" / "summary.json"))
    assert list(table.Configuration) == ["Default", "TPE", "Random search"] * 2 and "Test RMSE, capped truth" in table
    assert "<b>Table 2.</b>" in page and table["Test RMSE"].iloc[1] in page and "<b>Table 3.</b>" in page
    # A rehearsal is not a result: with its figures in results/figures, no pack is written.
    figures.main(["--source", "rehearsal", "--models", *MODELS])
    with pytest.raises(SystemExit, match="not drawn from the test evaluation"):
        report.main(["--partial"])
    figures.main(["--models", *MODELS])
    capsys.readouterr()


def test_report_tables_follow_the_configuration():
    spaces = report.table_search_spaces()
    assert len(spaces) == sum(len(config.search_spaces()[m]) for m in config.MODELS) + 1
    assert list(spaces[spaces.Hyperparameter == "max_depth"].Default) == ["none (no limit)", "6"]
    assert spaces.iloc[-1].to_dict() == {"Model": "1D-CNN and LSTM with the consistency loss",
                                         "Hyperparameter": "consistency_weight", "Range or choices": "0.01 to 100",
                                         "Scale": "log", "Default": "none (base network)"}
    assert report._minus("-0.04 [-0.12, +0.05]; 30-80; p-value 1e-3") == "−0.04 [−0.12, +0.05]; 30-80; p-value 1e-3"


def test_freeze_gate_wants_a_clean_tagged_repository_and_no_started_evaluation(world, capsys, tmp_path):
    mp, results = world["mp"], world["results"]
    everything = [*MODELS, "cnn_phys"]
    # The same studies and rehearsal in a results folder where no test evaluation was started.
    fresh = shutil.copytree(results, tmp_path / "fresh", ignore=shutil.ignore_patterns(
        "test_eval", "reference", "outage", "figures", "*.sampler.pkl"))

    def verdict(fake, folder=fresh):
        with mp.context() as m:
            m.setattr(config, "RESULTS_DIR", folder)
            m.setattr(gate, "_git", fake)
            code = gate.main(["freeze", "--models", *everything])
        return code, capsys.readouterr().out

    code, out = verdict(FakeGit())
    assert code == 0 and "[gate] freeze: PASS" in out and "PASS  no test evaluation has been started" in out
    assert "python -m cmapss_hpo.evaluate --confirm-freeze --models xgb cnn cnn_phys" in out
    assert "22 configurations x 2 refit seeds (44 fits)" in out
    code, out = verdict(FakeGit(), results)                                          # here the evaluation ran
    assert code == 1 and "results/test_eval exists (status 'completed')" in out
    code, out = verdict(FakeGit(status=" M cmapss_hpo/evaluate.py"))
    assert code == 1 and "FAIL  the working tree is clean" in out
    code, out = verdict(FakeGit(tags={"freeze-1": "0f0f0f0f0f0f"}))
    assert code == 1 and "FAIL  the tag freeze-2 exists: create it" in out
    code, out = verdict(FakeGit(tags={"freeze-1": "0f0f0f0f0f0f", "freeze-2": "7777777aaaaa"}))
    assert code == 1 and "it marks 7777777, the current commit is 1a2b3c4" in out
    code, out = verdict(FakeGit(configs_unchanged=False))
    assert code == 1 and "FAIL  configs/ and data/folds.json are unchanged since freeze-1" in out
    code, out = verdict(lambda *args: (None, ""))
    assert code == 1 and "git is not available" in out
    bare = shutil.copytree(fresh, tmp_path / "bare", ignore=shutil.ignore_patterns("rehearsal"))
    code, out = verdict(FakeGit(), bare)                                             # no rehearsal, no go
    assert code == 1 and "run the rehearsal and its gate first" in out

"""Analysis of saved studies: importance, the pooled random-search sample and the summary
table, on small synthetic studies written with the project's own naming and storage."""
import copy

import numpy as np
import optuna
import pytest

from cmapss_hpo import config, figures, hpo, plotstyle, studies, tracking

optuna.logging.set_verbosity(optuna.logging.WARNING)
N_TRIALS, SEEDS = 20, [0, 1, 2]


def objective(trial):
    """CV-RMSE-like score that depends strongly on the learning rate, weakly on the depth."""
    p = hpo.suggest(trial, config.search_spaces()["xgb"])
    return 13.0 + 2.0 * abs(np.log10(p["learning_rate"]) + 1.3) + 0.02 * p["max_depth"]


@pytest.fixture
def synthetic(scratch_results):
    exp = copy.deepcopy(config.experiment())
    exp["hpo"].update({"n_trials": N_TRIALS, "sampler_seeds": SEEDS})
    for sampler in config.SAMPLERS:
        for seed in SEEDS:
            name = config.study_name("xgb", sampler, seed, exp["subset"])
            config.study_path(name).parent.mkdir(parents=True, exist_ok=True)
            study = optuna.create_study(study_name=name, storage=config.storage_url(name),
                                        sampler=hpo.make_sampler(sampler, seed, 10))
            study.optimize(objective, n_trials=N_TRIALS)
    tracking.write_json(scratch_results / "baseline_cv_xgb.json", {"cv_rmse": 14.5})
    return exp


def test_importance_uses_the_random_search_studies(synthetic, scratch_results):
    table = studies.importance("xgb", synthetic)
    space = config.search_spaces()["xgb"]
    assert set(table.method) == {"ped_anova", "fanova"}
    for method in ("ped_anova", "fanova"):
        t = table[table.method == method]
        assert set(t.param) == set(space) and (t.n_studies == len(SEEDS)).all()
        assert (t.n_pooled_trials == N_TRIALS * len(SEEDS)).all()
        assert t.pooled.sum() == pytest.approx(1.0) and (t.pooled >= 0).all()
        assert t.sort_values("pooled").param.iloc[-1] == "learning_rate"
    assert set(table["sample"]) == {"random search"}
    plotstyle.setup()
    drawn = figures.fig_importance_landscape(["xgb", "rf"], synthetic, scratch_results)   # rf has no studies: skipped
    assert (scratch_results / "fig_importance_landscape.png").exists() and len(drawn) == len(table)
    maps = figures._landscapes(["xgb", "rf"], synthetic, drawn, min_count=3)
    assert list(maps) == ["xgb"] and maps["xgb"][0] == "learning_rate"   # the axes follow the importance ranking
    assert len(studies.importance("rf", synthetic)) == 0                 # no studies: empty, no error
    assert len(figures.fig_importance_landscape(["rf"], synthetic, scratch_results, "fig_none")) == 0
    assert not (scratch_results / "fig_none.png").exists()               # nothing to draw, no file


def test_extension_models_use_the_start_up_trials(synthetic, scratch_results):
    """The consistency-loss networks have TPE studies only. Their first 10 trials are drawn at
    random, so these (and only these) feed the importance of the loss weight."""
    exp, space = synthetic, config.search_spaces()["cnn_phys"]

    def score(trial):
        p = hpo.suggest(trial, space)
        return 15.0 + abs(np.log10(p["consistency_weight"])) + 0.1 * p["dropout"]

    for seed in SEEDS:
        name = config.study_name("cnn_phys", "tpe", seed, exp["subset"])
        study = optuna.create_study(study_name=name, storage=config.storage_url(name),
                                    sampler=hpo.make_sampler("tpe", seed, 10))
        study.optimize(score, n_trials=N_TRIALS)
    sample = studies.random_trials("cnn_phys", exp)
    assert sorted(sample) == SEEDS and all(len(trials) == 10 for trials in sample.values())
    assert all(t.number < 10 for trials in sample.values() for t in trials)
    pool = studies.pooled_random("cnn_phys", exp)
    assert len(pool) == 10 * len(SEEDS) and "consistency_weight" in pool.columns
    table = studies.importance("cnn_phys", exp)
    assert set(table["sample"]) == {"TPE start-up trials"} and (table.n_pooled_trials == 10 * len(SEEDS)).all()
    assert (table.per_study == "").all() and table["mean"].isna().all()   # too few trials per study
    for method in ("ped_anova", "fanova"):
        t = table[table.method == method]
        assert set(t.param) == set(space) and t.pooled.sum() == pytest.approx(1.0)
    assert table[table.method == "fanova"].sort_values("pooled").param.iloc[-1] == "consistency_weight"
    plotstyle.setup()
    figures.fig_importance_landscape(["cnn_phys"], exp, scratch_results, "fig_importance_landscape_consistency")
    figures.fig_consistency_weight(exp, scratch_results)
    for name in ("fig_importance_landscape_consistency.png", "fig_consistency_weight.png"):
        assert (scratch_results / name).exists(), name
    maps = figures._landscapes(["cnn_phys"], exp, table, min_count=3)
    assert maps["cnn_phys"][0] == "consistency_weight"                   # the weight of the loss is the horizontal axis


def test_map_axes_and_cells():
    space = config.search_spaces()
    u, edges, ticks, discrete = figures._axis(space["cnn"]["batch_size"], [64, 512, 128], 7)
    assert list(u) == [0, 3, 1] and discrete and ticks[1] == ["64", "128", "256", "512"] and len(edges) == 5
    u, edges, ticks, discrete = figures._axis(space["xgb"]["learning_rate"], [0.01, 0.3], 7)
    assert u[0] == pytest.approx(-2.0) and not discrete and len(edges) == 8
    assert ticks[1] == ["0.01", "0.03", "0.1", "0.3"]                     # a short log axis also shows the 3s
    assert figures._axis(space["cnn_phys"]["consistency_weight"], [1.0], 4)[2][1] == ["0.01", "0.1", "1", "10", "100"]
    u, edges, ticks, discrete = figures._axis(space["cnn"]["n_conv_layers"], [1, 4], 7)
    assert discrete and list(edges) == [0.5, 1.5, 2.5, 3.5, 4.5] and ticks[1] == ["1", "2", "3", "4"]
    u, *_ = figures._axis(space["rf"]["max_depth"], [None, 4], 7)                  # no limit sits at the top
    assert list(u) == [64.0, 4.0]
    Z = figures._median_map(np.array([0.1, 0.2, 0.9]), np.array([0.1, 0.1, 0.9]), np.array([1.0, 3.0, 5.0]),
                            np.array([0.0, 0.5, 1.0]), np.array([0.0, 0.5, 1.0]))
    assert Z[0, 0] == 2.0 and Z[1, 1] == 5.0 and np.isnan(Z[0, 1]) and np.isnan(Z[1, 0])
    Z = figures._median_map(np.array([0.1, 0.2, 0.9]), np.array([0.1, 0.1, 0.9]), np.array([1.0, 3.0, 5.0]),
                            np.array([0.0, 0.5, 1.0]), np.array([0.0, 0.5, 1.0]), min_count=2)
    assert Z[0, 0] == 2.0 and np.isnan(Z[1, 1])                          # a cell with one configuration stays empty


def test_fleet_map_places_every_window():
    import pandas as pd
    index = pd.DataFrame({"unit": [1, 1, 1, 2, 2], "cycle": [5, 6, 7, 5, 6], "rul_true": [12.0, 11.0, 10.0, 31.0, 30.0]})
    grid = figures._fleet_grid(index, x_max=20)
    M = figures._fleet_map([1.0, 2.0, 3.0, 4.0, 5.0], grid, 20)
    assert M.shape == (2, 21)
    # Engine 2 has more life left at its last cycle, so it is the top row; its windows lie beyond x_max.
    assert M[0].mask.all()
    assert M[1, 20 - 12] == 1.0 and M[1, 20 - 11] == 2.0 and M[1, 20 - 10] == 3.0 and M[1].count() == 3


def test_paired_searches_and_summary_table(synthetic):
    tpe, _ = studies.curves("xgb", "tpe", synthetic)
    rnd, seeds = studies.curves("xgb", "random", synthetic)
    assert seeds == SEEDS and tpe.shape == rnd.shape == (len(SEEDS), N_TRIALS)
    # The pairing the analysis relies on: the same seed gives both samplers the same first 10 trials.
    assert np.array_equal(tpe[:, :10], rnd[:, :10]) and not np.array_equal(tpe[:, 10:], rnd[:, 10:])
    assert np.all(np.diff(tpe, axis=1) <= 0)                             # best-so-far never gets worse

    pool = studies.pooled_random("xgb", synthetic)
    assert len(pool) == N_TRIALS * len(SEEDS) and set(config.search_spaces()["xgb"]) <= set(pool.columns)
    table = studies.hpo_summary(["xgb"], synthetic).set_index("sampler")
    assert list(table.n_searches) == [len(SEEDS)] * 2 and (table.n_pairs == len(SEEDS)).all()
    assert table.loc["random", "n_random_configs"] == len(pool)
    assert table.loc["random", "random_configs_beating_default_pct"] == pytest.approx(100 * np.mean(pool.cv_rmse < 14.5))
    assert table.loc["random", f"expected_best_of_{N_TRIALS}"] <= table.loc["random", "expected_best_of_10"]
    assert table.loc["tpe", "best_cv_mean"] == pytest.approx(tpe[:, -1].mean())

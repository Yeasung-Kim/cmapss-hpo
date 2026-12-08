import math

import numpy as np
import pytest

from cmapss_hpo import metrics


def test_rmse_mae():
    assert metrics.rmse([0, 0], [3, 4]) == pytest.approx(math.sqrt(12.5))
    assert metrics.mae([0, 0], [3, -4]) == pytest.approx(3.5)


def test_nasa_score_is_asymmetric():
    assert metrics.nasa_score([50], [60]) == pytest.approx(math.e - 1)      # 10 cycles late
    assert metrics.nasa_score([50], [37]) == pytest.approx(math.e - 1)      # 13 cycles early
    assert metrics.nasa_score([50], [50]) == 0.0
    assert metrics.nasa_score([50], [60]) > metrics.nasa_score([50], [40])  # late costs more


def test_late_share():
    assert metrics.late_share([10, 10, 10, 10], [11, 9, 10, 12]) == 0.5
    assert metrics.late_share([10, 10, 10, 10], [21, 20, 9, 30], threshold=10) == 0.5   # strictly more than 10


def test_bootstrap_matches_table_estimand():
    """Regression test: the interval must describe the mean of per-fit RMSEs (what Table 1
    reports), not the RMSE of the seed-averaged prediction. The two can differ in sign."""
    y = np.zeros(100)
    default = np.array([np.full(100, e) for e in (-10.0, -10.0, 0.0, 10.0, 10.0)])   # per-fit RMSE 10,10,0,10,10
    tuned = np.full((5, 100), 5.0)                                                    # per-fit RMSE 5
    out = metrics.group_delta_bootstrap(y, default, tuned, n_boot=200)
    assert out["delta"] == pytest.approx(8.0 - 5.0)
    assert out["ci_low"] == pytest.approx(3.0) and out["ci_high"] == pytest.approx(3.0)
    ens = metrics.ensemble_delta_bootstrap(y, default, tuned, n_boot=200)
    assert ens["delta"] == pytest.approx(0.0 - 5.0)                                   # the other estimand


def test_bootstrap_interval_and_direction():
    rng = np.random.default_rng(0)
    y = rng.uniform(0, 125, 100)
    good = y + rng.normal(0, 5, (10, 100))
    bad = y + rng.normal(0, 20, (5, 100))
    out = metrics.group_delta_bootstrap(y, bad, good, n_boot=500)
    assert out["delta"] > 0 and out["ci_low"] > 0                    # positive: the second group is better
    assert out["delta"] == pytest.approx(metrics.rmse_rows(y, bad).mean() - metrics.rmse_rows(y, good).mean())
    same = metrics.group_delta_bootstrap(y, good, good, n_boot=100)
    assert same["delta"] == 0 and same["ci_low"] == 0 and same["ci_high"] == 0
    with pytest.raises(ValueError):
        metrics.group_delta_bootstrap(y, bad[:, :50], good)
    with pytest.raises(ValueError):
        metrics.group_delta_bootstrap(y, np.full((1, 100), np.nan), good)


def test_binned_errors():
    out = metrics.binned_errors([10, 50, 100], [12, 50, 90], [0, 30, 80, 1000])
    assert [b["n"] for b in out] == [1, 1, 1]
    assert out[0]["late_share"] == 1.0 and out[2]["bin"] == ">80"
    mean = metrics.mean_binned_errors([10, 50, 100], [[12, 50, 90], [8, 54, 100]], [0, 30, 80, 1000])
    assert mean[0]["rmse"] == pytest.approx(2.0) and mean[0]["late_share"] == pytest.approx(0.5)
    assert mean[1]["rmse"] == pytest.approx(2.0) and mean[2]["rmse"] == pytest.approx(5.0)


def test_expected_best_of_n():
    values = [3.0, 1.0, 2.0, 5.0]
    assert metrics.expected_best_of_n(values, 1) == pytest.approx(np.mean(values))
    rng = np.random.default_rng(0)
    simulated = rng.choice(values, size=(200_000, 3)).min(axis=1).mean()
    assert metrics.expected_best_of_n(values, 3) == pytest.approx(simulated, abs=0.01)
    assert metrics.expected_best_of_n(values, 1000) == pytest.approx(1.0, abs=1e-6)


def test_consistency_of_predicted_trajectories():
    mask = np.array([True, True, True, False, True, True, True])   # two engines with four windows each
    admissible = [100, 99.5, 99, 98, 50, 50, 49, 48.2]              # every step changes by -1 to 0
    rising = [100, 102, 101, 100, 50, 50, 49, 48]                   # one step of +2
    dropping = [100, 96, 95, 94, 50, 50, 49, 48]                    # one step of -4, 3 cycles beyond -1
    out = metrics.consistency([admissible, rising, dropping], mask)
    assert out["n_steps"] == 6                                      # the jump between engines is not a step
    assert out["rms_violation"] == pytest.approx([0.0, math.sqrt(4 / 6), math.sqrt(9 / 6)])
    assert out["large_violation_share"] == pytest.approx([0.0, 1 / 6, 1 / 6])
    assert metrics.consistency([rising], mask, threshold=2.0)["large_violation_share"][0] == 0.0   # strictly more
    assert metrics.step_changes([dropping], mask)[0, 0] == -4
    with pytest.raises(ValueError):
        metrics.step_changes([[1.0, 2.0, 3.0]], mask)


def test_paired_wilcoxon():
    a = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
    out = metrics.paired_wilcoxon(a, a + np.linspace(0.1, 1.0, 10))       # a is lower in every pair
    assert out["n_a_lower"] == 10 and out["n"] == 10 and out["p"] < 0.01
    tied = metrics.paired_wilcoxon(a, a)
    assert tied["n_ties"] == 10 and math.isnan(tied["p"])
    with pytest.raises(ValueError):
        metrics.paired_wilcoxon(a, a[:5])


def test_mann_whitney():
    out = metrics.mann_whitney([1, 2, 3, 4, 5], [6, 7, 8, 9, 10])
    assert out["prob_a_lower"] == 1.0 and out["p"] < 0.05
    assert metrics.mann_whitney([1, 2, 3], [1, 2, 3])["prob_a_lower"] == pytest.approx(0.5)
    assert math.isnan(metrics.mann_whitney([1.0], [2.0])["p"])

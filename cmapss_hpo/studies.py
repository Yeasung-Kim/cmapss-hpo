"""Read finished studies back for analysis: convergence curves, the pooled random-search
sample, hyperparameter importance and the HPO summary table. Uses training data only."""
from __future__ import annotations

import json

import numpy as np
import optuna
import pandas as pd
from optuna.trial import TrialState

from . import config
from .metrics import expected_best_of_n, paired_wilcoxon

FINISHED = (TrialState.COMPLETE, TrialState.PRUNED)


def load(name: str):
    if not config.study_path(name).exists():
        return None
    try:
        return optuna.load_study(study_name=name, storage=config.storage_url(name))
    except KeyError:
        return None


def finished(study) -> list:
    return sorted((t for t in study.get_trials(deepcopy=False) if t.state in FINISHED),
                  key=lambda t: t.number)


def best_so_far(study, n_trials: int) -> np.ndarray:
    """Best CV RMSE after 1..n_trials finished trials (NaN where not yet available)."""
    out, best = np.full(n_trials, np.nan), np.inf
    for i, t in enumerate(finished(study)[:n_trials]):
        if t.state == TrialState.COMPLETE and t.value < best:
            best = t.value
        if np.isfinite(best):
            out[i] = best
    return out


def default_cv(model: str) -> float | None:
    path = config.RESULTS_DIR / f"baseline_cv_{config.base_model(model)}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))["cv_rmse"]


def curves(model: str, sampler: str, exp: dict) -> tuple[np.ndarray, list[int]]:
    """(searches x n_trials) matrix of best-so-far curves for the complete studies."""
    n = int(exp["hpo"]["n_trials"])
    rows, seeds = [], []
    for k in exp["hpo"]["sampler_seeds"]:
        study = load(config.study_name(model, sampler, k, exp["subset"]))
        if study is not None and len(finished(study)) >= n:
            rows.append(best_so_far(study, n))
            seeds.append(k)
    return (np.vstack(rows) if rows else np.empty((0, n))), seeds


def startup_trials(study, n_startup: int) -> list:
    """The completed trials among the first `n_startup` finished trials of a TPE study.
    TPE draws these at random (its start-up phase), so across studies they form an unbiased
    random sample of the search space."""
    return [t for t in finished(study)[:n_startup] if t.state == TrialState.COMPLETE]


def random_trials(model: str, exp: dict) -> dict[int, list]:
    """Per sampler seed, the completed trials that were drawn at random: every trial of the
    random-search studies or, for the extension models (TPE studies only), the start-up trials."""
    extension = model in config.EXTENSIONS
    out = {}
    for k in exp["hpo"]["sampler_seeds"]:
        study = load(config.study_name(model, "tpe" if extension else "random", k, exp["subset"]))
        if study is None:
            continue
        if extension:
            trials = startup_trials(study, int(exp["hpo"]["n_startup_trials"]))
        else:
            trials = [t for t in study.get_trials(deepcopy=False) if t.state == TrialState.COMPLETE]
        if trials:
            out[k] = trials
    return out


def pooled_random(model: str, exp: dict) -> pd.DataFrame:
    """The randomly drawn configurations of a model, one row each: an unbiased sample of the
    search space (no adaptive sampling)."""
    return pd.DataFrame([{"sampler_seed": k, "cv_rmse": t.value, **t.params}
                         for k, trials in random_trials(model, exp).items() for t in trials])


def _as_study(trials):
    study = optuna.create_study(direction="minimize")
    study.add_trials(trials)
    return study


def importance(model: str, exp: dict) -> pd.DataFrame:
    """Hyperparameter importance from randomly drawn configurations.

    Random sampling covers the space evenly, which TPE-guided trials do not. The table holds
    the value on the pooled sample, the value of every individual study (per_study, separated
    by ';') and their mean and std, for PED-ANOVA (which settings matter for reaching the
    best 10%) and fANOVA (share of the variance of CV RMSE). For the extension models the
    sample is the start-up trials of the TPE studies (10 per study), so only the pooled value
    exists. Both methods describe this search space only; treat them as exploratory."""
    extension = model in config.EXTENSIONS
    sample = random_trials(model, exp)
    if not extension:
        sample = {k: trials for k, trials in sample.items() if len(trials) >= 10}
    pooled_trials = [t for trials in sample.values() for t in trials]
    if len(pooled_trials) < 10:
        return pd.DataFrame()
    pooled = _as_study(pooled_trials)
    singles = [] if extension else [_as_study(trials) for trials in sample.values()]

    def evaluator(method):
        if method == "ped_anova":
            return optuna.importance.PedAnovaImportanceEvaluator(target_quantile=0.1)
        return optuna.importance.FanovaImportanceEvaluator(seed=0)

    rows = []
    for method in ("ped_anova", "fanova"):
        try:
            whole = optuna.importance.get_param_importances(pooled, evaluator=evaluator(method))
        except Exception as e:
            print(f"[studies] {model} {method} importance unavailable: {e}")
            continue
        per = []
        for single in singles:
            try:
                per.append(optuna.importance.get_param_importances(single, evaluator=evaluator(method)))
            except Exception:
                pass
        for p, v in whole.items():
            vals = [d[p] for d in per if p in d]
            rows.append({"model": model, "method": method, "param": p, "pooled": float(v),
                         "mean": float(np.mean(vals)) if vals else np.nan,
                         "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else np.nan,
                         "n_studies": len(sample), "n_pooled_trials": len(pooled_trials),
                         "per_study": ";".join(f"{x:.4f}" for x in vals),
                         "sample": "TPE start-up trials" if extension else "random search"})
    return pd.DataFrame(rows)


def hpo_summary(models, exp: dict) -> pd.DataFrame:
    """One row per model and sampler: what the searches found, how consistently, at what cost."""
    n = int(exp["hpo"]["n_trials"])
    rows = []
    for model in models:
        d = default_cv(model)
        finals = {}
        for sampler in exp["hpo"]["samplers"]:
            mat, seeds = curves(model, sampler, exp)
            if not len(seeds):
                continue
            final = mat[:, -1]
            finals[sampler] = dict(zip(seeds, final))
            costs, fails, interrupted, diverged = [], 0, 0, 0
            for k in seeds:
                study = load(config.study_name(model, sampler, k, exp["subset"]))
                done = [t for t in study.get_trials(deepcopy=False) if t.state == TrialState.COMPLETE]
                costs.append(sum(t.user_attrs.get("fit_time_s") or 0.0 for t in done))
                cut = set(study.user_attrs.get("interrupted_trials", []))
                failed = [t.number for t in study.get_trials(deepcopy=False) if t.state == TrialState.FAIL]
                interrupted += sum(n in cut for n in failed)
                fails += sum(n not in cut for n in failed)
                diverged += sum(bool(t.user_attrs.get("n_diverged_folds")) for t in done)
            row = {"model": model, "sampler": sampler, "n_searches": len(seeds),
                   "default_cv_rmse": d, "best_cv_mean": float(final.mean()),
                   "best_cv_std": float(final.std(ddof=1)) if len(final) > 1 else np.nan,
                   "best_cv_min": float(final.min()), "best_cv_max": float(final.max()),
                   "compute_min_per_search": float(np.mean(costs) / 60),
                   "n_failed_trials": fails, "n_interrupted_trials": interrupted,
                   "n_diverged_trials": diverged}
            if d is not None:
                beat = [(int(np.argmax(c < d)) + 1) if np.any(c < d) else np.nan for c in mat]
                row.update({"cv_gain_pct_mean": float(100 * (d - final.mean()) / d),
                            "searches_beating_default": int(np.sum(final < d)),
                            "median_trials_to_beat_default": float(np.nanmedian(beat))
                            if np.any(np.isfinite(beat)) else np.nan})
            rows.append(row)
        if "tpe" in finals and "random" in finals:
            # The same seed gives TPE and random search the same first 10 trials: a paired design.
            pairs = sorted(set(finals["tpe"]) & set(finals["random"]))
            test = paired_wilcoxon([finals["tpe"][k] for k in pairs], [finals["random"][k] for k in pairs])
            for row in rows:
                if row["model"] == model:
                    row.update({"n_pairs": test["n"], "pairs_tpe_better": test["n_a_lower"],
                                "pairs_tied": test["n_ties"], "tpe_vs_random_p": test["p"]})
        pool = pooled_random(model, exp)
        if len(pool) and d is not None:
            for row in rows:
                if row["model"] == model and row["sampler"] == "random":
                    row.update({"n_random_configs": len(pool),
                                "random_configs_beating_default_pct": float(100 * np.mean(pool.cv_rmse < d)),
                                "expected_best_of_10": expected_best_of_n(pool.cv_rmse, 10),
                                f"expected_best_of_{n}": expected_best_of_n(pool.cv_rmse, n)})
    return pd.DataFrame(rows)

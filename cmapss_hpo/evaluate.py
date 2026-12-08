"""Final evaluation: refit the default and every tuned configuration of each model on all
100 training engines with 5 seeds and score the official test set ONCE.

    python -m cmapss_hpo.evaluate --rehearsal --hpo-seeds 0 1 --refit-seeds 0   # dry run, training engines only
    python -m cmapss_hpo.evaluate --confirm-freeze                              # the real test set, after Freeze 2
    python -m cmapss_hpo.evaluate --confirm-freeze --resume                     # continue an interrupted run

Order of operations in the official run: (1) every baseline and study is checked without
touching the test set (protocol fingerprint, full trial budget, no running trials);
(2) the frozen list of configurations is written to results/test_eval/LOCK.json with status
"started"; (3) only then is the test set read. Each fit is saved as it finishes, so a run
that stops for a technical reason continues with --resume and the same frozen list.
A finished evaluation refuses to run again without --force, which keeps the old results
and records the rerun.

Besides the headline score (one prediction per test engine at its last observed cycle),
every fit also predicts the RUL at each earlier observed cycle of the test engines. These
trajectories give two secondary analyses: an error over all observed cycles that is
measured like the CV score, and how physically consistent the predictions are over time
(used to evaluate the consistency-loss networks, extension E). When the extension models are
evaluated, each tuned base network is also refit with fixed weights of the consistency loss
(a sweep), which shows how accuracy and consistency trade off as the weight grows. Every fit
also records how much its error over the observed cycles grows when one sensor is shuffled
(permutation importance), a descriptive view of which sensors a model relies on.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from dataclasses import dataclass, field

import numpy as np
import optuna
import pandas as pd
from optuna.trial import TrialState

from . import config, tracking
from .data import prepare, prepare_test, rehearsal_split
from .metrics import (all_metrics, consistency, ensemble_delta_bootstrap, group_delta_bootstrap,
                      mann_whitney, mean_binned_errors, paired_wilcoxon, rmse, rmse_rows)
from .models import fit_tree

METRICS = ("rmse", "mae", "nasa_score", "late_share", "late_over_share", "r2", "rmse_capped_truth")
# Secondary metrics from the predictions along each test engine's observed cycles.
TRAJ_METRICS = ("traj_rmse_capped", "rms_violation", "large_violation_share")


def violation_threshold(fe: dict) -> float:
    """A step counts as a large violation when the predicted RUL changes by more than this
    many cycles beyond the admissible range [-1, 0] (analysis threshold, PROTOCOL.md section 7)."""
    return float(fe.get("violation_threshold", 1.0))


def sweep_weights(fe: dict) -> list[float]:
    """Fixed weights of the consistency loss for the sweep (PROTOCOL.md section 7): from
    negligible to one decade above the search range."""
    return [float(w) for w in fe.get("consistency_sweep", (0.1, 1.0, 10.0, 100.0, 1000.0))]


def permutation_importance(predict, X: np.ndarray, n_sensors: int, truth, cap: float, order) -> np.ndarray:
    """How much a model relies on each sensor: the increase of its RMSE (against the capped
    truth, over the given windows) when the readings of that sensor are reassigned among the
    windows in the fixed random `order`, with all other sensors left as they are.
    X is the model input: raw windows (M, W, F) or window statistics (M, 4F, four per sensor)."""
    base = rmse(truth, np.clip(predict(X), 0.0, cap))
    out = np.zeros(n_sensors)
    for i in range(n_sensors):
        Xp = X.copy()
        if X.ndim == 3:
            Xp[:, :, i] = X[order][:, :, i]
        else:
            cols = i + n_sensors * np.arange(X.shape[1] // n_sensors)   # columns are grouped by statistic
            Xp[:, cols] = X[order][:, cols]
        out[i] = rmse(truth, np.clip(predict(Xp), 0.0, cap)) - base
    return out


@dataclass
class Cfg:
    model: str              # study model key: rf, xgb, cnn, lstm, cnn_phys, lstm_phys
    group: str              # default | tpe | random | sweep
    cfg_id: str             # default | tpe-s0 | random-s3 | tpe-s0-w10 (sweep: weight 10) ...
    params: dict
    epochs: int | None      # fixed epoch count for the network refit (median best epoch in CV)
    cv_rmse: float
    study: str | None = None
    hpo_seed: int | None = None
    info: dict = field(default_factory=dict)

    @property
    def key(self) -> str:
        return f"{self.model}__{self.cfg_id}"


# ----------------------------------------------------------------------------- preflight
def load_default(model: str, exp: dict, fingerprint: str, problems: list) -> Cfg | None:
    path = config.RESULTS_DIR / f"baseline_cv_{model}.json"
    if not path.exists():
        problems.append(f"{model}: baseline CV missing (python -m cmapss_hpo.baseline --model {model})")
        return None
    b = tracking.read_json(path)
    if b.get("study_fingerprint") != fingerprint:
        problems.append(f"{model}: baseline CV was computed under a different protocol; run it again")
    if b.get("params") != config.baselines()[model]:
        problems.append(f"{model}: configs/baselines.yaml changed since the baseline CV")
    if b.get("seed") != exp["model_seed"]:
        problems.append(f"{model}: baseline CV did not use the registered model seed")
    epochs = max(1, int(b["median_best_epoch"])) if config.is_nn(model) else None
    return Cfg(model, "default", "default", b["params"], epochs, float(b["cv_rmse"]))


def load_tuned(model: str, sampler: str, seed: int, exp: dict, fingerprint: str, official: bool,
               problems: list) -> Cfg | None:
    name = config.study_name(model, sampler, seed, exp["subset"])
    study = None
    if config.study_path(name).exists():
        try:
            study = optuna.load_study(study_name=name, storage=config.storage_url(name))
        except KeyError:
            pass
    if study is None:
        problems.append(f"{name}: study not found (python -m cmapss_hpo.run_all)")
        return None
    trials = study.get_trials(deepcopy=False)
    count = lambda state: sum(t.state == state for t in trials)   # noqa: E731
    n_complete, n_pruned = count(TrialState.COMPLETE), count(TrialState.PRUNED)
    if study.user_attrs.get("study_fingerprint") != fingerprint:
        problems.append(f"{name}: run under a different protocol (fingerprint mismatch)")
    if count(TrialState.RUNNING):
        problems.append(f"{name}: has running trials; let it finish or run it again")
    if official and n_complete + n_pruned != int(exp["hpo"]["n_trials"]):
        problems.append(f"{name}: {n_complete + n_pruned} finished trials, "
                        f"{exp['hpo']['n_trials']} registered")
    if not n_complete:
        problems.append(f"{name}: no completed trial")
        return None
    best = study.best_trial
    epochs = max(1, int(np.median(best.user_attrs["best_epochs"]))) if config.is_nn(model) else None
    complete = [t for t in trials if t.state == TrialState.COMPLETE]
    cut = set(study.user_attrs.get("interrupted_trials", []))
    failed = [t.number for t in trials if t.state == TrialState.FAIL]
    info = {"n_complete": n_complete, "n_pruned": n_pruned, "n_fail": sum(n not in cut for n in failed),
            "n_interrupted": sum(n in cut for n in failed), "best_trial": best.number,
            "compute_time_s": float(sum(t.user_attrs.get("fit_time_s") or 0.0 for t in complete))}
    return Cfg(model, sampler, f"{sampler}-s{seed}", dict(best.params), epochs, float(best.value),
               name, seed, info)


def collect(models, samplers, hpo_seeds, exp, fingerprint, official) -> tuple[list[Cfg], list[str]]:
    cfgs, problems = [], []
    for model in models:
        if model in config.MODELS:
            cfgs.append(load_default(model, exp, fingerprint, problems))
        for sampler in (samplers if model in config.MODELS else ["tpe"]):
            for seed in hpo_seeds:
                cfgs.append(load_tuned(model, sampler, seed, exp, fingerprint, official, problems))
    cfgs = [c for c in cfgs if c is not None]
    # Sweep: every tuned base network again, identical except for a fixed weight of the consistency loss.
    for base in dict.fromkeys(config.EXTENSIONS[m] for m in models if m in config.EXTENSIONS):
        for c in [c for c in cfgs if c.model == base and c.group == "tpe"]:
            for w in sweep_weights(exp["final_eval"]):
                cfgs.append(Cfg(base, "sweep", f"{c.cfg_id}-w{w:g}", {**c.params, "consistency_weight": w},
                                c.epochs, c.cv_rmse, c.study, c.hpo_seed, {"weight": w, "source": c.cfg_id}))
    return cfgs, problems


# ----------------------------------------------------------------------------- lock
def open_lock(out_dir, manifest: dict, manifest_hash: str, *, resume: bool, force: bool) -> None:
    """Record the start of an evaluation before any test data is read."""
    lock_path = out_dir / "LOCK.json"
    superseded = 0
    if lock_path.exists():
        lock = tracking.read_json(lock_path)
        same = lock.get("manifest_hash") == manifest_hash
        if resume:
            if not same:
                raise SystemExit(
                    "The configurations or analysis rules changed since this evaluation started, "
                    "so it cannot be resumed. Restore them, or start a new recorded evaluation "
                    "with --force (the old results are kept).")
            lock["attempts"].append(tracking.stamp())
            tracking.write_json(lock_path, lock)
            return
        if not force:
            if lock.get("status") == "completed":
                raise SystemExit(f"The test set was already evaluated ({lock_path}). Use the saved "
                                 "results; --resume rebuilds the tables from the saved fits.")
            raise SystemExit(f"An evaluation started at {lock['attempts'][0]['utc']} and did not finish. "
                             "If it stopped for a technical reason, continue it with --resume.")
        superseded = int(lock.get("superseded", 0)) + 1
        shutil.move(str(out_dir), str(out_dir.with_name(f"{out_dir.name}_superseded_{superseded}")))
    elif resume:
        raise SystemExit("Nothing to resume: no evaluation has been started.")
    out_dir.mkdir(parents=True, exist_ok=True)
    tracking.write_json(lock_path, {"status": "started", "manifest_hash": manifest_hash,
                                    "superseded": superseded, "attempts": [tracking.stamp()],
                                    "manifest": manifest})


# ----------------------------------------------------------------------------- fits
def fit_predict(c: Cfg, data, pool_idx, test, seed: int, device, n_jobs: int, nn_cfg: dict, order=None):
    """Refit one configuration on the training pool. Returns the prediction at each test
    engine's last cycle, the predictions at all its observed cycles, the permutation importance
    of every sensor on those cycles, and a divergence flag."""
    kind = config.base_model(c.model)
    n_sensors = data.X_seq.shape[-1]
    if order is None:
        order = np.random.default_rng(0).permutation(len(test.traj.units))
    capped = np.minimum(test.traj.rul_true, data.cap)
    if kind in config.TREE_MODELS:
        fitted = fit_tree(kind, c.params, data.X_tab[pool_idx], data.y[pool_idx], seed, n_jobs)
        pred, traj, diverged = fitted.predict(test.X_tab), fitted.predict(test.traj.X_tab), False
        importance = permutation_importance(fitted.predict, test.traj.X_tab, n_sensors, capped, data.cap, order)
    else:
        from .nn import predict_nn, train_nn
        scaler = data.scaler_for(pool_idx)
        use_consistency = float(c.params.get("consistency_weight", 0.0)) > 0
        net, _ = train_nn(kind, scaler.transform(data.X_seq[pool_idx]), data.y[pool_idx], c.params,
                          cap=data.cap, epochs=c.epochs, grad_clip=float(nn_cfg.get("grad_clip", 5.0)),
                          seed=seed, device=device,
                          next_idx=data.next_positions(pool_idx) if use_consistency else None)
        pred = predict_nn(net, scaler.transform(test.X_seq), data.cap)
        X_traj = scaler.transform(test.traj.X_seq)
        traj = predict_nn(net, X_traj, data.cap)
        diverged = not bool(np.all(np.isfinite(pred)) and np.all(np.isfinite(traj)))
        if diverged:                                   # same rule as in cross-validation
            constant = float(np.mean(data.y[pool_idx]))
            pred, traj = np.full(len(test.units), constant), np.full(len(test.traj.units), constant)
            importance = np.zeros(n_sensors)           # a constant predictor uses no sensor
        else:
            importance = permutation_importance(lambda X: predict_nn(net, X, data.cap), X_traj, n_sensors,
                                                capped, data.cap, order)
    return (np.clip(pred, 0.0, data.cap).astype(np.float64),
            np.clip(traj, 0.0, data.cap).astype(np.float64), importance, diverged)


def run_fits(cfgs, refit_seeds, data, pool_idx, test, out_dir, device, n_jobs, nn_cfg):
    """Fit everything that is not on disk yet. Returns {cfg key: (n_refits, n_engines)
    predictions}, {cfg key: (n_refits, n_trajectory_windows) predictions}, {cfg key:
    (n_refits, n_sensors) permutation importances} and the names of the fits that diverged."""
    fit_dir = out_dir / "fits"
    fit_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(c, s) for c in cfgs for s in refit_seeds]
    todo = [(c, s) for c, s in jobs if not (fit_dir / f"{c.key}__r{s}.npz").exists()]
    print(f"[evaluate] {len(jobs) - len(todo)}/{len(jobs)} fits on disk, {len(todo)} to run", flush=True)
    t0 = time.time()
    order = np.random.default_rng(0).permutation(len(test.traj.units))     # one shuffle for every fit
    for i, (c, s) in enumerate(todo, start=1):
        pred, traj, importance, diverged = fit_predict(c, data, pool_idx, test, s, device, n_jobs, nn_cfg, order)
        tmp = fit_dir / f"{c.key}__r{s}.tmp.npz"
        np.savez_compressed(tmp, pred=pred, traj=traj.astype(np.float32), sensor_importance=importance,
                            diverged=diverged)
        tmp.replace(fit_dir / f"{c.key}__r{s}.npz")
        eta = (time.time() - t0) / i * (len(todo) - i) / 60
        print(f"[evaluate] {i}/{len(todo)} {c.key} refit {s}: RMSE {rmse(test.rul_true, pred):.2f}"
              f"{' (diverged)' if diverged else ''}, about {eta:.0f} min left", flush=True)
    preds, trajs, imps, diverged = {}, {}, {}, []
    for c in cfgs:
        loaded = [np.load(fit_dir / f"{c.key}__r{s}.npz") for s in refit_seeds]
        preds[c.key] = np.vstack([z["pred"] for z in loaded])
        trajs[c.key] = np.vstack([z["traj"] for z in loaded]).astype(np.float64)
        imps[c.key] = np.vstack([z["sensor_importance"] for z in loaded])
        diverged += [f"{c.key}__r{s}" for s, z in zip(refit_seeds, loaded) if bool(z["diverged"])]
    return preds, trajs, imps, diverged


# ----------------------------------------------------------------------------- analysis
def pm(mean, std, digits=2) -> str:
    return f"{mean:.{digits}f}" if std is None or not np.isfinite(std) else f"{mean:.{digits}f} ± {std:.{digits}f}"


def fmt_p(p: float) -> str:
    return f"{p:.3f}" if np.isfinite(p) else "n/a"      # n/a: every pair tied, or too few searches


def signed(x: float, digits: int = 2) -> str:
    return f"{round(float(x), digits) + 0.0:+.{digits}f}"     # never "-0.00"


def delta_ci(cmp: dict) -> str:
    return f"{signed(cmp['delta'])} [{signed(cmp['ci_low'])}, {signed(cmp['ci_high'])}]"


def group_stats(members: list[Cfg], preds: dict, trajs: dict, imps: dict, truth, traj, cap: float,
                fe: dict) -> dict:
    """Statistics of one group: the default (1 configuration) or all searches of one sampler."""
    P = np.stack([preds[c.key] for c in members])              # (n_cfg, n_refit, n_engines)
    shape = P.shape[:2]
    flat = P.reshape(-1, P.shape[-1])
    R = rmse_rows(truth, flat).reshape(shape)
    per_fit = [dict(all_metrics(truth, p, fe["late_threshold"]),
                    rmse_capped_truth=rmse(np.minimum(truth, cap), p)) for p in flat]
    fits = {k: np.array([m[k] for m in per_fit]).reshape(shape) for k in METRICS}
    T = np.stack([trajs[c.key] for c in members]).reshape(-1, len(traj.rul_true))   # all observed cycles
    cons = consistency(T, traj.step_mask(), violation_threshold(fe))
    fits["traj_rmse_capped"] = rmse_rows(np.minimum(traj.rul_true, cap), T).reshape(shape)
    fits["rms_violation"] = cons["rms_violation"].reshape(shape)
    fits["large_violation_share"] = cons["large_violation_share"].reshape(shape)
    mean = {k: float(v.mean()) for k, v in fits.items()}
    cv = np.array([c.cv_rmse for c in members])
    importance = np.stack([imps[c.key].mean(axis=0) for c in members])          # (n_cfg, n_sensors)
    return {"n_configs": len(members), "n_refits": int(P.shape[1]), "mean": mean,
            "cv_rmse_mean": float(cv.mean()),
            "cv_rmse_std": float(cv.std(ddof=1)) if len(cv) > 1 else None,
            "rmse_per_config": [float(x) for x in R.mean(axis=1)],
            # mean over the refits of each configuration, for every metric
            "per_config": {k: [float(x) for x in v.mean(axis=1)] for k, v in fits.items()},
            # increase of the trajectory RMSE when one sensor is shuffled: mean and std across configurations
            "sensor_importance": {"mean": [float(x) for x in importance.mean(axis=0)],
                                  "std": [float(x) for x in importance.std(axis=0, ddof=1)]
                                  if len(members) > 1 else None},
            "between_search_std": float(R.mean(axis=1).std(ddof=1)) if len(members) > 1 else None,
            "between_refit_std": float(R.std(axis=1, ddof=1).mean()) if P.shape[1] > 1 else None,
            "by_rul_bin": mean_binned_errors(truth, flat, fe["rul_bins"]),
            "compute_min_per_search": float(np.mean([c.info.get("compute_time_s", 0.0) for c in members]) / 60)}


def compare(a: list[Cfg], b: list[Cfg], preds: dict, truth, fe: dict) -> dict:
    """Mean test RMSE of group a minus group b (positive: b is better), with intervals."""
    Pa = np.vstack([preds[c.key] for c in a])
    Pb = np.vstack([preds[c.key] for c in b])
    out = group_delta_bootstrap(truth, Pa, Pb, fe["n_bootstrap"], seed=0)
    ra = float(rmse_rows(truth, Pa).mean())
    per_b = [float(ra - rmse_rows(truth, preds[c.key]).mean()) for c in b]
    out.update({"per_config_delta": per_b, "n_improved": int(np.sum(np.array(per_b) > 0)), "n": len(b),
                "ensemble": ensemble_delta_bootstrap(truth, Pa, Pb, fe["n_bootstrap"], seed=0)})
    return out


# Metrics compared between the tuned base network and the tuned consistency-loss network.
EXT_TESTED = ("rmse", "nasa_score", "late_over_share", "traj_rmse_capped", "rms_violation",
              "large_violation_share")


def consistency_rows(base: str, default: dict | None, tuned: dict, phys: dict, cmp: dict, weights,
                     fe: dict) -> list[dict]:
    """Extension E as a table: one row per metric; columns default, tuned, tuned with the loss.
    Tuned columns show the mean over searches ± the standard deviation across searches."""
    def cell(stats, key, scale, digits):
        if stats is None:
            return ""
        values = np.array(stats["per_config"][key]) * scale
        return pm(float(values.mean()), float(values.std(ddof=1)) if len(values) > 1 else None, digits)

    specs = (("Test RMSE (cycles)", "rmse", 1.0, 2),
             ("NASA score", "nasa_score", 1.0, 0),
             (f"Late by >{fe['late_threshold']} cycles (%)", "late_over_share", 100.0, 1),
             ("RMSE over all observed cycles, capped truth (cycles)", "traj_rmse_capped", 1.0, 2),
             ("RMS violation of the admissible rate (cycles/step)", "rms_violation", 1.0, 3),
             (f"Steps violating by >{violation_threshold(fe):g} cycle (%)", "large_violation_share", 100.0, 1))
    rows = [{"Model": base.upper(), "Metric": label, "Default": cell(default, key, scale, digits),
             "Tuned": cell(tuned, key, scale, digits), "Tuned + consistency loss": cell(phys, key, scale, digits),
             "p": fmt_p(cmp["tests"][key]["p"])} for label, key, scale, digits in specs]
    blank = {"Model": base.upper(), "Default": "", "Tuned": "", "p": ""}
    rows.append({**blank, "Metric": "ΔRMSE, tuned − with loss [95% CI]", "Tuned + consistency loss": delta_ci(cmp)})
    rows.append({**blank, "Metric": "Tuned weight λ, median [min, max]",
                 "Tuned + consistency loss": f"{np.median(weights):.3g} [{np.min(weights):.3g}, {np.max(weights):.3g}]"})
    return [{k: r[k] for k in ("Model", "Metric", "Default", "Tuned", "Tuned + consistency loss", "p")} for r in rows]


def analyse(cfgs: list[Cfg], preds: dict, trajs: dict, imps: dict, truth, traj, cap: float, exp: dict,
            sensors: list[str]) -> tuple[dict, dict]:
    """Returns the summary (for summary.json) and the result tables by file name."""
    fe = exp["final_eval"]
    by = {}
    for c in cfgs:
        by.setdefault((c.model, c.group), []).append(c)
    stats_of = {key: group_stats(members, preds, trajs, imps, truth, traj, cap, fe)
                for key, members in by.items() if key[1] != "sweep"}
    summary, table, searches, sampler_rows, ext_rows, sweep_rows = {}, [], [], [], [], []
    sensor_rows = [{"model": model, "group": group, "sensor": sensor, "n_configs": st["n_configs"],
                    "rmse_increase_mean": st["sensor_importance"]["mean"][i],
                    "rmse_increase_std": st["sensor_importance"]["std"][i] if st["sensor_importance"]["std"] else np.nan}
                   for (model, group), st in stats_of.items() for i, sensor in enumerate(sensors)]
    labels = {"default": "default", "tpe": "TPE", "random": "Random"}
    for model in dict.fromkeys(c.model for c in cfgs):
        groups = {g: by[(model, g)] for g in ("default", "tpe", "random") if (model, g) in by}
        stats = {g: stats_of[(model, g)] for g in groups}
        entry = {"groups": stats, "comparisons": {}}
        base = config.base_model(model)
        reference = groups.get("default") or by.get((base, "default"))
        for g in ("tpe", "random"):
            if g in groups and reference:
                entry["comparisons"][f"default_vs_{g}"] = compare(reference, groups[g], preds, truth, fe)
        if "tpe" in groups and "random" in groups:
            cmp = compare(groups["random"], groups["tpe"], preds, truth, fe)
            # Searches with the same seed share their first 10 trials, so they are compared as pairs.
            tpe = {c.hpo_seed: c for c in groups["tpe"]}
            rnd = {c.hpo_seed: c for c in groups["random"]}
            pairs = sorted(set(tpe) & set(rnd))
            test_of = lambda c: float(rmse_rows(truth, preds[c.key]).mean())   # noqa: E731
            cmp["test_rmse"] = paired_wilcoxon([test_of(tpe[k]) for k in pairs], [test_of(rnd[k]) for k in pairs])
            cmp["cv_rmse"] = paired_wilcoxon([tpe[k].cv_rmse for k in pairs], [rnd[k].cv_rmse for k in pairs])
            entry["comparisons"]["random_vs_tpe"] = cmp
            cv, te = cmp["cv_rmse"], cmp["test_rmse"]
            sampler_rows.append({
                "Model": model.upper(), "Pairs": len(pairs),
                "Best CV RMSE, TPE": pm(stats["tpe"]["cv_rmse_mean"], stats["tpe"]["cv_rmse_std"], 3),
                "Best CV RMSE, Random": pm(stats["random"]["cv_rmse_mean"], stats["random"]["cv_rmse_std"], 3),
                "CV: TPE better": f"{cv['n_a_lower']}/{cv['n']}", "CV: p": fmt_p(cv["p"]),
                "Test RMSE, Random − TPE [95% CI]": delta_ci(cmp),
                "Test: TPE better": f"{te['n_a_lower']}/{te['n']}", "Test: p": fmt_p(te["p"])})
        if model in config.EXTENSIONS and "tpe" in groups and (base, "tpe") in by:
            # Same sampler, seeds and budget; the searches are not paired (the spaces differ).
            cmp = compare(by[(base, "tpe")], groups["tpe"], preds, truth, fe)
            tuned, phys = stats_of[(base, "tpe")], stats["tpe"]
            cmp["tests"] = {k: mann_whitney(phys["per_config"][k], tuned["per_config"][k]) for k in EXT_TESTED}
            cmp["test_rmse"] = cmp["tests"]["rmse"]
            entry["comparisons"]["base_vs_consistency"] = cmp
            weights = [float(c.params["consistency_weight"]) for c in groups["tpe"]]
            entry["tuned_weights"] = weights
            ext_rows += consistency_rows(base, stats_of.get((base, "default")), tuned, phys, cmp, weights, fe)
        if (model, "sweep") in by:
            # Weight 0 is the tuned network itself; the other rows differ from it in the weight only.
            levels = [(0.0, stats["tpe"])]
            for w in sweep_weights(fe):
                members = [c for c in by[(model, "sweep")] if c.info["weight"] == w]
                levels.append((w, group_stats(members, preds, trajs, imps, truth, traj, cap, fe)))
            rows = []
            for w, st in levels:
                row = {"model": model, "weight": w, "n_configs": st["n_configs"], "n_refits": st["n_refits"]}
                for k in EXT_TESTED:
                    values = np.array(st["per_config"][k])
                    row[f"{k}_mean"] = float(values.mean())
                    row[f"{k}_std"] = float(values.std(ddof=1)) if len(values) > 1 else float("nan")
                rows.append(row)
            entry["consistency_sweep"] = rows
            sweep_rows += rows
        members = sum(groups.values(), [])
        if len({c.key for c in members}) > 2:
            from scipy.stats import spearmanr
            cv_scores = [c.cv_rmse for c in members]
            for name, key in (("cv_test_spearman", "rmse"), ("cv_traj_spearman", "traj_rmse_capped")):
                rho = spearmanr(cv_scores, sum((stats[g]["per_config"][key] for g in groups), []))
                entry[name] = {"rho": float(rho.statistic), "p": float(rho.pvalue), "n": len(members)}
        summary[model] = entry
        for g, members in groups.items():
            s, cmp = stats[g], entry["comparisons"].get(f"default_vs_{g}")
            spread = s["between_refit_std"] if g == "default" else s["between_search_std"]
            table.append({
                "Model": model.upper(), "Config": labels[g],
                "Searches": "" if g == "default" else s["n_configs"],
                "CV RMSE": pm(s["cv_rmse_mean"], s["cv_rmse_std"]),
                "Test RMSE": pm(s["mean"]["rmse"], spread),
                "Test MAE": f"{s['mean']['mae']:.2f}", "NASA score": f"{s['mean']['nasa_score']:.0f}",
                "Late %": f"{100 * s['mean']['late_share']:.0f}",
                f"Late >{fe['late_threshold']} %": f"{100 * s['mean']['late_over_share']:.0f}",
                "ΔRMSE vs default [95% CI]": "" if cmp is None else delta_ci(cmp),
                "Improved": "" if cmp is None else f"{cmp['n_improved']}/{cmp['n']}",
                "Compute per search (min)": "" if g == "default" else f"{s['compute_min_per_search']:.1f}"})
            for i, (c, r) in enumerate(zip(members, s["rmse_per_config"])):
                fits = rmse_rows(truth, preds[c.key])
                searches.append({"model": model, "group": g, "cfg_id": c.cfg_id, "hpo_seed": c.hpo_seed,
                                 "cv_rmse": c.cv_rmse, "test_rmse_mean": r,
                                 "test_rmse_std": float(fits.std(ddof=1)) if len(fits) > 1 else np.nan,
                                 "test_traj_rmse": s["per_config"]["traj_rmse_capped"][i],
                                 "test_rms_violation": s["per_config"]["rms_violation"][i],
                                 "test_large_violation_share": s["per_config"]["large_violation_share"][i],
                                 "epochs": c.epochs, **{f"param_{k}": v for k, v in c.params.items()}})
    return summary, {"table1": pd.DataFrame(table), "searches": pd.DataFrame(searches),
                     "table_samplers": pd.DataFrame(sampler_rows), "table_consistency": pd.DataFrame(ext_rows),
                     "sweep": pd.DataFrame(sweep_rows), "sensor_importance": pd.DataFrame(sensor_rows)}


def to_markdown(df: pd.DataFrame) -> str:
    try:
        return df.to_markdown(index=False, disable_numparse=True)    # keep the numbers as formatted
    except ImportError:                                  # tabulate not installed
        return df.to_string(index=False)


# ----------------------------------------------------------------------------- CLI
def main(argv=None) -> None:
    config.setup_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--confirm-freeze", action="store_true", help="score the official test set")
    ap.add_argument("--rehearsal", action="store_true", help="dry run on held-out training engines")
    ap.add_argument("--resume", action="store_true", help="continue or re-tabulate the started evaluation")
    ap.add_argument("--force", action="store_true", help="start a new recorded evaluation (avoid)")
    ap.add_argument("--models", nargs="+", choices=config.all_models(), default=None,
                    help="default: the four main models; add cnn_phys lstm_phys for extension E")
    ap.add_argument("--hpo-seeds", nargs="+", type=int, default=None, help="rehearsal only: subset of searches")
    ap.add_argument("--refit-seeds", nargs="+", type=int, default=None, help="rehearsal only")
    ap.add_argument("--wandb-mode", choices=tracking.WANDB_MODES, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--n-jobs", type=int, default=-1)
    args = ap.parse_args(argv)

    if args.rehearsal == args.confirm_freeze:
        raise SystemExit("Choose exactly one: --rehearsal (safe dry run) or --confirm-freeze "
                         "(official test set, once, after Freeze 2).")
    official = args.confirm_freeze
    exp = config.experiment()
    fe, hpo = exp["final_eval"], exp["hpo"]
    if official and (args.hpo_seeds or args.refit_seeds):
        raise SystemExit("--hpo-seeds and --refit-seeds are for rehearsals; the official run uses experiment.yaml.")
    models = args.models or list(config.MODELS)
    for m in models:
        if m in config.EXTENSIONS and config.EXTENSIONS[m] not in models:
            raise SystemExit(f"{m} is compared with {config.EXTENSIONS[m]}; include both in --models.")
    hpo_seeds = args.hpo_seeds or list(hpo["sampler_seeds"])
    refit_seeds = args.refit_seeds or list(fe["refit_seeds"])
    wandb_mode = tracking.resolve_wandb_mode(args.wandb_mode)
    fingerprint = tracking.study_fingerprint(exp)
    out_dir = config.RESULTS_DIR / ("test_eval" if official else "rehearsal")
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    # 1. Preflight: training data and study databases only.
    data = prepare(exp)
    cfgs, problems = collect(models, list(hpo["samplers"]), hpo_seeds, exp, fingerprint, official)
    if problems:
        raise SystemExit("Not ready for evaluation; the test set was not read.\n  - " + "\n  - ".join(problems))
    manifest = {"mode": "official" if official else "rehearsal", "study_fingerprint": fingerprint,
                "final_eval": {**fe, "refit_seeds": refit_seeds, "violation_threshold": violation_threshold(fe),
                               "consistency_sweep": sweep_weights(fe),
                               "sensor_importance": "permutation over trajectory windows, one fixed order (seed 0)"},
                "models": models,
                "configs": {c.key: {"params": c.params, "epochs": c.epochs, "cv_rmse": c.cv_rmse,
                                    "study": c.study} for c in cfgs}}
    manifest_hash = hashlib.sha256(json.dumps(manifest, sort_keys=True, default=float).encode()).hexdigest()[:16]

    # 2. Lock before the test set is read.
    if not official and not args.resume and out_dir.exists():
        shutil.rmtree(out_dir)
    open_lock(out_dir, manifest, manifest_hash, resume=args.resume, force=args.force)

    device = "cpu"
    if any(config.is_nn(m) for m in models):
        from .nn import resolve_device
        device = resolve_device(args.device)

    # 3. Test data (or its rehearsal stand-in), fits, analysis.
    if official:
        pool_idx, test = np.arange(len(data.y)), prepare_test(exp)
    else:
        print("[evaluate] REHEARSAL on held-out training engines: these numbers are NOT results.")
        pool_idx, test = rehearsal_split(data, fold=0)
    print(f"[evaluate] {len(cfgs)} configurations x {len(refit_seeds)} refit seeds on {len(test.units)} engines "
          f"(device={device})", flush=True)
    preds, trajs, imps, diverged = run_fits(cfgs, refit_seeds, data, pool_idx, test, out_dir, device,
                                            args.n_jobs, exp["nn_training"])
    if diverged:
        print(f"[evaluate] {len(diverged)} fit(s) diverged and were scored as a constant predictor: "
              + ", ".join(diverged), flush=True)
    truth = np.asarray(test.rul_true, dtype=float)
    summary, tables = analyse(cfgs, preds, trajs, imps, truth, test.traj, data.cap, exp, list(data.sensors))
    # Which engine, cycle and true RUL each trajectory prediction in fits/*.npz belongs to.
    pd.DataFrame({"unit": test.traj.units, "cycle": test.traj.end_cycle,
                  "rul_true": test.traj.rul_true}).to_csv(out_dir / "trajectory_index.csv", index=False)

    rows = [{"model": c.model, "group": c.group, "cfg_id": c.cfg_id, "hpo_seed": c.hpo_seed, "refit_seed": s,
             "unit": int(u), "rul_true": float(t), "pred": float(p)}
            for c in cfgs for s, row in zip(refit_seeds, preds[c.key]) for u, t, p in zip(test.units, truth, row)]
    pd.DataFrame(rows).to_csv(out_dir / "predictions.csv", index=False)
    notes = {
        "table1": "Test RMSE: mean over all fits. Its ± is the std across the 5 refit seeds for the default and "
                  "across searches for tuned rows. CV RMSE ± is the std of the best CV score across searches. "
                  "ΔRMSE = default − tuned (positive: tuning helped); the interval resamples test engines.",
        "table_consistency": "Mean over searches ± std across searches (TPE, same seeds and budget for both "
                             "networks). p: two-sided Mann-Whitney U test over searches, tuned vs tuned with the "
                             "loss. The last three metrics use the predictions at every observed cycle of the test "
                             "engines; a step is admissible when the predicted RUL changes by −1 to 0 cycles. "
                             "ΔRMSE is positive when the consistency loss helped."}
    for name, df in tables.items():
        if not len(df):
            continue
        df.to_csv(out_dir / f"{name}.csv", index=False, encoding="utf-8")
        if name.startswith("table"):                     # the report tables also as Markdown
            (out_dir / f"{name}.md").write_text(to_markdown(df) + ("\n\n" + notes[name] if name in notes else "")
                                                + "\n", encoding="utf-8")
    tracking.write_json(out_dir / "summary.json", {
        "mode": manifest["mode"], "manifest_hash": manifest_hash, "refit_seeds": refit_seeds,
        "hpo_seeds": hpo_seeds, "n_test_engines": int(len(truth)), "diverged_fits": diverged,
        # Lowest RMSE any model clipped at the cap can reach (truths above the cap are unreachable).
        "rmse_floor_from_output_cap": float(np.sqrt(np.mean(np.maximum(truth - data.cap, 0.0) ** 2))),
        "n_truth_above_cap": int(np.sum(truth > data.cap)),
        "n_trajectory_windows": int(len(test.traj.units)), "n_trajectory_steps": int(test.traj.step_mask().sum()),
        "violation_threshold": violation_threshold(fe), "rul_cap": float(data.cap),
        "models": summary, **tracking.stamp()})
    lock = tracking.read_json(out_dir / "LOCK.json")
    lock["status"] = "completed"
    lock["completed"] = tracking.stamp()["utc"]
    tracking.write_json(out_dir / "LOCK.json", lock)

    if wandb_mode != "disabled":
        try:
            import wandb
            with tracking.init_run(wandb_mode, exp, job_type="final-evaluation",
                                   group="final" if official else "rehearsal",
                                   name="test-evaluation" if official else "rehearsal-evaluation",
                                   config={"manifest_hash": manifest_hash, **tracking.protocol(exp)}) as run:
                for name, df in tables.items():
                    if len(df):
                        run.log({name: wandb.Table(dataframe=df.astype(str))})
        except Exception as e:          # every result is already on disk
            print(f"[evaluate] the W&B run could not be logged ({type(e).__name__}: {e}); "
                  "the results on disk are complete.", flush=True)
    for name in ("table1", "table_samplers", "table_consistency"):
        if len(tables[name]):
            print(("" if name == "table1" else "\n") + tables[name].to_string(index=False))
    print(f"[evaluate] wrote {out_dir}")


if __name__ == "__main__":
    main()

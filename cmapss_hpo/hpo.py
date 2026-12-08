"""One Optuna study: one model, one sampler, one sampler seed.

    python -m cmapss_hpo.hpo --model xgb --sampler tpe --seed 0
    python -m cmapss_hpo.hpo --model cnn --sampler random --seed 3 --device cuda
    python -m cmapss_hpo.hpo --model lstm --smoke          # 2 short trials, nothing saved

Use cmapss_hpo.run_all to run the whole grid. A study that stopped early continues when
the same command is run again: the sampler's random state is restored from a checkpoint,
so the resumed search proposes exactly what the uninterrupted search would have.
"""
from __future__ import annotations

import argparse
import os
import pickle
import time
from contextlib import nullcontext

import optuna
import pandas as pd
from optuna.trial import TrialState

from . import config, tracking
from .cv import run_cv
from .data import prepare

FINISHED = (TrialState.COMPLETE, TrialState.PRUNED)


# ----------------------------------------------------------------------------- search
def suggest(trial: optuna.Trial, space: dict) -> dict:
    """Turn a search_spaces.yaml block into Optuna suggest_* calls."""
    params = {}
    for name, s in space.items():
        if s["type"] == "int":
            params[name] = trial.suggest_int(name, s["low"], s["high"], step=s.get("step", 1),
                                             log=s.get("log", False))
        elif s["type"] == "float":
            params[name] = trial.suggest_float(name, s["low"], s["high"], log=s.get("log", False))
        elif s["type"] == "categorical":
            params[name] = trial.suggest_categorical(name, s["choices"])
        else:
            raise ValueError(f"{name}: unknown type {s['type']!r}")
    return params


def make_sampler(kind: str, seed: int, n_startup: int):
    if kind == "tpe":
        return optuna.samplers.TPESampler(seed=seed, n_startup_trials=n_startup)
    if kind == "random":
        return optuna.samplers.RandomSampler(seed=seed)
    raise ValueError(kind)


def make_pruner(kind: str):
    if kind == "none":
        return optuna.pruners.NopPruner()
    if kind == "median":
        return optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=1)
    raise ValueError(kind)


# ----------------------------------------------------------------------------- resume
def finished_trials(study) -> list:
    return sorted((t for t in study.get_trials(deepcopy=False) if t.state in FINISHED),
                  key=lambda t: t.number)


def finished_signature(study) -> list:
    return [[t.number, t.state.name] for t in finished_trials(study)]


def note_interrupted(study, numbers) -> None:
    """Remember which failed trials were cut off by an interruption (restart, Ctrl-C) rather
    than by an error, so the two are counted separately."""
    numbers = [int(n) for n in numbers]
    if numbers:
        known = set(study.user_attrs.get("interrupted_trials", []))
        study.set_user_attr("interrupted_trials", sorted(known | set(numbers)))


def fail_stale_trials(study) -> int:
    """Trials left RUNNING by a killed process would otherwise be treated as pending
    points by the sampler forever. Studies here run in a single process, so on start-up
    every RUNNING trial is stale."""
    stale = study.get_trials(deepcopy=False, states=(TrialState.RUNNING,))
    for t in stale:
        study.tell(t.number, state=TrialState.FAIL)
    note_interrupted(study, [t.number for t in stale])
    return len(stale)


def restore_sampler(study, path) -> str:
    """Continue the sampler's random stream where the last finished trial left it."""
    signature = finished_signature(study)
    if not signature:
        if path.exists():
            path.unlink()
        return "new"
    problem = None
    if not path.exists():
        problem = "its sampler checkpoint is missing"
    else:
        with open(path, "rb") as f:
            saved = pickle.load(f)                  # written by this project, same machine
        if saved.get("optuna_version") != optuna.__version__:
            problem = "its sampler checkpoint was written by another Optuna version"
        elif saved.get("finished") != signature:
            problem = "its sampler checkpoint and its database disagree"
    if problem:
        raise SystemExit(
            f"Study {study.study_name} has {len(signature)} finished trials but {problem}, so the "
            "search cannot be continued exactly. Run the same command with --restart to delete "
            "the study and run it again from trial 0.")
    study.sampler = saved["sampler"]
    return "resumed"


def checkpoint_callback(path):
    def save(study, trial) -> None:
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "wb") as f:
            pickle.dump({"optuna_version": optuna.__version__, "finished": finished_signature(study),
                         "sampler": study.sampler}, f)
        os.replace(tmp, path)
    return save


# ----------------------------------------------------------------------------- objective
def make_objective(model: str, data, exp: dict, *, name: str, sampler: str, seed: int, device,
                   n_jobs: int, pruner: str, wandb_mode: str, log_trials: bool, smoke: bool):
    space = config.search_spaces()[model]
    nn_cfg = dict(exp["nn_training"])
    if smoke:
        nn_cfg["max_epochs"] = 3

    def objective(trial: optuna.Trial) -> float:
        params = suggest(trial, space)
        ctx = nullcontext(tracking.NullRun())
        if log_trials:
            try:
                ctx = tracking.init_run(wandb_mode, exp, job_type="hpo-trial", group=name,
                                        name=f"{name}-t{trial.number:03d}",
                                        config={**params, "model": model, "trial": trial.number,
                                                "sampler": sampler, "sampler_seed": seed,
                                                **tracking.protocol(exp)})
            except Exception as e:      # W&B records, it does not decide: an outage must not stop a search
                print(f"[hpo] trial {trial.number}: W&B run could not be started ({type(e).__name__}: {e}); "
                      "the trial runs without it", flush=True)
        pruned, res = False, None
        with ctx as run:
            try:
                res = run_cv(model, params, data, seed=exp["model_seed"], device=device,
                             n_jobs=n_jobs, nn_cfg=nn_cfg,
                             trial=trial if pruner != "none" else None,
                             on_fold=lambda k, r, m, t: run.log({"fold": k, "fold_rmse": r,
                                                                 "fold_mae": m, "fold_time_s": t}),
                             on_epoch=lambda e, tr, va: run.log({"epoch": e, "train_rmse": tr,
                                                                 "val_rmse": va}))
            except optuna.TrialPruned:
                pruned = True
                run.summary["state"] = "pruned"
            else:
                summary = res.summary()
                run.summary.update({**summary, "state": "complete"})
                for key, value in summary.items():
                    trial.set_user_attr(key, value)
        if pruned:
            raise optuna.TrialPruned()
        return res.cv_rmse

    return objective


# ----------------------------------------------------------------------------- outputs
def trial_seconds(t) -> float:
    if t.datetime_start and t.datetime_complete:
        return (t.datetime_complete - t.datetime_start).total_seconds()
    return 0.0


def study_stats(study) -> dict:
    """Counts and cost of a study. compute_time_s sums the CV fitting time of completed
    trials (no logging overhead); wall_time_s sums the duration of every trial."""
    trials = study.get_trials(deepcopy=False)
    complete = [t for t in trials if t.state == TrialState.COMPLETE]
    cut = set(study.user_attrs.get("interrupted_trials", []))
    failed = [t.number for t in trials if t.state == TrialState.FAIL]
    return {"n_complete": len(complete),
            "n_pruned": sum(t.state == TrialState.PRUNED for t in trials),
            "n_fail": sum(n not in cut for n in failed),             # stopped by an error
            "n_interrupted": sum(n in cut for n in failed),          # cut off by a restart or Ctrl-C
            "n_running": sum(t.state == TrialState.RUNNING for t in trials),
            "n_diverged": sum(bool(t.user_attrs.get("n_diverged_folds")) for t in complete),
            "compute_time_s": float(sum(t.user_attrs.get("fit_time_s") or 0.0 for t in complete)),
            "wall_time_s": float(sum(trial_seconds(t) for t in trials))}


def summarize(study, model: str, out_dir) -> dict:
    """Write the trial table and the best configuration of a study."""
    stats = study_stats(study)
    if not stats["n_complete"]:
        return {}
    best = study.best_trial
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [{"number": t.number, "state": t.state.name, "cv_rmse": t.value,
             "fit_time_s": t.user_attrs.get("fit_time_s"), "duration_s": trial_seconds(t), **t.params}
            for t in study.get_trials(deepcopy=False)]
    pd.DataFrame(rows).to_csv(out_dir / f"{study.study_name}_trials.csv", index=False)
    summary = {"study": study.study_name, "model": model,
               "sampler": study.user_attrs.get("sampler"), "sampler_seed": study.user_attrs.get("sampler_seed"),
               "pruner": study.user_attrs.get("pruner"),
               "study_fingerprint": study.user_attrs.get("study_fingerprint"),
               "best_value": best.value, "best_trial": best.number, "best_params": best.params,
               "best_user_attrs": best.user_attrs, **stats, **tracking.stamp()}
    tracking.write_json(out_dir / f"{study.study_name}_best.json", summary)
    return summary


def log_study_run(study, model: str, exp: dict, wandb_mode: str) -> None:
    """One W&B run per study holding its whole history. Grouping these runs by model and
    sampler gives the mean convergence curve with its spread across search seeds."""
    attrs = study.user_attrs
    with tracking.init_run(wandb_mode, exp, job_type="hpo-study",
                           group=f"{model}-{attrs.get('sampler')}", name=study.study_name,
                           config={"model": model, "sampler": attrs.get("sampler"),
                                   "sampler_seed": attrs.get("sampler_seed"),
                                   "pruner": attrs.get("pruner"), **tracking.protocol(exp)}) as run:
        run.define_metric("trial")
        run.define_metric("*", step_metric="trial")
        best, elapsed = float("inf"), 0.0
        for i, t in enumerate(finished_trials(study), start=1):
            row = {"trial": i}
            if t.state == TrialState.COMPLETE:
                best = min(best, t.value)
                elapsed += t.user_attrs.get("fit_time_s") or 0.0
                row["cv_rmse"] = t.value
            if best < float("inf"):
                row["best_cv_rmse"] = best
            row["compute_time_s"] = elapsed
            run.log(row)
        stats = study_stats(study)
        run.summary.update({"best_cv_rmse": study.best_value, "best_trial": study.best_trial.number,
                            **{f"best/{k}": v for k, v in study.best_params.items()}, **stats})


# ----------------------------------------------------------------------------- CLI
def main(argv=None) -> None:
    config.setup_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=config.all_models(), required=True)
    ap.add_argument("--sampler", choices=config.SAMPLERS, default="tpe")
    ap.add_argument("--seed", type=int, default=0, help="sampler seed")
    ap.add_argument("--pruner", choices=config.PRUNERS, default=None,
                    help="default from experiment.yaml (none); 'median' is an optional ablation")
    ap.add_argument("--wandb-mode", choices=tracking.WANDB_MODES, default=None,
                    help="default: $WANDB_MODE, else online (a --smoke run logs nothing)")
    ap.add_argument("--device", default="auto", help="network device: auto, cpu, cuda, mps")
    ap.add_argument("--n-jobs", type=int, default=-1, help="CPU threads for RF/XGBoost")
    ap.add_argument("--restart", action="store_true", help="delete this study and start it again")
    ap.add_argument("--relog-wandb", action="store_true", help="log the study-level W&B run again")
    ap.add_argument("--smoke", action="store_true",
                    help="short in-memory check (networks: 3 epochs); nothing is saved")
    ap.add_argument("--trials", type=int, default=None, help="only with --smoke (default 2)")
    args = ap.parse_args(argv)

    exp = config.experiment()
    hpo = exp["hpo"]
    model, sampler, seed = args.model, args.sampler, args.seed
    pruner = args.pruner or hpo.get("pruner", "none")
    fingerprint = tracking.study_fingerprint(exp)
    wandb_mode = "disabled" if args.smoke else tracking.resolve_wandb_mode(args.wandb_mode)
    name = config.study_name(model, sampler, seed, exp["subset"], pruner)

    if args.smoke:
        name, storage, ckpt, n_trials = name + "-smoke", None, None, args.trials or 2
    else:
        if args.trials is not None:
            raise SystemExit("--trials is only for --smoke; the official budget is hpo.n_trials "
                             "in configs/experiment.yaml.")
        path, ckpt = config.study_path(name), config.sampler_checkpoint_path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        if args.restart:
            for p in (path, ckpt):
                if p.exists():
                    p.unlink()
        storage, n_trials = config.storage_url(name), int(hpo["n_trials"])

    study = optuna.create_study(study_name=name, storage=storage, direction="minimize",
                                sampler=make_sampler(sampler, seed, int(hpo["n_startup_trials"])),
                                pruner=make_pruner(pruner), load_if_exists=True)
    previous = study.user_attrs.get("study_fingerprint")
    if (previous is not None and previous != fingerprint) or (previous is None and study.trials):
        raise SystemExit(
            f"Study {name} was run under a different protocol (fingerprint {previous}, current "
            f"{fingerprint}): configs, folds or data changed since it started. Restore the original "
            "files, or run again with --restart to discard the study.")
    for key, value in (("study_fingerprint", fingerprint), ("model", model), ("sampler", sampler),
                       ("sampler_seed", seed), ("pruner", pruner)):
        study.set_user_attr(key, value)

    done = len(finished_trials(study))
    remaining = max(0, n_trials - done)
    state = "new"
    if not args.smoke:
        stale = fail_stale_trials(study)
        # A finished study needs no sampler: it can be summarised or logged without its checkpoint.
        state = restore_sampler(study, ckpt) if remaining else "complete"
        if stale:
            print(f"[hpo] marked {stale} interrupted trial(s) as failed", flush=True)

    device = "cpu"
    if config.is_nn(model):
        from .nn import resolve_device
        device = resolve_device(args.device)
    per_trial = (not args.smoke and wandb_mode != "disabled"
                 and seed in (exp.get("wandb", {}).get("per_trial_seeds") or []))
    print(f"[hpo] {name} ({state}): {done}/{n_trials} finished, running {remaining} "
          f"(device={device}, W&B={wandb_mode}{', one run per trial' if per_trial else ''})", flush=True)

    t0 = time.time()
    if remaining:
        data = prepare(exp)
        objective = make_objective(model, data, exp, name=name, sampler=sampler, seed=seed,
                                   device=device, n_jobs=args.n_jobs, pruner=pruner,
                                   wandb_mode=wandb_mode, log_trials=per_trial, smoke=args.smoke)
        try:
            study.optimize(objective, n_trials=remaining, gc_after_trial=True,
                           callbacks=[] if args.smoke else [checkpoint_callback(ckpt)])
        except KeyboardInterrupt:
            last = max(study.get_trials(deepcopy=False), key=lambda t: t.number, default=None)
            if last is not None and last.state == TrialState.FAIL and not args.smoke:
                note_interrupted(study, [last.number])
            print(f"\n[hpo] {name}: interrupted after {len(finished_trials(study))}/{n_trials} finished "
                  "trials. Run the same command again to continue exactly from there.", flush=True)
            raise SystemExit(130)

    if args.smoke:
        best = study.best_trial
        print(f"[hpo] smoke ok: best CV RMSE {best.value:.2f} in {time.time() - t0:.0f}s", flush=True)
        return
    summary = summarize(study, model, config.RESULTS_DIR / "hpo")
    complete = len(finished_trials(study)) >= n_trials
    if complete and wandb_mode != "disabled" and (args.relog_wandb
                                                  or not study.user_attrs.get("wandb_study_run")):
        try:
            log_study_run(study, model, exp, wandb_mode)
        except Exception as e:          # the study itself is safe in its database
            print(f"[hpo] {name}: the W&B study run could not be logged ({type(e).__name__}: {e}). "
                  "Run the same command again later to log it.", flush=True)
        else:
            study.set_user_attr("wandb_study_run", wandb_mode)
    if summary:
        print(f"[hpo] {name}: best CV RMSE {summary['best_value']:.3f} (trial {summary['best_trial']}), "
              f"complete={summary['n_complete']} failed={summary['n_fail']} "
              f"interrupted={summary['n_interrupted']}, "
              f"compute {summary['compute_time_s'] / 60:.1f} min, this session {time.time() - t0:.0f}s",
              flush=True)


if __name__ == "__main__":
    main()

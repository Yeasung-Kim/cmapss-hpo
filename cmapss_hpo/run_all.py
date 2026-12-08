"""Run the study grid: every model x sampler x sampler seed from experiment.yaml.

    python -m cmapss_hpo.run_all --models rf xgb             # CPU track
    python -m cmapss_hpo.run_all --models cnn lstm --jobs 3  # GPU track, 3 studies at a time
    python -m cmapss_hpo.run_all --models cnn_phys lstm_phys --samplers tpe --jobs 3   # extension E
    python -m cmapss_hpo.run_all --status                    # progress table, runs nothing

Studies run seed by seed (all models for seed 0, then seed 1, ...), so a grid that is cut
short still holds complete sets for the first seeds. Finished studies are skipped and
interrupted ones continue, so the same command can simply be run again; a finished study
whose W&B run could not be logged (for example during an outage) is logged then. Each study
writes its log to results/logs/<study>.log.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

import optuna
from optuna.trial import TrialState

from . import config, tracking


def grid(models, samplers, seeds, subset: str, pruner: str = "none"):
    return [(m, s, k, config.study_name(m, s, k, subset, pruner))
            for k in seeds for m in models for s in samplers]


def progress(name: str) -> tuple[int, float | None, str | None]:
    """(finished trials, best value, W&B mode of the logged study run) from a study's database."""
    if not config.study_path(name).exists():
        return 0, None, None
    try:
        study = optuna.load_study(study_name=name, storage=config.storage_url(name))
    except KeyError:
        return 0, None, None
    trials = study.get_trials(deepcopy=False)
    done = sum(t.state in (TrialState.COMPLETE, TrialState.PRUNED) for t in trials)
    values = [t.value for t in trials if t.state == TrialState.COMPLETE]
    return done, (min(values) if values else None), study.user_attrs.get("wandb_study_run")


_children: set[subprocess.Popen] = set()        # study processes running right now
_children_lock = threading.Lock()


def run_one(model: str, sampler: str, seed: int, name: str, extra: list[str]) -> tuple[str, int, float]:
    log_dir = config.RESULTS_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "cmapss_hpo.hpo", "--model", model, "--sampler", sampler,
           "--seed", str(seed), *extra]
    t0 = time.time()
    with open(log_dir / f"{name}.log", "a", encoding="utf-8") as log:
        log.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd)}\n")
        log.flush()
        proc = subprocess.Popen(cmd, cwd=config.ROOT, stdout=log, stderr=subprocess.STDOUT)
        with _children_lock:
            _children.add(proc)
        try:
            code = proc.wait()
        finally:
            with _children_lock:
                _children.discard(proc)
    return name, code, time.time() - t0


def stop_children(grace_s: float = 20.0) -> None:
    """After Ctrl-C: the study processes received the same signal and are closing their
    current trial; any that is still alive after the grace period is terminated. Either way
    the study continues exactly from its last finished trial on the next run."""
    with _children_lock:
        procs = list(_children)
    deadline = time.time() + grace_s
    for proc in procs:
        try:
            proc.wait(timeout=max(0.1, deadline - time.time()))
        except subprocess.TimeoutExpired:
            proc.terminate()


def main(argv=None) -> int:
    config.setup_console()
    exp = config.experiment()
    hpo = exp["hpo"]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", choices=config.all_models(), default=list(config.MODELS))
    ap.add_argument("--samplers", nargs="+", choices=config.SAMPLERS, default=list(hpo["samplers"]))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(hpo["sampler_seeds"]))
    ap.add_argument("--jobs", type=int, default=1,
                    help="studies run at the same time (keep 1 for rf/xgb: each already uses all cores)")
    ap.add_argument("--wandb-mode", choices=tracking.WANDB_MODES, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--n-jobs", type=int, default=-1, help="CPU threads per RF/XGBoost study")
    ap.add_argument("--status", action="store_true", help="print progress and exit")
    args = ap.parse_args(argv)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    n_trials = int(hpo["n_trials"])
    wandb_on = tracking.resolve_wandb_mode(args.wandb_mode) != "disabled"
    todo, complete, to_log = [], 0, 0
    for m, s, k, name in grid(args.models, args.samplers, args.seeds, exp["subset"]):
        done, best, logged = progress(name)
        if args.status:
            print(f"{name:32s} {done:3d}/{n_trials}  best {'-' if best is None else f'{best:.3f}':8s}"
                  f"  W&B study run: {logged or '-'}")
        if done >= n_trials:
            complete += 1
            if wandb_on and not logged:         # finished, but its W&B run is still missing
                to_log += 1
                todo.append((m, s, k, name))
        else:
            todo.append((m, s, k, name))
    total = complete + len(todo) - to_log
    print(f"[run_all] {complete}/{total} studies complete, {len(todo) - to_log} to run"
          + (f", {to_log} complete but not yet logged to W&B" if to_log else ""), flush=True)
    if args.status or not todo:
        return 0

    extra = ["--device", args.device, "--n-jobs", str(args.n_jobs)]
    if args.wandb_mode:
        extra += ["--wandb-mode", args.wandb_mode]
    failed, unlogged, t_start, finished, spent = [], [], time.time(), 0, 0.0
    pool = ThreadPoolExecutor(max_workers=max(1, args.jobs))
    try:
        pending = {pool.submit(run_one, m, s, k, name, extra) for m, s, k, name in todo}
        while pending:
            # A short timeout keeps Ctrl-C responsive on every operating system.
            done_now, pending = wait(pending, timeout=1.0, return_when=FIRST_COMPLETED)
            for fut in done_now:
                name, code, seconds = fut.result()
                finished += 1
                done, best, logged = progress(name)
                ok = code == 0 and done >= n_trials
                if not ok:
                    failed.append(name)
                elif wandb_on and not logged:
                    unlogged.append(name)
                spent += seconds
                left = len(todo) - finished             # includes the studies running right now
                eta = spent / finished * left / max(1, min(args.jobs, left)) / 60
                print(f"[run_all] {finished}/{len(todo)} {name}: "
                      f"{'ok' if ok else f'FAILED (exit {code}, {done}/{n_trials} trials)'}"
                      f"{'' if best is None else f', best CV RMSE {best:.3f}'}, {seconds / 60:.1f} min, "
                      f"at most about {eta:.0f} min left", flush=True)
    except KeyboardInterrupt:
        pool.shutdown(wait=False, cancel_futures=True)      # do not start the studies still queued
        print("\n[run_all] interrupted: stopping the running studies ...", flush=True)
        stop_children()
        print("[run_all] stopped. Run the same command again to continue where it stopped.", flush=True)
        return 130
    pool.shutdown()
    if unlogged:
        print(f"[run_all] {len(unlogged)} finished studies are not in W&B yet: {', '.join(unlogged)}\n"
              "          Their results are safe; run the same command again to log them.")
    if failed:
        print(f"[run_all] {len(failed)} studies did not finish: {', '.join(failed)}\n"
              "          See results/logs/<study>.log, then run the same command again to continue.")
        return 1
    print(f"[run_all] all {total} studies complete ({(time.time() - t_start) / 60:.0f} min this session)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

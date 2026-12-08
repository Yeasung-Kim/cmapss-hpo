"""Go/no-go checks between the steps that lead to the single test evaluation.

    python -m cmapss_hpo.gate studies      # every study and baseline the evaluation needs is complete
    python -m cmapss_hpo.gate rehearsal    # the rehearsal finished, its numbers are sane, its figures exist
    python -m cmapss_hpo.gate freeze       # the repository is frozen and no test evaluation has started
    python -m cmapss_hpo.gate final        # the test evaluation finished once, on the frozen commit

A gate prints one line per check (PASS, FAIL or NOTE) and exits with code 1 when a check
failed. The gates read the study databases, git and the files an evaluation has written.
They never read the official test files and they change nothing.
"""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import numpy as np
import optuna
import pandas as pd

from . import config, evaluate, studies, tracking

TABLES = ("table1.csv", "table_samplers.csv", "searches.csv", "sensor_importance.csv", "predictions.csv",
          "trajectory_index.csv")
EXTENSION_TABLES = ("table_consistency.csv", "sweep.csv")
# A rehearsal score at or above this multiple of the RMSE of a constant prediction (the mean RUL
# for every engine) means the pipeline is broken, not that a model is weak.
CONSTANT_FACTOR = 1.0


class Gate:
    """Prints the outcome of every check of one gate and remembers whether one failed."""

    def __init__(self, name: str):
        self.name, self.failures = name, 0

    def ok(self, text: str) -> None:
        print(f"PASS  {text}", flush=True)

    def fail(self, text: str) -> None:
        self.failures += 1
        print(f"FAIL  {text}", flush=True)

    def note(self, text: str) -> None:
        print(f"NOTE  {text}", flush=True)

    def check(self, passed, text: str, problem: str = "") -> bool:
        if passed:
            self.ok(text)
        else:
            self.fail(f"{text}: {problem}" if problem else text)
        return bool(passed)

    def close(self) -> int:
        if self.failures:
            print(f"[gate] {self.name}: FAIL ({self.failures} of the checks above). Stop here.", flush=True)
            return 1
        print(f"[gate] {self.name}: PASS", flush=True)
        return 0


def _git(*args: str) -> tuple[int | None, str]:
    """(exit code, output) of a git command in the repository; (None, "") when git cannot run."""
    try:
        done = subprocess.run(["git", *args], cwd=config.ROOT, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None, ""
    return done.returncode, done.stdout.strip()


def evaluation_command(models) -> str:
    return "python -m cmapss_hpo.evaluate --confirm-freeze --models " + " ".join(models)


def planned(models, exp: dict):
    """The configurations the official evaluation would run and everything that stands in its
    way: the same preflight the evaluation runs before it reads the test set."""
    hpo = exp["hpo"]
    return evaluate.collect(models, list(hpo["samplers"]), list(hpo["sampler_seeds"]), exp,
                            tracking.study_fingerprint(exp), official=True)


# ----------------------------------------------------------------------------- studies
def gate_studies(g: Gate, models, exp: dict) -> None:
    cfgs, problems = planned(models, exp)
    for problem in problems:
        g.fail(problem)
    tuned = [c for c in cfgs if c.study and c.group != "sweep"]
    defaults = [c for c in cfgs if c.group == "default"]
    if not problems:
        g.ok(f"{len(tuned)} studies with {exp['hpo']['n_trials']} finished trials each and {len(defaults)} "
             f"default baselines, all under fingerprint {tracking.study_fingerprint(exp)}")
    for m in models:
        info = [c.info for c in tuned if c.model == m]
        if info:
            g.note(f"{m}: {len(info)} studies, {sum(i['n_complete'] for i in info)} complete, "
                   f"{sum(i['n_fail'] for i in info)} failed and {sum(i['n_interrupted'] for i in info)} "
                   f"interrupted trials, {sum(i['compute_time_s'] for i in info) / 3600:.1f} compute hours")
    unlogged = [c.study for c in tuned if not studies.load(c.study).user_attrs.get("wandb_study_run")]
    g.note(f"{len(unlogged)} studies have no W&B study run yet (run_all logs them): "
           + ", ".join(unlogged[:5]) + (" ..." if len(unlogged) > 5 else "")
           if unlogged else "every study has its W&B study run")
    seeds = exp["final_eval"]["refit_seeds"]
    g.note(f"the test evaluation of these models runs {len(cfgs)} configurations x {len(seeds)} refit seeds "
           f"= {len(cfgs) * len(seeds)} fits")


# ----------------------------------------------------------------------------- evaluation outputs
def check_evaluation(g: Gate, src: Path, mode: str, models, strict: bool):
    """Checks shared by the rehearsal and the test evaluation. Returns (summary, lock) when the
    outputs can be read, else None. `strict` (the rehearsal) turns a diverged fit and a score
    no better than a constant prediction into failures; in the test evaluation they are results
    and are only noted."""
    if not (src / "LOCK.json").exists():
        g.fail(f"results/{src.name}: no evaluation has been started")
        return None
    lock = tracking.read_json(src / "LOCK.json")
    g.check(lock.get("status") == "completed", f"results/{src.name}: the evaluation ran to its end",
            f"its status is {lock.get('status')!r}")
    if not (src / "summary.json").exists():
        g.fail(f"results/{src.name}/summary.json is missing")
        return None
    summary, manifest = tracking.read_json(src / "summary.json"), lock["manifest"]
    kind = "official test set" if mode == "official" else "rehearsal on training engines"
    g.check(summary.get("mode") == mode, f"its outputs are from the {kind}", f"mode is {summary.get('mode')!r}")
    missing = [m for m in models if m not in manifest["models"]]
    g.check(not missing, "it covers " + ", ".join(models), "missing " + ", ".join(missing))

    n_configs, n_seeds = len(manifest["configs"]), len(summary["refit_seeds"])
    on_disk = sum(not p.name.endswith(".tmp.npz") for p in (src / "fits").glob("*.npz"))
    g.check(on_disk == n_configs * n_seeds,
            f"all {n_configs * n_seeds} fits are on disk ({n_configs} configurations x {n_seeds} refit seeds)",
            f"{on_disk} of {n_configs * n_seeds}")
    diverged = summary.get("diverged_fits", [])
    if diverged and not strict:
        g.note(f"{len(diverged)} fit(s) diverged and were scored as a constant predictor, as the protocol "
               "says: " + ", ".join(diverged))
    else:
        g.check(not diverged, "no fit diverged", ", ".join(diverged))

    expected = list(TABLES) + (list(EXTENSION_TABLES) if any(m in config.EXTENSIONS for m in manifest["models"])
                               else [])
    absent = [name for name in expected if not (src / name).exists()]
    g.check(not absent, f"its {len(expected)} tables are written", "missing " + ", ".join(absent))
    if "predictions.csv" not in absent:
        truth = (pd.read_csv(src / "predictions.csv", usecols=["unit", "rul_true"])
                 .drop_duplicates("unit").rul_true.to_numpy(float))
        constant = float(np.std(truth))                  # RMSE of predicting the mean RUL for every engine
        scores = {f"{m} {group}": st["mean"]["rmse"] for m, entry in summary["models"].items()
                  for group, st in entry["groups"].items()}
        g.check(all(np.isfinite(v) for v in scores.values()), f"all {len(scores)} mean RMSE values are finite",
                "; ".join(k for k, v in scores.items() if not np.isfinite(v)))
        weak = [f"{k} {v:.2f}" for k, v in scores.items() if np.isfinite(v) and v >= CONSTANT_FACTOR * constant]
        text = f"every mean RMSE is below the {CONSTANT_FACTOR * constant:.1f} cycles of a constant prediction"
        if weak and not strict:
            g.note("no better than a constant prediction (" + f"{constant:.1f} cycles): " + "; ".join(weak))
        else:
            g.check(not weak, text, "; ".join(weak))
    return summary, lock


def expected_figures(models, exp: dict) -> tuple[list[str], list[str]]:
    """Files an evaluation of `models` followed by cmapss_hpo.figures leaves in results/figures:
    (those that must exist, those drawn only from studies with enough random configurations)."""
    main = [m for m in models if m in config.MODELS]
    ext = [m for m in models if m in config.EXTENSIONS and config.EXTENSIONS[m] in models]
    must = ["fig_convergence.png", "fig_random_configs.png", "hpo_summary.csv", "fig_gain.png",
            "fig_error_by_rul.png", "fig_cv_vs_test.png", "fig_pred_vs_true.png", "fig_sensor_importance.png"]
    must += [f"fig_rul_map_{m}.png" for m in main]
    if ext:
        must += ["fig_consistency.png", "fig_consistency_sweep.png", "fig_consistency_weight.png",
                 "fig_rul_map_consistency.png"]

    def sizes(m):                                        # random trials the importance can use
        sample = studies.random_trials(m, exp)
        return sum(len(t) for t in sample.values() if m in config.EXTENSIONS or len(t) >= 10)

    # Importance and landscape share one figure; it exists as soon as an importance can be computed
    # (its landscape row needs 30 random configurations of a model).
    by_size = [name for group, name in ((main, "fig_importance_landscape.png"),
                                        (ext, "fig_importance_landscape_consistency.png"))
               if any(sizes(m) >= 10 for m in group)]
    if by_size:
        by_size.append("importance.csv")
    return must, by_size


def check_figures(g: Gate, summary: dict, models, exp: dict) -> None:
    out = config.RESULTS_DIR / "figures"
    must, by_size = expected_figures(models, exp)
    absent = [name for name in must + by_size if not (out / name).exists()]
    g.check(not absent, f"its {len(must) + len(by_size)} figure and table files are in results/figures",
            "missing " + ", ".join(absent))
    source = tracking.read_json(out / "source.json") if (out / "source.json").exists() else {}
    g.check(source.get("mode") == summary["mode"] and source.get("manifest_hash") == summary["manifest_hash"],
            "the figures in results/figures were drawn from this evaluation",
            f"they were drawn from {source.get('mode') or 'nothing'}; run cmapss_hpo.figures"
            + (" --source rehearsal" if summary["mode"] == "rehearsal" else ""))
    eda = config.RESULTS_DIR / "eda" / "fig_eda_sensor_map.png"
    g.check(eda.exists(), "the sensor drift map of the training data exists", "run python -m cmapss_hpo.eda")


def gate_rehearsal(g: Gate, models, exp: dict) -> None:
    read = check_evaluation(g, config.RESULTS_DIR / "rehearsal", "rehearsal", models, strict=True)
    if read:
        check_figures(g, read[0], models, exp)


# ----------------------------------------------------------------------------- freeze
def gate_freeze(g: Gate, models, exp: dict) -> None:
    code, head = _git("rev-parse", "HEAD")
    if code != 0:
        g.fail("git is not available here or this folder is not the repository")
        return
    _, changes = _git("status", "--porcelain")
    g.check(not changes, "the working tree is clean (nothing modified, nothing untracked)",
            "; ".join(changes.splitlines()[:8]))
    for tag in ("freeze-1", "freeze-2"):
        code, commit = _git("rev-list", "-n", "1", tag)
        if not g.check(code == 0, f"the tag {tag} exists", "create it" if tag == "freeze-2" else "it is missing"):
            continue
        if tag == "freeze-1":
            g.check(_git("merge-base", "--is-ancestor", tag, "HEAD")[0] == 0, "freeze-1 is part of this history")
            g.check(_git("diff", "--quiet", tag, "HEAD", "--", "configs", "data/folds.json")[0] == 0,
                    "configs/ and data/folds.json are unchanged since freeze-1")
        else:
            g.check(commit == head, "freeze-2 marks the current commit",
                    f"it marks {commit[:7]}, the current commit is {head[:7]}")
    cfgs, problems = planned(models, exp)
    g.check(not problems, f"all studies and baselines of {', '.join(models)} are complete", "; ".join(problems))
    rehearsal = config.RESULTS_DIR / "rehearsal"
    covered = False
    if (rehearsal / "summary.json").exists() and (rehearsal / "LOCK.json").exists():
        lock = tracking.read_json(rehearsal / "LOCK.json")
        covered = lock.get("status") == "completed" and all(m in lock["manifest"]["models"] for m in models)
    g.check(covered, "a rehearsal of these models has run to its end", "run the rehearsal and its gate first")
    target = config.RESULTS_DIR / "test_eval"
    if target.exists():
        status = tracking.read_json(target / "LOCK.json").get("status") if (target / "LOCK.json").exists() else "?"
        g.fail(f"results/test_eval exists (status {status!r}): the test evaluation was already started. Do not "
               "start another one; a run that stopped for a technical reason continues with --resume")
    else:
        g.ok("no test evaluation has been started")
    seeds = exp["final_eval"]["refit_seeds"]
    g.note(f"next, and only once: {evaluation_command(models)}")
    g.note(f"it must announce {len(cfgs)} configurations x {len(seeds)} refit seeds "
           f"({len(cfgs) * len(seeds)} fits)")


# ----------------------------------------------------------------------------- final
def gate_final(g: Gate, models, exp: dict) -> None:
    read = check_evaluation(g, config.RESULTS_DIR / "test_eval", "official", models, strict=False)
    if not read:
        return
    summary, lock = read
    g.check(int(lock.get("superseded", 0)) == 0, "the test set was evaluated once (no forced second evaluation)",
            f"{lock.get('superseded')} earlier evaluation(s) were set aside")
    if len(lock["attempts"]) > 1:
        g.note(f"the evaluation was continued with --resume {len(lock['attempts']) - 1} time(s); "
               "the protocol allows this after a technical stop")
    code, frozen = _git("rev-list", "-n", "1", "freeze-2")
    commit = summary.get("git_commit")
    if code == 0 and commit:
        g.check(frozen.startswith(commit), "it ran on the commit tagged freeze-2",
                f"it ran on {commit}, freeze-2 marks {frozen[:7]}")
        g.check(summary.get("git_dirty") is False, "no tracked file differed from that commit during the run")
    else:
        g.fail("the commit of the evaluation cannot be compared with freeze-2 (git or the tag is missing)")
    check_figures(g, summary, models, exp)
    g.note(f"{summary['n_test_engines']} test engines, {summary['n_truth_above_cap']} of them above the cap of "
           f"{summary['rul_cap']:g} cycles (RMSE floor {summary['rmse_floor_from_output_cap']:.2f}), "
           f"{summary['n_trajectory_windows']} trajectory windows")
    tuned = {m: v["groups"]["tpe"]["mean"]["rmse"] for m, v in summary["models"].items()
             if m in config.MODELS and "tpe" in v["groups"]}
    if tuned:
        best = min(tuned, key=tuned.get)
        g.note(f"lowest tuned test RMSE: {best} ({tuned[best]:.2f}); its fleet map is fig_rul_map_{best}.png")


GATES = {"studies": gate_studies, "rehearsal": gate_rehearsal, "freeze": gate_freeze, "final": gate_final}


def main(argv=None) -> int:
    config.setup_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gate", choices=list(GATES))
    ap.add_argument("--models", nargs="+", choices=config.all_models(), default=config.all_models(),
                    help="default: the four models and the two consistency-loss networks")
    args = ap.parse_args(argv)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    g = Gate(args.gate)
    GATES[args.gate](g, list(args.models), config.experiment())
    return g.close()


if __name__ == "__main__":
    raise SystemExit(main())

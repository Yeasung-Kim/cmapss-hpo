"""Baseline CV: the pre-registered default configurations on the fixed engine-level folds.

    python -m cmapss_hpo.baseline --model all
    python -m cmapss_hpo.baseline --model rf xgb          # CPU-only models
    python -m cmapss_hpo.baseline --model cnn lstm --device cuda
"""
from __future__ import annotations

import argparse

from . import config, tracking
from .cv import run_cv
from .data import prepare


def run_baseline(model: str, data, exp: dict, args, wandb_mode: str) -> dict:
    params = config.baselines()[model]
    device = "cpu"
    if config.is_nn(model):
        from .nn import resolve_device
        device = resolve_device(args.device)
    ctx = (tracking.NullRun() if wandb_mode == "disabled" else
           tracking.init_run(wandb_mode, exp, job_type="baseline-cv", group="baselines",
                             name=f"{model}-default",
                             config={**params, "model": model, "config": "default",
                                     **tracking.protocol(exp)}))
    with ctx as run:
        res = run_cv(model, params, data, seed=exp["model_seed"], device=device, n_jobs=args.n_jobs,
                     nn_cfg=exp["nn_training"],
                     on_fold=lambda k, r, m, t: run.log({"fold": k, "fold_rmse": r, "fold_mae": m,
                                                         "fold_time_s": t}),
                     on_epoch=lambda e, tr, va: run.log({"epoch": e, "train_rmse": tr,
                                                         "val_rmse": va}))
        summary = res.summary()
        run.summary.update(summary)
    out = {"model": model, "config": "default", "params": params, "seed": exp["model_seed"],
           "study_fingerprint": tracking.study_fingerprint(exp), "device": str(device),
           **summary, **tracking.stamp()}
    tracking.write_json(config.RESULTS_DIR / f"baseline_cv_{model}.json", out)
    return out


def main(argv=None) -> None:
    config.setup_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", nargs="+", choices=[*config.MODELS, "all"], default=["all"])
    ap.add_argument("--wandb-mode", choices=tracking.WANDB_MODES, default=None,
                    help="default: $WANDB_MODE, else online")
    ap.add_argument("--device", default="auto", help="network device: auto, cpu, cuda, mps")
    ap.add_argument("--n-jobs", type=int, default=-1, help="CPU threads for RF/XGBoost")
    args = ap.parse_args(argv)

    exp = config.experiment()
    wandb_mode = tracking.resolve_wandb_mode(args.wandb_mode)
    data = prepare(exp)
    models = config.MODELS if "all" in args.model else tuple(args.model)
    for m in models:
        out = run_baseline(m, data, exp, args, wandb_mode)
        extra = f"  median best epoch {out['median_best_epoch']}" if "median_best_epoch" in out else ""
        print(f"[baseline] {m:5s} CV RMSE {out['cv_rmse']:.2f} ± {out['cv_rmse_std']:.2f}  "
              f"MAE {out['cv_mae']:.2f}  time {out['fit_time_s']:.0f}s{extra}", flush=True)


if __name__ == "__main__":
    main()

"""Engine-level cross-validation shared by the baselines and every Optuna trial."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from . import config
from .data import Prepared
from .metrics import mae, rmse
from .models import fit_tree


@dataclass
class CVResult:
    fold_rmse: list[float] = field(default_factory=list)
    fold_mae: list[float] = field(default_factory=list)
    fold_time_s: list[float] = field(default_factory=list)
    best_epochs: list[int] = field(default_factory=list)       # networks only
    diverged_folds: list[int] = field(default_factory=list)    # networks only
    oof: np.ndarray | None = None                               # out-of-fold predictions

    @property
    def cv_rmse(self) -> float:
        return float(np.mean(self.fold_rmse))

    def summary(self) -> dict:
        out = {"cv_rmse": self.cv_rmse, "cv_rmse_std": float(np.std(self.fold_rmse)),
               "cv_mae": float(np.mean(self.fold_mae)), "fit_time_s": float(np.sum(self.fold_time_s)),
               "fold_rmse": [float(x) for x in self.fold_rmse],
               "fold_mae": [float(x) for x in self.fold_mae]}
        if self.best_epochs:
            out["best_epochs"] = [int(e) for e in self.best_epochs]
            out["median_best_epoch"] = int(np.median(self.best_epochs))
            out["n_diverged_folds"] = len(self.diverged_folds)
        return out


def run_cv(model: str, params: dict, data: Prepared, *, seed: int = 0, device="cpu",
           n_jobs: int = -1, nn_cfg: dict | None = None, trial=None, on_fold=None,
           on_epoch=None) -> CVResult:
    """Score one configuration with the fixed engine-level folds.

    nn_cfg:   max_epochs, patience, grad_clip for the networks (experiment.yaml nn_training).
    trial:    an Optuna trial; when given, the running mean RMSE is reported after each fold
              and optuna.TrialPruned is raised if the pruner says so. A trial is never pruned
              after its last fold: its full score is already known.
    on_fold:  callback(k, rmse, mae, seconds) after each fold.
    on_epoch: callback(epoch, train_rmse, val_rmse) for a network's first fold."""
    kind = config.base_model(model)
    nn_cfg = nn_cfg or {}
    n_folds = len(data.folds)
    res = CVResult(oof=np.full(len(data.y), np.nan))
    for k in range(n_folds):
        tr, va = data.fold_indices(k)
        t0 = time.perf_counter()
        if kind in config.TREE_MODELS:
            fitted = fit_tree(kind, params, data.X_tab[tr], data.y[tr], seed, n_jobs)
            pred = fitted.predict(data.X_tab[va])
        elif kind in config.NN_MODELS:
            from .nn import predict_nn, train_nn       # torch is only needed for the networks
            scaler = data.scaler_for(tr)
            X_va = scaler.transform(data.X_seq[va])
            use_consistency = float(params.get("consistency_weight", 0.0)) > 0
            net, info = train_nn(kind, scaler.transform(data.X_seq[tr]), data.y[tr], params,
                                 cap=data.cap, X_va=X_va, y_va=data.y[va],
                                 max_epochs=int(nn_cfg.get("max_epochs", 100)),
                                 patience=int(nn_cfg.get("patience", 10)),
                                 grad_clip=float(nn_cfg.get("grad_clip", 5.0)),
                                 seed=seed, device=device,
                                 next_idx=data.next_positions(tr) if use_consistency else None,
                                 on_epoch=on_epoch if k == 0 else None)
            pred = predict_nn(net, X_va, data.cap)
            if not np.all(np.isfinite(pred)):
                # Diverged training: score the fold as a constant predictor at the training
                # mean, so the trial keeps a finite (poor) value and counts toward the budget.
                pred = np.full(len(va), float(np.mean(data.y[tr])))
                res.diverged_folds.append(k)
            res.best_epochs.append(max(1, int(info["best_epoch"])))
        else:
            raise ValueError(f"unknown model {model!r}")
        pred = np.clip(pred, 0.0, data.cap)
        res.oof[va] = pred
        res.fold_rmse.append(rmse(data.y[va], pred))
        res.fold_mae.append(mae(data.y[va], pred))
        res.fold_time_s.append(time.perf_counter() - t0)
        if on_fold is not None:
            on_fold(k, res.fold_rmse[-1], res.fold_mae[-1], res.fold_time_s[-1])
        if trial is not None:
            import optuna
            trial.report(float(np.mean(res.fold_rmse)), step=k)
            if k < n_folds - 1 and trial.should_prune():
                raise optuna.TrialPruned(f"pruned after fold {k}")
    return res

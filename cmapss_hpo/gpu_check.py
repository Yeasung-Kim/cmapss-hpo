"""Check the training device before launching network studies: environment snapshot,
run-to-run determinism and a time estimate. Uses training data only.

    python -m cmapss_hpo.gpu_check                 # the device --device auto would pick
    python -m cmapss_hpo.gpu_check --device cpu

Writes results/env/environment.json and results/env/pip_freeze.txt.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time

import numpy as np

from . import config, tracking
from .data import prepare


def main(argv=None) -> int:
    config.setup_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--epochs", type=int, default=5)
    args = ap.parse_args(argv)

    import torch
    from .nn import predict_nn, resolve_device, train_nn

    exp = config.experiment()
    device = resolve_device(args.device)
    info = tracking.stamp()
    info["device"] = str(device)
    info["torch_threads"] = torch.get_num_threads()
    env_dir = config.RESULTS_DIR / "env"
    env_dir.mkdir(parents=True, exist_ok=True)
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True).stdout
    (env_dir / "pip_freeze.txt").write_text(freeze, encoding="utf-8")
    print(f"[gpu_check] device {device} | gpu {info['hardware'].get('gpu')} | cpu threads {info['hardware']['cpu_count']} "
          f"| torch {info['versions']['torch']}", flush=True)

    data = prepare(exp)
    tr, va = data.fold_indices(0)
    scaler = data.scaler_for(tr)
    X_tr, X_va = scaler.transform(data.X_seq[tr]), scaler.transform(data.X_seq[va])
    base = config.baselines()
    checks = {}
    for label, kind, params, nxt in (
            ("cnn", "cnn", base["cnn"], None),
            ("lstm", "lstm", base["lstm"], None),
            ("cnn + consistency loss", "cnn", {**base["cnn"], "consistency_weight": 1.0}, data.next_positions(tr)),
            ("lstm + consistency loss", "lstm", {**base["lstm"], "consistency_weight": 1.0}, data.next_positions(tr))):
        runs, seconds = [], []
        for _ in range(2):
            t0 = time.perf_counter()
            net, tinfo = train_nn(kind, X_tr, data.y[tr], params, cap=data.cap, epochs=args.epochs,
                                  grad_clip=exp["nn_training"]["grad_clip"], seed=0, device=device, next_idx=nxt)
            seconds.append(time.perf_counter() - t0)
            runs.append(predict_nn(net, X_va, data.cap))
        diff = float(np.max(np.abs(runs[0] - runs[1])))
        per_epoch = min(seconds) / args.epochs
        checks[label] = {"max_abs_diff_cycles": diff, "identical": diff == 0.0, "seconds_per_epoch": per_epoch,
                         "finite": bool(np.all(np.isfinite(runs[0])))}
        print(f"[gpu_check] {label:24s} same seed twice: max difference {diff:.2e} cycles "
              f"({'identical' if diff == 0 else 'NOT identical'}), {per_epoch:.2f} s/epoch", flush=True)
    info["determinism"] = checks
    tracking.write_json(env_dir / "environment.json", info)

    n_trials, folds = int(exp["hpo"]["n_trials"]), int(exp["cv"]["n_folds"])
    for kind in ("cnn", "lstm"):
        # A trial trains about 20 epochs per fold at the default batch size; small batches take longer.
        est = checks[kind]["seconds_per_epoch"] * 20 * folds * n_trials / 60
        print(f"[gpu_check] rough time for one {kind} study ({n_trials} trials): {est:.0f} min "
              "(order of magnitude; small batch sizes take longer)")
    ok = all(c["finite"] for c in checks.values())
    if not all(c["identical"] for c in checks.values()):
        print("[gpu_check] Training is not bit-identical on this device. Studies remain valid, but report "
              "that network results are reproducible only up to this difference.")
    print(f"[gpu_check] wrote {env_dir}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

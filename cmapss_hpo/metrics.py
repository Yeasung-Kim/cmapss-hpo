"""Regression and prognostics metrics, bootstrap intervals and search statistics.

Sign convention: d = predicted RUL - true RUL, so d > 0 is a late (unsafe) prediction.
"""
from __future__ import annotations

import numpy as np


def _arr(*xs):
    return [np.asarray(x, dtype=float) for x in xs]


def rmse(y, p) -> float:
    y, p = _arr(y, p)
    return float(np.sqrt(np.mean((p - y) ** 2)))


def mae(y, p) -> float:
    y, p = _arr(y, p)
    return float(np.mean(np.abs(p - y)))


def r2(y, p) -> float:
    y, p = _arr(y, p)
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return float(1.0 - np.sum((y - p) ** 2) / ss_tot) if ss_tot > 0 else float("nan")


def nasa_score(y, p) -> float:
    """Saxena et al. (2008): sum of exp(-d/13)-1 for early (d<0) and exp(d/10)-1 for late."""
    y, p = _arr(y, p)
    d = p - y
    return float(np.sum(np.where(d < 0, np.expm1(-d / 13.0), np.expm1(d / 10.0))))


def late_share(y, p, threshold: float = 0.0) -> float:
    """Fraction of engines whose predicted RUL exceeds the truth by more than `threshold`."""
    y, p = _arr(y, p)
    return float(np.mean(p - y > threshold))


def all_metrics(y, p, late_threshold: float = 10.0) -> dict[str, float]:
    return {"rmse": rmse(y, p), "mae": mae(y, p), "nasa_score": nasa_score(y, p),
            "late_share": late_share(y, p), "late_over_share": late_share(y, p, late_threshold),
            "r2": r2(y, p)}


def rmse_rows(y, P) -> np.ndarray:
    """RMSE of every fit: P has shape (n_fits, n_engines)."""
    y = np.asarray(y, dtype=float)
    P = np.atleast_2d(np.asarray(P, dtype=float))
    if P.shape[1] != len(y):
        raise ValueError(f"expected (n_fits, {len(y)}) predictions, got {P.shape}")
    if not (np.isfinite(P).all() and np.isfinite(y).all()):
        raise ValueError("non-finite labels or predictions")
    return np.sqrt(np.mean((P - y) ** 2, axis=1))


def group_delta_bootstrap(y, P_a, P_b, n_boot: int = 2000, seed: int = 0) -> dict:
    """Delta = mean RMSE of the fits in A minus mean RMSE of the fits in B.

    A and B are (n_fits, n_engines) prediction matrices, e.g. A = the default configuration
    refit with 5 seeds and B = every tuned configuration refit with 5 seeds. The point
    estimate equals the difference of the mean RMSEs reported in Table 1. The interval
    resamples test engines (the same engines for every fit), so it expresses test-set
    sampling uncertainty conditional on the fits at hand. A positive delta means B is better."""
    y = np.asarray(y, dtype=float)
    rmse_rows(y, P_a), rmse_rows(y, P_b)                      # shape and finiteness checks
    ea = (np.atleast_2d(np.asarray(P_a, dtype=float)) - y) ** 2
    eb = (np.atleast_2d(np.asarray(P_b, dtype=float)) - y) ** 2

    def delta(idx):
        return float(np.sqrt(ea[:, idx].mean(axis=1)).mean() - np.sqrt(eb[:, idx].mean(axis=1)).mean())

    rng = np.random.default_rng(seed)
    n = len(y)
    draws = np.array([delta(rng.integers(0, n, n)) for _ in range(n_boot)])
    return {"delta": delta(np.arange(n)), "ci_low": float(np.percentile(draws, 2.5)),
            "ci_high": float(np.percentile(draws, 97.5))}


def ensemble_delta_bootstrap(y, P_a, P_b, n_boot: int = 2000, seed: int = 0) -> dict:
    """Same interval for the ensembles: RMSE of A's mean prediction minus RMSE of B's.
    Reported as a secondary result; it answers a different question than Table 1."""
    return group_delta_bootstrap(y, np.atleast_2d(P_a).mean(axis=0), np.atleast_2d(P_b).mean(axis=0),
                                 n_boot, seed)


def binned_errors(y, p, edges) -> list[dict]:
    """Error by true-RUL range: bins (edges[i], edges[i+1]]."""
    y, p = _arr(y, p)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (y > lo) & (y <= hi)
        label = f"{lo}-{hi}" if hi < 1000 else f">{lo}"
        if m.any():
            out.append({"bin": label, "n": int(m.sum()), "rmse": rmse(y[m], p[m]),
                        "mae": mae(y[m], p[m]), "late_share": late_share(y[m], p[m])})
        else:
            out.append({"bin": label, "n": 0, "rmse": np.nan, "mae": np.nan, "late_share": np.nan})
    return out


def mean_binned_errors(y, P, edges) -> list[dict]:
    """binned_errors averaged over the fits in P (n_fits, n_engines), matching Table 1."""
    per = [binned_errors(y, p, edges) for p in np.atleast_2d(P)]
    return [{"bin": b["bin"], "n": b["n"],
             **{k: float(np.mean([q[i][k] for q in per])) if b["n"] else float("nan")
                for k in ("rmse", "mae", "late_share")}}
            for i, b in enumerate(per[0])]


def step_changes(P, step_mask) -> np.ndarray:
    """Change of the predicted RUL between consecutive cycles of the same engine.
    P: (n_fits, M) predictions for windows in engine and cycle order; step_mask[i] is True
    when window i+1 is the same engine one cycle later. Returns (n_fits, n_steps)."""
    P = np.atleast_2d(np.asarray(P, dtype=float))
    mask = np.asarray(step_mask, dtype=bool)
    if P.shape[1] != len(mask) + 1:
        raise ValueError(f"expected {len(mask) + 1} predictions per fit, got {P.shape[1]}")
    return (P[:, 1:] - P[:, :-1])[:, mask]


def consistency(P, step_mask, threshold: float = 1.0) -> dict:
    """How far predicted RUL trajectories are from physically admissible ones.

    One cycle of operation removes at most one cycle of remaining life and never adds any,
    so the change d of the prediction over one cycle should lie in [-1, 0]. The violation of
    a step is max(d, 0) + max(-d - 1, 0) cycles. Per fit:
      rms_violation          root mean square violation over all steps (cycles per step); the
                             square root of what the consistency loss penalises
      large_violation_share  share of steps that violate by more than `threshold` cycles"""
    d = step_changes(P, step_mask)
    v = np.maximum(d, 0.0) + np.maximum(-d - 1.0, 0.0)
    return {"rms_violation": np.sqrt(np.mean(v ** 2, axis=1)),
            "large_violation_share": np.mean(v > threshold, axis=1), "n_steps": int(d.shape[1])}


def expected_best_of_n(values, n: int) -> float:
    """Expected minimum of n independent draws (with replacement) from `values`.
    Turns a pool of random-search trials into the exact random-search curve for any budget."""
    v = np.sort(np.asarray(values, dtype=float))
    N = len(v)
    i = np.arange(N)
    prob = ((N - i) / N) ** n - ((N - i - 1) / N) ** n       # P(minimum is the i-th smallest)
    return float(np.sum(v * prob))


def paired_wilcoxon(a, b) -> dict:
    """Two-sided Wilcoxon signed-rank test for paired 'lower is better' scores (a[i] with b[i]).
    Used for TPE vs random search: searches with the same seed share their first 10 trials."""
    a, b = _arr(a, b)
    if len(a) != len(b):
        raise ValueError("paired test needs equally many scores")
    d = a - b
    d[np.abs(d) < 1e-9] = 0.0         # the same configuration refit twice differs only by rounding
    out = {"n": len(d), "n_a_lower": int(np.sum(d < 0)), "n_ties": int(np.sum(d == 0)),
           "median_diff": float(np.median(d)) if len(d) else float("nan"), "p": float("nan")}
    if len(d) >= 2 and np.any(d != 0):
        from scipy.stats import wilcoxon
        out["p"] = float(wilcoxon(d, alternative="two-sided").pvalue)     # ties (d = 0) are dropped
    return out


def mann_whitney(a, b) -> dict:
    """Two-sided Mann-Whitney U test for 'lower is better' scores.
    prob_a_lower is the probability that a random score from a is below one from b."""
    a, b = _arr(a, b)
    if len(a) < 2 or len(b) < 2:
        return {"p": float("nan"), "prob_a_lower": float("nan"), "n_a": len(a), "n_b": len(b)}
    from scipy.stats import mannwhitneyu
    res = mannwhitneyu(a, b, alternative="two-sided")
    return {"p": float(res.pvalue), "prob_a_lower": float(1.0 - res.statistic / (len(a) * len(b))),
            "n_a": len(a), "n_b": len(b)}

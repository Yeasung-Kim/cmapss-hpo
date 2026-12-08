"""Report figures, built from the saved studies and evaluation outputs.

    python -m cmapss_hpo.figures                      # search figures (+ test figures once they exist)
    python -m cmapss_hpo.figures --source rehearsal   # test-style figures from the rehearsal run

Every figure is in journal format: 6.5 in wide (the text block of the report), no title, panels
labelled (a), (b), ... What a figure shows is said in its caption; cmapss_hpo.report writes the
captions and collects the figures of the report under their figure numbers.

Writes results/figures/ (each figure as .png at 300 dpi and .pdf):
  fig_convergence              best CV RMSE against the number of trials, TPE and random search
  fig_random_configs           how random configurations compare with the default
  fig_importance_landscape     hyperparameter importance from the random-search studies and, below,
                               the median CV RMSE over the two most important hyperparameters
  fig_gain                     test RMSE gain over the default, one dot per search
  fig_error_by_rul             test error by remaining life, default against tuned
  fig_cv_vs_test               does a better CV score mean a better test score?
  fig_pred_vs_true             predictions of the best model on the test engines
  fig_rul_map_<model>          target, prediction and error at every observed cycle of every test engine
  fig_sensor_importance        how much each model relies on each sensor (permutation importance)
  hpo_summary.csv, importance.csv
and, when the consistency-loss studies (extension E) exist:
  fig_consistency_sweep                    consistency and test RMSE of the tuned networks as the weight of
                                           the loss grows from 0 (no loss) to one decade above the search range
  fig_consistency                          predicted RUL over the observed life of test engines, and how the
                                           prediction changes from cycle to cycle, with and without the loss
  fig_rul_map_consistency                  fleet maps of one fit with and one without the loss
  fig_consistency_weight                   the weight of the loss in every trial against its CV RMSE
  fig_importance_landscape_consistency     importance and landscape with the weight as a hyperparameter
Figures drawn from a rehearsal carry a mark across the page, because they are not results.
"""
from __future__ import annotations

import argparse

import numpy as np
import optuna
import pandas as pd
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator
from optuna.trial import TrialState

from . import config, plotstyle, studies, tracking
from .metrics import late_share, mean_binned_errors, step_changes
from .plotstyle import (GRID, MODEL_LABELS, NEUTRAL, TEXT, TEXT_2, color, diverging_cmap, panel, plt,
                        sequential_cmap, tint)

W = plotstyle.WIDTH
# Files of earlier versions that this version replaces (removed so that no stale figure is left).
OBSOLETE = ("fig_importance", "fig_landscape", "fig_importance_consistency", "fig_landscape_consistency")
SMALL = 7.0                                # smallest text in a figure (points)
TICK_STEPS = [1, 2, 3, 5, 10]              # tick spacings of the small panels (no 2.5: it costs a decimal)


def row(n: int, height: float, **kw):
    """n panels side by side over the full width."""
    fig, axes = plt.subplots(1, n, figsize=(W, height), layout="constrained", squeeze=False, **kw)
    return fig, list(axes[0])


def legend_below(fig, handles, labels, ncols: int, **kw):
    """One legend for all panels, centred under them."""
    return fig.legend(handles, labels, loc="outside lower center", ncols=ncols,
                      handler_map={tuple: HandlerTuple(ndivide=None, pad=0.25)}, **kw)


def model_handles(models, **kw) -> tuple:
    """A legend handle for a series drawn in the colour of its panel: one mark per model colour."""
    return tuple(Line2D([], [], color=color(m), **kw) for m in models)


# ----------------------------------------------------------------------------- search figures
def fig_convergence(models, exp, out) -> None:
    data = {m: {s: studies.curves(m, s, exp) for s in exp["hpo"]["samplers"]} for m in models}
    models = [m for m in models if any(len(seeds) for _, seeds in data[m].values())]
    if not models:
        print("[figures] no complete studies yet")
        return
    n_trials, n_startup = int(exp["hpo"]["n_trials"]), int(exp["hpo"]["n_startup_trials"])
    fig, axes = row(len(models), 2.3)
    marked = False
    for i, (ax, m) in enumerate(zip(axes, models)):
        low, high = [], []
        for sampler in ("random", "tpe"):                       # TPE is drawn last, on top
            mat, seeds = data[m].get(sampler, (None, []))
            if not len(seeds):
                continue
            c = color(m) if sampler == "tpe" else NEUTRAL
            x, mean = np.arange(1, mat.shape[1] + 1), np.nanmean(mat, axis=0)
            sd = np.nanstd(mat, axis=0, ddof=1) if len(seeds) > 1 else np.zeros_like(mean)
            if len(seeds) > 1:
                ax.fill_between(x, mean - sd, mean + sd, color=c, alpha=0.22, linewidth=0, step="post")
            ax.step(x, mean, where="post", color=c, zorder=3 if sampler == "tpe" else 2)
            tail = slice(min(n_startup, len(mean) - 1), None)
            low.append(float(np.nanmin((mean - sd)[tail])))
            high.append(float(mean[np.isfinite(mean)][0]))
        d = studies.default_cv(m)
        if d is not None:
            ax.axhline(d, color=TEXT, linewidth=0.8, linestyle="--", zorder=1)
            high.append(d)
            low.append(d)
        if len(data[m]) > 1 and n_startup < n_trials:
            ax.axvline(n_startup + 0.5, color=TEXT_2, linewidth=0.7, linestyle=":", zorder=1)
            marked = True
        # The axis follows the mean curves and the default: the spread of the first trials may leave it.
        lo, hi = min(low), max(high)
        pad = 0.07 * max(hi - lo, 1e-6)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_xlim(0, n_trials + 1)
        if n_trials >= 30:
            ax.set_xticks(np.arange(0, n_trials + 1, 10))
        else:
            ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=TICK_STEPS))
        ax.set_xlabel("Finished trials")
        panel(ax, i, MODEL_LABELS[m])
    axes[0].set_ylabel("Best CV RMSE so far (cycles)")
    handles = [model_handles(models), Line2D([], [], color=NEUTRAL),
               Line2D([], [], color=TEXT, linewidth=0.8, linestyle="--")]
    labels = ["TPE", "Random search", "Default configuration"]
    if marked:
        handles.append(Line2D([], [], color=TEXT_2, linewidth=0.7, linestyle=":"))
        labels.append(f"End of the {n_startup} shared start-up trials")
    legend_below(fig, handles, labels, ncols=len(labels))
    plotstyle.save(fig, out / "fig_convergence")


def fig_random_configs(models, exp, out) -> None:
    pools = {m: studies.pooled_random(m, exp) for m in models}
    models = [m for m in models if len(pools[m])]
    if not models:
        return
    fig, axes = row(len(models), 2.1, sharey=True)
    for i, (ax, m) in enumerate(zip(axes, models)):
        v = np.sort(pools[m].cv_rmse.to_numpy())
        ax.step(np.concatenate([[v[0]], v]), np.arange(0, len(v) + 1) / len(v), where="post", color=color(m))
        d = studies.default_cv(m)
        hi = np.percentile(v, 95)                          # the worst 5% would flatten the curve
        if d is not None:
            hi = max(hi, d)
        pad = 0.06 * max(hi - v[0], 1e-6)
        ax.set_xlim(v[0] - pad, hi + pad)
        if d is not None:
            ax.axvline(d, color=TEXT, linewidth=0.8, linestyle="--")
            at = (d - (v[0] - pad)) / (hi - v[0] + 2 * pad)           # where the default sits across the panel
            ax.text(at - 0.05 if at > 0.55 else 0.95, 0.06, f"{100 * np.mean(v < d):.0f}% below\nthe default",
                    transform=ax.transAxes, ha="right", va="bottom", fontsize=SMALL, linespacing=1.15)
        ax.set_ylim(0, 1.02)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=3, steps=TICK_STEPS))
        ax.set_xlabel("CV RMSE (cycles)")
        panel(ax, i, MODEL_LABELS[m])
    axes[0].set_ylabel("Share of random configurations")
    plotstyle.save(fig, out / "fig_random_configs")


def _axis(spec: dict, values, n_bins: int):
    """One hyperparameter as a map axis: the coordinate of each value, the bin edges, the ticks
    and whether the axis is discrete. Categories sit at 0, 1, ...; numbers on a linear or log10 scale."""
    if spec["type"] == "categorical":
        choices = list(spec["choices"])
        u = np.array([choices.index(v) for v in values], dtype=float)
        return u, np.arange(len(choices) + 1) - 0.5, (np.arange(len(choices)), [str(c) for c in choices]), True
    log = bool(spec.get("log"))
    scale = (lambda v: np.log10(np.asarray(v, dtype=float))) if log else (lambda v: np.asarray(v, dtype=float))
    u = scale([spec["high"] if v is None else v for v in values])     # None (no limit) sits at the top
    if spec["type"] == "int" and not log and spec["high"] - spec["low"] < 10:
        ints = np.arange(spec["low"], spec["high"] + 1)
        return u, np.arange(spec["low"], spec["high"] + 2) - 0.5, (ints, [str(i) for i in ints]), True
    lo, hi = float(scale(spec["low"])), float(scale(spec["high"]))
    ticks = None
    if log:
        # Decades; on an axis shorter than 2.5 decades also the 3s (0.01, 0.03, 0.1, 0.3).
        steps = (1.0, 3.0) if hi - lo < 2.5 else (1.0,)
        marks = [m * 10.0 ** d for d in range(int(np.floor(lo)), int(np.ceil(hi)) + 1) for m in steps]
        marks = [v for v in marks if lo - 1e-9 <= np.log10(v) <= hi + 1e-9]
        ticks = (np.log10(marks), [f"{v:g}" for v in marks])
    return u, np.linspace(lo, hi, n_bins + 1), ticks, False


def _median_map(ux, uy, values, xedges, yedges, min_count: int = 1) -> np.ndarray:
    """Median of `values` in every cell of the grid (NaN where a cell holds fewer than
    `min_count` configurations)."""
    ix = np.clip(np.digitize(ux, xedges) - 1, 0, len(xedges) - 2)
    iy = np.clip(np.digitize(uy, yedges) - 1, 0, len(yedges) - 2)
    Z = np.full((len(yedges) - 1, len(xedges) - 1), np.nan)
    cells = pd.DataFrame({"iy": iy, "ix": ix, "v": values}).groupby(["iy", "ix"]).v.agg(["median", "size"])
    for (j, i), cell in cells[cells["size"] >= min_count].iterrows():
        Z[j, i] = cell["median"]
    return Z


def _landscapes(models, exp, importance: pd.DataFrame, min_count: int) -> dict:
    """For every model with at least 30 random configurations: their median CV RMSE over the two
    hyperparameters that matter most (PED-ANOVA). For the consistency-loss networks the horizontal
    axis is the weight of the loss. The grid is sized so that a cell holds about eight
    configurations on average."""
    spaces, found = config.search_spaces(), {}
    for m in models:
        pool = studies.pooled_random(m, exp)
        if len(pool) < 30:
            continue
        ranked = (importance[(importance.model == m) & (importance.method == "ped_anova")]
                  .sort_values("pooled", ascending=False).param.to_list())
        if m in config.EXTENSIONS:
            ranked = ["consistency_weight"] + [q for q in ranked if q != "consistency_weight"]
        if len(ranked) < 2:
            continue
        px, py = ranked[:2]
        n_bins = int(np.clip(np.sqrt(len(pool) / 8), 4, 8))
        x = _axis(spaces[m][px], pool[px].to_list(), n_bins)
        y = _axis(spaces[m][py], pool[py].to_list(), n_bins)
        Z = _median_map(x[0], y[0], pool.cv_rmse.to_numpy(), x[1], y[1], min_count)
        if np.isfinite(Z).any():
            found[m] = (px, py, x, y, Z, n_bins)
    return found


def _thin(ticks, limit: int = 6):
    """Every other tick of a discrete axis with many values."""
    return (ticks[0][::2], ticks[1][::2]) if ticks is not None and len(ticks[0]) > limit else ticks


def fig_importance_landscape(models, exp, out, name: str = "fig_importance_landscape",
                             min_count: int = 3) -> pd.DataFrame:
    """Top row: hyperparameter importance of each model (PED-ANOVA on its randomly drawn
    configurations; bar = all of them pooled, dots = each study alone). Bottom row: the median CV
    RMSE of those configurations over the two most important hyperparameters, with the default and
    the best configuration of every TPE search marked; cells with fewer than `min_count`
    configurations stay white. Returns the importance table (both methods) of these models."""
    tables = [t for m in models if len(t := studies.importance(m, exp))]
    if not tables:
        return pd.DataFrame()
    table = pd.concat(tables, ignore_index=True)
    shown = [m for m in models if ((table.model == m) & (table.method == "ped_anova")).any()]
    if not shown:
        return table
    maps = _landscapes(shown, exp, table, min_count)
    n = len(shown)
    fig = plt.figure(figsize=(W, 4.75 if maps else 2.2), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=(1.0, 1.32)) if maps else (fig, None)

    # ---- importance: the name of a hyperparameter stands above its bar, so the bars keep the full width
    ranked = {m: table[(table.model == m) & (table.method == "ped_anova")].sort_values("pooled", ascending=False)
              for m in shown}
    slots = max(len(t) for t in ranked.values())
    axes = top.subplots(1, n, squeeze=False)[0]
    studied = False
    for i, (ax, m) in enumerate(zip(axes, shown)):
        for r, (param, pooled, per) in enumerate(zip(ranked[m].param, ranked[m].pooled, ranked[m].per_study)):
            ax.annotate(param, xy=(0, r - 0.27), xytext=(2.5, 0), textcoords="offset points", ha="left",
                        va="center", fontsize=SMALL)
            ax.barh(r + 0.17, pooled, height=0.3, color=color(m), linewidth=0)
            v = [float(x) for x in str(per).split(";") if x and x != "nan"]
            if v:
                ax.scatter(v, np.full(len(v), r + 0.17), s=5.5, color=TEXT, edgecolor="white", linewidth=0.3,
                           zorder=3)
                studied = True
        ax.set_ylim(slots - 0.42, -0.62)
        ax.set_yticks([])
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
        ends = ax.get_xticklabels()                        # the end labels stay inside their panel
        ends[0].set_horizontalalignment("left")
        ends[-1].set_horizontalalignment("right")
        ax.set_xlabel("Importance")
        panel(ax, i, MODEL_LABELS[config.base_model(m)])
    handles, labels = [Patch(facecolor=NEUTRAL, linewidth=0)], ["All random trials"]
    if studied:
        handles.append(Line2D([], [], marker="o", markersize=3, color=TEXT, markeredgecolor="white",
                              markeredgewidth=0.3, linestyle="none"))
        labels.append("Each search alone")
    free = [slots - len(ranked[m]) for m in shown]
    if max(free) >= len(labels) + 0.4:                    # room under the bars of one panel
        axes[int(np.argmax(free))].legend(handles, labels, loc="lower right", fontsize=SMALL, handlelength=1.2)
    elif len(labels) > 1:
        legend_below(top, handles, labels, ncols=len(labels))

    # ---- landscape
    if maps:
        spaces, defaults = config.search_spaces(), config.baselines()
        rng = np.random.default_rng(0)
        cmap = sequential_cmap(reverse=True)                   # dark = low RMSE
        marks = {}
        for i, (ax, m) in enumerate(zip(bottom.subplots(1, n, squeeze=False)[0], shown)):
            if m not in maps:
                ax.set_visible(False)
                continue
            px, py, (_, xedges, xticks, xdisc), (_, yedges, yticks, ydisc), Z, n_bins = maps[m]
            sx, sy = spaces[m][px], spaces[m][py]
            low = float(np.nanmin(Z))
            mesh = ax.pcolormesh(xedges, yedges, np.ma.masked_invalid(Z), cmap=cmap, vmin=low,
                                 vmax=max(float(np.nanpercentile(Z, 90)), low + 1e-6), edgecolor="white",
                                 linewidth=0.4)
            base = defaults.get(config.base_model(m), {})
            if px in base and py in base:
                ax.scatter(_axis(sx, [base[px]], n_bins)[0], _axis(sy, [base[py]], n_bins)[0], marker="X", s=44,
                           color="white", edgecolor=TEXT, linewidth=0.8, zorder=5, clip_on=False)
                marks["Default configuration"] = Line2D([], [], marker="X", markersize=6.5, color="white",
                                                        markeredgecolor=TEXT, markeredgewidth=0.8, linestyle="none")
            best = []
            for k in exp["hpo"]["sampler_seeds"]:
                study = studies.load(config.study_name(m, "tpe", k, exp["subset"]))
                if study is not None and any(t.state == TrialState.COMPLETE for t in study.get_trials(deepcopy=False)):
                    best.append(study.best_trial.params)
            if best:
                bx = _axis(sx, [b[px] for b in best], n_bins)[0] + (rng.uniform(-0.2, 0.2, len(best)) if xdisc else 0)
                by = _axis(sy, [b[py] for b in best], n_bins)[0] + (rng.uniform(-0.2, 0.2, len(best)) if ydisc else 0)
                ax.scatter(bx, by, s=13, color="white", edgecolor=TEXT, linewidth=0.7, zorder=4, clip_on=False)
                marks["Best configuration of each TPE search"] = Line2D(
                    [], [], marker="o", markersize=3.8, color="white", markeredgecolor=TEXT, markeredgewidth=0.7,
                    linestyle="none")
            for setter, ticks in ((ax.set_xticks, _thin(xticks)), (ax.set_yticks, _thin(yticks))):
                if ticks is not None:
                    setter(*ticks)
            ax.set_xlim(xedges[0], xedges[-1])
            ax.set_ylim(yedges[0], yedges[-1])
            ax.set_xlabel(px)
            ax.set_ylabel(py)
            panel(ax, n + i, MODEL_LABELS[config.base_model(m)])
            bar = bottom.colorbar(mesh, ax=ax, location="bottom", pad=0.03, fraction=0.06, aspect=18, extend="max")
            bar.ax.xaxis.set_major_locator(MaxNLocator(nbins=3, steps=TICK_STEPS))
            bar.ax.tick_params(labelsize=SMALL, length=2)
            bar.outline.set_linewidth(0.5)
            bar.set_label("CV RMSE (cycles)", fontsize=SMALL + 0.5, labelpad=2)
        if marks:
            legend_below(bottom, list(marks.values()), list(marks), ncols=2)
    plotstyle.save(fig, out / name)
    return table


def fig_consistency_weight(exp, out) -> None:
    """Extension E: the weight of the consistency loss in every trial against its CV RMSE."""
    n_startup = int(exp["hpo"]["n_startup_trials"])
    found = {}
    for ext in config.EXTENSIONS:
        rows = []
        for k in exp["hpo"]["sampler_seeds"]:
            study = studies.load(config.study_name(ext, "tpe", k, exp["subset"]))
            done = [] if study is None else [t for t in studies.finished(study) if t.state == TrialState.COMPLETE]
            if not done:
                continue
            start = {t.number for t in studies.startup_trials(study, n_startup)}
            best = study.best_trial.number
            rows += [(t.params["consistency_weight"], t.value, t.number in start, t.number == best) for t in done]
        if rows:
            found[ext] = np.array(rows, dtype=float)
    if not found:
        return
    fig, axes = row(len(found), 2.75)
    lines = {}
    for i, (ax, (ext, r)) in enumerate(zip(axes, found.items())):
        base = config.EXTENSIONS[ext]
        lam, cv, start, best = r.T
        ax.scatter(lam[start == 1], cv[start == 1], s=10, facecolor="white", edgecolor=NEUTRAL, linewidth=0.7)
        ax.scatter(lam[start == 0], cv[start == 0], s=10, color=tint(color(base), 0.35), edgecolor="white",
                   linewidth=0.3)
        ax.scatter(lam[best == 1], cv[best == 1], s=26, color=color(base), edgecolor=TEXT, linewidth=0.7, zorder=4)
        d = studies.default_cv(ext)
        if d is not None:
            ax.axhline(d, color=TEXT, linewidth=0.8, linestyle="--")
            lines["Default network, no loss"] = Line2D([], [], color=TEXT, linewidth=0.8, linestyle="--")
        mat, seeds = studies.curves(base, "tpe", exp)
        if len(seeds):
            ax.axhline(float(mat[:, -1].mean()), color=TEXT_2, linewidth=0.8, linestyle=":")
            lines["Tuned network, no loss (mean)"] = Line2D([], [], color=TEXT_2, linewidth=0.8, linestyle=":")
        lo, hi = float(cv.min()), float(np.percentile(cv, 90))       # the worst 10% would flatten the plot
        hi = max(hi, d if d is not None else hi)
        pad = 0.06 * max(hi - lo, 1e-6)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        ax.set_xlabel("Weight of the consistency loss, λ")
        panel(ax, i, MODEL_LABELS[base])
    axes[0].set_ylabel("CV RMSE (cycles)")
    bases = [config.EXTENSIONS[e] for e in found]
    handles = [Line2D([], [], marker="o", markersize=3.2, markerfacecolor="white", markeredgecolor=NEUTRAL,
                      markeredgewidth=0.7, linestyle="none"),
               tuple(Line2D([], [], marker="o", markersize=3.4, color=tint(color(b), 0.35), markeredgecolor="white",
                            markeredgewidth=0.3, linestyle="none") for b in bases),
               tuple(Line2D([], [], marker="o", markersize=5, color=color(b), markeredgecolor=TEXT,
                            markeredgewidth=0.7, linestyle="none") for b in bases), *lines.values()]
    labels = ["Random start-up trial", "Trial proposed by TPE", "Best trial of a search", *lines]
    legend_below(fig, handles, labels, ncols=3)
    plotstyle.save(fig, out / "fig_consistency_weight")


# ----------------------------------------------------------------------------- test figures
def fig_gain(summary: dict, out) -> None:
    models = [m for m in summary["models"] if m in config.MODELS]
    fig, ax = plt.subplots(figsize=(W, 2.6), layout="constrained")
    ticks, labels = [], []
    for i, m in enumerate(models):
        for j, g in enumerate(("tpe", "random")):
            cmp = summary["models"][m]["comparisons"].get(f"default_vs_{g}")
            if cmp is None:
                continue
            x = i + (j - 0.5) * 0.44
            c = color(m) if g == "tpe" else NEUTRAL
            d = np.asarray(cmp["per_config_delta"])
            jitter = np.linspace(-0.07, 0.07, len(d)) if len(d) > 1 else np.zeros(1)
            ax.scatter(x + jitter - 0.035, d, s=11, color=c, edgecolor="white", linewidth=0.4, zorder=3)
            ax.errorbar(x + 0.115, cmp["delta"], yerr=[[cmp["delta"] - cmp["ci_low"]], [cmp["ci_high"] - cmp["delta"]]],
                        fmt="D", color=TEXT, markersize=3.2, elinewidth=0.9, capsize=2.2, capthick=0.9, zorder=4)
            ax.text(x, 0.955, f"{cmp['n_improved']}/{cmp['n']}", transform=ax.get_xaxis_transform(), ha="center",
                    va="top", fontsize=SMALL, color=TEXT_2)
            ticks.append(x)
            labels.append("TPE" if g == "tpe" else "Random")
        ax.text(i, -0.135, MODEL_LABELS[m], transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8)
    ax.axhline(0, color=TEXT, linewidth=0.6)
    ax.set_xticks(ticks, labels)
    ax.set_xlim(-0.55, len(models) - 0.45)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.14 * (hi - lo))                 # a line for the counts of improved searches
    ax.set_ylabel("Reduction of the test RMSE\nrelative to the default (cycles)")
    handles = [(*model_handles(models, marker="o", markersize=3.3, markeredgecolor="white", markeredgewidth=0.4,
                               linestyle="none"),
                Line2D([], [], marker="o", markersize=3.3, color=NEUTRAL, markeredgecolor="white",
                       markeredgewidth=0.4, linestyle="none")),
               ax.errorbar([], [], yerr=[], fmt="D", color=TEXT, markersize=3.2, elinewidth=0.9, capsize=2.2,
                           capthick=0.9)]
    ax.legend(handles, ["One search", "Mean and 95% confidence interval"], loc="upper right",
              bbox_to_anchor=(1.0, 0.9), handler_map={tuple: HandlerTuple(ndivide=None, pad=0.25)},
              handlelength=3.0)
    plotstyle.save(fig, out / "fig_gain")


def fig_error_by_rul(pred: pd.DataFrame, bins, out) -> None:
    models = [m for m in config.MODELS if m in set(pred.model)]
    fig, axes = row(len(models), 2.3, sharey=True)
    top = 0.0
    for i, (ax, m) in enumerate(zip(axes, models)):
        late, labels = {}, []
        for j, g in enumerate(("default", "tpe")):
            q = pred[(pred.model == m) & (pred.group == g)]
            if not len(q):
                continue
            P = q.pivot_table(index=["cfg_id", "refit_seed"], columns="unit", values="pred").to_numpy()
            y = q.drop_duplicates("unit").sort_values("unit").rul_true.to_numpy()
            b = mean_binned_errors(y, P, bins)
            xs = np.arange(len(b)) + (j - 0.5) * 0.38
            ax.bar(xs, [r["rmse"] for r in b], width=0.38, edgecolor="white", linewidth=0.6,
                   color=tint(color(m)) if g == "default" else color(m))
            late[g] = float(np.mean([late_share(y, p) for p in P]))
            labels = [f"{r['bin'].replace('-', '–')}\n(n = {r['n']})" for r in b]
            top = max(top, np.nanmax([r["rmse"] for r in b]))
        ax.set_xticks(np.arange(len(labels)), labels)
        ax.tick_params(axis="x", length=0)
        if len(late) == 2:
            ax.text(0.05, 0.955, f"Late: {100 * late['default']:.0f}% → {100 * late['tpe']:.0f}%",
                    transform=ax.transAxes, ha="left", va="top", fontsize=SMALL)
        ax.set_xlabel("True RUL (cycles)")
        panel(ax, i, MODEL_LABELS[m])
    axes[0].set_ylim(0, 1.2 * top)                         # headroom for the line of text
    axes[0].set_ylabel("Test RMSE (cycles)")
    handles = [tuple(Patch(facecolor=tint(color(m)), linewidth=0) for m in models),
               tuple(Patch(facecolor=color(m), linewidth=0) for m in models)]
    legend_below(fig, handles, ["Default", "Tuned (TPE)"], ncols=2, handlelength=3.4)
    plotstyle.save(fig, out / "fig_error_by_rul")


def fig_cv_vs_test(searches: pd.DataFrame, summary: dict, out) -> None:
    """Mean test RMSE of every tuned configuration against its CV RMSE. The axes follow the tuned
    configurations; a default that lies outside them is named with an arrow toward it."""
    models = [m for m in config.MODELS if m in set(searches.model)]
    fig, axes = row(len(models), 2.3)
    for i, (ax, m) in enumerate(zip(axes, models)):
        q = searches[searches.model == m]
        tuned, default = q[q.group != "default"], q[q.group == "default"]
        for g, kw in (("random", {"facecolor": "white", "edgecolor": NEUTRAL, "linewidth": 0.8}),
                      ("tpe", {"facecolor": color(m), "edgecolor": "white", "linewidth": 0.4})):
            s = q[q.group == g]
            ax.scatter(s.cv_rmse, s.test_rmse_mean, s=15, zorder=3, **kw)
        frame = tuned if len(tuned) else q
        (x0, x1), (y0, y1) = [(float(frame[k].min()), float(frame[k].max())) for k in ("cv_rmse", "test_rmse_mean")]
        inside = len(default) and x0 <= float(default.cv_rmse.iloc[0]) <= x1
        if inside:                                          # a default among the tuned configurations is drawn
            ax.scatter(default.cv_rmse, default.test_rmse_mean, s=17, marker="D", color=TEXT, edgecolor="white",
                       linewidth=0.4, zorder=4)
            y0, y1 = min(y0, float(default.test_rmse_mean.iloc[0])), max(y1, float(default.test_rmse_mean.iloc[0]))
        px, py = 0.09 * max(x1 - x0, 1e-6), 0.09 * max(y1 - y0, 1e-6)
        ax.set_xlim(x0 - px, x1 + px)
        ax.set_ylim(y0 - py, y1 + py + 0.17 * (y1 - y0 + 2 * py))      # a line above the points for the notes
        rho = summary["models"][m].get("cv_test_spearman")
        if rho:
            ax.text(0.05, 0.955, f"ρ = {rho['rho']:.2f}", transform=ax.transAxes, ha="left", va="top", fontsize=SMALL)
        if len(default) and not inside:
            right = float(default.cv_rmse.iloc[0]) > x1
            ax.annotate("Default", xy=(0.97 if right else 0.03, 0.93), xycoords="axes fraction",
                        xytext=(0.78 if right else 0.22, 0.93), textcoords="axes fraction",
                        ha="right" if right else "left", va="center", fontsize=SMALL,
                        arrowprops={"arrowstyle": "-|>", "color": TEXT, "linewidth": 0.7, "mutation_scale": 6,
                                    "shrinkA": 1.5, "shrinkB": 0})
        ax.xaxis.set_major_locator(MaxNLocator(nbins=3, steps=TICK_STEPS))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=TICK_STEPS))
        ax.set_xlabel("CV RMSE (cycles)")
        panel(ax, i, MODEL_LABELS[m])
    axes[0].set_ylabel("Test RMSE (cycles)")
    handles = [model_handles(models, marker="o", markersize=3.8, markeredgecolor="white", markeredgewidth=0.4,
                             linestyle="none"),
               Line2D([], [], marker="o", markersize=3.6, markerfacecolor="white", markeredgecolor=NEUTRAL,
                      markeredgewidth=0.8, linestyle="none")]
    legend_below(fig, handles, ["Best configuration of a TPE search", "Best configuration of a random search"],
                 ncols=2, handlelength=3.0)
    plotstyle.save(fig, out / "fig_cv_vs_test")


def best_tuned_model(summary: dict) -> str | None:
    """The model whose tuned (TPE) configurations have the lowest mean test RMSE."""
    tuned = {m: v["groups"]["tpe"]["mean"]["rmse"] for m, v in summary["models"].items()
             if m in config.MODELS and "tpe" in v["groups"]}
    return min(tuned, key=tuned.get) if tuned else None


def fig_pred_vs_true(pred: pd.DataFrame, summary: dict, out) -> None:
    best = best_tuned_model(summary)
    if best is None:
        return
    q = pred[pred.model == best]
    avg = q.groupby(["group", "unit"], as_index=False).agg(pred=("pred", "mean"), rul_true=("rul_true", "first"))
    order = avg[avg.group == "tpe"].sort_values("rul_true").unit.to_list()
    x = np.arange(1, len(order) + 1)
    fig, ax = plt.subplots(figsize=(W, 2.6), layout="constrained")
    truth = avg[avg.group == "tpe"].set_index("unit").loc[order, "rul_true"]
    ax.plot(x, truth, color=TEXT, linewidth=1.0, label="True RUL", zorder=2)
    for g, c, label in (("default", tint(color(best)), "Default"), ("tpe", color(best), "Tuned (TPE), mean of all fits")):
        s = avg[avg.group == g].set_index("unit").loc[order]
        ax.scatter(x, s.pred, s=9, color=c, edgecolor="white", linewidth=0.3, zorder=3, label=label)
    ax.set_xlabel("Test engines, sorted by true RUL")
    ax.set_xlim(0, len(order) + 1)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylabel("RUL at the last observed cycle (cycles)")
    ax.legend(loc="upper left", title=MODEL_LABELS[best], title_fontsize=8, alignment="left")
    plotstyle.save(fig, out / "fig_pred_vs_true")


def _extension_pairs(summary: dict) -> list[tuple[str, str]]:
    return [(base, ext) for ext, base in config.EXTENSIONS.items()
            if "base_vs_consistency" in summary["models"].get(ext, {}).get("comparisons", {})]


def fig_consistency(src, summary: dict, out) -> None:
    """Extension E. Left: predicted RUL at every observed cycle of three test engines, for one
    fit of the tuned network and one fit of the tuned network with the consistency loss (first
    search seed, first refit seed). Right: how the prediction changes from one cycle to the
    next, over all steps of all test engines and all fits of each group."""
    pairs = _extension_pairs(summary)
    index_path = src / "trajectory_index.csv"
    if not pairs or not index_path.exists():
        return
    idx = pd.read_csv(index_path)
    units, cycles, truth = idx.unit.to_numpy(), idx.cycle.to_numpy(), idx.rul_true.to_numpy(dtype=float)
    mask = (units[1:] == units[:-1]) & (cycles[1:] == cycles[:-1] + 1)
    cap = float(summary["rul_cap"])
    hpo_seeds, refit_seeds = summary["hpo_seeds"], summary["refit_seeds"]
    # The engines observed closest to failure: their trajectories show the degradation phase.
    shown = idx.groupby("unit").tail(1).sort_values(["rul_true", "unit"]).unit.to_list()[:3]

    def load(model, hpo_seed, refit_seed):
        return np.load(src / "fits" / f"{model}__tpe-s{hpo_seed}__r{refit_seed}.npz")["traj"].astype(float)

    fig, axes = plt.subplots(len(pairs), 4, figsize=(W, 1.85 * len(pairs) + 0.5), layout="constrained",
                             squeeze=False)
    k = 0
    for r, (line, (base, ext)) in enumerate(zip(axes, pairs)):
        styles = ((base, NEUTRAL, 1.0), (ext, color(base), 1.2))
        for ax, u in zip(line[:3], shown):
            m = units == u
            ax.plot(cycles[m], np.minimum(truth[m], cap), color=TEXT, linewidth=0.8)
            for model, c, lw in styles:
                ax.plot(cycles[m], load(model, hpo_seeds[0], refit_seeds[0])[m], color=c, linewidth=lw)
            ax.set_ylim(-4, cap * 1.08)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
            panel(ax, k, f"Engine {u}")
            k += 1
            if r == len(pairs) - 1:
                ax.set_xlabel("Cycle")
        for ax in line[1:3]:
            ax.set_yticklabels([])
        line[0].set_ylabel(f"{MODEL_LABELS[base]}\nRUL (cycles)")
        ax = line[3]
        ax.axvspan(-1, 0, color=GRID, zorder=0)
        q = np.linspace(0, 1, 2001)
        for model, c, lw in styles:
            d = np.concatenate([step_changes(load(model, s, f), mask)[0] for s in hpo_seeds for f in refit_seeds])
            ax.plot(np.quantile(d, q), q, color=c, linewidth=lw)
        ax.set_xlim(-4, 3)
        ax.set_ylim(0, 1.02)
        ax.set_ylabel("Share of steps")
        panel(ax, k, "All steps, all fits")
        k += 1
        if r == len(pairs) - 1:
            ax.set_xlabel("Step change (cycles)")
    bases = [base for base, _ in pairs]
    handles = [Line2D([], [], color=TEXT, linewidth=0.8), Line2D([], [], color=NEUTRAL, linewidth=1.0),
               model_handles(bases, linewidth=1.2), Patch(facecolor=GRID, linewidth=0)]
    legend_below(fig, handles, ["True RUL (capped)", "Tuned", "Tuned with the consistency loss",
                                "Admissible change (−1 to 0)"], ncols=4)
    plotstyle.save(fig, out / "fig_consistency")


def _break_mark(ax, x: float) -> None:
    """Two slanted strokes on the horizontal axis: the scale is interrupted at x."""
    for shift in (0.93, 1.07):
        ax.plot([x * shift * 0.95, x * shift * 1.05], [-0.022, 0.022], transform=ax.get_xaxis_transform(),
                color=TEXT, linewidth=0.6, clip_on=False, zorder=10, solid_capstyle="butt")


def fig_consistency_sweep(src, summary: dict, out) -> None:
    """Extension E: the tuned networks refit with fixed weights of the consistency loss. Each
    point is the mean over the tuned configurations (bars: std across them); weight 0 is the
    tuned network without the loss. The diamond is what the searches that tune the weight reached."""
    path = src / "sweep.csv"
    if not path.exists():
        return
    sweep = pd.read_csv(path)
    bases = list(dict.fromkeys(sweep.model))
    panels = (("rms_violation", "RMS violation (cycles per step)"), ("rmse", "Test RMSE (cycles)"))
    markers = dict(zip(bases, ("o", "s", "^", "v")))
    fig, axes = row(len(panels), 2.65)
    weights = np.sort(sweep.weight[sweep.weight > 0].unique())
    x_none = weights.min() / 10                             # where "no loss" sits on the log axis
    # The networks are drawn a little apart, so that their error bars do not hide each other.
    dodge = dict(zip(bases, np.exp(np.linspace(-1, 1, len(bases)) * (0.09 if len(bases) > 1 else 0.0))))
    tuned_shown = False
    for i, (ax, (key, ylabel)) in enumerate(zip(axes, panels)):
        for j, base in enumerate(bases):
            t = sweep[sweep.model == base].sort_values("weight")
            w, c, mk = t.weight.to_numpy(), color(base), markers[base]
            on = w > 0
            mean, std = t[f"{key}_mean"].to_numpy(), t[f"{key}_std"].to_numpy()
            style = {"color": c, "marker": mk, "markersize": 3.6, "capsize": 1.8, "elinewidth": 0.8, "capthick": 0.8}
            ax.errorbar([x_none * dodge[base]], mean[~on], yerr=std[~on], linestyle="none", markerfacecolor="white",
                        markeredgewidth=0.9, **style)
            ax.errorbar(w[on] * dodge[base], mean[on], yerr=std[on], linewidth=1.2, **style)
            ext = next(e for e, b in config.EXTENSIONS.items() if b == base)
            chosen = summary["models"].get(ext, {}).get("tuned_weights", [])
            searched = summary["models"].get(ext, {}).get("groups", {}).get("tpe")
            if searched and chosen:
                ax.scatter([np.median(chosen)], [searched["mean"][key]], marker="D", s=24, color=c, edgecolor=TEXT,
                           linewidth=0.7, zorder=5)
                ax.plot(chosen, np.full(len(chosen), 0.03 + 0.05 * j), "|", color=c, markersize=5,
                        markeredgewidth=0.9, transform=ax.get_xaxis_transform())
                tuned_shown = True
        ax.set_xscale("log")
        ax.set_xticks([x_none, *weights], ["0", *[f"{v:g}" for v in weights]])
        ax.minorticks_off()
        ax.set_xlim(x_none / 2.2, weights.max() * 2.2)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo - 0.1 * (hi - lo), hi)              # room for the chosen weights above the axis
        _break_mark(ax, float(np.sqrt(x_none * weights.min())))
        ax.set_xlabel("Weight of the consistency loss, λ")
        ax.set_ylabel(ylabel)
        panel(ax, i)
    handles = [Line2D([], [], color=color(b), marker=markers[b], markersize=3.6, linewidth=1.2) for b in bases]
    labels = [f"{MODEL_LABELS[b]}, fixed weight" for b in bases]
    handles.append(tuple(Line2D([], [], color=color(b), marker=markers[b], markersize=3.6, markerfacecolor="white",
                                markeredgewidth=0.9, linestyle="none") for b in bases))
    labels.append("No consistency loss (λ = 0)")
    if tuned_shown:
        handles.append(tuple(Line2D([], [], color=color(b), marker="D", markersize=4.4, markeredgecolor=TEXT,
                                    markeredgewidth=0.7, linestyle="none") for b in bases))
        labels.append("Weight tuned by the search (at the median weight)")
        handles.append(tuple(Line2D([], [], color=color(b), marker="|", markersize=5, markeredgewidth=0.9,
                                    linestyle="none") for b in bases))
        labels.append("Weights chosen by the searches")
    legend_below(fig, handles, labels, ncols=3, handlelength=2.4)
    plotstyle.save(fig, out / "fig_consistency_sweep")


# ----------------------------------------------------------------------------- maps
def _fleet_grid(index: pd.DataFrame, x_max: int):
    """Where every trajectory window sits on a fleet map: one row per test engine (sorted by the
    remaining life at its last observed cycle, longest at the top) and one column per cycle of
    true RUL, from x_max on the left down to 0 on the right."""
    units, truth = index.unit.to_numpy(), index.rul_true.to_numpy(dtype=float)
    last = index.groupby("unit", sort=False).tail(1).sort_values(["rul_true", "unit"], ascending=[False, True])
    row_of = {u: r for r, u in enumerate(last.unit)}
    rows = np.array([row_of[u] for u in units])
    cols = np.rint(x_max - truth).astype(int)
    return rows, cols, truth <= x_max, len(row_of)


def _fleet_map(values, grid, x_max: int) -> np.ndarray:
    rows, cols, keep, n_rows = grid
    M = np.full((n_rows, x_max + 1), np.nan)
    M[rows[keep], cols[keep]] = np.asarray(values, dtype=float)[keep]
    return np.ma.masked_invalid(M)


def _mean_trajectory(src, searches: pd.DataFrame, model: str, group: str, refit_seeds) -> np.ndarray | None:
    """Mean predicted RUL at every trajectory window over all fits of one group."""
    ids = searches[(searches.model == model) & (searches.group == group)].cfg_id.to_list()
    fits = [np.load(src / "fits" / f"{model}__{cid}__r{r}.npz")["traj"].astype(float) for cid in ids for r in refit_seeds]
    return np.mean(fits, axis=0) if fits else None


def _draw_fleet(ax, M, x_max, cap, index: int, name: str, **kw):
    im = ax.imshow(M, aspect="auto", interpolation="nearest", extent=(x_max + 0.5, -0.5, M.shape[0], 0), **kw)
    ax.axvline(cap, color=TEXT, linewidth=0.6, linestyle="--")
    ax.set_xticks(np.arange(0, x_max, 50))             # no label at the left end: it would meet the panel beside it
    ax.set_yticks([])
    panel(ax, index, name)
    return im


def _error_limit(maps) -> float:
    """Symmetric colour limit for error maps: the 98th percentile of |error|, rounded up to 5 cycles."""
    values = np.concatenate([np.abs(np.ma.compressed(m)) for m in maps])
    return float(max(10.0, 5.0 * np.ceil(np.percentile(values, 98) / 5.0))) if len(values) else 10.0


def _map_bar(fig, im, axes, label: str, **kw):
    bar = fig.colorbar(im, ax=axes, location="bottom", pad=0.02, **kw)
    bar.set_label(label, fontsize=8)
    bar.ax.tick_params(labelsize=SMALL, length=2)
    bar.outline.set_linewidth(0.5)
    return bar


def fig_rul_map(src, summary: dict, searches: pd.DataFrame, out, models) -> None:
    """Fleet maps, one file per model: the target, the predicted RUL of the default and of the
    tuned (TPE) configurations, and their errors, at every observed cycle of every test engine.
    Predictions are means over all fits of a group, so the error maps show systematic error."""
    index_path = src / "trajectory_index.csv"
    if not index_path.exists():
        return
    index = pd.read_csv(index_path)
    cap = float(summary["rul_cap"])
    x_max = int(cap) + 25
    grid = _fleet_grid(index, x_max)
    target = np.minimum(index.rul_true.to_numpy(dtype=float), cap)
    rul_kw = {"cmap": sequential_cmap(reverse=True), "vmin": 0, "vmax": cap}       # dark = close to failure
    for m in models:
        default = _mean_trajectory(src, searches, m, "default", summary["refit_seeds"])
        tuned = _mean_trajectory(src, searches, m, "tpe", summary["refit_seeds"])
        if default is None or tuned is None:
            continue
        errors = [_fleet_map(default - target, grid, x_max), _fleet_map(tuned - target, grid, x_max)]
        limit = _error_limit(errors)
        err_kw = {"cmap": diverging_cmap(), "vmin": -limit, "vmax": limit}
        fig, axes = plt.subplots(1, 5, figsize=(W, 2.75), sharey=True, layout="constrained")
        im = _draw_fleet(axes[0], _fleet_map(target, grid, x_max), x_max, cap, 0, "Target", **rul_kw)
        _draw_fleet(axes[1], _fleet_map(default, grid, x_max), x_max, cap, 1, "Default", **rul_kw)
        _draw_fleet(axes[2], _fleet_map(tuned, grid, x_max), x_max, cap, 2, "Tuned", **rul_kw)
        _draw_fleet(axes[3], errors[0], x_max, cap, 3, "Error, default", **err_kw)
        ie = _draw_fleet(axes[4], errors[1], x_max, cap, 4, "Error, tuned", **err_kw)
        for ax in axes:
            ax.set_xlabel("True RUL (cycles)")
        axes[0].set_ylabel(f"Test engines (n = {grid[3]})")
        _map_bar(fig, im, axes[:3], "RUL (cycles)", shrink=0.62, aspect=42)
        _map_bar(fig, ie, axes[3:], "Predicted − target (cycles)", shrink=0.9, aspect=40, extend="both")
        plotstyle.save(fig, out / f"fig_rul_map_{m}")


def fig_rul_map_consistency(src, summary: dict, out) -> None:
    """Extension E as fleet maps: one fit of the tuned network and one fit of the tuned network
    with the consistency loss (first search seed, first refit seed), predictions and errors.
    Single fits are shown because averaging over fits would hide the cycle-to-cycle jitter."""
    pairs = _extension_pairs(summary)
    index_path = src / "trajectory_index.csv"
    if not pairs or not index_path.exists():
        return
    index = pd.read_csv(index_path)
    cap = float(summary["rul_cap"])
    x_max = int(cap) + 25
    grid = _fleet_grid(index, x_max)
    target = np.minimum(index.rul_true.to_numpy(dtype=float), cap)
    k0, r0 = summary["hpo_seeds"][0], summary["refit_seeds"][0]
    rul_kw = {"cmap": sequential_cmap(reverse=True), "vmin": 0, "vmax": cap}
    loaded = {m: np.load(src / "fits" / f"{m}__tpe-s{k0}__r{r0}.npz")["traj"].astype(float)
              for pair in pairs for m in pair}
    limit = _error_limit([_fleet_map(p - target, grid, x_max) for p in loaded.values()])
    err_kw = {"cmap": diverging_cmap(), "vmin": -limit, "vmax": limit}
    fig, axes = plt.subplots(len(pairs), 4, figsize=(W, 1.75 * len(pairs) + 0.85), sharey=True, squeeze=False,
                             layout="constrained")
    for r, (line, (base, ext)) in enumerate(zip(axes, pairs)):
        im = _draw_fleet(line[0], _fleet_map(loaded[base], grid, x_max), x_max, cap, 4 * r, "Tuned", **rul_kw)
        _draw_fleet(line[1], _fleet_map(loaded[ext], grid, x_max), x_max, cap, 4 * r + 1, "Tuned with loss", **rul_kw)
        ie = _draw_fleet(line[2], _fleet_map(loaded[base] - target, grid, x_max), x_max, cap, 4 * r + 2,
                         "Error, tuned", **err_kw)
        _draw_fleet(line[3], _fleet_map(loaded[ext] - target, grid, x_max), x_max, cap, 4 * r + 3,
                    "Error, with loss", **err_kw)
        line[0].set_ylabel(f"{MODEL_LABELS[base]}\nTest engines (n = {grid[3]})")
        if r == len(pairs) - 1:
            for ax in line:
                ax.set_xlabel("True RUL (cycles)")
        else:
            for ax in line:
                ax.set_xticklabels([])
    _map_bar(fig, im, axes[:, :2], "RUL (cycles)", shrink=0.8, aspect=40)
    _map_bar(fig, ie, axes[:, 2:], "Predicted − target (cycles)", shrink=0.8, aspect=40, extend="both")
    plotstyle.save(fig, out / "fig_rul_map_consistency")


def fig_sensor_importance(src, summary: dict, out) -> None:
    """Which sensors each model relies on: the increase of the RMSE over all observed cycles of
    the test engines when one sensor is shuffled, for the default and the tuned configurations."""
    path = src / "sensor_importance.csv"
    if not path.exists():
        return
    table = pd.read_csv(path)
    sensors = list(dict.fromkeys(table.sensor))
    rows, labels, breaks = [], [], []
    for m in [m for m in config.MODELS if m in set(table.model)]:
        ext = next((e for e, b in config.EXTENSIONS.items() if b == m and e in set(table.model)), None)
        for model, group, label in ((m, "default", "default"), (m, "tpe", "tuned"), (ext, "tpe", "tuned with loss")):
            t = table[(table.model == model) & (table.group == group)]
            if model is None or not len(t):
                continue
            rows.append(t.set_index("sensor").rmse_increase_mean.reindex(sensors).to_numpy())
            labels.append(f"{MODEL_LABELS[m]}, {label}")
        breaks.append(len(rows))
    if not rows:
        return
    M = np.clip(np.vstack(rows), 0.0, None)
    fig, ax = plt.subplots(figsize=(W, 0.21 * len(rows) + 0.75), layout="constrained")
    im = ax.imshow(M, aspect="auto", interpolation="nearest", cmap=sequential_cmap(), vmin=0)
    for b in breaks[:-1]:
        ax.axhline(b - 0.5, color="white", linewidth=2.2)
    ax.set_xticks(np.arange(len(sensors)), sensors)
    ax.set_yticks(np.arange(len(labels)), labels)
    ax.set_xticks(np.arange(len(sensors) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(labels) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=0.8)
    ax.tick_params(which="both", length=0)
    ax.set_xlabel("Sensor")
    bar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.015, aspect=22)
    bar.set_label("RMSE increase when the\nsensor is shuffled (cycles)", fontsize=8)
    bar.ax.tick_params(labelsize=SMALL, length=2)
    bar.outline.set_linewidth(0.5)
    plotstyle.save(fig, out / "fig_sensor_importance")


def main(argv=None) -> None:
    config.setup_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=("test_eval", "rehearsal"), default="test_eval")
    ap.add_argument("--models", nargs="+", choices=config.MODELS, default=list(config.MODELS))
    args = ap.parse_args(argv)

    exp = config.experiment()
    out = config.RESULTS_DIR / "figures"
    out.mkdir(parents=True, exist_ok=True)
    for stem in OBSOLETE:
        for suffix in (".png", ".pdf"):
            (out / f"{stem}{suffix}").unlink(missing_ok=True)
    plotstyle.setup()
    plotstyle.set_watermark(None)
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    fig_convergence(args.models, exp, out)
    fig_random_configs(args.models, exp, out)
    extensions = [m for m, base in config.EXTENSIONS.items() if base in args.models]
    importance = [t for t in (fig_importance_landscape(args.models, exp, out),
                              fig_importance_landscape(extensions, exp, out, "fig_importance_landscape_consistency"))
                  if len(t)]
    if importance:
        pd.concat(importance, ignore_index=True).to_csv(out / "importance.csv", index=False)
    fig_consistency_weight(exp, out)
    table = studies.hpo_summary(args.models, exp)
    if len(table):
        table.to_csv(out / "hpo_summary.csv", index=False)

    src = config.RESULTS_DIR / args.source
    if (src / "summary.json").exists():
        summary = tracking.read_json(src / "summary.json")
        pred = pd.read_csv(src / "predictions.csv")
        searches = pd.read_csv(src / "searches.csv")
        # A figure has no title that could say so: rehearsal figures are marked across the page.
        plotstyle.set_watermark("REHEARSAL: not results" if summary["mode"] == "rehearsal" else None)
        try:
            fig_gain(summary, out)
            fig_error_by_rul(pred, exp["final_eval"]["rul_bins"], out)
            fig_cv_vs_test(searches, summary, out)
            fig_pred_vs_true(pred, summary, out)
            fig_consistency(src, summary, out)
            fig_consistency_sweep(src, summary, out)
            fig_rul_map(src, summary, searches, out, args.models)
            fig_rul_map_consistency(src, summary, out)
            fig_sensor_importance(src, summary, out)
        finally:
            plotstyle.set_watermark(None)
        # Which evaluation the figures in this folder show (read by cmapss_hpo.gate).
        tracking.write_json(out / "source.json", {"source": args.source, "mode": summary["mode"],
                                                  "manifest_hash": summary["manifest_hash"]})
    print(f"[figures] wrote {out}")


if __name__ == "__main__":
    main()

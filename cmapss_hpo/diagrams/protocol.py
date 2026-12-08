"""The experimental protocol. Three phases separated by two freezes; six steps with the
registered numbers; below, which data each phase may touch. Every number is read from the
configuration or computed from the training file, so the figure cannot drift from the protocol."""
from __future__ import annotations

import numpy as np

from .base import W, audit, canvas, card, label, panel_label, para, save, text_width
from .parts import BODY, MUTE, NAVY, RED, RED_FILL, TOOL, icon_lock, route, wcard

H = 3.88
NAME = "diagram_protocol"
COLS = ((0.13, 1.88), (2.39, 4.14), (4.65, 6.40))
CUTS = (2.135, 4.395)                                   # the two freezes, in the gaps between the columns
R1, R2 = (2.50, 3.60), (1.26, 2.36)
TRAIN_FILL, LOCK_FILL = "#dfeafa", "#eceef1"


def counts(exp: dict) -> dict:
    """The numbers of the protocol that follow from the configuration alone."""
    from .. import config

    hpo, fe = exp["hpo"], exp["final_eval"]
    seeds, samplers, trials = len(hpo["sampler_seeds"]), len(hpo["samplers"]), int(hpo["n_trials"])
    main = len(config.MODELS) * samplers * seeds
    ext = len(config.EXTENSIONS) * seeds                      # extension E: TPE only
    sweep_weights = 5                                         # protocol section 7: 0.1, 1, 10, 100, 1000
    sweep = len(config.EXTENSIONS) * seeds * sweep_weights
    configs = len(config.MODELS) + main + ext + sweep
    refits = len(fe["refit_seeds"])
    # the rehearsal: search seeds 0 and 1, one refit seed
    reh = len(config.MODELS) + len(config.MODELS) * samplers * 2 + len(config.EXTENSIONS) * 2 * (1 + sweep_weights)
    return dict(models=len(config.MODELS), samplers=samplers, seeds=seeds, trials=trials, main=main, ext=ext,
                studies=main + ext, sweep=sweep, configs=configs, refits=refits, fits=configs * refits, reh=reh,
                boot=int(fe["n_bootstrap"]), folds=int(exp["cv"]["n_folds"]))


def numbers():
    """counts() and what the training data adds. The registered protocol gives 100 studies, 204
    configurations, 1,020 fits and a rehearsal of 44 fits; the schematic refuses to draw other numbers."""
    from .. import config, data

    exp = config.experiment()
    prep = data.prepare(exp)
    n = counts(exp)
    n.update(windows=len(prep.X_seq), engines=len(np.unique(prep.units)), folds=len(prep.folds),
             fold_size=len(prep.folds[0]), window=int(exp["window"]), sensors=len(prep.sensors))
    assert (n["studies"], n["configs"], n["fits"], n["reh"]) == (100, 204, 1020, 44), n
    return n


def step(ax, xs, ys, num, kicker, big, detail, tool=None, red=False):
    (x0, x1), (_, y1) = xs, ys
    wcard(ax, xs, ys, num, red=red)
    label(ax, x0 + 0.27, y1 - 0.15, kicker, fs=7.6, color=RED if red else MUTE, weight="bold")
    label(ax, x0 + 0.1, y1 - 0.36, big, fs=9.4, color=RED if red else NAVY, weight="bold")
    y = para(ax, x0 + 0.1, y1 - 0.50, detail, x1 - x0 - 0.2, fs=7, color=BODY, lh=1.23)
    if tool:
        label(ax, x0 + 0.1, y - 0.004, tool, fs=7, color=TOOL, va="top", weight="bold")


def freeze(ax, x, y, name):
    """A freeze sits on the path between two phases: a vertical pill on the line."""
    w, h = 0.165, text_width(ax.figure, name, 7.2, "bold") + 0.16
    card(ax, x - w / 2, y - h / 2, w, h, edge=NAVY, fill=NAVY, lw=1.0, r=w * 0.49, z=7)
    label(ax, x + 0.002, y, name, fs=7.2, color="white", ha="center", weight="bold", rotation=90, z=8)


def band(ax, y, h, segments):
    for (x0, x1), text, fill, edge, ink, bold in segments:
        card(ax, x0, y, x1 - x0, h, edge=edge, fill=fill, lw=0.8, r=0.03, z=2)
        label(ax, (x0 + x1) / 2, y + h / 2 - 0.003, text, fs=7, color=ink, ha="center",
              weight="bold" if bold else "normal")


def draw(out) -> int:
    n = numbers()
    fig, ax = canvas(H)
    A, B, C = COLS

    # ---------------- the three phases
    ty = H - 0.1
    for i, ((x0, _), name) in enumerate(((A, "Design"), (B, "Search"), (C, "Evaluation"))):
        panel_label(ax, x0 - 0.07, ty, i, name)

    step(ax, A, R1, 1, "Prepare", f"{n['windows']:,} windows",
         f"of {n['window']} cycles × {n['sensors']} sensors from\n{n['engines']} training engines;\n"
         f"{n['folds']} engine-disjoint folds of\n{n['fold_size']} engines")
    step(ax, A, R2, 2, "Defaults", f"{n['models']} baselines",
         f"default configuration of each model, scored by {n['folds']}-fold cross-validation")
    step(ax, B, R1, 3, "Search", f"{n['studies']} studies × {n['trials']} trials",
         f"{n['main']} main: {n['models']} models × TPE and random × {n['seeds']} seeds. {n['ext']} more: "
         f"2 networks with the consistency loss, TPE, {n['seeds']} seeds")
    step(ax, B, R2, 4, "Rehearse", f"{n['reh']} fits, no test data",
         f"the whole final step on {n['fold_size']}\ntraining engines cut off like\ntest engines")
    step(ax, C, R1, 5, "Evaluate once", f"{n['fits']:,} fits",
         f"{n['configs']} configurations × {n['refits']} refit\nseeds: {n['models']} defaults, {n['studies']} search\n"
         f"winners, {n['sweep']} for the sweep of λ", red=True)
    icon_lock(ax, C[1] - 0.2, R1[1] - 0.2, s=0.2)
    step(ax, C, R2, 6, "Analyse", "ΔRMSE, 95% interval",
         f"{n['boot']:,} resamples of the test\nengines; TPE against random\nover {n['seeds']} seed pairs; importance\n"
         "from random trials")

    # ---------------- the path, through the two freezes
    y1c, y2c = (R1[0] + R1[1]) / 2, (R2[0] + R2[1]) / 2
    for (x0, x1) in COLS:
        xm = (x0 + x1) / 2
        route(ax, [(xm, R1[0]), (xm, R2[1])])
    for cut, left, right, name in ((CUTS[0], A, B, "Freeze 1"), (CUTS[1], B, C, "Freeze 2")):
        route(ax, [(left[1], y2c), (cut, y2c), (cut, y1c), (right[0], y1c)])
        freeze(ax, cut, (y1c + y2c) / 2, name)
        ax.plot([cut, cut], [0.16, y2c - 0.02], color=NAVY, lw=0.9, linestyle=(0, (2.5, 2)), zorder=1.5)

    # ---------------- which data each phase may touch, and what is frozen
    segs = ((0.06, CUTS[0] - 0.03), (CUTS[0] + 0.03, CUTS[1] - 0.03), (CUTS[1] + 0.03, W - 0.06))
    h, gap = 0.215, 0.05
    y_tr, y_te, y_fr = 0.16 + 2 * (h + gap), 0.16 + (h + gap), 0.16
    band(ax, y_tr, h, [(segs[0], f"Training engines ({n['engines']}): folds, defaults", TRAIN_FILL, "#a9c2e8", NAVY, False),
                       (segs[1], "cross-validation in every trial", TRAIN_FILL, "#a9c2e8", NAVY, False),
                       (segs[2], f"refit on all {n['engines']} engines", TRAIN_FILL, "#a9c2e8", NAVY, False)])
    band(ax, y_te, h, [(segs[0], "Test engines (100): locked", LOCK_FILL, "#c4c9d1", MUTE, False),
                       (segs[1], "locked", LOCK_FILL, "#c4c9d1", MUTE, False),
                       (segs[2], "read once, by one command", RED_FILL, RED, RED, True)])
    band(ax, y_fr, h, [(segs[0], "Frozen: nothing yet", "white", "#c4c9d1", MUTE, False),
                       (segs[1], "search spaces, defaults, folds, protocol", "#e3e7ee", "#9aa5b5", NAVY, False),
                       (segs[2], "+ code and all studies", "#cfd6e2", "#7d8aa0", NAVY, False)])
    label(ax, segs[0][0], y_tr + h + 0.12, "Data access and freezes, by phase", fs=7.4, color=NAVY,
          weight="bold")
    for x in (segs[0][0] + 0.13, segs[1][0] + 0.13):
        icon_lock(ax, x, y_te + h / 2, s=0.13, color="#8b96a5")

    problems = audit(fig, NAME)
    save(fig, out, NAME)
    return problems

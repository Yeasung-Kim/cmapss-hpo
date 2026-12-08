"""The four pipelines and the hyperparameters that are tuned. Names of hyperparameters come from
the registered search spaces, so the figure cannot drift from the configuration."""
from __future__ import annotations

import numpy as np

from .base import (Circle, FancyBboxPatch, W, audit, canvas, card, inset, label, panel_label, plotstyle, save,
                   text_width)
from .parts import BODY, CARD_EDGE, MUTE, NAVY, route, wcard

H = 3.78
BOTTOM = 0.31                              # the canvas starts under the lower row of cards
NAME = "diagram_models"
UNIT, T_NOW = 26, 150
GROUPS = {   # which tuned hyperparameter belongs to the training recipe rather than the architecture
    "cnn": ("learning_rate", "batch_size"), "lstm": ("learning_rate", "batch_size")}
TAG_ROWS = {"rf": (("n_estimators", "max_depth"), ("min_samples_leaf", "max_features")),
            "xgb": (("n_estimators", "learning_rate", "max_depth"), ("min_child_weight", "subsample"),
                    ("colsample_bytree", "reg_lambda")),
            "cnn": (("n_conv_layers", "n_filters", "kernel_size"), ("dense_units", "dropout"),
                    ("learning_rate", "batch_size")),
            "lstm": (("n_layers", "hidden_size", "bidirectional"), ("dense_units", "dropout"),
                     ("learning_rate", "batch_size"))}


def thin(ax, p0, p1, color=NAVY, lw=0.9, head=6.5):
    route(ax, [p0, p1], color=color, lw=lw, head=head, z=5)


def tree(ax, cx, cy, s, color):
    """A small decision tree: root, two nodes, four leaves."""
    root, kids = (cx, cy + 0.36 * s), [(cx - 0.26 * s, cy), (cx + 0.26 * s, cy)]
    leaves = [(k[0] + d * 0.13 * s, cy - 0.36 * s) for k in kids for d in (-1, 1)]
    for k in kids:
        ax.plot([root[0], k[0]], [root[1], k[1]], color=color, lw=0.9, zorder=5)
    for i, leaf in enumerate(leaves):
        k = kids[i // 2]
        ax.plot([k[0], leaf[0]], [k[1], leaf[1]], color=color, lw=0.9, zorder=5)
    for p in [root] + kids:
        ax.add_patch(Circle(p, 0.075 * s, fc=color, ec="white", lw=0.6, zorder=6))
    for p in leaves:
        ax.add_patch(FancyBboxPatch((p[0] - 0.06 * s, p[1] - 0.06 * s), 0.12 * s, 0.12 * s,
                                    boxstyle=f"round,pad=0,rounding_size={0.02 * s}", fc="white", ec=color, lw=0.8,
                                    zorder=6))


def node(ax, x, y, color, r=0.04, filled=True):
    ax.add_patch(Circle((x, y), r, fc=color if filled else "white", ec=color, lw=0.9, zorder=6))


def tag_rows(ax, x0, y, rows, color, key, registered):
    """The tuned hyperparameters as tags, checked against the registered search space."""
    used = [name for row in rows for name in row]
    assert sorted(used) == sorted(registered), (key, used, registered)
    fill = plotstyle.tint(color, 0.80)
    for i, row in enumerate(rows):
        x = x0
        if key in GROUPS and row == GROUPS[key]:
            label(ax, x, y - i * 0.172, "training:", fs=7, color=MUTE, style="italic")
            x += text_width(ax.figure, "training:", 7, style="italic") + 0.06
        for name in row:
            w = text_width(ax.figure, name, 7) + 0.11
            card(ax, x, y - i * 0.172 - 0.07, w, 0.14, edge="none", fill=fill, lw=0, r=0.035, z=5)
            label(ax, x + w / 2, y - i * 0.172 - 0.003, name, fs=7, color=NAVY, ha="center", z=6)
            x += w + 0.05


def header(ax, x0, x1, y1, key, n):
    color = plotstyle.MODEL_COLORS[key]
    ax.add_patch(Circle((x0 + 0.14, y1 - 0.165), 0.052, fc=color, ec="none", zorder=6))
    label(ax, x0 + 0.245, y1 - 0.165, plotstyle.MODEL_LABELS[key], fs=8.6, color=NAVY, weight="bold")
    label(ax, x1 - 0.1, y1 - 0.165, f"{n} tuned", fs=7, color=MUTE, ha="right")
    return color


# ------------------------------------------------------------------ the four sketches
def box_and_out(ax, x, yc, name, color):
    """The combining step and the output: -> [mean] -> RUL."""
    thin(ax, (x - 0.16, yc + 0.02), (x, yc + 0.02))
    card(ax, x, yc - 0.09, 0.38, 0.22, edge=color, fill="white", lw=0.9, r=0.04, z=5)
    label(ax, x + 0.19, yc + 0.018, name, fs=7, color=NAVY, ha="center", z=6)
    thin(ax, (x + 0.38, yc + 0.02), (x + 0.53, yc + 0.02))
    label(ax, x + 0.56, yc + 0.018, "RUL", fs=7.2, color=NAVY, weight="bold")


def sketch_rf(ax, x0, x1, yc, color):
    xs = [x0 + 0.30 + 0.33 * i for i in range(3)]
    for x in xs:
        tree(ax, x, yc + 0.02, 0.34, color)
    label(ax, xs[-1] + 0.24, yc + 0.02, "…", fs=9, color=color, ha="center")
    box_and_out(ax, x0 + 1.52, yc, "mean", color)
    label(ax, x0 + 0.1, yc - 0.265, "trees grown independently", fs=7, color=MUTE)


def sketch_xgb(ax, x0, x1, yc, color):
    xs = [x0 + 0.28 + 0.34 * i for i in range(3)]
    for x in xs:
        tree(ax, x, yc + 0.02, 0.32, color)
        label(ax, x + 0.17, yc + 0.02, "+", fs=9, color=color, ha="center", weight="bold")
    label(ax, xs[-1] + 0.275, yc + 0.02, "…", fs=9, color=color, ha="center")
    box_and_out(ax, x0 + 1.52, yc, "sum", color)
    label(ax, x0 + 0.1, yc - 0.265, "each tree fits what is left", fs=7, color=MUTE)


def dense_and_out(ax, x, yc, color, x_from):
    ys = (yc + 0.14, yc + 0.02, yc - 0.10)
    for y in ys:
        ax.plot([x_from, x], [yc + 0.02, y], color=color, lw=0.6, zorder=4)
        ax.plot([x, x + 0.27], [y, yc + 0.02], color=color, lw=0.6, zorder=4)
        node(ax, x, y, color)
    node(ax, x + 0.27, yc + 0.02, NAVY, r=0.045)
    label(ax, x + 0.345, yc + 0.018, "RUL", fs=7.2, color=NAVY, weight="bold")
    label(ax, x, yc - 0.265, "dense", fs=7, color=MUTE, ha="center")


def sketch_cnn(ax, x0, x1, yc, color):
    x = x0 + 0.24
    tint = plotstyle.tint(color, 0.55)
    for k in range(3):                                       # stacked feature maps
        card(ax, x + 0.105 * k, yc - 0.17 + 0.03 * (2 - k), 0.2, 0.34, edge=color, fill=tint, lw=0.9, r=0.02, z=5 + k)
    label(ax, x + 0.21, yc - 0.265, "Conv1d + ReLU", fs=7, color=MUTE, ha="center")
    label(ax, x + 0.53, yc + 0.02, "× n", fs=7.4, color=NAVY, weight="bold")
    xf = x + 1.0
    thin(ax, (x + 0.78, yc + 0.02), (xf - 0.05, yc + 0.02))
    card(ax, xf, yc - 0.17, 0.07, 0.38, edge=color, fill=tint, lw=0.9, r=0.015, z=5)
    label(ax, xf + 0.035, yc - 0.265, "flatten", fs=7, color=MUTE, ha="center")
    dense_and_out(ax, xf + 0.5, yc, color, xf + 0.07)


def sketch_lstm(ax, x0, x1, yc, color):
    x = x0 + 0.2
    tint = plotstyle.tint(color, 0.55)
    xs = [x + 0.27 * i for i in range(4)]
    for i, xc in enumerate(xs):
        if i == 2:
            label(ax, xc + 0.085, yc + 0.02, "…", fs=9, color=color, ha="center")
            continue
        card(ax, xc, yc - 0.065, 0.17, 0.17, edge=color, fill=tint, lw=0.9, r=0.03, z=5)
        if i < 2:
            thin(ax, (xc + 0.17, yc + 0.02), (xc + 0.27, yc + 0.02), color=color, lw=0.8, head=5)
    thin(ax, (xs[2] + 0.19, yc + 0.02), (xs[3], yc + 0.02), color=color, lw=0.8, head=5)
    label(ax, (xs[0] + xs[3] + 0.17) / 2, yc - 0.265, "one cell per cycle", fs=7, color=MUTE, ha="center")
    label(ax, xs[3] + 0.23, yc + 0.02, "× n", fs=7.4, color=NAVY, weight="bold")
    xl = xs[3] + 0.47
    ax.plot([xl - 0.05, xl], [yc + 0.02, yc + 0.02], color=color, lw=0.6, zorder=4)
    dense_and_out(ax, xl + 0.3, yc, color, xl)


SKETCH = {"rf": sketch_rf, "xgb": sketch_xgb, "cnn": sketch_cnn, "lstm": sketch_lstm}


def model_card(ax, key, xs, ys, spaces):
    (x0, x1), (_, y1) = xs, ys
    wcard(ax, xs, ys)
    color = header(ax, x0, x1, y1, key, len(spaces[key]))
    SKETCH[key](ax, x0, x1, y1 - 0.53, color)
    tag_rows(ax, x0 + 0.1, y1 - 0.965, TAG_ROWS[key], color, key, list(spaces[key]))


def draw(out) -> int:
    from .. import config, data

    exp, spaces = config.experiment(), config.search_spaces()
    prep = data.prepare(exp)
    window = int(exp["window"])
    # the window of the example engine that ends at the example cycle, and its 56 statistics
    pick = np.flatnonzero((prep.units == UNIT) & (prep.end_cycle == T_NOW))[0] if hasattr(prep, "end_cycle") else None
    fig, ax = canvas(H, bottom=BOTTOM)
    r1, r2 = (2.06, 3.50), (0.44, 1.88)
    bx0, bx1 = 1.36, W - 0.06
    ca, cb = (bx0 + 0.07, bx0 + 0.07 + 2.43), (bx1 - 0.07 - 2.43, bx1 - 0.07)

    # ---------------- panel labels
    ty = H - 0.1
    panel_label(ax, 0.06, ty, 0, "Input")
    panel_label(ax, bx0, ty, 1, "Models and their tuned hyperparameters")

    # ---------------- the two rows
    for (y0, y1), tint in ((r1, "#f1f5fc"), (r2, "#f7f7f5")):
        card(ax, bx0, y0 - 0.07, bx1 - bx0, y1 - y0 + 0.14, edge="#c3cad4", fill=tint, lw=0.9, r=0.06, z=1)
    model_card(ax, "rf", ca, r1, spaces)
    model_card(ax, "xgb", cb, r1, spaces)
    model_card(ax, "cnn", ca, r2, spaces)
    model_card(ax, "lstm", cb, r2, spaces)

    # ---------------- a) the window and its two representations
    scaler = prep.scaler_for(np.arange(len(prep.X_seq)))
    idx = pick if pick is not None else 0
    z = scaler.transform(prep.X_seq[idx])                      # (30, 14), z-scored per sensor
    tab = prep.X_tab
    zt = ((tab[idx] - tab.mean(axis=0)) / tab.std(axis=0)).reshape(4, -1)   # rows: last, mean, std, slope
    cmap = plotstyle.diverging_cmap()
    gx0, gw = 0.38, 0.84

    def heat(y0, h, values, ylabels=None):
        sub = inset(fig, ax, gx0, y0, gw, h)
        sub.imshow(values, cmap=cmap, vmin=-2.5, vmax=2.5, aspect="auto", interpolation="nearest")
        sub.set_xticks([])
        sub.set_yticks(range(len(ylabels)) if ylabels else [])
        if ylabels:
            sub.set_yticklabels(ylabels, fontsize=7, color=BODY)
        sub.tick_params(length=0, pad=2)
        sub.grid(False)
        for sp in sub.spines.values():
            sp.set_visible(True)
            sp.set_color(CARD_EDGE)

    # the 56 statistics, beside the tree row
    sy0, sh = 2.44, 0.54
    heat(sy0, sh, zt, list(data.STATS))
    label(ax, 0.06, 3.36, "56 statistics", fs=7.6, color=NAVY, weight="bold")
    label(ax, 0.06, 3.22, "4 per sensor, 14 sensors", fs=7, color=BODY)
    # the raw window, beside the network row
    wy0, wh = 0.86, 0.56
    heat(wy0, wh, z.T)
    label(ax, gx0 + gw / 2, wy0 - 0.09, f"{window} cycles", fs=7, color=BODY, ha="center")
    label(ax, gx0 - 0.07, wy0 + wh / 2, "14 sensors", fs=7, color=BODY, ha="center", rotation=90)
    label(ax, 0.06, 1.74, "Window", fs=7.6, color=NAVY, weight="bold")
    label(ax, 0.06, 1.60, "z-scored per sensor", fs=7, color=BODY)
    # the statistics are computed from the window; each representation feeds its row
    xr = gx0 + gw - 0.1
    thin(ax, (xr, wy0 + wh + 0.03), (xr, sy0 - 0.03), lw=1.2, head=8)
    route(ax, [(gx0 + gw + 0.03, sy0 + sh / 2), (bx0 - 0.02, sy0 + sh / 2)], lw=1.4, head=9)
    route(ax, [(gx0 + gw + 0.03, wy0 + wh / 2), (bx0 - 0.02, wy0 + wh / 2)], lw=1.4, head=9)

    problems = audit(fig, NAME)
    save(fig, out, NAME)
    return problems

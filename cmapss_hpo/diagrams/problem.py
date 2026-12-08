"""The problem. Sensor histories of an engine -> a model whose hyperparameters are tuned ->
remaining useful life. The engine is an original drawing; the traces are one training engine; the
test engines are drawn schematically (the test files are not read here)."""
from __future__ import annotations

import numpy as np

from .base import (Circle, FancyBboxPatch, Polygon, audit, canvas, card, inset, label, panel_label, para, plotstyle,
                   save)
from .parts import BLUE, BODY, CARD_EDGE, DASH, MUTE, NAVY, PINK, RED, RED_FILL, icon_lock, route

H = 3.83
NAME = "diagram_problem"
ENGINE_FILL, ENGINE_EDGE, COWL = "#dfe5ee", "#77849a", "#56627a"
UNIT = 26                                   # the training engine shown (199 cycles, the median life)
T_NOW = 150                                 # the cycle at which the example prediction is made
SENSORS = (("s4", "LPT outlet temperature"), ("s11", "HPC outlet static pressure"), ("s12", "fuel flow to pressure ratio"))


# ------------------------------------------------------------------ the engine
def engine(ax, x0, yc, s):
    """A two-spool turbofan in section, drawn from scratch. Units: 10 long, about 3.8 high."""
    def T(pts, flip=1):
        return [(x0 + s * x, yc + flip * s * y) for x, y in pts]

    def both(pts, **kw):
        for flip in (1, -1):
            ax.add_patch(Polygon(T(pts, flip), closed=True, **kw))

    def quad(xa, xb, ri, ro):
        return [(xa, ri[0]), (xb, ri[1]), (xb, ro[1]), (xa, ro[0])]

    # fan cowl (nacelle) and core cowl
    both([(0.38, 1.66), (0.62, 1.84), (1.25, 1.92), (3.3, 1.92), (4.7, 1.82), (5.75, 1.62), (5.75, 1.57), (4.7, 1.66),
          (1.25, 1.64), (0.62, 1.63)], fc=COWL, ec="none", zorder=3)
    both([(1.72, 1.0), (2.15, 1.15), (4.9, 1.15), (6.4, 1.12), (7.9, 1.06), (9.15, 0.76), (9.15, 0.70), (7.9, 0.98),
          (6.4, 1.03), (4.9, 1.06), (2.15, 1.06), (1.86, 0.96)], fc=COWL, ec="none", zorder=3)
    # spinner, shaft and tail cone
    th = np.linspace(0, np.pi / 2, 20)
    nose = [(1.0 - 0.72 * np.cos(t), 0.42 * np.sin(t)) for t in th]
    ax.add_patch(Polygon(T(nose + [(1.0, -0.42)] + [(x, -y) for x, y in nose[::-1]]), closed=True, fc=ENGINE_FILL,
                         ec=ENGINE_EDGE, lw=0.8, zorder=3))
    ax.add_patch(Polygon(T([(7.55, 0.42), (9.75, 0.0), (7.55, -0.42)]), closed=True, fc=ENGINE_FILL, ec=ENGINE_EDGE,
                         lw=0.8, zorder=3))
    ax.plot(*zip(*T([(1.0, 0), (7.55, 0)])), color=ENGINE_EDGE, lw=0.8, linestyle=(0, (6, 2, 1, 2)), zorder=2)
    # the modules
    parts = {"Fan": quad(1.0, 1.5, (0.42, 0.46), (1.56, 1.56)),
             "LPC": quad(1.95, 2.8, (0.5, 0.55), (0.98, 0.94)),
             "HPC": quad(2.9, 4.3, (0.55, 0.58), (0.94, 0.72)),
             "Combustor": quad(4.4, 5.4, (0.5, 0.5), (0.98, 0.98)),
             "HPT": quad(5.5, 6.05, (0.52, 0.5), (0.8, 0.9)),
             "LPT": quad(6.15, 7.45, (0.5, 0.42), (0.9, 0.98))}
    for name, pts in parts.items():
        fault = name == "HPC"
        both(pts, fc=RED_FILL if fault else ENGINE_FILL, ec=RED if fault else ENGINE_EDGE, lw=1.2 if fault else 0.8,
             zorder=4, joinstyle="round")
    for k in range(1, 4):                                       # a hint of blades on the fan
        x = 1.0 + 0.125 * k
        for flip in (1, -1):
            ax.plot(*zip(*T([(x, 0.5), (x, 1.5)], flip)), color=ENGINE_EDGE, lw=0.5, zorder=5)
    # labels with leaders that end on the part itself, alternating above and below
    marks = (("Fan", 1.25, 1.05, 1), ("LPC", 2.37, 0.75, -1), ("HPC", 3.6, 0.72, 1), ("Combustor", 4.9, 0.75, -1),
             ("HPT", 5.78, 0.68, 1), ("LPT", 6.8, 0.7, -1), ("Nozzle", 8.55, 0.87, 1))
    for name, x, r, side in marks:
        fault = name == "HPC"
        col = RED if fault else MUTE
        xa, ya, yb = x0 + s * x, yc + side * s * r, yc + side * s * 2.15
        ax.plot([xa, xa], [ya, yb], color=col, lw=0.7, zorder=6)
        ax.add_patch(Circle((xa, ya), 0.017, fc=col, ec="none", zorder=6))
        label(ax, xa, yb + side * 0.075, name, fs=7.2, color=RED if fault else NAVY, ha="center",
              weight="bold" if fault else "normal")
    # air in, exhaust out
    route(ax, [(x0 - 0.02, yc), (x0 + s * 0.3, yc)], color=NAVY, lw=1.2, head=7)
    route(ax, [(x0 + s * 9.8, yc), (x0 + s * 10.6, yc)], color=NAVY, lw=1.2, head=7)


def network(ax, x_in, box, x_out, yc):
    """A generic model: input nodes, a block of hidden nodes, one output."""
    (bx0, bx1), r = box, 0.056
    card(ax, bx0, yc - 0.44, bx1 - bx0, 0.88, edge="#b9c6da", fill="#eaf0f8", lw=0.9, r=0.07, z=2)
    cols = np.linspace(bx0 + 0.15, bx1 - 0.15, 3)
    ins = [(x_in, yc + d) for d in (0.27, 0.0, -0.27)]
    hid = [[(x, yc + d) for d in (0.315, 0.105, -0.105, -0.315)] for x in cols]
    out = (x_out, yc)
    layers = [ins] + hid + [[out]]
    for left, right in zip(layers[:-1], layers[1:]):
        for p in left:
            for q in right:
                ax.plot([p[0], q[0]], [p[1], q[1]], color="#aab6c8", lw=0.45, zorder=3)
    for p in ins + [q for col in hid for q in col]:
        ax.add_patch(Circle(p, r, fc="white", ec=NAVY, lw=0.9, zorder=4))
    ax.add_patch(Circle(out, r * 1.15, fc=PINK, ec="white", lw=1.0, zorder=4))
    return cols


def cv_grid(ax, x0, y0, w, h, folds=5):
    """The usual picture of k-fold cross-validation: each row holds out another fold."""
    cw, ch, g = (w - (folds - 1) * 0.02) / folds, (h - (folds - 1) * 0.022) / folds, 0.02
    for i in range(folds):
        for j in range(folds):
            held = i == j
            ax.add_patch(FancyBboxPatch((x0 + j * (cw + g), y0 + h - ch - i * (ch + 0.022)), cw, ch,
                                        boxstyle="round,pad=0,rounding_size=0.012", fc=PINK if held else "#cfdcf1",
                                        ec="none", zorder=3))


def fleet(ax, x0, x1, y_top, lives):
    """Run-to-failure training engines and test engines that stop before failure."""
    scale = (x1 - x0 - 0.1) / max(lives)
    label(ax, x0, y_top, "Training set", fs=7.2, color=NAVY, weight="bold")
    label(ax, x0 + 0.66, y_top, "100 engines, run to failure", fs=7, color=BODY)
    for k, life in enumerate(lives):
        y = y_top - 0.16 - 0.08 * k
        ax.plot([x0, x0 + scale * life], [y, y], color=NAVY, lw=1.3, solid_capstyle="butt", zorder=3)
        ax.plot([x0 + scale * life], [y], marker="x", ms=4.2, mew=1.3, color=NAVY, zorder=4)
    y2 = y_top - 0.64
    label(ax, x0, y2, "Test set", fs=7.2, color=RED, weight="bold")
    label(ax, x0 + 0.45, y2, "100 engines, stopped earlier", fs=7, color=BODY)
    icon_lock(ax, x1 - 0.08, y2, s=0.14)
    seen, rest = (1.02, 0.60, 1.30, 0.82), (0.50, 0.74, 0.34, 0.58)      # schematic, not data
    for k, (a, b) in enumerate(zip(seen, rest)):
        y = y2 - 0.16 - 0.08 * k
        ax.plot([x0, x0 + a], [y, y], color=RED, lw=1.3, solid_capstyle="butt", zorder=3)
        ax.plot([x0 + a, x0 + a + b], [y, y], color="#e3a59d", lw=1.0, linestyle=(0, (2, 1.6)), zorder=3)
        ax.plot([x0 + a + b], [y], marker="x", ms=4.2, mew=1.1, color="#e3a59d", zorder=4)
        ax.plot([x0 + a, x0 + a], [y - 0.028, y + 0.028], color=RED, lw=1.1, zorder=4)
    # the quantity to predict, marked on the last test engine
    a, b = seen[-1], rest[-1]
    yb = y2 - 0.16 - 0.08 * (len(seen) - 1) - 0.085
    ax.annotate("", xy=(x0 + a + b, yb), xytext=(x0 + a, yb), arrowprops=dict(arrowstyle="<->", color=PINK, lw=1.0,
                                                                              shrinkA=0, shrinkB=0, mutation_scale=7))
    label(ax, x0 + a + b / 2, yb - 0.105, "RUL to predict", fs=7, color=PINK, ha="center", weight="bold")


def draw(out) -> int:
    from .. import config, data

    exp = config.experiment()
    train = data.load_train(config.resolve(exp["data_dir"]), exp["subset"])     # the training file only
    g = train[train["unit"] == UNIT].sort_values("cycle")
    cycles, life = g["cycle"].to_numpy(), int(g["cycle"].max())
    window, cap = int(exp["window"]), float(exp["rul_cap"])
    lives = train.groupby("unit")["cycle"].max().sort_values()
    shown = [int(lives.iloc[i]) for i in (99, 74, 49, 0)]                     # longest, upper quartile, median, shortest

    fig, ax = canvas(H)
    xa0, xa1, xb0, xc0, xc1 = 0.06, 2.45, 2.60, 4.40, 6.44

    # ---------------- panel labels
    ty = H - 0.1
    panel_label(ax, xa0, ty, 0, "Input")
    panel_label(ax, xb0, ty, 1, "Model and tuning loop")
    panel_label(ax, xc0, ty, 2, "Output")

    # ---------------- a) the engine
    engine(ax, xa0 + 0.06, 3.0, 0.213)
    para(ax, xa0, 2.31, "FD001: one operating condition, one fault mode\n(HPC degradation); 14 of 21 sensors used.",
         xa1 - xa0, fs=7, color=BODY)

    # ---------------- a) sensor traces of one training engine, with the window that is the input
    px0, px1, py0, py1 = 0.16, 2.40, 0.42, 1.78
    hh = (py1 - py0 - 0.12) / 3
    for i, (name, what) in enumerate(SENSORS):
        sub = inset(fig, ax, px0, py1 - (i + 1) * hh - i * 0.06, px1 - px0, hh)
        v = g[name].to_numpy(dtype=float)
        smooth = np.convolve(np.pad(v, 7, mode="edge"), np.ones(15) / 15, mode="valid")
        sub.axvspan(T_NOW - window + 0.5, T_NOW + 0.5, color="#ffd166", alpha=0.55, lw=0)
        sub.plot(cycles, v, color="#9fb0cc", lw=0.6)
        sub.plot(cycles, smooth, color=NAVY, lw=1.3)
        sub.set_xlim(1, life)
        pad = 0.12 * (v.max() - v.min())
        sub.set_ylim(v.min() - pad, v.max() + 6.0 * pad)
        sub.set_yticks([])
        sub.grid(False)
        for side in ("left", "top", "right"):
            sub.spines[side].set_visible(False)
        sub.spines["bottom"].set_color(CARD_EDGE)
        if i < 2:
            sub.set_xticks([])
        else:
            sub.set_xticks([1, 50, 100, 150, life])
            sub.tick_params(axis="x", labelsize=7, length=2, color=CARD_EDGE, pad=1.5)
            sub.set_xlabel(f"cycle of training engine {UNIT}", fontsize=7, color=BODY, labelpad=1.5)
        sub.text(0.012, 0.97, name, transform=sub.transAxes, fontsize=7, color=NAVY, fontweight="bold", va="top")
        sub.text(0.115, 0.97, what, transform=sub.transAxes, fontsize=7, color=BODY, va="top")
    label(ax, xa0, py1 + 0.13, f"Input at cycle t: last {window} cycles of 14 sensors (shaded)", fs=7.2,
          color=NAVY, weight="bold")

    # ---------------- b) the model ...
    yc = 1.27
    box = (2.92, 3.74)
    x_in, x_out = 2.72, 4.0
    cols = network(ax, x_in, box, x_out, yc)
    label(ax, x_in, yc - 0.42, "window", fs=7, color=BODY, ha="center")
    label(ax, x_out, yc + 0.17, "RUL", fs=7.2, color=PINK, ha="center", weight="bold")
    label(ax, (box[0] + box[1]) / 2, yc - 0.55, "f(window; λ)", fs=7.6, color=NAVY, ha="center", weight="bold")
    for i, key in enumerate(("rf", "xgb", "cnn", "lstm")):
        x, y = (2.64, 3.56)[i % 2], (0.53, 0.38)[i // 2]
        ax.add_patch(Circle((x + 0.04, y), 0.04, fc=plotstyle.MODEL_COLORS[key], ec="none", zorder=6))
        label(ax, x + 0.12, y, plotstyle.MODEL_LABELS[key], fs=7, color=NAVY)

    # ---------------- b) ... and the loop that tunes its hyperparameters
    gx0, gy0, gw, gh = 2.62, 2.50, 0.62, 0.52
    cv_grid(ax, gx0, gy0, gw, gh)
    label(ax, xb0, 3.33, "5-fold cross-validation", fs=7.2, color=NAVY, weight="bold")
    label(ax, xb0, 3.19, "held-out engines in pink", fs=7, color=BODY)
    ox0, ox1, oy0, oy1 = 3.62, 4.28, 2.58, 2.94
    card(ax, ox0, oy0, ox1 - ox0, oy1 - oy0, edge="none", fill=BLUE, lw=0, r=0.06, z=3)
    label(ax, (ox0 + ox1) / 2, oy1 - 0.115, "Optuna", fs=7.6, color="white", ha="center", weight="bold")
    label(ax, (ox0 + ox1) / 2, oy0 + 0.105, "50 trials", fs=7, color="white", ha="center")
    ym = (oy0 + oy1) / 2
    route(ax, [(gx0 + gw + 0.03, ym), (ox0 - 0.02, ym)], lw=1.2, head=8)
    label(ax, (gx0 + gw + ox0) / 2 + 0.005, ym + 0.1, "RMSE", fs=7, color=NAVY, ha="center")
    route(ax, [(cols[0], yc + 0.44), (cols[0], gy0 - 0.03)], lw=1.2, head=8)             # the model is scored
    xd = 3.68
    route(ax, [(xd, oy0), (xd, yc + 0.45)], color=BLUE, lw=1.3, ls=DASH, head=8)          # the next proposal
    label(ax, xd + 0.06, (oy0 + yc + 0.45) / 2, "next λ", fs=7.2, color=BLUE, style="italic", weight="bold")

    # ---------------- c) what is known and what must be predicted
    fleet(ax, xc0 + 0.04, xc1 - 0.02, 3.43, shown)

    # ---------------- c) the target and one prediction
    qx0, qx1, qy0, qy1 = xc0 + 0.46, xc1 - 0.06, 0.42, 1.96
    sub = inset(fig, ax, qx0, qy0, qx1 - qx0, qy1 - qy0)
    true = life - cycles
    sub.axvspan(T_NOW - window + 0.5, T_NOW + 0.5, color="#ffd166", alpha=0.55, lw=0)
    sub.plot(cycles, true, color="#9fb0cc", lw=1.0, linestyle=(0, (3, 2)))
    sub.plot(cycles, np.minimum(true, cap), color=NAVY, lw=1.6)
    sub.plot([T_NOW], [life - T_NOW], "o", ms=5.5, mfc=PINK, mec="white", mew=1.0, zorder=5)
    sub.set_xlim(1, life)
    sub.set_ylim(0, 215)
    sub.set_xticks([1, 50, 100, 150, life])
    sub.set_yticks([0, 50, 100, int(cap), 200])
    sub.tick_params(axis="both", labelsize=7, length=2, color=CARD_EDGE, pad=1.5)
    sub.set_xlabel("cycle", fontsize=7, color=BODY, labelpad=1.5)
    sub.set_ylabel("RUL (cycles)", fontsize=7, color=BODY, labelpad=2)
    sub.grid(True, color="#eceef2", lw=0.5)
    for side in ("left", "bottom"):
        sub.spines[side].set_color(CARD_EDGE)
    for k, (name, kind) in enumerate((("time to failure", "true"), (f"target (cap {int(cap)})", "target"),
                                      ("to predict at t", "point"))):
        yk = 66 - 22 * k
        if kind == "true":
            sub.plot([8, 26], [yk, yk], color="#9fb0cc", lw=1.0, linestyle=(0, (3, 2)))
        elif kind == "target":
            sub.plot([8, 26], [yk, yk], color=NAVY, lw=1.6)
        else:
            sub.plot([17], [yk], "o", ms=5, mfc=PINK, mec="white", mew=0.9)
        sub.text(32, yk, name, fontsize=7, color=BODY, va="center")
    sub.text(T_NOW + 7, life - T_NOW + 14, f"{life - T_NOW}", fontsize=7.5, color=PINK, fontweight="bold",
             va="center")

    # ---------------- the flow through the three panels
    route(ax, [(px1 + 0.03, yc), (x_in - 0.1, yc)], lw=1.5, head=10)
    route(ax, [(x_out + 0.1, yc), (qx0 - 0.4, yc)], lw=1.5, head=10)

    problems = audit(fig, NAME)
    save(fig, out, NAME)
    return problems

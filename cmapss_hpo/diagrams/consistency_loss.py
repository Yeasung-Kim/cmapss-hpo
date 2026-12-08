"""The degradation-consistency loss of extension E: one cycle of operation removes at most one cycle
of remaining life and never adds any."""
from __future__ import annotations

import numpy as np

from .base import Circle, W, audit, canvas, card, inset, label, panel_label, para, save
from .parts import BODY, CARD_EDGE, MUTE, NAVY, PINK, route, wcard

H = 1.86
ALLOW = "#d9eedf"
NAME = "diagram_consistency_loss"


def draw(out) -> int:
    fig, ax = canvas(H)
    ty = H - 0.1

    # ---------------- left: two windows, one network, two predictions
    y0, y1 = 0.10, 1.58
    xa0, xa1 = 0.06, 2.24
    wcard(ax, (xa0, xa1), (y0, y1))
    tint = "#dbe6f6"
    ya, yb = 1.24, 0.90
    for y, name, dx in ((ya, "window ending at cycle t", 0.0), (yb, "window ending at cycle t + 1", 0.045)):
        card(ax, xa0 + 0.12 + dx, y - 0.075, 0.62, 0.15, edge="#7f93b3", fill=tint, lw=0.8, r=0.02, z=5)
        for k in range(1, 8):
            ax.plot([xa0 + 0.12 + dx + 0.0775 * k] * 2, [y - 0.075, y + 0.075], color="#b6c4dc", lw=0.5, zorder=5.5)
        route(ax, [(xa0 + 0.82 + dx, y), (xa0 + 1.0, y)], lw=1.0, head=6.5, z=5)
    card(ax, xa0 + 1.0, yb - 0.12, 0.56, ya - yb + 0.24, edge=NAVY, fill="white", lw=1.0, r=0.05, z=5)
    label(ax, xa0 + 1.28, (ya + yb) / 2 + 0.07, "same", fs=7, color=NAVY, ha="center")
    label(ax, xa0 + 1.28, (ya + yb) / 2 - 0.06, "network", fs=7, color=NAVY, ha="center")
    for y, name in ((ya, "ŷ(t)"), (yb, "ŷ(t + 1)")):
        route(ax, [(xa0 + 1.56, y), (xa0 + 1.72, y)], lw=1.0, head=6.5, z=5)
        label(ax, xa0 + 1.75, y - 0.002, name, fs=7.6, color=NAVY, weight="bold")
    label(ax, xa0 + 0.12, 0.58, "Δ = ŷ(t + 1) − ŷ(t)", fs=8.2, color=PINK, weight="bold")
    para(ax, xa0 + 0.12, 0.47, "the change of the predicted RUL over\none cycle of the same engine", xa1 - xa0 - 0.24,
         fs=7, color=BODY)

    # ---------------- middle: the penalty
    px0, px1 = 2.92, 4.40
    sub = inset(fig, ax, px0, 0.42, px1 - px0, 1.10)
    d = np.linspace(-3, 2, 400)
    pen = np.maximum(d, 0) ** 2 + np.maximum(-d - 1, 0) ** 2
    sub.axvspan(-1, 0, color=ALLOW, lw=0)
    sub.plot(d, pen, color=PINK, lw=1.8)
    sub.set_xlim(-3, 2)
    sub.set_ylim(-0.15, 4.3)
    sub.set_xticks([-3, -2, -1, 0, 1, 2])
    sub.set_yticks([0, 2, 4])
    sub.tick_params(axis="both", labelsize=7, length=2, color=CARD_EDGE, pad=1.5)
    sub.set_xlabel("Δ (cycles of RUL per cycle)", fontsize=7, color=BODY, labelpad=1.5)
    sub.set_ylabel("penalty", fontsize=7, color=BODY, labelpad=2)
    sub.grid(True, color="#eceef2", lw=0.5)
    for side in ("left", "bottom"):
        sub.spines[side].set_color(CARD_EDGE)
    sub.text(-0.5, 3.75, "allowed", fontsize=7, color="#1d6b3a", ha="center", va="center", fontweight="bold")
    sub.text(-1.78, 3.75, "falls", fontsize=7, color=MUTE, ha="center", va="center", style="italic")
    sub.text(-1.78, 3.2, "too fast", fontsize=7, color=MUTE, ha="center", va="center", style="italic")
    sub.text(0.72, 3.75, "rises", fontsize=7, color=MUTE, ha="center", va="center", style="italic")

    # ---------------- right: the loss
    xb0, xb1 = 4.70, W - 0.06
    wcard(ax, (xb0, xb1), (y0, y1))
    label(ax, xb0 + 0.1, y1 - 0.17, "loss = MSE + λ · penalty", fs=8.2, color=NAVY, weight="bold")
    y = para(ax, xb0 + 0.1, y1 - 0.32, "penalty = mean of max(Δ, 0)² + max(−Δ − 1, 0)²", xb1 - xb0 - 0.2, fs=7, color=NAVY)
    ax.plot([xb0 + 0.1, xb1 - 0.1], [y - 0.03, y - 0.03], color=CARD_EDGE, lw=0.8, zorder=5)
    y -= 0.09
    for text in ("Added to the 1D-CNN\nand the LSTM.", "Uses no labels.",
                 "λ is tuned: 0.01 to 100,\nlog scale."):
        ax.add_patch(Circle((xb0 + 0.13, y - 0.062), 0.016, fc=MUTE, ec="none", zorder=6))
        y = para(ax, xb0 + 0.2, y, text, xb1 - xb0 - 0.3, fs=7, color=BODY, lh=1.22) - 0.035

    route(ax, [(xa1 + 0.05, 0.98), (px0 - 0.36, 0.98)], lw=1.4, head=9)
    route(ax, [(px1 + 0.04, 0.98), (xb0 - 0.03, 0.98)], lw=1.4, head=9)
    panel_label(ax, xa0, ty, 0, "Two predictions one cycle apart")
    panel_label(ax, px0 - 0.3, ty, 1, "Penalty")
    panel_label(ax, xb0, ty, 2, "Loss")
    problems = audit(fig, NAME)
    save(fig, out, NAME)
    return problems

"""Colours and small parts that the schematic figures share: the card with a soft shadow, the padlock
tile and the routed arrow."""
from __future__ import annotations

import numpy as np

from .base import Circle, FancyArrowPatch, FancyBboxPatch, badge, card

NAVY, BLUE, PINK, RED = "#1b2a41", "#2f6fdd", "#d6246e", "#c8322b"
RED_FILL, TOOL, BODY, MUTE = "#fdeeec", "#c2570c", "#3d4654", "#6b7482"
CARD_EDGE, SHADOW = "#c3cad4", "#dde2e9"
DASH = (0, (3.4, 2.2))


def tile(ax, cx, cy, s, color, z=6):
    ax.add_patch(FancyBboxPatch((cx - s / 2, cy - s / 2), s, s, boxstyle=f"round,pad=0,rounding_size={0.2 * s}",
                                fc=color, ec="none", zorder=z))


def icon_lock(ax, cx, cy, s=0.27, color=RED, z=6):
    tile(ax, cx, cy, s, color, z)
    bw, bh = 0.46 * s, 0.34 * s
    y0 = cy - 0.27 * s
    ax.add_patch(FancyBboxPatch((cx - bw / 2, y0), bw, bh, boxstyle=f"round,pad=0,rounding_size={0.06 * s}",
                                fc="white", ec="none", zorder=z + 0.1))
    th = np.linspace(0, np.pi, 40)
    ax.plot(cx + 0.15 * s * np.cos(th), y0 + bh + 0.17 * s * np.sin(th), color="white", lw=4.4 * s, zorder=z + 0.1,
            solid_capstyle="butt")
    ax.add_patch(Circle((cx, y0 + 0.52 * bh), 0.045 * s, fc=color, ec="none", zorder=z + 0.2))


def wcard(ax, xs, ys, n=None, red=False):
    (x0, x1), (y0, y1) = xs, ys
    card(ax, x0 + 0.02, y0 - 0.026, x1 - x0, y1 - y0, edge="none", fill=SHADOW, lw=0, r=0.06, z=2)
    card(ax, x0, y0, x1 - x0, y1 - y0, edge=RED if red else CARD_EDGE, fill=RED_FILL if red else "white",
         lw=1.3 if red else 1.0, r=0.06, z=3)
    if n is not None:
        badge(ax, x0 + 0.015, y1 - 0.015, n, NAVY, r=0.105, fs=8)


def route(ax, pts, color=NAVY, lw=1.6, ls="-", head=10.5, z=4):
    """A polyline that ends in an arrowhead."""
    pts = [np.array(p, float) for p in pts]
    d = pts[-1] - pts[-2]
    length = float(np.linalg.norm(d))
    base = pts[-1] - d / length * min(0.125, 0.92 * length)
    line = pts[:-1] + [base]
    ax.plot([p[0] for p in line], [p[1] for p in line], color=color, lw=lw, linestyle=ls, zorder=z,
            solid_capstyle="butt", solid_joinstyle="miter", dash_capstyle="butt")
    ax.add_patch(FancyArrowPatch(tuple(base), tuple(pts[-1]), arrowstyle="-|>", mutation_scale=head, lw=lw, color=color,
                                 shrinkA=0, shrinkB=0, zorder=z, joinstyle="miter"))

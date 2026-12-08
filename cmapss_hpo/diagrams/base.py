"""Shared helpers of the schematic figures of the report.

Every schematic is drawn on one axes whose units are inches, at the width of the text block of the
report (6.5 in), so a font size in points is the size it has on the printed page. Like the data
figures, a schematic has no title: its panels are labelled (a), (b), ... and the caption says the rest."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle  # noqa: E402

from .. import plotstyle  # noqa: E402

W = plotstyle.WIDTH                       # width of the text block of the report (inches)

INK, INK2, NEUTRAL, GRID = "#0b0b0b", "#52514e", "#8d8c87", "#e6e5e1"
PAPER = "#ffffff"
ACCENT = "#b93a26"                        # the one warning hue: the fault, the locked test set
ACCENT_FILL = "#fbe3dc"
SOFT = "#f4f5f7"                          # quiet panel background
SOFT_EDGE = "#c9ced6"
MIN_PT = 7.0                              # smallest font size allowed in any figure
# Text is rasterised a little differently from machine to machine: the same line was 0.7% narrower
# on a second machine. A line break must therefore not hinge on less than this share of the
# available width, or a paragraph gets another number of lines elsewhere.
WRAP_MARGIN = 0.02


# Style of the small data axes inside a schematic (open axes in a quiet grey, light grid). It is set
# from matplotlib's defaults on every canvas, so a schematic does not depend on what was drawn before.
STYLE = {
    "font.family": ["Inter", "DejaVu Sans"], "font.size": 9.5,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "axes.edgecolor": GRID, "axes.linewidth": 0.8, "axes.labelcolor": INK2,
    "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "axes.labelsize": 9.5, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
    "legend.frameon": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "grid.linestyle": "-", "axes.axisbelow": True, "lines.linewidth": 2.0,
    "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "path",
}


def canvas(height: float, bottom: float = 0.0):
    """One axes in inches: x from 0 to W, y from `bottom` to `height` (the figure is height - bottom tall)."""
    plotstyle.register_fonts()                                 # Inter ships with the repository
    matplotlib.rcdefaults()
    plt.rcParams.update(STYLE)
    fig = plt.figure(figsize=(W, height - bottom))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(bottom, height)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.bottom = bottom
    fig.tight_breaks = []                                      # filled by wrap()
    return fig, ax


def text_width(fig, s: str, fs: float, weight="normal", style="normal") -> float:
    t = fig.text(0, 0, s, fontsize=fs, fontweight=weight, fontstyle=style)
    w = t.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi
    t.remove()
    return w


def wrap(fig, s: str, width: float, fs: float, weight="normal", style="normal") -> list[str]:
    """Greedy word wrap to a width in inches, measured with the real font. A decision that hinges
    on less than WRAP_MARGIN of the width is noted on the figure; audit() reports it."""
    lines = []
    for para in s.split("\n"):
        words, line = para.split(" "), ""
        for word in words:
            trial = word if not line else f"{line} {word}"
            measured = text_width(fig, trial, fs, weight, style) if line else 0.0
            if line and abs(measured - width) < WRAP_MARGIN * width:
                fig.tight_breaks.append((trial, measured / width))
            if line and measured > width:
                lines.append(line)
                line = word
            else:
                line = trial
        lines.append(line)
    return lines


def para(ax, x, y, s, width, fs=7.5, color=INK2, ha="left", lh=1.28, weight="normal",
         style="normal", z=5) -> float:
    """Wrapped text whose first line has its top at y. Returns the y of the bottom."""
    assert fs >= MIN_PT, f"font size {fs} is below {MIN_PT} pt: {s[:40]!r}"
    step = fs / 72 * lh
    for i, line in enumerate(wrap(ax.figure, s, width, fs, weight, style)):
        ax.text(x, y - i * step, line, fontsize=fs, color=color, ha=ha, va="top", fontweight=weight,
                fontstyle=style, zorder=z)
        last = i
    return y - (last + 1) * step


def label(ax, x, y, s, fs=7.5, color=INK2, ha="left", va="center", weight="normal", style="normal",
          z=5, **kw):
    assert fs >= MIN_PT, f"font size {fs} is below {MIN_PT} pt: {s[:40]!r}"
    return ax.text(x, y, s, fontsize=fs, color=color, ha=ha, va=va, fontweight=weight, fontstyle=style,
                   zorder=z, **kw)


def panel_label(ax, x, y, index: int, name: str = "", fs: float = 8.5) -> None:
    """Label of a panel, as in the data figures: the letter in bold, then a short name."""
    tag = plotstyle.letter(index)
    label(ax, x, y, tag, fs=fs, color=INK, weight="bold")
    if name:
        label(ax, x + text_width(ax.figure, tag, fs, "bold") + 0.42 * fs / 72, y, name, fs=fs, color=INK)


def card(ax, x, y, w, h, edge=SOFT_EDGE, fill=SOFT, lw=1.0, r=0.06, z=2, ls="-"):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fill, ec=edge,
                       lw=lw, zorder=z, linestyle=ls)
    ax.add_patch(p)
    return p


def badge(ax, x, y, n, color, r=0.115, fs=8.5, z=8):
    ax.add_patch(Circle((x, y), r + 0.022, fc=PAPER, ec="none", zorder=z))
    ax.add_patch(Circle((x, y), r, fc=color, ec="none", zorder=z + 0.1))
    ax.text(x, y - 0.004, str(n), fontsize=fs, color="white", ha="center", va="center",
            fontweight="bold", zorder=z + 0.2)


def arrow(ax, p0, p1, color=INK2, lw=1.1, rad=0.0, ls="-", head=8.0, z=4, style="-|>"):
    a = FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=head, lw=lw, color=color,
                        connectionstyle=f"arc3,rad={rad}", linestyle=ls, shrinkA=0, shrinkB=0, zorder=z)
    ax.add_patch(a)
    return a


def rule(ax, x0, x1, y, color=SOFT_EDGE, lw=0.8, ls="-", z=3):
    ax.plot([x0, x1], [y, y], color=color, lw=lw, linestyle=ls, zorder=z, solid_capstyle="butt")


def chip(ax, x, y, s, color, fs=7.5, r=0.045, weight="normal", ink=INK):
    """A colour dot with a name: colour never carries the identity alone."""
    ax.add_patch(Circle((x + r, y), r, fc=color, ec="none", zorder=6))
    return label(ax, x + 2 * r + 0.05, y, s, fs=fs, color=ink, weight=weight)


def lock(ax, x, y, s=0.1, color=ACCENT, z=7):
    """A small padlock centred at (x, y); s is the width of its body."""
    body_h = 0.78 * s
    ax.add_patch(FancyBboxPatch((x - s / 2, y - body_h / 2 - 0.12 * s), s, body_h,
                                boxstyle=f"round,pad=0,rounding_size={0.12 * s}", fc=color, ec="none", zorder=z))
    import numpy as np
    th = np.linspace(0, np.pi, 40)
    ax.plot(x + 0.3 * s * np.cos(th), y + body_h / 2 - 0.12 * s + 0.36 * s * np.sin(th), color=color,
            lw=max(0.9, 11 * s), zorder=z, solid_capstyle="butt")


def inset(fig, ax, x, y, w, h):
    """A normal data axes placed at a rectangle given in inches."""
    H = fig.get_figheight()
    sub = fig.add_axes([x / W, (y - fig.bottom) / H, w / W, h / H])
    sub.set_zorder(6)
    sub.patch.set_alpha(0.0)
    return sub


def audit(fig, name: str, allow=()) -> int:
    """Report text that leaves the page, collides with other text or asks for a style of the
    typeface that has no font file in the repository. Returns the number of problems."""
    r = fig.canvas.get_renderer()
    fig.canvas.draw()
    styles = plotstyle.bundled_styles()
    boxes, unstyled = [], set()
    for a in fig.axes:
        items = list(a.texts)
        if a.axison:                                  # tick labels of a hidden axis are not drawn
            items += [a.xaxis.label, a.yaxis.label, a.title] + a.get_xticklabels() + a.get_yticklabels()
        for t in items:
            if t.get_text().strip() and t.get_visible():
                boxes.append((t.get_text().replace("\n", " "), t.get_window_extent(r), t.get_fontsize()))
                weight = font_manager.weight_dict.get(t.get_fontweight(), t.get_fontweight())
                if (t.get_fontstyle(), int(weight)) not in styles:
                    unstyled.add((t.get_fontstyle(), int(weight), boxes[-1][0]))
    wpx, hpx = fig.get_size_inches() * fig.dpi
    tight = sorted(set(fig.tight_breaks))
    problems = len(unstyled) + len(tight)
    for style, weight, s in sorted(unstyled):
        # matplotlib would draw it with the nearest style it has, at a different width
        print(f"[{name}] no font file for {style} {weight}: {s!r}")
    for s, share in tight:
        print(f"[{name}] a line break hinges on {abs(1 - share):.1%} of the width ({s!r} fills {share:.1%}): "
              "it may fall elsewhere on another machine")
    for s, b, fs in boxes:
        if fs < MIN_PT - 1e-6:
            print(f"[{name}] font {fs:.1f} pt below {MIN_PT}: {s!r}")
            problems += 1
        if b.x0 < -0.5 or b.y0 < -0.5 or b.x1 > wpx + 0.5 or b.y1 > hpx + 0.5:
            print(f"[{name}] leaves the page: {s!r}")
            problems += 1
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            (s1, b1, _), (s2, b2, _) = boxes[i], boxes[j]
            dx = min(b1.x1, b2.x1) - max(b1.x0, b2.x0)
            dy = min(b1.y1, b2.y1) - max(b1.y0, b2.y0)
            if dx > 1.0 and dy > 1.5 and (s1, s2) not in allow and (s2, s1) not in allow:
                print(f"[{name}] overlap {dx:.0f}x{dy:.0f}px: {s1!r} / {s2!r}")
                problems += 1
    print(f"[{name}] {len(boxes)} text items, {problems} problems")
    return problems


def save(fig, out, name: str) -> None:
    """PNG at 300 dpi for the Word report and PDF (vector), both at the exact size of the figure."""
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png", dpi=plotstyle.DPI)
    fig.savefig(out / f"{name}.pdf")
    plt.close(fig)


__all__ = ["ACCENT", "ACCENT_FILL", "Circle", "FancyArrowPatch", "FancyBboxPatch", "GRID", "INK", "INK2",
           "NEUTRAL", "PAPER", "Polygon", "Rectangle", "SOFT", "SOFT_EDGE", "W", "arrow", "audit", "badge",
           "canvas", "card", "chip", "inset", "label", "lock", "panel_label", "para", "plotstyle", "plt", "rule",
           "save", "text_width", "wrap"]

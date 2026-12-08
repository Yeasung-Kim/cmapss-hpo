"""Shared matplotlib style of the report figures: journal format.

Every figure is drawn at the width of the text block of the report (6.5 in) and saved at exactly
that size, so a font size in points is the size it has on the printed page. Figures carry no
title: what a figure shows is said in its caption (cmapss_hpo.report writes the captions)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

WIDTH = 6.5                               # text block of a US-letter page with 1-inch margins (inches)
DPI = 300
FONT_DIR = Path(__file__).resolve().parent / "fonts"

# Four hues that stay distinguishable in every pairing, including under colour-vision
# deficiency (validated set). Yellow and magenta have low contrast on white, so every
# figure also names the model in a panel label or legend: colour never carries it alone.
MODEL_COLORS = {"rf": "#2a78d6", "xgb": "#008300", "cnn": "#e87ba4", "lstm": "#eda100"}
MODEL_LABELS = {"rf": "Random forest", "xgb": "XGBoost", "cnn": "1D-CNN", "lstm": "LSTM",
                "cnn_phys": "1D-CNN + consistency loss", "lstm_phys": "LSTM + consistency loss"}
NEUTRAL = "#8d8c87"
TEXT = "#000000"
TEXT_2 = "#4a4a48"
GRID = "#e6e5e1"
WARNING = "#c8322b"

_watermark: str | None = None
_fonts_registered = False


def register_fonts() -> None:
    """Make matplotlib draw "Inter" with the files of this repository and with nothing else.
    Inter ships in cmapss_hpo/fonts (SIL Open Font License), so the text of a figure has the same
    shape and size on every machine. An Inter that is installed on the machine is taken off
    matplotlib's list for this session: it may be another version, and it would hide a style that
    is missing here."""
    global _fonts_registered
    if _fonts_registered:
        return
    manager = font_manager.fontManager
    manager.ttflist = [f for f in manager.ttflist if f.name != "Inter"]
    for path in sorted(FONT_DIR.glob("*.otf")):
        manager.addfont(str(path))                         # addfont also clears matplotlib's cache of lookups
    _fonts_registered = True


def bundled_styles() -> set[tuple[str, int]]:
    """(style, weight) of every Inter file in the repository, as matplotlib reads them. Text in any
    other style would silently be drawn with the nearest of these."""
    register_fonts()
    return {(f.style, int(f.weight)) for f in font_manager.fontManager.ttflist if f.name == "Inter"}


def color(model: str) -> str:
    return MODEL_COLORS[model.replace("_phys", "")]


def tint(hex_color: str, amount: float = 0.55) -> str:
    """Mix a colour with white: the lighter tint marks the default configuration."""
    h = hex_color.lstrip("#")
    rgb = [int(h[i:i + 2], 16) for i in (0, 2, 4)]
    mixed = [round(c + (255 - c) * amount) for c in rgb]
    return "#" + "".join(f"{c:02x}" for c in mixed)


def sequential_cmap(reverse: bool = False):
    """One hue from light to dark for magnitudes on maps. Cells without data stay white, so the
    lightest step is tinted enough to tell the two apart."""
    from matplotlib.colors import LinearSegmentedColormap
    stops = ["#dde8f6", "#bdd2ee", "#86aee4", "#3f83d8", "#1b57a8", "#0c2f66"]
    return LinearSegmentedColormap.from_list("sequential", stops[::-1] if reverse else stops).with_extremes(bad="white")


def diverging_cmap():
    """Cool for negative, warm for positive, a neutral grey at zero; cells without data stay white."""
    from matplotlib.colors import LinearSegmentedColormap
    stops = ["#12407f", "#5d93dc", "#e9e8e4", "#e28463", "#9c2f1b"]
    return LinearSegmentedColormap.from_list("diverging", stops).with_extremes(bad="white")


def setup() -> None:
    register_fonts()
    matplotlib.rcdefaults()                # the style does not depend on what was drawn before
    plt.rcParams.update({
        "font.family": ["Inter", "DejaVu Sans"], "font.size": 8.0,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "figure.dpi": 100, "savefig.dpi": DPI,
        # A closed frame in black, ticks outside, no grid.
        "axes.edgecolor": TEXT, "axes.linewidth": 0.6, "axes.labelcolor": TEXT, "text.color": TEXT,
        "axes.spines.top": True, "axes.spines.right": True, "axes.grid": False, "axes.axisbelow": True,
        "xtick.color": TEXT, "ytick.color": TEXT, "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.size": 2.8, "ytick.major.size": 2.8, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.minor.size": 1.6, "ytick.minor.size": 1.6, "xtick.minor.width": 0.5, "ytick.minor.width": 0.5,
        "xtick.major.pad": 2.5, "ytick.major.pad": 2.5,
        "axes.labelsize": 8.0, "axes.labelpad": 3.0, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "axes.titlesize": 8.0, "axes.titleweight": "normal", "axes.titlepad": 4.0,
        "legend.fontsize": 7.5, "legend.frameon": False, "legend.handlelength": 1.7,
        "legend.handletextpad": 0.5, "legend.columnspacing": 1.6, "legend.borderaxespad": 0.4,
        "legend.labelspacing": 0.35,
        "lines.linewidth": 1.3, "lines.markersize": 4.0, "patch.linewidth": 0.6, "hatch.linewidth": 0.5,
        "grid.color": GRID, "grid.linewidth": 0.5,
        "figure.constrained_layout.h_pad": 0.03, "figure.constrained_layout.w_pad": 0.03,
        "svg.fonttype": "path",
    })


def letter(index: int) -> str:
    return f"({chr(ord('a') + index)})"


def panel(ax, index: int, text: str = "", size: float = 8.5) -> None:
    """Label a panel above its upper left corner: the letter in bold, then a short name."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextToPath

    tag = letter(index)
    pad = plt.rcParams["axes.titlepad"]
    ax.annotate(tag, xy=(0, 1), xycoords="axes fraction", xytext=(0, pad), textcoords="offset points",
                ha="left", va="baseline", fontsize=size, fontweight="bold", annotation_clip=False)
    if text:
        family = plt.rcParams["font.family"]
        width = TextToPath().get_text_width_height_descent(
            tag + " ", FontProperties(family=family, weight="bold", size=size), ismath=False)[0]
        ax.annotate(text, xy=(0, 1), xycoords="axes fraction", xytext=(width + 0.05 * size, pad),
                    textcoords="offset points", ha="left", va="baseline", fontsize=size, annotation_clip=False)


def set_watermark(text: str | None) -> None:
    """Text printed across every figure saved from now on (None: no mark). A figure has no title
    that could say it is a rehearsal, so the rehearsal figures carry this mark instead."""
    global _watermark
    _watermark = text


def save(fig, path_without_suffix) -> None:
    """PNG at 300 dpi for the Word report and PDF (vector). Both have the exact size of the figure."""
    if _watermark:
        fig.text(0.5, 0.5, _watermark, ha="center", va="center", rotation=14, fontsize=24, fontweight="bold",
                 color=WARNING, alpha=0.3, zorder=1000).set_in_layout(False)
    fig.savefig(f"{path_without_suffix}.png", dpi=DPI)
    fig.savefig(f"{path_without_suffix}.pdf")
    plt.close(fig)

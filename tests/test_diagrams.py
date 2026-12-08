"""The schematic figures: drawn from the configuration and the training file, in the format of the
data figures, with a layout that does not depend on the machine. The tests that draw the task, the
models and the protocol need the C-MAPSS training file."""
from pathlib import Path

import pytest
from matplotlib import font_manager
from PIL import Image

from cmapss_hpo import config, diagrams, plotstyle
from cmapss_hpo.diagrams import base, consistency_loss, protocol

TRAIN = config.resolve(config.experiment()["data_dir"]) / "train_FD001.txt"
needs_data = pytest.mark.skipif(not TRAIN.exists(), reason="the C-MAPSS training file is not downloaded")


def test_protocol_numbers_follow_the_configuration():
    n = protocol.counts(config.experiment())
    assert (n["studies"], n["trials"], n["configs"], n["fits"], n["reh"], n["folds"]) == (100, 50, 204, 1020, 44, 5)


def test_the_typeface_is_the_one_in_the_repository():
    """Regular, italic, bold and bold italic all ship with the repository, and an Inter that is
    installed on the machine is not used: it could be another version or supply a style that is
    missing here (missing italic files once went unnoticed on a machine that had Inter installed)."""
    plotstyle.setup()
    found = {(style, weight): Path(font_manager.findfont(
        font_manager.FontProperties(family="Inter", style=style, weight=weight), fallback_to_default=False))
        for style in ("normal", "italic") for weight in ("normal", "bold")}
    assert {key: path.name for key, path in found.items()} == {
        ("normal", "normal"): "Inter-Regular.otf", ("normal", "bold"): "Inter-Bold.otf",
        ("italic", "normal"): "Inter-Italic.otf", ("italic", "bold"): "Inter-BoldItalic.otf"}
    listed = [Path(f.fname) for f in font_manager.fontManager.ttflist if f.name == "Inter"]
    assert len(listed) == 4 and all(path.parent == plotstyle.FONT_DIR for path in listed)
    assert plotstyle.bundled_styles() == {("normal", 400), ("normal", 700), ("italic", 400), ("italic", 700)}


def test_a_style_without_a_font_file_is_a_layout_problem(tmp_path, monkeypatch, capsys):
    assert consistency_loss.draw(tmp_path) == 0
    monkeypatch.setattr(plotstyle, "bundled_styles", lambda: {("normal", 400), ("normal", 700)})
    assert consistency_loss.draw(tmp_path) > 0
    assert "no font file for italic 400: 'too fast'" in capsys.readouterr().out


def test_a_line_break_that_hinges_on_the_rasteriser_is_a_layout_problem(tmp_path, monkeypatch, capsys):
    """Text is a fraction of a percent wider or narrower on another machine. A break that would
    move with that is reported; the schematics have none."""
    fig, ax = base.canvas(1.0)
    full = base.text_width(fig, "one two three", 8)
    base.para(ax, 0.1, 0.9, "one two three", full * 1.01, fs=8)           # fits, by 1% of the width
    base.para(ax, 0.1, 0.5, "one two three", full * 1.10, fs=8)           # fits clearly
    assert base.audit(fig, "probe") == 1 and "a line break hinges on" in capsys.readouterr().out
    base.plt.close(fig)

    def lines(scale):
        with monkeypatch.context() as m:
            m.setattr(base, "text_width", lambda fig, s, fs, weight="normal", style="normal":
                      scale * real(fig, s, fs, weight, style))
            drawn = {}
            m.setattr(consistency_loss, "save", lambda fig, out, name: drawn.update(      # it needs no data
                {name: [t.get_text() for a in fig.axes for t in a.texts]}))
            assert consistency_loss.draw(tmp_path) == 0
            return drawn

    real = base.text_width
    assert lines(1.0) == lines(1.01) == lines(0.99)


@needs_data
def test_schematics_are_drawn_without_layout_problems(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path)
    problems = {m.NAME: m.draw(tmp_path / "diagrams") for m in diagrams.MODULES}
    out = capsys.readouterr().out
    assert problems == dict.fromkeys(diagrams.NAMES, 0), out
    # The number of text lines is part of the layout: it must be the same on every machine.
    counts = {line.split("]")[0][1:]: int(line.split("] ")[1].split()[0]) for line in out.splitlines() if "text items" in line}
    assert counts == {"diagram_problem": 62, "diagram_models": 70, "diagram_protocol": 57,
                      "diagram_consistency_loss": 36}
    for name in diagrams.NAMES:
        assert (tmp_path / "diagrams" / f"{name}.pdf").exists()
        assert Image.open(tmp_path / "diagrams" / f"{name}.png").size[0] == round(plotstyle.WIDTH * plotstyle.DPI)
    assert diagrams.main([]) == 0 and "[diagrams] wrote" in capsys.readouterr().out


def test_a_schematic_does_not_inherit_the_style_of_the_data_figures():
    plotstyle.setup()
    fig, _ = base.canvas(1.0)
    rc = base.plt.rcParams
    assert (rc["axes.spines.top"], rc["axes.grid"], rc["axes.edgecolor"]) == (False, True, base.GRID)
    base.plt.close(fig)
    plotstyle.setup()                                     # and the other way round
    assert (rc["axes.spines.top"], rc["axes.grid"], rc["axes.edgecolor"]) == (True, False, plotstyle.TEXT)

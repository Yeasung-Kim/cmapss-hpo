"""Training-data EDA for the report's data section. Never reads the test set.

    python -m cmapss_hpo.eda          # writes results/eda/ (three figures and sensor_variation.csv)

The figures are in the journal format of cmapss_hpo.plotstyle: no title, panels labelled (a), (b), ...
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config, plotstyle
from .data import COLUMNS, add_rul, load_train
from .plotstyle import NEUTRAL, TEXT, WIDTH, diverging_cmap, panel, plt


def main() -> None:
    config.setup_console()
    exp = config.experiment()
    out = config.RESULTS_DIR / "eda"
    out.mkdir(parents=True, exist_ok=True)
    plotstyle.setup()
    cap = exp["rul_cap"]
    train = add_rul(load_train(config.resolve(exp["data_dir"]), exp["subset"]), cap)

    # 1. Why 14 sensors: variation of every setting and sensor on the training data.
    cols = COLUMNS[2:]
    var = pd.DataFrame({"std": train[cols].std(), "unique_values": train[cols].nunique()})
    var["used"] = [c in exp["sensors"] for c in cols]
    var.to_csv(out / "sensor_variation.csv", index_label="column")

    # 2. Why the cap: sensors stay flat until degradation starts, then trend toward failure.
    rng = np.random.default_rng(0)
    units = rng.choice(train["unit"].unique(), size=12, replace=False)
    show = ["s2", "s3", "s4", "s7", "s11", "s12"]
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 3.5), sharex=True, layout="constrained")
    for i, (ax, s) in enumerate(zip(axes.flat, show)):
        for u in units:
            g = train[train["unit"] == u]
            ax.plot(g["rul_true"], g[s], color=NEUTRAL, linewidth=0.6, alpha=0.6)
        ax.axvline(cap, color=TEXT, linewidth=0.8, linestyle="--")
        panel(ax, i, f"Sensor {s[1:]}")
        ax.set_xlim(260, 0)
    for ax in axes[1]:
        ax.set_xlabel("Cycles remaining until failure")
    for ax in axes[:, 0]:
        ax.set_ylabel("Reading")
    plotstyle.save(fig, out / "fig_eda_sensors")

    # 3. The piecewise-linear target for one engine.
    g = train[train["unit"] == train["unit"].min()]
    fig, ax = plt.subplots(figsize=(0.55 * WIDTH, 2.3), layout="constrained")
    ax.plot(g["cycle"], g["rul_true"], color=NEUTRAL, label="Time to failure")
    ax.plot(g["cycle"], g["rul"], color=plotstyle.MODEL_COLORS["rf"], label=f"Training target, capped at {cap}")
    ax.set_xlabel("Cycle")
    ax.set_ylabel("RUL (cycles)")
    ax.legend(loc="upper right")
    plotstyle.save(fig, out / "fig_eda_rul_target")

    # 4. Sensor drift map: when in the life of an engine each sensor starts to move. Readings are
    #    expressed relative to early life (150 or more cycles left), so a healthy engine sits at zero.
    sensors = list(exp["sensors"])
    x_max, early_from = 200, 150
    early = train.loc[train["rul_true"] >= early_from, sensors]
    z = (train[sensors] - early.mean()) / early.std()
    z["rul_true"] = train["rul_true"]
    drift = z[z["rul_true"] <= x_max].groupby("rul_true")[sensors].mean()        # rows: 0 ... x_max cycles left
    order = drift.loc[drift.index <= 5].mean().sort_values(ascending=False).index.to_list()   # rising sensors on top
    n_left = int((train.groupby("unit")["rul_true"].max() >= x_max).sum())
    limit = float(np.ceil(np.abs(drift.to_numpy()).max() * 2) / 2)
    fig, ax = plt.subplots(figsize=(WIDTH, 3.0), layout="constrained")
    im = ax.imshow(drift[order].to_numpy()[::-1].T, aspect="auto", interpolation="nearest", cmap=diverging_cmap(),
                   vmin=-limit, vmax=limit, extent=(x_max + 0.5, -0.5, len(order), 0))
    ax.axvline(cap, color=TEXT, linewidth=0.8, linestyle="--")
    ax.set_yticks(np.arange(len(order)) + 0.5, order)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Cycles remaining until failure")
    ax.set_ylabel("Sensor")
    bar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.015, aspect=22)
    bar.set_label("Mean reading (early-life\nstandard deviations)", fontsize=8)
    bar.ax.tick_params(labelsize=7, length=2)
    bar.outline.set_linewidth(0.5)
    plotstyle.save(fig, out / "fig_eda_sensor_map")
    # Numbers the captions of these figures need (read by cmapss_hpo.report).
    notes = {"rul_cap": cap, "n_engines": int(train["unit"].nunique()), "sensor_panels": show,
             "n_engines_in_sensor_panels": len(units), "map_x_max": x_max, "map_early_from": early_from,
             "n_engines_at_map_x_max": n_left}
    (out / "eda_notes.json").write_text(json.dumps(notes, indent=2), encoding="utf-8")

    lives = train.groupby("unit")["cycle"].max()
    print(f"[eda] engines {len(lives)}, life {lives.min()}-{lives.max()} cycles (median {lives.median():.0f}); "
          f"dropped columns: {', '.join(var.index[~var.used])}")
    print(f"[eda] wrote {out}")


if __name__ == "__main__":
    main()

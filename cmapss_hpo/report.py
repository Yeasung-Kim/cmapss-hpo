"""Collect what goes into the report.

    python -m cmapss_hpo.report             # writes results/report/

The pack holds the figures of the report under their figure numbers, a caption for each of them
and the tables:
  Fig01_... to Fig08_...     figures of the main text (.png at 300 dpi and .pdf)
  FigA01_... to FigA03_...   figures of the appendix
  FigS01_... to FigS09_...   supplementary figures
  captions.md                a caption for every figure, with the numbers of this run filled in
  tables.html, tables.md     the tables (open tables.html in a browser and copy a table into Word)
  contents.csv               which file under results/ each figure is a copy of

It only copies and formats saved outputs: no model is fitted and the test set is not read. The
pack is built from the official evaluation, never from a rehearsal. Run cmapss_hpo.eda,
cmapss_hpo.diagrams and cmapss_hpo.figures first.
"""
from __future__ import annotations

import argparse
import html
import json
import re
import shutil

import pandas as pd

from . import config, figures, tracking
from .diagrams.protocol import counts
from .plotstyle import MODEL_LABELS

PANELS = "(a) the random forest, (b) XGBoost, (c) the 1D-CNN and (d) the LSTM"
SHORT = {"RF": "rf", "XGB": "xgb", "CNN": "cnn", "LSTM": "lstm", "CNN_PHYS": "cnn_phys", "LSTM_PHYS": "lstm_phys"}


# ----------------------------------------------------------------------------- figures
def plan(summary: dict) -> tuple[list, list, list]:
    """(figures of the main text, figures of the appendix, supplementary figures) as (folder under
    results, file stem), in the order of their numbers in the report."""
    models = [m for m in config.MODELS if m in summary["models"]]
    best = figures.best_tuned_model(summary)
    extension = bool(figures._extension_pairs(summary))
    main = [("diagrams", "diagram_problem"), ("diagrams", "diagram_models")]
    if extension:
        main.append(("diagrams", "diagram_consistency_loss"))
    main += [("figures", "fig_convergence"), ("figures", "fig_gain"), ("figures", "fig_importance_landscape"),
             ("figures", "fig_error_by_rul")]
    appendix = [("figures", "fig_cv_vs_test"), ("figures", "fig_pred_vs_true")]
    supplement = [("eda", "fig_eda_sensor_map"), ("diagrams", "diagram_protocol"), ("figures", "fig_random_configs"),
                  ("figures", f"fig_rul_map_{best}")]
    supplement += [("figures", f"fig_rul_map_{m}") for m in models if m != best]
    supplement.append(("figures", "fig_sensor_importance"))
    if extension:
        main.append(("figures", "fig_consistency_sweep"))
        appendix.append(("figures", "fig_consistency"))
        supplement.append(("figures", "fig_rul_map_consistency"))
    return main, appendix, supplement


SECTIONS = {"": "Main text", "A": "Appendix", "S": "Supplementary figures"}


def numbered(main: list, appendix: list, supplement: list) -> list[dict]:
    rows = []
    for prefix, items in (("", main), ("A", appendix), ("S", supplement)):
        for i, (folder, stem) in enumerate(items, start=1):
            short = re.sub(r"^(fig_eda_|fig_|diagram_)", "", stem)
            rows.append({"figure": f"{prefix}{i}", "section": SECTIONS[prefix], "file": f"Fig{prefix}{i:02d}_{short}",
                         "folder": folder, "stem": stem})
    return rows


def captions(exp: dict, summary: dict, rows: list[dict]) -> dict[str, str]:
    """A caption for every figure of the pack, keyed by file stem. The numbers come from the
    configuration and the saved outputs, so a caption cannot disagree with its figure."""
    hpo, fe = exp["hpo"], exp["final_eval"]
    n = counts(exp)
    folds = json.loads(config.resolve(exp["cv"]["folds_file"]).read_text(encoding="utf-8"))["folds"]
    n_train, fold_size = sum(len(f) for f in folds), len(folds[0])
    window, cap, n_sensors = int(exp["window"]), f"{exp['rul_cap']:g}", len(exp["sensors"])
    searches, trials, startup = n["seeds"], n["trials"], int(hpo["n_startup_trials"])
    refits, boot, n_test = len(summary["refit_seeds"]), f"{int(fe['n_bootstrap']):,}", summary["n_test_engines"]
    random_trials = searches * trials
    importance = config.RESULTS_DIR / "figures" / "importance.csv"
    if importance.exists():
        table = pd.read_csv(importance)
        pooled = table[table.model.isin(config.MODELS)].n_pooled_trials
        random_trials = int(pooled.max()) if len(pooled) else random_trials
    rho = next((v["cv_test_spearman"]["n"] for v in summary["models"].values() if "cv_test_spearman" in v), None)
    notes_path = config.RESULTS_DIR / "eda" / "eda_notes.json"
    notes = json.loads(notes_path.read_text(encoding="utf-8")) if notes_path.exists() else {}
    weight = config.search_spaces().get("cnn_phys", {}).get("consistency_weight", {})
    number = {r["stem"]: f"Figure {r['figure']}" for r in rows}
    best = figures.best_tuned_model(summary)
    fleet = number.get(f"fig_rul_map_{best}", "the map of the best model")

    def fleet_map(model: str) -> str:
        return (f"Predicted RUL of {_the(model)} at every observed cycle of the {n_test} test engines. (a) Target "
                f"(true RUL capped at {cap} cycles), predicted RUL of (b) the default and (c) the tuned "
                "configurations, and (d, e) their errors. Each row is one engine, sorted by the RUL at its last "
                "observed cycle, and the predictions are the mean over all fits of a group. The dashed line marks "
                "the RUL cap; red indicates late and blue early predictions.")

    text = {
        "diagram_problem":
            "Remaining useful life (RUL) prediction of turbofan engines and its hyperparameter optimization. "
            f"(a) Input: the engine with the degrading high-pressure compressor (HPC) and three of the {n_sensors} "
            f"sensor channels of one training engine; the shaded band is the {window}-cycle window that forms one "
            "input. (b) Model and tuning loop: a model f maps a window to an RUL estimate, and Optuna proposes its "
            f"hyperparameters λ from the root-mean-square error (RMSE) of {n['folds']}-fold cross-validation (CV) "
            f"for {trials} trials. (c) Output: the {n_train} training engines run to failure, whereas the test "
            "engines stop earlier and their RUL is to be predicted; the training target is the time to failure "
            f"capped at {cap} cycles.",
        "diagram_models":
            f"The four models and their tuned hyperparameters. (a) The two representations of one {window}-cycle "
            f"window: {4 * n_sensors} summary statistics (last value, mean, standard deviation and slope of each "
            "sensor) for the tree ensembles and the z-scored window for the neural networks. (b) Random forest, "
            "XGBoost, one-dimensional convolutional neural network (1D-CNN) and long short-term memory (LSTM) "
            "network. The tags are the hyperparameters tuned by Optuna; Table 1 lists their ranges and defaults.",
        "fig_convergence":
            "Search progress of the tree-structured Parzen estimator (TPE) and random search. Best CV RMSE against "
            f"the number of finished trials for {PANELS}. Lines are the mean of {searches} searches and bands show "
            "± one standard deviation; the band of the first trials extends beyond the axis. The dashed line is the "
            f"CV RMSE of the default configuration, and the dotted line marks the end of the {startup} start-up "
            "trials, which the two samplers share.",
        "fig_gain":
            "Reduction of the test RMSE by hyperparameter optimization. Each dot is one search (mean of "
            f"{refits} refits of its best configuration), and diamonds are the mean of the {searches} searches with "
            f"the 95% confidence interval from {boot} bootstrap resamples of the test engines. The fractions give "
            "the number of searches that improve on the default configuration.",
        "fig_cv_vs_test":
            f"Test RMSE against CV RMSE of the tuned configurations for {PANELS}. Each point is the best "
            f"configuration of one search (mean test RMSE of {refits} refits). ρ is the Spearman correlation over "
            f"the {rho or 'tuned and default'} configurations of a model, including the default, which lies outside "
            "the plotted range (arrow).",
        "fig_importance_landscape":
            "Hyperparameter importance and landscape. (a–d) Importance of each hyperparameter for reaching the best "
            f"10% of the configurations (PED-ANOVA); bars are computed from all {random_trials} random-search trials "
            f"of a model and dots from each of the {searches} searches alone. (e–h) Median CV RMSE of the random "
            "configurations over the two most important hyperparameters; darker cells have a lower error, and "
            "cells with fewer than 3 configurations are left white. Crosses mark the default configuration and "
            "circles the best configuration of each TPE search.",
        "fig_consistency_sweep":
            "Effect of the weight of the consistency loss. (a) Root-mean-square violation of the admissible rate of "
            "change of the predicted RUL (−1 to 0 cycles per cycle) and (b) test RMSE of the tuned 1D-CNN and LSTM "
            f"refit with a fixed weight λ. Points are the mean over the {searches} tuned configurations and error "
            "bars show one standard deviation; open symbols are the networks without the loss. Diamonds show the "
            "networks whose weight was tuned by the search, placed at the median of the chosen weights, and the "
            "ticks above the axis mark the chosen weights.",
        "diagram_protocol":
            "Experimental protocol. (a) Design: the training data are prepared and the default configurations are "
            "scored by cross-validation; Freeze 1 then fixes the search spaces, the defaults, the folds and the "
            f"protocol. (b) Search: {n['studies']} searches (studies in Optuna) of {trials} trials each and a "
            f"rehearsal of the evaluation on {fold_size} held-out training engines; Freeze 2 then fixes the code and "
            f"all searches. (c) Evaluation: {n['fits']:,} fits are scored once on the test set. The bands at the "
            "bottom show which data each phase may read and what is frozen.",
        "diagram_consistency_loss":
            "Degradation-consistency loss. (a) The same network predicts the RUL from two windows of one engine "
            "that end one cycle apart. (b) The penalty is zero while the change Δ of the predicted RUL per cycle "
            "lies between −1 and 0 and grows quadratically outside this range. (c) The penalty is added to the mean "
            "squared error (MSE) with the weight λ"
            + (f", which is tuned on a logarithmic scale from {weight['low']:g} to {weight['high']:g}." if weight
               else "."),
        "fig_eda_sensor_map":
            f"Sensor drift toward failure in the training data. Mean reading of the {n_sensors} sensors over the "
            f"{n_train} training engines against the number of cycles remaining until failure, in standard "
            f"deviations of the readings at {notes.get('map_early_from', 150)} or more remaining cycles. The dashed "
            f"line marks the RUL cap of {cap} cycles.",
        "fig_random_configs":
            "Performance of random configurations. Cumulative distribution of the CV RMSE of the "
            f"{random_trials} random-search configurations of {PANELS}. The dashed line is the default "
            "configuration; the worst 5% of the configurations are not shown.",
        "fig_pred_vs_true":
            f"Predicted and true RUL of the {n_test} test engines at their last observed cycle for "
            f"{_the(best) if best else 'the best model'}, sorted by true RUL. Points are the mean over all fits of "
            "the default and of the tuned (TPE) configurations.",
        "fig_error_by_rul":
            f"Test RMSE by range of true RUL for {PANELS}, mean over all fits of the default and of the tuned (TPE) "
            "configurations. n is the number of test engines in a range. The annotation in each panel gives the "
            "share of late predictions (predicted RUL above the true RUL) of the default and of the tuned "
            "configurations.",
        "fig_sensor_importance":
            "Permutation importance of the sensors. Increase of the RMSE over all observed cycles of the test "
            "engines when the readings of one sensor are shuffled, for the default and the tuned configurations of "
            "each model (mean over all fits).",
        "fig_consistency":
            "Predicted RUL over the observed life of test engines with and without the consistency loss, for the "
            "1D-CNN (top) and the LSTM (bottom). (a–c, e–g) The three test engines observed closest to failure, one "
            "fit each of the tuned network and of the tuned network with the consistency loss. (d, h) Cumulative "
            "distribution of the change of the predicted RUL per cycle over all steps of all test engines and all "
            "fits; the shaded band is the admissible range of −1 to 0 cycles per cycle.",
        "fig_rul_map_consistency":
            "Predicted RUL and error at every observed cycle of the test engines for one fit of the tuned network "
            "(a, c, e, g) without and (b, d, f, h) with the consistency loss, for the 1D-CNN (top) and the LSTM "
            f"(bottom). Rows, dashed line and colors as in {fleet}.",
    }
    for m in config.MODELS:
        text[f"fig_rul_map_{m}"] = fleet_map(m)
    return text


def _the(model: str) -> str:
    label = MODEL_LABELS[model]
    return label if model == "xgb" else f"the {label[0].lower() + label[1:] if model == 'rf' else label}"


# ----------------------------------------------------------------------------- tables
def _minus(text: str) -> str:
    """A true minus sign in front of numbers (the saved tables use the hyphen)."""
    return re.sub(r"(?<![\w.])-(?=\d)", "−", text)


def _value(v) -> str:
    if v is None:
        return "none"
    if isinstance(v, bool):
        return "yes" if v else "no"
    return f"{v:g}" if isinstance(v, (int, float)) else str(v)


def table_search_spaces() -> pd.DataFrame:
    spaces, defaults = config.search_spaces(), config.baselines()
    rows = []
    for m in config.MODELS:
        for i, (name, spec) in enumerate(spaces[m].items()):
            if spec["type"] == "categorical":
                values, scale = ", ".join(_value(c) for c in spec["choices"]), "choice"
            else:
                values = f"{_value(spec['low'])} to {_value(spec['high'])}"
                if spec.get("step"):
                    values += f", step {_value(spec['step'])}"
                scale = ("log" if spec.get("log") else "linear") + (", integer" if spec["type"] == "int" else "")
            default = defaults[m].get(name)
            rows.append({"Model": MODEL_LABELS[m] if i == 0 else "", "Hyperparameter": name,
                         "Range or choices": values, "Scale": scale,
                         "Default": "none (no limit)" if default is None else _value(default)})
    extra = {name: spec for ext, base in config.EXTENSIONS.items()
             for name, spec in spaces.get(ext, {}).items() if name not in spaces[base]}
    for name, spec in extra.items():
        rows.append({"Model": "1D-CNN and LSTM with the consistency loss", "Hyperparameter": name,
                     "Range or choices": f"{_value(spec['low'])} to {_value(spec['high'])}",
                     "Scale": "log" if spec.get("log") else "linear", "Default": "none (base network)"})
    return pd.DataFrame(rows)


def table_results(summary: dict) -> pd.DataFrame:
    def pm(mean, std) -> str:
        return f"{mean:.2f}" if std is None or pd.isna(std) else f"{mean:.2f} ± {std:.2f}"

    rows = []
    for m, entry in summary["models"].items():
        first = True
        for g, label in (("default", "Default"), ("tpe", "TPE"), ("random", "Random search")):
            s = entry["groups"].get(g)
            if s is None:
                continue
            cmp = entry["comparisons"].get(f"default_vs_{g}")
            spread = s["between_refit_std"] if g == "default" else s["between_search_std"]
            rows.append({
                "Model": MODEL_LABELS[m] if first else "", "Configuration": label,
                "CV RMSE": pm(s["cv_rmse_mean"], s["cv_rmse_std"]),
                "Test RMSE": pm(s["mean"]["rmse"], spread),
                "Test RMSE, capped truth": f"{s['mean']['rmse_capped_truth']:.2f}",
                "NASA score": f"{s['mean']['nasa_score']:.0f}",
                "ΔRMSE vs default [95% CI]": "" if cmp is None else _minus(
                    f"{cmp['delta']:+.2f} [{cmp['ci_low']:+.2f}, {cmp['ci_high']:+.2f}]"),
                "Improved": "" if cmp is None else f"{cmp['n_improved']}/{cmp['n']}",
                "Compute per search (min)": "" if g == "default" else f"{s['compute_min_per_search']:.1f}"})
            first = False
    return pd.DataFrame(rows)


def saved_table(path) -> pd.DataFrame:
    """A table the evaluation wrote, with full model names and true minus signs."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    names = df["Model"].map(lambda v: MODEL_LABELS.get(SHORT.get(v, v), v))
    df["Model"] = names.where(names != names.shift(), "")
    return df.map(_minus)


def tables(exp: dict, summary: dict, src) -> list[tuple[str, str, pd.DataFrame]]:
    n, refits = counts(exp), len(summary["refit_seeds"])
    found = [("Table 1", "Search space and default value of every tuned hyperparameter. The networks with the "
              "consistency loss use the search space of their base network and the weight of the loss.",
              table_search_spaces()),
             ("Table 2", "Cross-validation (CV) and test performance of the default and the tuned configurations. "
              f"Tuned rows are the mean over {n['seeds']} searches and {refits} refits of the best configuration of "
              "each search (± standard deviation across the searches; for the default, across the refits). The test "
              f"RMSE is measured against the true RUL and, for comparison with the literature, against the RUL "
              f"capped at {exp['rul_cap']:g} cycles. ΔRMSE is the test RMSE of the default minus that of the tuned "
              f"configurations, with the 95% confidence interval from {int(exp['final_eval']['n_bootstrap']):,} "
              "bootstrap resamples of the test engines.", table_results(summary))]
    if (src / "table_samplers.csv").exists():
        found.append(("Table 3", f"Paired comparison of TPE and random search over {n['seeds']} seeds (Wilcoxon "
                      "signed-rank test). A positive difference of the test RMSE means that TPE is better.",
                      saved_table(src / "table_samplers.csv")))
    if (src / "table_consistency.csv").exists():
        found.append(("Table A1", "Tuned networks without and with the consistency loss (mean ± standard deviation "
                      f"over {n['seeds']} searches; p from the Mann-Whitney U test).",
                      saved_table(src / "table_consistency.csv")))
    return found


def to_markdown(df: pd.DataFrame) -> str:
    head = "| " + " | ".join(df.columns) + " |\n| " + " | ".join("---" for _ in df.columns) + " |\n"
    return head + "\n".join("| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False))


def to_html(items) -> str:
    style = ("body{font-family:Arial,Helvetica,sans-serif;font-size:10pt;margin:24px}"
             "table{border-collapse:collapse;margin:0 0 28px 0}"
             "th,td{border:1px solid #000;padding:3px 7px;text-align:center;vertical-align:top}"
             "th:first-child,td:first-child,th:nth-child(2),td:nth-child(2){text-align:left}"
             "caption{caption-side:top;text-align:left;padding:0 0 6px 0}")
    parts = [f"<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\"><title>Tables of the report</title>"
             f"<style>{style}</style></head><body>"]
    for label, caption, df in items:
        parts.append(f"<table><caption><b>{html.escape(label)}.</b> {html.escape(caption)}</caption>")
        parts.append("<tr>" + "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns) + "</tr>")
        parts += ["<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in row) + "</tr>"
                  for row in df.itertuples(index=False)]
        parts.append("</table>")
    parts.append("</body></html>\n")
    return "\n".join(parts)


# ----------------------------------------------------------------------------- CLI
def main(argv=None) -> int:
    config.setup_console()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--partial", action="store_true",
                    help="write the pack although figures are missing (dry runs on small data)")
    args = ap.parse_args(argv)

    results, src = config.RESULTS_DIR, config.RESULTS_DIR / "test_eval"
    if not (src / "summary.json").exists():
        raise SystemExit("[report] results/test_eval/summary.json is missing: the pack is built from the test "
                         "evaluation, which has not finished.")
    summary = tracking.read_json(src / "summary.json")
    drawn = results / "figures" / "source.json"
    source = tracking.read_json(drawn) if drawn.exists() else {}
    if (summary.get("mode"), source.get("mode"), source.get("manifest_hash")) != ("official", "official",
                                                                                   summary.get("manifest_hash")):
        raise SystemExit("[report] the figures in results/figures were not drawn from the test evaluation "
                         "(a rehearsal is not a result). Run: python -m cmapss_hpo.figures")
    exp = config.experiment()
    rows = numbered(*plan(summary))
    missing = [f"results/{r['folder']}/{r['stem']}.png" for r in rows
               if not (results / r["folder"] / f"{r['stem']}.png").exists()]
    if missing and not args.partial:
        print("[report] these figures do not exist yet:\n  " + "\n  ".join(missing), flush=True)
        raise SystemExit("[report] nothing was written. Run cmapss_hpo.eda, cmapss_hpo.diagrams and "
                         "cmapss_hpo.figures first.")

    out = results / "report"
    out.mkdir(parents=True, exist_ok=True)
    for old in list(out.glob("Fig*.png")) + list(out.glob("Fig*.pdf")):      # no file of an earlier numbering stays
        old.unlink()
    text = captions(exp, summary, rows)
    lines = ["# Figure captions", "",
             "Drafts with the numbers of this run filled in. The figures carry no title: these captions say what "
             "they show.", ""]
    section = None
    for r in rows:
        source_png = results / r["folder"] / f"{r['stem']}.png"
        r["source"] = f"results/{r['folder']}/{r['stem']}.png"
        r["written"] = source_png.exists()
        if not r["written"]:
            continue
        for suffix in (".png", ".pdf"):
            if (results / r["folder"] / f"{r['stem']}{suffix}").exists():
                shutil.copyfile(results / r["folder"] / f"{r['stem']}{suffix}", out / f"{r['file']}{suffix}")
        if section != r["section"]:
            section = r["section"]
            lines += [f"## {section}", ""]
        lines += [f"**Figure {r['figure']}.** {text[r['stem']]}", "", f"File: `{r['file']}.png`", ""]
    (out / "captions.md").write_text("\n".join(lines), encoding="utf-8")
    pd.DataFrame([{"figure": f"Figure {r['figure']}", "file": f"{r['file']}.png", "source": r["source"]}
                  for r in rows if r["written"]]).to_csv(out / "contents.csv", index=False)

    items = tables(exp, summary, src)
    (out / "tables.html").write_text(to_html(items), encoding="utf-8")
    (out / "tables.md").write_text("# Tables\n\n" + "\n\n".join(
        f"**{label}.** {caption}\n\n{to_markdown(df)}" for label, caption, df in items) + "\n", encoding="utf-8")
    n_written = sum(r["written"] for r in rows)
    note = f" ({len(missing)} missing)" if missing else ""
    print(f"[report] {n_written} figures{note}, {len(items)} tables and the captions are in {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

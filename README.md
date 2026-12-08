# Automated Hyperparameter Optimization for Turbofan Engine RUL Prediction

MAE 551 final project (Fall 2026), Yeasung Kim and Jacob Koglmeier, Arizona State University.

How much does automated hyperparameter optimization improve remaining-useful-life (RUL)
prediction on NASA C-MAPSS FD001 over default configurations, for a random forest, XGBoost, a
1D-CNN and an LSTM, and how much of that improvement survives when the search is repeated?

This repository holds the code, the study plan ([PROTOCOL.md](PROTOCOL.md)), the search databases
and the saved results behind every number, figure and table of the report.

## Main result

Test RMSE in cycles on the 100 test engines of FD001. Each value is a mean over 5 refits; the
tuned values are also means over 10 searches with the tree-structured Parzen estimator (TPE).
ΔRMSE is default minus tuned, with a 95% bootstrap interval over the test engines.

| Model | Default | Tuned | ΔRMSE [95% CI] | Cost of one search (min) |
| --- | --- | --- | --- | --- |
| Random forest | 13.41 | 13.03 | 0.38 [−0.21, 0.99] | 55.8 |
| XGBoost | 15.47 | 13.03 | 2.44 [1.12, 3.76] | 10.7 |
| 1D-CNN | 16.69 | 15.39 | 1.30 [0.46, 2.12] | 44.6 |
| LSTM | 15.77 | 15.00 | 0.77 [−0.42, 1.90] | 84.4 |

The full table, with random search and the networks with the consistency loss, is
`results/test_eval/table1.md`.

## Design in brief

- **Data:** C-MAPSS FD001. Target `min(T_end − t, 125)`. Input: the last 30 cycles of 14 sensors.
  The networks read the raw window; the trees read last value, mean, std and slope per sensor.
- **Validation:** five fixed engine-disjoint folds; mean fold RMSE is the search objective.
- **Search:** Optuna 5.0, 50 trials per search, TPE and random search, 10 independent searches
  (sampler seeds 0–9) per model and sampler: 80 studies, 4,000 trials. No pruning.
- **Extension:** the two networks with a degradation-consistency loss, 10 TPE searches each
  (20 more studies, 1,000 trials).
- **Tracking:** Weights & Biases, one run per study (full history) plus one run per trial for seed 0.
- **Final evaluation:** the default and the best configuration of every search are refit on all
  100 training engines with 5 seeds and scored once on the official test set.

## 1. Setup

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch                     # use the pytorch.org command for your CUDA version
pip install -r requirements.txt
python scripts/download_data.py       # downloads FD001 from NASA and checks SHA-256
```

## 2. Quick check

```bash
python -m pytest -q                               # 78 tests, about two minutes
python -m cmapss_hpo.hpo --model xgb --smoke      # two short trials, saves nothing
```

The saved results are enough to redraw every figure and table without running a search:

```bash
python -m cmapss_hpo.eda          # figures of the training data
python -m cmapss_hpo.diagrams     # schematic figures
python -m cmapss_hpo.figures      # figures of the searches and of the test evaluation
python -m cmapss_hpo.report       # results/report/: figures under their numbers, captions, tables
```

## 3. How the study was run

| Step | Command | Result |
| --- | --- | --- |
| 1 | `python -m cmapss_hpo.gpu_check` | device, determinism and time estimate; writes `results/env/` |
| 2 | `python -m cmapss_hpo.eda` | `results/eda/`: sensor variation table, sensor trends, sensor drift map, RUL target figure |
| 3 | `python -m cmapss_hpo.baseline --model all` | `results/baseline_cv_{rf,xgb,cnn,lstm}.json` |
| 4 | commit, `git tag freeze-1` | **Freeze 1**: configs, folds and protocol are fixed |
| 5a | `python -m cmapss_hpo.run_all --models rf xgb` | CPU track: 40 studies |
| 5b | `python -m cmapss_hpo.run_all --models cnn lstm --jobs 3` | GPU track: 40 studies, 3 at a time |
| 5c | `python -m cmapss_hpo.run_all --models cnn_phys lstm_phys --samplers tpe --jobs 3` | the networks with the consistency loss: 20 studies |
| 6 | `python -m cmapss_hpo.evaluate --rehearsal --models rf xgb cnn lstm cnn_phys lstm_phys --hpo-seeds 0 1 --refit-seeds 0 --wandb-mode disabled`, then `python -m cmapss_hpo.figures --source rehearsal` | dry run of the final step on held-out **training** engines |
| 7 | commit, `git tag freeze-2` | **Freeze 2**: code and studies are fixed |
| 8 | `python -m cmapss_hpo.evaluate --confirm-freeze --models rf xgb cnn lstm cnn_phys lstm_phys`, then `python -m cmapss_hpo.figures` | the single test evaluation: `results/test_eval/` and all figures |
| 9 | `python -m cmapss_hpo.diagrams`, then `python -m cmapss_hpo.report` | `results/report/` |

`python -m cmapss_hpo.run_all --status` shows the progress of every study, and every result file
records the commit it was produced with. To repeat the study without touching the saved results,
set the environment variable `CMAPSS_HPO_RESULTS_DIR` to an empty folder.

This repository is a snapshot of our working repository, taken after the final evaluation. The
tags `freeze-1` and `freeze-2` and the commit ids recorded in the result files belong to the
working repository, so the gates `freeze` and `final` cannot be repeated in this copy.

<details>
<summary>Notes on long runs</summary>

- **Gates.** `python -m cmapss_hpo.gate studies`, `rehearsal`, `freeze` and `final` print PASS or
  FAIL for the conditions of steps 5 to 8 and exit with code 1 on a failure: every study complete
  under the registered protocol; the rehearsal finished, sane and drawn; the repository clean and
  tagged `freeze-2` with no test evaluation started; the test evaluation finished once on that
  commit. They read study databases, git and saved outputs, never the test files.
- **Interruptions are safe.** Ctrl-C stops `run_all` and its studies; a reboot does no harm
  either. Run the same `run_all` command again: finished studies are skipped and an interrupted
  study continues exactly where it stopped (the trial that was cut off is proposed again and
  counted as "interrupted", not as failed). If a study reports an inconsistent checkpoint, rerun
  it from scratch with `python -m cmapss_hpo.hpo --model M --sampler S --seed K --restart`.
- **Order.** `run_all` works seed by seed, so stopping early still leaves complete sets for the
  first seeds. To use fewer searches, shorten `hpo.sampler_seeds` in `configs/experiment.yaml`
  before the evaluation.
- **W&B.** Run `wandb login` once and set `wandb.entity` in `configs/experiment.yaml`. An outage
  does not stop a search: the Optuna database holds every trial, and a study whose W&B run is
  missing is logged the next time the same `run_all` command runs. To avoid the network entirely,
  add `--wandb-mode offline` and upload later with `wandb sync --sync-all`.
- **Two machines.** Each study is one file in `results/studies/`; copy the `.db` files to combine.
- **Timing.** Run the `rf` and `xgb` studies one at a time (`--jobs 1`, the default): each already
  uses every CPU core. When the GPU track runs at the same time, give the CPU track `--n-jobs N`
  with N a few below the number of physical cores. Reported compute times describe the machine
  as it was used.
- **Evaluation.** The test set is evaluated once, for all six model keys; the studies of the
  consistency loss must be complete before Freeze 2. The evaluation runs 1,020 fits (420 for the
  four models, 100 for the networks with the loss, 500 for the sweep of the loss weight), and
  `--resume` continues it if it stops. Every fit also predicts the RUL at each observed cycle of
  the test engines and records how much its error grows when one sensor at a time is shuffled.

</details>

## 4. Rules that keep the comparison fair

1. `configs/`, `data/folds.json` and `PROTOCOL.md` are committed before the first study. Every
   baseline and study stores a fingerprint of the settings; results with another fingerprint are
   refused.
2. Only `evaluate --confirm-freeze` reads the test set, after checking every baseline and study.
   It records its start in `results/test_eval/LOCK.json` and does not run twice.
3. Every model gets the same budget: 50 trials per search, 10 searches per sampler.
4. The test set never feeds early stopping or model selection.

## 5. Figures and tables of the report

`python -m cmapss_hpo.report` collects the figures under their numbers in the report, with a
caption for each (`captions.md`) and the tables (`tables.md`, `tables.html`). Figures S1 to S9 are
the supplementary figures that the report cites; `docs/Supplementary_Figures.pdf` holds them in
one file.

| In the report | File in `results/report/` | Drawn by |
| --- | --- | --- |
| Fig. 1 | `Fig01_problem` | `diagrams` |
| Fig. 2 | `Fig02_models` | `diagrams` |
| Fig. 3 | `Fig03_consistency_loss` | `diagrams` |
| Fig. 4 | `Fig04_convergence` | `figures` |
| Fig. 5 | `Fig05_gain` | `figures` |
| Fig. 6 | `Fig06_importance_landscape` | `figures` |
| Fig. 7 | `Fig07_error_by_rul` | `figures` |
| Fig. 8 | `Fig08_consistency_sweep` | `figures` |
| Fig. A1 | `FigA01_cv_vs_test` | `figures` |
| Fig. A2 | `FigA02_pred_vs_true` | `figures` |
| Fig. A3 | `FigA03_consistency` | `figures` |
| Fig. S1 | `FigS01_sensor_map` | `eda` |
| Fig. S2 | `FigS02_protocol` | `diagrams` |
| Fig. S3 | `FigS03_random_configs` | `figures` |
| Figs. S4–S7 | `FigS04_rul_map_xgb`, `FigS05_rul_map_rf`, `FigS06_rul_map_cnn`, `FigS07_rul_map_lstm` | `figures` |
| Fig. S8 | `FigS08_sensor_importance` | `figures` |
| Fig. S9 | `FigS09_rul_map_consistency` | `figures` |
| Table 1 | `tables.md` (from `configs/search_spaces.yaml` and `configs/baselines.yaml`) | `report` |
| Table 2 | `tables.md` (from `results/test_eval/summary.json`; `table1.md` there has more columns) | `report` |
| Table 3 | `tables.md` (from `results/test_eval/table_samplers.csv`) | `report` |
| Table A1 | `tables.md` (from `results/test_eval/table_consistency.csv`) | `report` |

Algorithm 1 of the report names the functions that carry out each step: `suggest`, `objective`
and `main` in `hpo.py`, `run_cv` in `cv.py`, `fit_tree` in `models.py`, `train_nn` in `nn.py`,
`fit_predict` and `analyse` in `evaluate.py`, and the statistics in `metrics.py`.

**Figure format.** Every figure is 6.5 in wide (the text block of the report), saved at exactly
that size as PNG (300 dpi) and PDF, with no title and with its panels labelled (a), (b), ... The
typeface is Inter, which ships in `cmapss_hpo/fonts/` (SIL Open Font License), so the figures look
the same on every machine. A figure drawn from a rehearsal carries the mark "REHEARSAL: not
results" across the page.

## 6. Other outputs

| Content | File |
| --- | --- |
| Every search with its test score | `results/test_eval/searches.csv` |
| Intervals, RUL-range errors, variance components | `results/test_eval/summary.json` |
| Summary of the searches, hyperparameter importance | `results/figures/hpo_summary.csv`, `importance.csv` |
| Sweep of the weight of the consistency loss | `results/test_eval/sweep.csv` |
| The tuned weight, its importance and its landscape | `results/figures/fig_consistency_weight`, `fig_importance_landscape_consistency` |
| Predictions at every observed test cycle | `results/test_eval/fits/*.npz` (`traj`), `trajectory_index.csv` |
| Permutation importance of the sensors | `results/test_eval/sensor_importance.csv` |
| Search databases | `results/studies/*.db` (one SQLite file per study) |
| Environment | `results/env/environment.json`, `pip_freeze.txt` |
| Parallel coordinates, grouped convergence curves | W&B project |

## 7. Reference values

Default-configuration 5-fold CV on a 2-core CPU (model seed 0). The tree models should
reproduce these closely on any machine; the networks can differ by a few tenths.

| Model | Default CV RMSE | 5-fold time on 2 CPU cores |
| --- | --- | --- |
| Random forest | 14.03 | about 2 min |
| XGBoost | 14.42 | about 3 s |
| 1D-CNN | 16.07 | about 40 s |
| LSTM | 14.25 | about 3 min |

Values far from these point to a problem worth checking (data files, package versions, labels)
before any study is launched.

## 8. Repository layout

```text
PROTOCOL.md          the registered plan and its amendment log
configs/             experiment.yaml, baselines.yaml, search_spaces.yaml
data/folds.json      engine ids per CV fold
cmapss_hpo/
  data.py            loading, hash check, RUL labels, causal windows, tree features, folds, scaling
  nn.py, models.py   CNN, LSTM, training loop, consistency loss; RF and XGBoost builders
  cv.py              engine-level cross-validation shared by baselines and trials
  baseline.py        default configurations on the CV folds
  hpo.py             one study (model, sampler, seed) with exact resume
  run_all.py         the whole grid of studies
  evaluate.py        preflight, lock and the one-time test evaluation (and --rehearsal)
  gate.py            go/no-go checks before and after the test evaluation
  studies.py         convergence, pooled random search, importance, summary table
  figures.py, eda.py data figures of the report
  plotstyle.py       the figure style: size, typeface, colours, panel labels
  diagrams/          schematic figures: task, models, protocol, consistency loss
  report.py          the report pack: numbered figures, captions, tables
  fonts/             Inter (regular, italic, bold, bold italic) with its licence
  metrics.py         RMSE, MAE, NASA score, bootstrap intervals, search statistics
  tracking.py        protocol fingerprint, run metadata, W&B helpers
  gpu_check.py       device, determinism and timing check
scripts/             download_data.py
tests/               78 tests: leakage, labels, scaling, resume, protocol, W&B outage, evaluation lock, maps, gates,
                     figure format, schematics, report pack
docs/                Supplementary_Figures.pdf (Figs. S1 to S9 of the report)
results/             saved outputs; they back every number in the report
```

## Data

NASA Prognostics Center of Excellence, *CMAPSS Jet Engine Simulated Data*,
<https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data>. Saxena, Goebel, Simon and
Eklund (2008), "Damage propagation modeling for aircraft engine run-to-failure simulation", PHM08.

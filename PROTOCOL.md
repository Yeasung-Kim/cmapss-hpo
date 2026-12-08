# Protocol (version 2, 2026-11-17)

This file is the pre-registered plan: what is run, what is compared, and how the results are
analysed. It is fixed at Freeze 1, before any official study runs. Section 10 lists every change
made since the first design (2026-11-09) and why. No official study had been run and the test set
had not been read when version 2 was written. Items 19–21 of section 10 were added on 2026-11-19,
after version 2 had been packaged: they add secondary evaluation outputs and the analysis plan of
extension E, change nothing a study depends on (the study fingerprint is unchanged), and were fixed
before any official study had run and before the test set was read. Item 22 was added on
2026-11-20, after Freeze 1 and while the official studies were running: it adds descriptive maps
without tests, changes nothing a study or a fit depends on, and was fixed without using any result
of the official studies and before the test set was read. Item 23 was added on 2026-11-25, after
the single test evaluation: it changes how the saved results are drawn and collected for the
report, not what was computed or how it is analysed. Item 24 was added on 2026-12-07 with the
final report: it changes which figures the report pack holds and how they are numbered.

## 1. Questions

**Main question.** Under a fixed budget of 50 finished trials per search, how much does
hyperparameter tuning improve official-test RUL prediction over pre-specified default
configurations for four model pipelines (Random Forest, XGBoost, 1D-CNN, LSTM) on C-MAPSS FD001,
and how consistent is that improvement across 10 independent searches and 5 refit seeds?

Secondary questions:

1. **SQ1, who benefits?** How does the gain differ between the four pipelines? The answer is
   conditional on the chosen defaults, search spaces and budget.
2. **SQ2, what matters?** Which hyperparameters are associated with good configurations
   (exploratory importance analysis on random-search trials)?
3. **SQ3, does it help where it matters?** Does tuning for RMSE also improve the NASA score, the
   share of late predictions and the error near failure (true RUL ≤ 30)?
4. **SQ4, is the search algorithm responsible?** Does TPE find better configurations than random
   search with the same budget?

Hypotheses, stated before any result:

- **H1.** The relative gain is larger for the networks than for XGBoost, and smallest for Random
  Forest, whose gain may be indistinguishable from zero.
- **H2.** The learning rate is the most important hyperparameter of XGBoost and of both networks;
  `max_features` and `min_samples_leaf` matter most for Random Forest.
- **H3 (descriptive).** We compare relative improvements in cross-validation and on the test set.
  The two evaluations differ in target capping, sampling unit and refit conditions, so a
  discrepancy does not by itself identify over-fitting to the cross-validation objective.
- **H4.** TPE reaches a lower cross-validation RMSE than random search after 50 trials, with a
  smaller difference on the test set.
- **H5 (extension E).** A network trained with the degradation-consistency loss gives predictions
  that change more plausibly from cycle to cycle on the test engines (a lower violation of the
  admissible rate) than the tuned network without it, at a test RMSE that is not worse. Its effect
  on late predictions and on the NASA score is examined without a directional hypothesis.

## 2. Data and preprocessing

| Item | Choice |
| --- | --- |
| Data | NASA C-MAPSS FD001: 100 run-to-failure training engines, 100 truncated test engines. Files are checked against pinned SHA-256 hashes every time they are loaded. |
| Target | `rul_true = T_end − t` (0 at the last cycle); training target `min(rul_true, 125)`. The cap is fixed. |
| Sensors | 14: s2, s3, s4, s7, s8, s9, s11, s12, s13, s14, s15, s17, s20, s21. The other 7 sensors have at most 2 distinct values in the training data. The 3 operational settings are not inputs: FD001 has a single operating condition (setting 3 is constant; settings 1 and 2 only fluctuate around one operating point). |
| Windows | Length 30, stride 1, causal: the window ending at cycle t holds cycles t−29 … t; the label is the target at t. |
| Network input | The raw 30 × 14 window, z-scored per sensor with statistics (computed in float64) from the rows of the training engines of the current fold, or of all 100 engines in the final refit. |
| Tree input | Per sensor: last value, mean, standard deviation and least-squares slope over the same window (56 features, unscaled). This is a compressed view of the window the networks read; the representation is part of each pipeline. |
| Never inputs | Engine id, cycle number, anything computed from `T_end`. |
| Validation | Five fixed engine-disjoint folds of 20 engines (random partition, seed 0, stored in `data/folds.json`), identical for every model, baseline and trial. |
| CV score | Mean over the five folds of the RMSE over all windows of the validation engines, against the capped target. |
| Predictions | Clipped to [0, 125] for every model. |

## 3. Models and defaults

Defaults are in `configs/baselines.yaml`. Random Forest and XGBoost use their library defaults,
written out explicitly (verified to reproduce `RandomForestRegressor()` and `XGBRegressor()`).
The networks have no library default; theirs are pre-registered practitioner defaults.

- **Random Forest** (scikit-learn), **XGBoost** (`tree_method="hist"`), on the 56 window features.
- **1D-CNN:** [Conv1d → ReLU] × n layers with "same" padding → flatten → dropout → dense → 1.
- **LSTM:** stacked LSTM layers (optionally bidirectional) with dropout between layers → final
  hidden state(s) → dropout → dense → 1.
- **Shared network recipe:** Adam, MSE on RUL/125, gradient-norm clipping at 5, at most 100
  epochs, early stopping with patience 10 on the validation fold (best weights restored).

Search spaces are in `configs/search_spaces.yaml`: 4 hyperparameters for Random Forest, 7 each for
XGBoost, the CNN and the LSTM. Every default lies inside its search space.

## 4. Search protocol

| Item | Choice |
| --- | --- |
| Budget | 50 finished trials per search. |
| Samplers | Optuna 5.0 `TPESampler(seed, n_startup_trials=10)` (multivariate TPE, the v5 default) and `RandomSampler(seed)`. |
| Replication | 10 independent searches (sampler seeds 0–9) per model and sampler: 80 studies, 4,000 trials. Searches of the two samplers with the same seed start from the same 10 random trials. |
| Model seed | 0 inside every trial and baseline, so trials differ only by hyperparameters. |
| Pruning | None in the main studies: every trial is evaluated on all five folds, for all four models. |
| Diverged training | A fold whose network produces non-finite predictions is scored as a constant predictor at the training-fold mean. The trial keeps a finite value and counts toward the budget. |
| Failed trials | A trial that raises an error is recorded as failed and does not count toward the budget; the study stops, and proposes the same configuration again when it is rerun. A trial cut off by an interruption (restart, Ctrl-C) is recorded separately and is also proposed again. Counts of failed, interrupted and diverged trials are reported. |
| Resume | The sampler's random state is saved after every trial and restored on resume, so an interrupted search proposes exactly what the uninterrupted search would have (tested). A study whose checkpoint is missing or inconsistent is not continued; it is restarted from trial 0. |
| Protocol check | Every baseline and study stores a fingerprint of the settings in sections 2–4, the default configurations, the search spaces, the fold assignment and the data hashes. Results with a different fingerprint are refused instead of being combined. |
| Cost | Reported as the summed cross-validation fitting time of the completed trials of a search (logging overhead excluded), together with the hardware. Equal trial budgets are not equal compute budgets. |

## 5. Tracking

Weights & Biases records; it makes no decisions. Each study logs one run holding its full
history (best CV RMSE after each trial), grouped by model and sampler, which gives mean
convergence curves with their spread across searches. The searches with sampler seed 0
additionally log one run per trial for parallel-coordinate plots. Baselines and the final
evaluation log one run each. A W&B outage neither stops nor changes a search: the Optuna
database is the record of every trial, a per-trial run that cannot be started is skipped, and a
study-level run that could not be logged is logged later from the database.

## 6. Final evaluation (after Freeze 2)

1. **Preflight, without the test set.** Every baseline and study must exist, carry the current
   fingerprint, hold exactly the registered number of finished trials and have no running trial.
2. **Lock.** The frozen list of configurations is written to `results/test_eval/LOCK.json` with
   status "started" before the test set is read.
3. **Refits.** For each model: the default configuration and the best configuration of each of
   the 20 searches are refit on all 100 training engines with refit seeds 0–4 (420 fits; with
   extension E another 100 fits for its 20 searches and 500 for the weight sweep). Networks
   train for a fixed number of epochs, the median best epoch of that configuration's own
   cross-validation; the test set is never used for early stopping or selection.
4. **Scoring.** One prediction per test engine from its last 30 cycles, against `RUL_FD001.txt`
   as given (uncapped). RMSE against the capped truth and the RMSE floor implied by the output cap
   are reported alongside.
   **Secondary, trajectory predictions.** Every fit also predicts the RUL at each earlier observed
   cycle of the test engines (from cycle 30 on). The truth at such a cycle is the file value plus
   the cycles observed after it. These predictions never enter the headline score.
5. An evaluation that stops for a technical reason continues with `--resume` and the same frozen
   list. A finished evaluation is not rerun; `--force` keeps the old results and records the rerun.

**Metrics.** RMSE (headline), MAE, NASA score (d = predicted − true; exp(d/10) − 1 if d ≥ 0,
exp(−d/13) − 1 otherwise, summed), share of late predictions (d > 0), share late by more than 10
cycles (an analysis threshold, not a safety standard), errors by true-RUL range (0, 30], (30, 80],
> 80. From the trajectory predictions: (a) the RMSE over all observed cycles against the capped
truth, which is measured like the CV score; (b) the RMS violation of the admissible rate: over one
cycle the predicted RUL should change by d between −1 and 0, and the violation of a step is
max(d, 0) + max(−d − 1, 0) cycles; (c) the share of steps that violate by more than 1 cycle (an
analysis threshold).

**Statistics.**

- Table 1 reports, per model and group (default, TPE, Random), the mean over all fits. The
  spread shown is the standard deviation across refit seeds for the default and across searches
  for the tuned groups; both components are saved. The XGBoost default uses no row or column
  subsampling, so its refits do not depend on the seed and its spread is zero by construction.
- ΔRMSE = mean RMSE of the default fits − mean RMSE of the tuned fits (positive: tuning helped).
  Its 95% interval resamples the 100 test engines (2,000 resamples, the same engines for every
  fit), so it expresses test-set sampling uncertainty for exactly the quantity in the table.
  The number of searches that beat the default is reported next to it. The corresponding numbers
  for seed-averaged ensembles are saved as a secondary result.
- TPE versus Random: a TPE search and a random search with the same seed share their first 10
  trials (TPE's start-up phase is random search with that seed; verified), so the 10 seeds form
  10 pairs that differ only in trials 11–50. Two-sided Wilcoxon signed-rank test over the pairs,
  on the best CV RMSE and on the mean test RMSE, with the number of pairs TPE wins.
- CV versus test: Spearman correlation between the CV RMSE and the mean test RMSE of the 21
  configurations of each model (descriptive), and the same correlation with the trajectory RMSE,
  which matches the CV score in target capping and in what is averaged.
- Importance: PED-ANOVA (which settings matter for reaching the best 10%) and fANOVA, computed
  on the random-search trials, as mean and standard deviation across the 10 studies and on the
  pooled sample of 500 configurations. These rankings are exploratory and describe this search
  space only.
- The pooled random-search sample also gives the share of random configurations that beat the
  default and the expected best score of a random search of any size.

**Maps (descriptive, no tests; added 2026-11-20, item 22 of section 10).**

- *Fleet maps.* For each model, the capped target, the predicted RUL and the error (predicted −
  target) at every observed cycle of every test engine: one row per engine, ordered by the true RUL
  at its last observed cycle, against the true remaining life from 150 cycles down to 0.
  Predictions are means over all fits of a group (5 fits for the default, 50 for the TPE
  searches), so the error maps show systematic error. For extension E the maps show one
  pre-specified fit per group (search seed 0, refit seed 0), because averaging over fits would
  hide the cycle-to-cycle changes the loss acts on. The colour range of an error map ends at the
  98th percentile of the absolute error, rounded up to 5 cycles (at least 10).
- *Sensor reliance.* For every fit and each of the 14 sensors in turn, the readings of that sensor
  are reassigned among all trajectory windows of the test engines (one fixed permutation, seed 0,
  the same for every fit and sensor; a network's whole 30-cycle window of the sensor and a tree's
  four statistics of the sensor move together), and the increase of the trajectory RMSE is
  recorded. It is reported per model and group as the mean over fits, with the standard deviation
  across searches. Shuffling one sensor breaks its correlation with the other sensors, so the
  measure shows how much a fitted model relies on a sensor, not how informative the sensor is.
- *Hyperparameter landscapes.* For each model, the median CV RMSE of its random configurations
  over the two hyperparameters with the highest pooled PED-ANOVA importance (for extension E: the
  weight of the loss and the most important other hyperparameter, from the start-up trials). A
  continuous axis is cut into as many bins as give about eight configurations per cell (4 to 8
  bins); a hyperparameter with few distinct values keeps one cell per value. Cells with fewer than
  three configurations stay empty, and the colour range ends at the 90th percentile of the cell
  medians. The default and the best configuration of each TPE search are marked.
- *Sensor drift map (training data).* The mean reading of each sensor over the training engines
  against the cycles remaining until failure (200 to 0), in standard deviations of that sensor's
  readings at 150 or more cycles remaining.

## 7. Optional extensions (decided before Freeze 2, reported as extensions)

- **E, degradation-consistency loss.** The two networks are trained with an extra loss term whose
  weight λ (log-uniform in [0.01, 100]) is tuned together with the other hyperparameters:
  `loss = MSE + λ · mean(relu(Δ)² + relu(−Δ − 1)²) / 125²`, where Δ is the change in predicted
  RUL, in cycles, between windows of the same engine one cycle apart. One cycle of operation
  removes at most one cycle of remaining life and never adds any, so Δ must lie in [−1, 0]. The
  term uses no labels. It is a physics-guided regulariser, not a PINN: FD001 provides no
  governing equation. Design: TPE, the same 10 seeds and budget; comparison with the tuned base
  network (ΔRMSE with interval, two-sided Mann-Whitney U test over the 10 + 10 searches, which
  are not paired because the search spaces differ, and the tuned values of λ).
  **Evaluation of E (fixed 2026-11-19, before any official study and any test evaluation).** The search still minimises
  CV RMSE only; whether the loss does what it is meant to do is measured afterwards on the test
  engines. The tuned network with the loss is compared with the tuned network without it on six
  measures: test RMSE, NASA score, share late by more than 10 cycles, trajectory RMSE, RMS
  violation of the admissible rate and share of large violations, each as mean ± standard
  deviation across searches with a two-sided Mann-Whitney U test over searches. Twelve tests are
  run without a multiplicity correction and are read as descriptive. The 10 tuned values of λ per
  network are reported, and the importance of λ next to the other hyperparameters is computed on
  the 100 start-up trials of the TPE studies (10 per study, drawn at random by TPE's start-up
  phase). One figure shows the predicted trajectories of the three test engines observed closest
  to failure (smallest true RUL at the last cycle), from one pre-specified fit per group (search
  seed 0, refit seed 0), next to the distribution of the per-cycle change over all steps and fits.
  **Sweep of the weight.** A search that minimises RMSE may choose a weight too small to change
  the predictions. To show what the loss does at any strength, each of the 10 tuned base
  configurations of each network is refit with fixed weights λ = 0.1, 1, 10, 100 and 1000 (one
  decade above the search range), everything else unchanged, including the number of epochs and
  the five refit seeds: 500 further fits. The six measures are reported per weight as mean ±
  standard deviation across the 10 configurations, with λ = 0 being the tuned network itself.
  The sweep is descriptive (no tests); it shows how accuracy and consistency trade off.
- **Pruning ablation.** `--pruner median` stops a trial whose running-mean RMSE is worse than
  the median of completed trials (never after the last fold). Not part of the main protocol.

## 8. Freezes

- **Freeze 1** (before the first official study): `configs/`, `data/folds.json` and this file are
  committed and tagged `freeze-1`.
- **Freeze 2** (after all studies and one rehearsal, before the test evaluation): the commit is
  tagged `freeze-2`. After it the only new computation is the single test evaluation.
- Between the two freezes this file changes only by additions to the analysis plan, each listed
  with its date in section 10; `configs/` and `data/folds.json` do not change.

## 9. Known limitations

1. One subset (FD001) and one fold assignment; the test set has 100 engines.
2. The network defaults are our own choice, so the size of the networks' gain depends on them.
3. The CV score weights windows, many of them on the 125 plateau; the test score weights engines.
4. Early stopping uses the validation fold, which makes network CV scores slightly optimistic
   (equally for default and tuned configurations).
5. The fixed epoch count of the final refit comes from folds with 80 engines and is applied to
   100 engines.
6. Test engines whose true RUL exceeds 125 carry an error that no capped model can remove; the
   evaluation reports their number and the resulting RMSE floor.
7. Network training on a GPU may not be bit-reproducible; `cmapss_hpo.gpu_check` measures it.
8. Importance and tunability statements hold for these search spaces, defaults and this budget.

## 10. Amendment log

Version 1 (2026-11-09) was reviewed externally on 2026-11-17 and by us; every item below was
changed before any official study or test evaluation.

| # | Change | Reason |
| --- | --- | --- |
| 1 | Scaler statistics are accumulated in float64. | float32 accumulation overstated the standard deviation of s8 and s13 by about 60% and shifted their mean by 0.78 standard deviations (reproduced on the training data). Earlier CNN numbers are void. |
| 2 | The sampler state is checkpointed and restored on resume; stale running trials are marked failed. | A fresh seeded sampler on resume replayed the first trials (6 duplicates in 25 trials in our reproduction). |
| 3 | Protocol fingerprint stored with every baseline and study and checked on resume and before evaluation. | Changed configs or defaults could silently be mixed with earlier scores. |
| 4 | Evaluation preflight and "started" lock before the test set is read; resumable fits. | The test set was read before the configurations were checked, and an interrupted run left no record. |
| 5 | ΔRMSE and its interval now use the mean of per-fit RMSEs. | The interval described a seed-averaged ensemble while the table reported per-fit means; the two can differ in sign. |
| 6 | H3 reworded as a descriptive comparison. | CV and test differ in capping, sampling unit and refit conditions. |
| 7 | No pruning in the main studies; a trial is never pruned after its last fold. | A fully evaluated trial could be discarded; pruning only one model family complicated the comparison and the importance analysis. |
| 8 | `WANDB_MODE` is honoured when `--wandb-mode` is not given. | The documentation promised it; the code overrode it. |
| 9 | Deterministic GPU settings, environment snapshot, `gpu_check`. | CPU reproducibility does not imply GPU reproducibility. |
| 10 | Importance is computed on random-search trials and described as exploratory. | Adaptive sampling biases importance estimates; PED-ANOVA and fANOVA answer different questions. |
| 11 | Random Forest `max_depth` range 4–64 (was 4–40). | Default trees are 30–63 levels deep, so the default was outside the old range. |
| 12 | Non-finite network predictions are scored as a constant predictor. | No rule existed; such trials would have failed or been dropped from the budget. |
| 13 | Added the LSTM, 10 searches per model and sampler, and random search for every model. | One search per model cannot show how much of a gain is search luck; a second network family and a search-algorithm control deepen the study. |
| 14 | Added the share of predictions late by more than 10 cycles and per-search test results. | Makes SQ3 and the consistency of the gain directly visible; fixed before the test set is read. |
| 15 | One SQLite file per study; grid runner; data hashes checked at load time. | Parallel studies, simple transfer between machines, identical data on both machines. |
| 16 | Wording: "five fixed engine-disjoint folds" (not sklearn GroupKFold); the 56 tree features are a compressed view of the window. | Matches what the code does. |
| 17 | Wording: the operational settings are excluded because FD001 has one operating condition, not because they are constant. | Settings 1 and 2 take 158 and 13 distinct values in the training data; only setting 3 is constant. The inputs did not change. |
| 18 | A W&B outage no longer fails a trial or a study; missing study-level runs are logged later from the database. | Tracking must not influence which trials a search runs. |
| 19 | Every fit also predicts the RUL at all observed cycles of the test engines; the trajectory RMSE and two consistency measures are reported as secondary results. | The consistency loss acts on how the prediction changes over time, which one prediction per engine cannot show, and the trajectory RMSE is measured like the CV score. Added 2026-11-19; sections 2–4 and the study fingerprint are unchanged. |
| 20 | Extension E is part of the study, with a stated hypothesis (H5), outcome measures, tests and figure rules; the importance of the loss weight uses the random start-up trials of the TPE studies. | E was listed as optional with a single comparison on RMSE. Fixed on 2026-11-19, before any official study and any test evaluation. |
| 21 | The tuned base networks are refit with fixed weights of the consistency loss (0.1 to 1000). | The searches tune the weight for RMSE only, so their choice alone cannot show how accuracy and consistency trade off. Fixed on 2026-11-19, before any official study and any test evaluation. |
| 22 | Descriptive maps: fleet maps of target, prediction and error; sensor reliance by permutation; hyperparameter landscapes; a sensor drift map of the training data (section 6). | Tables of averages do not show where in an engine's life, on which engines and through which sensors a model errs, nor where in the search space the good configurations lie. Added 2026-11-20, after Freeze 1 and while the official studies were running, without using any of their results and before the test set was read. No tests are attached. Sections 2–4, the study fingerprint and every fit are unchanged: a rehearsal gave identical fits and tables with and without the addition. The figure code was checked on synthetic studies, on a rehearsal and on XGBoost random searches of 14 trials per seed run for that check; having the same seeds, these coincide with the first 14 trials of the official XGBoost random searches. |

### After the test evaluation

| # | Change | Reason |
| --- | --- | --- |
| 23 | Presentation only. All figures are redrawn in journal format (6.5 in wide, no title, panels labelled; a rehearsal is marked across the figure instead of in a title). Hyperparameter importance and landscape share one figure, and the sweep of the consistency weight shows both networks in the same panels. Schematic figures of the task, the models, the workflow, the protocol and the consistency loss are added, and `cmapss_hpo.report` collects the figures of the report with captions and tables. | Made on 2026-11-25, after the test evaluation, for the written report. No fit, table, statistic or analysis rule changed: the figures are drawn from the saved outputs of the single evaluation, and `results/test_eval` was not rewritten. Three presentation choices were made with the results in view. (a) In the figure of test against CV RMSE the axes follow the tuned configurations and the default is named with an arrow, because the default lies far outside them; ρ remains the registered correlation over all configurations of a model. (b) The report shows the fleet map of the model with the lowest tuned test RMSE in the main text and the other models in the appendix. (c) The results table of the report quotes the test RMSE against the capped truth, a registered secondary output (section 6), next to the headline RMSE, for comparison with published results that cap the test labels. |
| 24 | Presentation only. The report pack follows the final report: eight figures of the main text, three of the appendix and nine supplementary figures, numbered as in the report. The maps of all four models and the schematic of the protocol are supplementary figures, the schematic of the consistency loss is part of the main text, and the schematic of the workflow is no longer drawn. | Made on 2026-12-07 for the final report, whose main text is limited to about 15 pages. No fit, table, statistic or analysis rule changed, and `results/test_eval` was not rewritten. Choice (b) of item 23 no longer applies: no map is shown in the main text. |

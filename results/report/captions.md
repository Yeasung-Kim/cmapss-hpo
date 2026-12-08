# Figure captions

Drafts with the numbers of this run filled in. The figures carry no title: these captions say what they show.

## Main text

**Figure 1.** Remaining useful life (RUL) prediction of turbofan engines and its hyperparameter optimization. (a) Input: the engine with the degrading high-pressure compressor (HPC) and three of the 14 sensor channels of one training engine; the shaded band is the 30-cycle window that forms one input. (b) Model and tuning loop: a model f maps a window to an RUL estimate, and Optuna proposes its hyperparameters λ from the root-mean-square error (RMSE) of 5-fold cross-validation (CV) for 50 trials. (c) Output: the 100 training engines run to failure, whereas the test engines stop earlier and their RUL is to be predicted; the training target is the time to failure capped at 125 cycles.

File: `Fig01_problem.png`

**Figure 2.** The four models and their tuned hyperparameters. (a) The two representations of one 30-cycle window: 56 summary statistics (last value, mean, standard deviation and slope of each sensor) for the tree ensembles and the z-scored window for the neural networks. (b) Random forest, XGBoost, one-dimensional convolutional neural network (1D-CNN) and long short-term memory (LSTM) network. The tags are the hyperparameters tuned by Optuna; Table 1 lists their ranges and defaults.

File: `Fig02_models.png`

**Figure 3.** Degradation-consistency loss. (a) The same network predicts the RUL from two windows of one engine that end one cycle apart. (b) The penalty is zero while the change Δ of the predicted RUL per cycle lies between −1 and 0 and grows quadratically outside this range. (c) The penalty is added to the mean squared error (MSE) with the weight λ, which is tuned on a logarithmic scale from 0.01 to 100.

File: `Fig03_consistency_loss.png`

**Figure 4.** Search progress of the tree-structured Parzen estimator (TPE) and random search. Best CV RMSE against the number of finished trials for (a) the random forest, (b) XGBoost, (c) the 1D-CNN and (d) the LSTM. Lines are the mean of 10 searches and bands show ± one standard deviation; the band of the first trials extends beyond the axis. The dashed line is the CV RMSE of the default configuration, and the dotted line marks the end of the 10 start-up trials, which the two samplers share.

File: `Fig04_convergence.png`

**Figure 5.** Reduction of the test RMSE by hyperparameter optimization. Each dot is one search (mean of 5 refits of its best configuration), and diamonds are the mean of the 10 searches with the 95% confidence interval from 2,000 bootstrap resamples of the test engines. The fractions give the number of searches that improve on the default configuration.

File: `Fig05_gain.png`

**Figure 6.** Hyperparameter importance and landscape. (a–d) Importance of each hyperparameter for reaching the best 10% of the configurations (PED-ANOVA); bars are computed from all 500 random-search trials of a model and dots from each of the 10 searches alone. (e–h) Median CV RMSE of the random configurations over the two most important hyperparameters; darker cells have a lower error, and cells with fewer than 3 configurations are left white. Crosses mark the default configuration and circles the best configuration of each TPE search.

File: `Fig06_importance_landscape.png`

**Figure 7.** Test RMSE by range of true RUL for (a) the random forest, (b) XGBoost, (c) the 1D-CNN and (d) the LSTM, mean over all fits of the default and of the tuned (TPE) configurations. n is the number of test engines in a range. The annotation in each panel gives the share of late predictions (predicted RUL above the true RUL) of the default and of the tuned configurations.

File: `Fig07_error_by_rul.png`

**Figure 8.** Effect of the weight of the consistency loss. (a) Root-mean-square violation of the admissible rate of change of the predicted RUL (−1 to 0 cycles per cycle) and (b) test RMSE of the tuned 1D-CNN and LSTM refit with a fixed weight λ. Points are the mean over the 10 tuned configurations and error bars show one standard deviation; open symbols are the networks without the loss. Diamonds show the networks whose weight was tuned by the search, placed at the median of the chosen weights, and the ticks above the axis mark the chosen weights.

File: `Fig08_consistency_sweep.png`

## Appendix

**Figure A1.** Test RMSE against CV RMSE of the tuned configurations for (a) the random forest, (b) XGBoost, (c) the 1D-CNN and (d) the LSTM. Each point is the best configuration of one search (mean test RMSE of 5 refits). ρ is the Spearman correlation over the 21 configurations of a model, including the default, which lies outside the plotted range (arrow).

File: `FigA01_cv_vs_test.png`

**Figure A2.** Predicted and true RUL of the 100 test engines at their last observed cycle for XGBoost, sorted by true RUL. Points are the mean over all fits of the default and of the tuned (TPE) configurations.

File: `FigA02_pred_vs_true.png`

**Figure A3.** Predicted RUL over the observed life of test engines with and without the consistency loss, for the 1D-CNN (top) and the LSTM (bottom). (a–c, e–g) The three test engines observed closest to failure, one fit each of the tuned network and of the tuned network with the consistency loss. (d, h) Cumulative distribution of the change of the predicted RUL per cycle over all steps of all test engines and all fits; the shaded band is the admissible range of −1 to 0 cycles per cycle.

File: `FigA03_consistency.png`

## Supplementary figures

**Figure S1.** Sensor drift toward failure in the training data. Mean reading of the 14 sensors over the 100 training engines against the number of cycles remaining until failure, in standard deviations of the readings at 150 or more remaining cycles. The dashed line marks the RUL cap of 125 cycles.

File: `FigS01_sensor_map.png`

**Figure S2.** Experimental protocol. (a) Design: the training data are prepared and the default configurations are scored by cross-validation; Freeze 1 then fixes the search spaces, the defaults, the folds and the protocol. (b) Search: 100 searches (studies in Optuna) of 50 trials each and a rehearsal of the evaluation on 20 held-out training engines; Freeze 2 then fixes the code and all searches. (c) Evaluation: 1,020 fits are scored once on the test set. The bands at the bottom show which data each phase may read and what is frozen.

File: `FigS02_protocol.png`

**Figure S3.** Performance of random configurations. Cumulative distribution of the CV RMSE of the 500 random-search configurations of (a) the random forest, (b) XGBoost, (c) the 1D-CNN and (d) the LSTM. The dashed line is the default configuration; the worst 5% of the configurations are not shown.

File: `FigS03_random_configs.png`

**Figure S4.** Predicted RUL of XGBoost at every observed cycle of the 100 test engines. (a) Target (true RUL capped at 125 cycles), predicted RUL of (b) the default and (c) the tuned configurations, and (d, e) their errors. Each row is one engine, sorted by the RUL at its last observed cycle, and the predictions are the mean over all fits of a group. The dashed line marks the RUL cap; red indicates late and blue early predictions.

File: `FigS04_rul_map_xgb.png`

**Figure S5.** Predicted RUL of the random forest at every observed cycle of the 100 test engines. (a) Target (true RUL capped at 125 cycles), predicted RUL of (b) the default and (c) the tuned configurations, and (d, e) their errors. Each row is one engine, sorted by the RUL at its last observed cycle, and the predictions are the mean over all fits of a group. The dashed line marks the RUL cap; red indicates late and blue early predictions.

File: `FigS05_rul_map_rf.png`

**Figure S6.** Predicted RUL of the 1D-CNN at every observed cycle of the 100 test engines. (a) Target (true RUL capped at 125 cycles), predicted RUL of (b) the default and (c) the tuned configurations, and (d, e) their errors. Each row is one engine, sorted by the RUL at its last observed cycle, and the predictions are the mean over all fits of a group. The dashed line marks the RUL cap; red indicates late and blue early predictions.

File: `FigS06_rul_map_cnn.png`

**Figure S7.** Predicted RUL of the LSTM at every observed cycle of the 100 test engines. (a) Target (true RUL capped at 125 cycles), predicted RUL of (b) the default and (c) the tuned configurations, and (d, e) their errors. Each row is one engine, sorted by the RUL at its last observed cycle, and the predictions are the mean over all fits of a group. The dashed line marks the RUL cap; red indicates late and blue early predictions.

File: `FigS07_rul_map_lstm.png`

**Figure S8.** Permutation importance of the sensors. Increase of the RMSE over all observed cycles of the test engines when the readings of one sensor are shuffled, for the default and the tuned configurations of each model (mean over all fits).

File: `FigS08_sensor_importance.png`

**Figure S9.** Predicted RUL and error at every observed cycle of the test engines for one fit of the tuned network (a, c, e, g) without and (b, d, f, h) with the consistency loss, for the 1D-CNN (top) and the LSTM (bottom). Rows, dashed line and colors as in Figure S4.

File: `FigS09_rul_map_consistency.png`

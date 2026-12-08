# Tables

**Table 1.** Search space and default value of every tuned hyperparameter. The networks with the consistency loss use the search space of their base network and the weight of the loss.

| Model | Hyperparameter | Range or choices | Scale | Default |
| --- | --- | --- | --- | --- |
| Random forest | n_estimators | 100 to 800, step 50 | linear, integer | 100 |
|  | max_depth | 4 to 64 | linear, integer | none (no limit) |
|  | min_samples_leaf | 1 to 32 | log, integer | 1 |
|  | max_features | 0.1 to 1 | linear | 1 |
| XGBoost | learning_rate | 0.01 to 0.3 | log | 0.3 |
|  | n_estimators | 100 to 1500 | log, integer | 100 |
|  | max_depth | 2 to 10 | linear, integer | 6 |
|  | min_child_weight | 1 to 20 | log | 1 |
|  | subsample | 0.5 to 1 | linear | 1 |
|  | colsample_bytree | 0.4 to 1 | linear | 1 |
|  | reg_lambda | 0.001 to 10 | log | 1 |
| 1D-CNN | n_conv_layers | 1 to 4 | linear, integer | 2 |
|  | n_filters | 16, 32, 64 | choice | 32 |
|  | kernel_size | 3, 5, 7, 9 | choice | 5 |
|  | dense_units | 32, 64, 128 | choice | 64 |
|  | dropout | 0 to 0.5 | linear | 0.2 |
|  | learning_rate | 0.0001 to 0.01 | log | 0.001 |
|  | batch_size | 64, 128, 256, 512 | choice | 256 |
| LSTM | n_layers | 1 to 3 | linear, integer | 2 |
|  | hidden_size | 32, 64, 128 | choice | 64 |
|  | bidirectional | no, yes | choice | no |
|  | dense_units | 32, 64, 128 | choice | 64 |
|  | dropout | 0 to 0.5 | linear | 0.2 |
|  | learning_rate | 0.0001 to 0.01 | log | 0.001 |
|  | batch_size | 64, 128, 256, 512 | choice | 256 |
| 1D-CNN and LSTM with the consistency loss | consistency_weight | 0.01 to 100 | log | none (base network) |

**Table 2.** Cross-validation (CV) and test performance of the default and the tuned configurations. Tuned rows are the mean over 10 searches and 5 refits of the best configuration of each search (± standard deviation across the searches; for the default, across the refits). The test RMSE is measured against the true RUL and, for comparison with the literature, against the RUL capped at 125 cycles. ΔRMSE is the test RMSE of the default minus that of the tuned configurations, with the 95% confidence interval from 2,000 bootstrap resamples of the test engines.

| Model | Configuration | CV RMSE | Test RMSE | Test RMSE, capped truth | NASA score | ΔRMSE vs default [95% CI] | Improved | Compute per search (min) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Random forest | Default | 14.03 | 13.41 ± 0.27 | 12.12 | 256 |  |  |  |
|  | TPE | 13.56 ± 0.01 | 13.03 ± 0.06 | 11.69 | 237 | +0.38 [−0.21, +0.99] | 10/10 | 55.8 |
|  | Random search | 13.57 ± 0.01 | 13.00 ± 0.05 | 11.63 | 234 | +0.42 [−0.21, +1.07] | 10/10 | 70.9 |
| XGBoost | Default | 14.42 | 15.47 ± 0.00 | 14.14 | 347 |  |  |  |
|  | TPE | 12.99 ± 0.02 | 13.03 ± 0.06 | 11.68 | 236 | +2.44 [+1.12, +3.76] | 10/10 | 10.7 |
|  | Random search | 13.08 ± 0.05 | 13.13 ± 0.07 | 11.78 | 239 | +2.34 [+1.07, +3.61] | 10/10 | 15.5 |
| 1D-CNN | Default | 15.86 | 16.69 ± 0.32 | 15.48 | 490 |  |  |  |
|  | TPE | 13.96 ± 0.12 | 15.39 ± 0.25 | 14.04 | 371 | +1.30 [+0.46, +2.12] | 10/10 | 44.6 |
|  | Random search | 14.19 ± 0.13 | 15.49 ± 0.40 | 14.12 | 381 | +1.20 [+0.40, +1.96] | 10/10 | 46.2 |
| LSTM | Default | 14.16 | 15.77 ± 0.33 | 14.20 | 393 |  |  |  |
|  | TPE | 12.99 ± 0.15 | 15.00 ± 0.42 | 13.85 | 423 | +0.77 [−0.42, +1.90] | 9/10 | 84.4 |
|  | Random search | 13.23 ± 0.10 | 14.88 ± 0.26 | 13.67 | 399 | +0.89 [−0.21, +1.95] | 10/10 | 80.9 |
| 1D-CNN + consistency loss | TPE | 14.07 ± 0.09 | 15.38 ± 0.35 | 14.09 | 395 | +1.32 [+0.58, +2.04] | 10/10 | 81.0 |
| LSTM + consistency loss | TPE | 13.05 ± 0.20 | 15.08 ± 0.44 | 13.92 | 436 | +0.69 [−0.49, +1.84] | 10/10 | 155.2 |

**Table 3.** Paired comparison of TPE and random search over 10 seeds (Wilcoxon signed-rank test). A positive difference of the test RMSE means that TPE is better.

| Model | Pairs | Best CV RMSE, TPE | Best CV RMSE, Random | CV: TPE better | CV: p | Test RMSE, Random − TPE [95% CI] | Test: TPE better | Test: p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Random forest | 10 | 13.561 ± 0.011 | 13.573 ± 0.012 | 7/10 | 0.049 | −0.04 [−0.12, +0.05] | 3/10 | 0.160 |
| XGBoost | 10 | 12.989 ± 0.018 | 13.081 ± 0.052 | 10/10 | 0.002 | +0.10 [−0.01, +0.22] | 9/10 | 0.004 |
| 1D-CNN | 10 | 13.956 ± 0.124 | 14.188 ± 0.129 | 9/10 | 0.006 | +0.10 [−0.06, +0.25] | 7/10 | 0.275 |
| LSTM | 10 | 12.986 ± 0.145 | 13.231 ± 0.105 | 9/10 | 0.010 | −0.12 [−0.32, +0.09] | 3/10 | 0.275 |

**Table A1.** Tuned networks without and with the consistency loss (mean ± standard deviation over 10 searches; p from the Mann-Whitney U test).

| Model | Metric | Default | Tuned | Tuned + consistency loss | p |
| --- | --- | --- | --- | --- | --- |
| 1D-CNN | Test RMSE (cycles) | 16.69 | 15.39 ± 0.25 | 15.38 ± 0.35 | 0.678 |
|  | NASA score | 490 | 371 ± 29 | 395 ± 84 | 0.970 |
|  | Late by >10 cycles (%) | 26.6 | 22.6 ± 2.1 | 24.0 ± 3.5 | 0.405 |
|  | RMSE over all observed cycles, capped truth (cycles) | 16.32 | 14.83 ± 0.40 | 14.86 ± 0.53 | 1.000 |
|  | RMS violation of the admissible rate (cycles/step) | 2.932 | 3.494 ± 0.462 | 3.175 ± 0.651 | 0.273 |
|  | Steps violating by >1 cycle (%) | 55.8 | 59.0 ± 4.8 | 55.5 ± 8.7 | 0.273 |
|  | ΔRMSE, tuned − with loss [95% CI] |  |  | +0.02 [−0.20, +0.25] |  |
|  | Tuned weight λ, median [min, max] |  |  | 0.148 [0.0685, 2.55] |  |
| LSTM | Test RMSE (cycles) | 15.77 | 15.00 ± 0.42 | 15.08 ± 0.44 | 0.623 |
|  | NASA score | 393 | 423 ± 54 | 436 ± 58 | 0.623 |
|  | Late by >10 cycles (%) | 17.8 | 22.8 ± 3.0 | 23.5 ± 2.3 | 0.345 |
|  | RMSE over all observed cycles, capped truth (cycles) | 16.14 | 14.29 ± 0.35 | 14.30 ± 0.28 | 0.970 |
|  | RMS violation of the admissible rate (cycles/step) | 2.025 | 3.183 ± 0.164 | 2.944 ± 0.264 | 0.038 |
|  | Steps violating by >1 cycle (%) | 39.0 | 52.3 ± 3.0 | 49.8 ± 2.4 | 0.045 |
|  | ΔRMSE, tuned − with loss [95% CI] |  |  | −0.08 [−0.26, +0.11] |  |
|  | Tuned weight λ, median [min, max] |  |  | 0.135 [0.0219, 0.393] |  |

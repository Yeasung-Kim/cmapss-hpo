| Model   | Metric                                               | Default   | Tuned         | Tuned + consistency loss   | p     |
|:--------|:-----------------------------------------------------|:----------|:--------------|:---------------------------|:------|
| CNN     | Test RMSE (cycles)                                   | 16.69     | 15.39 ± 0.25  | 15.38 ± 0.35               | 0.678 |
| CNN     | NASA score                                           | 490       | 371 ± 29      | 395 ± 84                   | 0.970 |
| CNN     | Late by >10 cycles (%)                               | 26.6      | 22.6 ± 2.1    | 24.0 ± 3.5                 | 0.405 |
| CNN     | RMSE over all observed cycles, capped truth (cycles) | 16.32     | 14.83 ± 0.40  | 14.86 ± 0.53               | 1.000 |
| CNN     | RMS violation of the admissible rate (cycles/step)   | 2.932     | 3.494 ± 0.462 | 3.175 ± 0.651              | 0.273 |
| CNN     | Steps violating by >1 cycle (%)                      | 55.8      | 59.0 ± 4.8    | 55.5 ± 8.7                 | 0.273 |
| CNN     | ΔRMSE, tuned − with loss [95% CI]                    |           |               | +0.02 [-0.20, +0.25]       |       |
| CNN     | Tuned weight λ, median [min, max]                    |           |               | 0.148 [0.0685, 2.55]       |       |
| LSTM    | Test RMSE (cycles)                                   | 15.77     | 15.00 ± 0.42  | 15.08 ± 0.44               | 0.623 |
| LSTM    | NASA score                                           | 393       | 423 ± 54      | 436 ± 58                   | 0.623 |
| LSTM    | Late by >10 cycles (%)                               | 17.8      | 22.8 ± 3.0    | 23.5 ± 2.3                 | 0.345 |
| LSTM    | RMSE over all observed cycles, capped truth (cycles) | 16.14     | 14.29 ± 0.35  | 14.30 ± 0.28               | 0.970 |
| LSTM    | RMS violation of the admissible rate (cycles/step)   | 2.025     | 3.183 ± 0.164 | 2.944 ± 0.264              | 0.038 |
| LSTM    | Steps violating by >1 cycle (%)                      | 39.0      | 52.3 ± 3.0    | 49.8 ± 2.4                 | 0.045 |
| LSTM    | ΔRMSE, tuned − with loss [95% CI]                    |           |               | -0.08 [-0.26, +0.11]       |       |
| LSTM    | Tuned weight λ, median [min, max]                    |           |               | 0.135 [0.0219, 0.393]      |       |

Mean over searches ± std across searches (TPE, same seeds and budget for both networks). p: two-sided Mann-Whitney U test over searches, tuned vs tuned with the loss. The last three metrics use the predictions at every observed cycle of the test engines; a step is admissible when the predicted RUL changes by −1 to 0 cycles. ΔRMSE is positive when the consistency loss helped.

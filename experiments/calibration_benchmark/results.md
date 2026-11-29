# Probability calibration benchmark

Seed 42, 4 CPU threads.

All metrics are changes from the same model's uncalibrated test scores. ECE uses 10 quantile bins, with macro one-vs-rest averaging for multiclass tasks. Relative ECE changes are percentages of the uncalibrated ECE. A dash indicates a zero baseline. Multiclass accuracy is top-1 accuracy. Values that round to zero at eight decimal places are shown as 0. Parameter counts exclude interval boundaries.

## Adult

- LightGBM uncalibrated ECE = 0.00736346
- CatBoost uncalibrated ECE = 0.00984760

| Model | Calibration | Parameters | Δ ECE | Δ ECE (%) | Δ ROC AUC |
| --- | --- | --- | --- | --- | --- |
| LightGBM | Sigmoid (logit of probabilities) | 2 | +0.00325895 | +44.26% | 0 |
| LightGBM | Temperature scaling | 1 | +0.00109834 | +14.92% | 0 |
| LightGBM | Isotonic (unlimited) | 43 intervals, 43 values | +0.00546021 | +74.15% | -0.00028620 |
| LightGBM | Piecewise-linear isotonic (unlimited) | 43 intervals, 86 values | +0.00327667 | +44.50% | 0 |
| LightGBM | Piecewise-linear isotonic (max 10 bins) | 10 intervals, 20 values | +0.00392820 | +53.35% | 0 |
| CatBoost | Sigmoid (logit of probabilities) | 2 | -0.00024753 | -2.51% | 0 |
| CatBoost | Temperature scaling | 1 | +0.00077944 | +7.92% | 0 |
| CatBoost | Isotonic (unlimited) | 36 intervals, 36 values | -0.00413962 | -42.04% | -0.00035077 |
| CatBoost | Piecewise-linear isotonic (unlimited) | 36 intervals, 72 values | -0.00470206 | -47.75% | 0 |
| CatBoost | Piecewise-linear isotonic (max 10 bins) | 10 intervals, 20 values | -0.00414342 | -42.08% | 0 |

## Home Credit — Credit Risk Model Stability

Models are fitted through November 8, 2019, with early stopping on November 9–December 30, 2019. Calibration uses April–May 2020, and the final test uses June–July 2020.

- LightGBM uncalibrated ECE = 0.00820480
- CatBoost uncalibrated ECE = 0.00916538

| Model | Calibration | Parameters | Δ ECE | Δ ECE (%) | Δ ROC AUC |
| --- | --- | --- | --- | --- | --- |
| LightGBM | Sigmoid (logit of probabilities) | 2 | -0.00576942 | -70.32% | 0 |
| LightGBM | Temperature scaling | 1 | -0.00539711 | -65.78% | 0 |
| LightGBM | Isotonic (unlimited) | 32 intervals, 32 values | -0.00582966 | -71.05% | -0.00136721 |
| LightGBM | Piecewise-linear isotonic (unlimited) | 32 intervals, 64 values | -0.00575985 | -70.20% | 0 |
| LightGBM | Piecewise-linear isotonic (max 10 bins) | 10 intervals, 20 values | -0.00598983 | -73.00% | -0.00000005 |
| CatBoost | Sigmoid (logit of probabilities) | 2 | -0.00623153 | -67.99% | 0 |
| CatBoost | Temperature scaling | 1 | -0.00607650 | -66.30% | 0 |
| CatBoost | Isotonic (unlimited) | 35 intervals, 35 values | -0.00624201 | -68.10% | -0.00094766 |
| CatBoost | Piecewise-linear isotonic (unlimited) | 35 intervals, 70 values | -0.00622351 | -67.90% | -0.00002470 |
| CatBoost | Piecewise-linear isotonic (max 10 bins) | 10 intervals, 20 values | -0.00629662 | -68.70% | 0 |

## Otto Group Product Classification (multiclass)

- LightGBM uncalibrated macro ECE = 0.00440667
- CatBoost uncalibrated macro ECE = 0.00821746

| Model | Calibration | Parameters | Δ macro ECE | Δ macro ECE (%) | Δ log loss | Δ accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| LightGBM | Shared sigmoid (default) | 2 | +0.01665844 | +378.03% | +0.11597855 | 0 |
| LightGBM | Temperature scaling | 1 | -0.00036161 | -8.21% | -0.00245797 | 0 |
| LightGBM | Shared isotonic (unlimited) | 71 intervals, 71 values | -0.00057352 | -13.01% | -0.00066121 | -0.00043094 |
| LightGBM | Shared piecewise-linear isotonic (unlimited) | 71 intervals, 142 values | -0.00062973 | -14.29% | -0.00088634 | 0 |
| LightGBM | Shared piecewise-linear isotonic (max 10 bins) | 10 intervals, 20 values | -0.00044441 | -10.08% | -0.00163593 | 0 |
| CatBoost | Shared sigmoid (default) | 2 | +0.01218141 | +148.24% | +0.08306954 | 0 |
| CatBoost | Temperature scaling | 1 | -0.00225555 | -27.45% | -0.00743303 | 0 |
| CatBoost | Shared isotonic (unlimited) | 78 intervals, 78 values | -0.00283379 | -34.49% | +0.00286466 | +0.00043094 |
| CatBoost | Shared piecewise-linear isotonic (unlimited) | 78 intervals, 156 values | -0.00286456 | -34.86% | +0.00276795 | 0 |
| CatBoost | Shared piecewise-linear isotonic (max 10 bins) | 10 intervals, 20 values | -0.00269265 | -32.77% | -0.00832573 | 0 |

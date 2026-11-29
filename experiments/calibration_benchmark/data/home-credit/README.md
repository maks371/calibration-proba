# Home Credit benchmark data

Download these files from the `parquet_files/train` directory of the Kaggle
competition archive and place them directly in this directory.
[Home Credit — Credit Risk Model Stability](https://www.kaggle.com/competitions/home-credit-credit-risk-model-stability/data)

- `train_base.parquet`
- `train_static_0_0.parquet`
- `train_static_0_1.parquet`

The benchmark requires all three files. The runner skips Home Credit if any
are missing. See the [benchmark README](../../README.md) for the run command.

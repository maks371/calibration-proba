# Probability calibration benchmark

The benchmark compares five calibration methods on LightGBM and CatBoost
predictions. Adult and Home Credit are binary tasks. Otto is a nine-class
task. Every calibrator for a given dataset and model uses
the same calibration and test scores.

## Data files

Download the following files from Kaggle and put them in the directories
shown below. The three Home Credit files are under `parquet_files/train` in
the competition archive. For Otto, use either the labeled `train.csv` or its
original `train.csv.zip`. Adult is downloaded and cached automatically.
If a local dataset is missing any required files, the runner lists them in
the console and skips that dataset. The generated report covers the datasets
that ran.

```text
experiments/calibration_benchmark/data/
  home-credit/
    train_base.parquet
    train_static_0_0.parquet
    train_static_0_1.parquet
  otto/
    train.csv
```

[Home Credit setup](data/home-credit/README.md) · [Otto setup](data/otto/README.md)

## Run

From the project root on Windows with Python 3.12.

```powershell
py -3.12 -m venv experiments/calibration_benchmark/.venv
experiments/calibration_benchmark/.venv/Scripts/python.exe -m pip install -e . -r experiments/calibration_benchmark/requirements.txt
$env:OMP_NUM_THREADS = '4'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
experiments/calibration_benchmark/.venv/Scripts/python.exe -m experiments.calibration_benchmark.run --threads 4
```

## Protocol

- **Datasets.** Adult combines the original train and test files for a total
  of 48,842 rows. Home Credit contains 1,526,659 labeled credit applications.
  The two parts of the static application table are joined to the base table
  by `case_id`. Date features are expressed relative to `date_decision`.
  Otto contains 61,878 labeled products, 93 numeric features, and nine classes.
  [Adult](https://archive.ics.uci.edu/dataset/2/adult)
- **Splits and training.** Adult and Otto use stratified random splits with
  70% of cases for training, 15% for calibration, and 15% for testing.
  They use a stratified 20% of the training partition for validation.
  Home Credit is split by `date_decision`. Model fitting uses January 1–November 8,
  2019, and early stopping uses November 9–December 30, 2019. Calibration uses
  April–May 2020, and the final test uses June–July 2020. Home Credit uses
  native categorical and missing-value handling, with category levels learned
  on the fit partition. Adult and Otto fit imputation and one-hot encoding on
  that partition. Both models run for up to 1,200 boosting rounds with early
  stopping after 50 rounds without an improvement in validation log loss.
- **Calibrators.** Sigmoid uses the library defaults, including internal
  conversion to logits for binary tasks, Platt target smoothing, and
  `l2=1e-6`. Binary temperature scaling takes the positive-class probabilities.
  Multiclass temperature scaling takes the full probability matrix.
  Isotonic regression uses all blocks. Piecewise-linear isotonic regression uses
  either all blocks or at most 10 with the default `ward` merge rule.
  The multiclass sigmoid and both piecewise-linear variants share one mapping
  across classes. The benchmark applies the same pooling and row normalization
  to the library's binary isotonic fit for the shared isotonic comparison.
- **Reporting.** All deltas subtract the same model's uncalibrated test metric.
  The uncalibrated test ECE is listed above each table. The relative change
  is `100 * Δ ECE / uncalibrated ECE`. A dash marks a zero baseline.
  A negative Δ ECE indicates improvement. ECE uses 10 quantile bins, with
  the same binning and weighting as the library's default reliability plot.
  Quantile boundaries are computed from each set of predictions. Repeated
  boundaries can yield fewer than 10 populated bins. In binary tasks ECE
  and ROC AUC use the positive-class probabilities. For the
  multiclass task, macro ECE gives all classes equal weight, log loss uses
  the true-class probabilities, and accuracy is the fraction of correct top-1
  predictions.
  The `Parameters` column counts one temperature, two sigmoid coefficients,
  one fitted value per isotonic interval, or two values per piecewise-linear
  interval. Interval boundaries are excluded from the value count.

The runner writes [results.md](results.md). Use `--seed`, `--threads`,
`--cache-dir`, `--data-dir`, or `--output` to change the run configuration.

"""Compare calibration_proba methods on binary and multiclass datasets."""

from argparse import ArgumentParser
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile, gettempdir
from time import perf_counter
from typing import Callable
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier, early_stopping
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

from calibration_proba import (
    BinaryTemperatureScalingCalibrator,
    IsotonicCalibrator,
    IsotonicLinearCalibrator,
    SharedIsotonicLinearCalibrator,
    SharedSigmoidCalibrator,
    SigmoidCalibrator,
    TemperatureScalingCalibrator,
)
from calibration_proba._calibrators.multiclass.shared import _PooledBinaryCalibrator
from calibration_proba.base import _RELIABILITY_BINS, _bin_stats, _binned_ece


ADULT_COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education_num", "marital_status",
    "occupation", "relationship", "race", "sex", "capital_gain", "capital_loss",
    "hours_per_week", "native_country", "income",
]
MODELS = ("LightGBM", "CatBoost")
EARLY_STOPPING_ROUNDS = 50
HOME_CREDIT_FILES = (
    "train_base.parquet", "train_static_0_0.parquet", "train_static_0_1.parquet",
)
OTTO_FILES = ("train.csv", "train.csv.zip")
SPLITS = ("fit", "validation", "calibration", "test")


def read_adult(path):
    with ZipFile(path) as archive:
        parts = [
            pd.read_csv(
                BytesIO(archive.read(name)),
                names=ADULT_COLUMNS,
                comment="|",
                skipinitialspace=True,
                na_values="?",
            )
            for name in ("adult.data", "adult.test")
        ]
    data = pd.concat(parts, ignore_index=True)
    labels = data.pop("income").str.rstrip(".").map({"<=50K": 0, ">50K": 1})
    return data, labels.to_numpy(dtype=int)


def read_home_credit(directory):
    base = pd.read_parquet(
        directory / HOME_CREDIT_FILES[0],
        columns=["case_id", "date_decision", "target"],
    ).set_index("case_id", verify_integrity=True)
    decision_dates = pd.to_datetime(base["date_decision"])
    parts = []
    for name in HOME_CREDIT_FILES[1:]:
        part = pd.read_parquet(directory / name).set_index("case_id", verify_integrity=True)
        dates = decision_dates.reindex(part.index)
        for column in part:
            if column.endswith("D"):
                part[column] = (pd.to_datetime(part[column]) - dates).dt.days.astype(np.float32)
            elif pd.api.types.is_numeric_dtype(part[column]):
                part[column] = part[column].astype(np.float32)
            else:
                part[column] = part[column].astype("string")
        parts.append(part)
    static = pd.concat(parts, verify_integrity=True)
    del parts
    features = static.reindex(base.index)
    features["date_decision"] = decision_dates
    return features, base["target"].to_numpy(dtype=int)


def read_otto(directory):
    path = next((directory / name for name in OTTO_FILES if (directory / name).is_file()), None)
    if path is None:
        raise FileNotFoundError(f"Expected train.csv or train.csv.zip in {directory}")
    feature_names = [f"feat_{index}" for index in range(1, 94)]
    data = pd.read_csv(
        path, usecols=[*feature_names, "target"], dtype=dict.fromkeys(feature_names, np.float32)
    )
    class_ids = {f"Class_{index}": index - 1 for index in range(1, 10)}
    labels = data.pop("target").map(class_ids).to_numpy(dtype=int)
    return data, labels


@dataclass(frozen=True)
class Dataset:
    title: str
    rows: int
    n_classes: int
    filename: str
    read: Callable[[Path], tuple[pd.DataFrame, np.ndarray]]
    url: str | None = None
    chronological: bool = False
    local_inputs: tuple[tuple[str, ...], ...] = ()


DATASETS = {
    "adult": Dataset(
        "Adult", 48_842, 2, "adult.zip", read_adult,
        url="https://archive.ics.uci.edu/static/public/2/adult.zip",
    ),
    "home-credit": Dataset(
        "Home Credit — Credit Risk Model Stability", 1_526_659, 2,
        "home-credit", read_home_credit, chronological=True,
        local_inputs=tuple((name,) for name in HOME_CREDIT_FILES),
    ),
    "otto": Dataset(
        "Otto Group Product Classification (multiclass)", 61_878, 9, "otto", read_otto,
        local_inputs=(OTTO_FILES,),
    ),
}


@dataclass
class CalibrationResult:
    n_intervals: int | None
    n_values: int
    metric_deltas: dict[str, float]


@dataclass
class Run:
    dataset: str
    model: str
    baseline: dict[str, float]
    metrics: dict[str, CalibrationResult]


def load_dataset(spec, cache_dir, data_dir):
    path = (cache_dir if spec.url is not None else data_dir) / spec.filename
    temporary_path = None
    try:
        if spec.url is not None and not path.is_file():
            print(f"Downloading {spec.title}", flush=True)
            with NamedTemporaryFile(dir=cache_dir, delete=False) as output:
                temporary_path = Path(output.name)
                with urlopen(spec.url, timeout=60) as response:
                    copyfileobj(response, output, length=1024 * 1024)
        features, labels = spec.read(temporary_path or path)
        if len(features) != spec.rows or labels.shape != (spec.rows,):
            raise ValueError(f"Unexpected row count for {spec.title}")
        if not np.array_equal(np.unique(labels), np.arange(spec.n_classes)):
            raise ValueError(f"Unexpected class labels for {spec.title}")
        if temporary_path is not None:
            temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return features, labels


def _split_home_credit(decision_dates):
    if np.isnat(decision_dates).any():
        raise ValueError("Home Credit decision dates must be present on every case")
    order = np.argsort(decision_dates, kind="stable")
    dates = decision_dates[order]
    # Keep the original fit and early-stopping periods and use whole calendar months after them.
    cutoffs = np.array([
        "2019-11-09", "2019-12-31", "2020-04-01", "2020-06-01", "2020-08-01",
    ], dtype="datetime64[D]")
    fit_end, train_end, cal_start, test_start, test_end = np.searchsorted(dates, cutoffs)
    rows = (
        order[:fit_end], order[fit_end:train_end],
        order[cal_start:test_start], order[test_start:test_end],
    )
    if any(split.size == 0 for split in rows):
        raise ValueError("Home Credit needs distinct decision dates for all four splits")
    return dict(zip(SPLITS, rows))


def _encode_home_credit_categories(features, fit):
    for column in features.select_dtypes(include="string"):
        values = features[column]
        observed = pd.Index(values.iloc[fit].dropna().unique())
        # Code zero covers missing values and categories unseen during fitting.
        codes = pd.Categorical(values, categories=observed).codes.astype(np.int32) + 1
        features[column] = pd.Categorical.from_codes(
            codes, categories=np.arange(observed.size + 1, dtype=np.int32)
        )


def split_and_preprocess(features, labels, seed, *, chronological=False):
    if chronological:
        decision_dates = features.pop("date_decision").to_numpy()
        indices = _split_home_credit(decision_dates)
        _encode_home_credit_categories(features, indices["fit"])
        matrices = {split: features.iloc[rows] for split, rows in indices.items()}
        for split, rows in indices.items():
            first, last = np.datetime_as_string(decision_dates[rows[[0, -1]]], unit="D")
            print(f"  {split}: {first} to {last} ({rows.size:,} cases)", flush=True)
        return matrices, {split: labels[rows] for split, rows in indices.items()}

    train, holdout = train_test_split(
        np.arange(labels.size), test_size=0.30, stratify=labels, random_state=seed
    )
    calibration, test = train_test_split(
        holdout, test_size=0.50, stratify=labels[holdout], random_state=seed
    )
    fit, validation = train_test_split(
        train, test_size=0.20, stratify=labels[train], random_state=seed
    )
    indices = {"fit": fit, "validation": validation, "calibration": calibration, "test": test}

    numeric = features.select_dtypes(include="number").columns
    categorical = features.columns.difference(numeric, sort=False)
    for column in categorical:
        features[column] = features[column].astype("string").fillna("__missing__")
    transformer = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), numeric),
        ("categorical", OneHotEncoder(
            handle_unknown="ignore", sparse_output=False, dtype=np.float32
        ), categorical),
    ])
    transformer.fit(features.iloc[fit])
    columns = [f"f{i}" for i in range(len(transformer.get_feature_names_out()))]
    matrices = {
        split: pd.DataFrame(
            transformer.transform(features.iloc[rows]), columns=columns, dtype=np.float32,
        )
        for split, rows in indices.items()
    }
    return matrices, {split: labels[rows] for split, rows in indices.items()}


def fit_model(name, matrices, labels, seed, threads):
    features, targets = matrices["fit"], labels["fit"]
    validation = (matrices["validation"], labels["validation"])
    multiclass = np.unique(targets).size > 2
    if name == "LightGBM":
        model = LGBMClassifier(
            objective="multiclass" if multiclass else "binary",
            n_estimators=1200, learning_rate=0.05, n_jobs=threads,
            random_state=seed, verbosity=-1, deterministic=True, force_col_wise=True,
        )
        model.fit(
            features, targets, eval_set=[validation],
            eval_metric="multi_logloss" if multiclass else "binary_logloss",
            callbacks=[early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
        )
        return model, model.best_iteration_

    loss = "MultiClass" if multiclass else "Logloss"
    model = CatBoostClassifier(
        iterations=1200, depth=6, learning_rate=0.05, loss_function=loss,
        eval_metric=loss, random_seed=seed, thread_count=threads,
        verbose=False, allow_writing_files=False,
    )
    model.fit(
        features, targets, eval_set=validation, use_best_model=True,
        early_stopping_rounds=EARLY_STOPPING_ROUNDS,
        cat_features=features.select_dtypes(include="category").columns.tolist(),
    )
    return model, model.tree_count_


def classwise_ece(scores, labels):
    mean_scores, mean_targets, shares, _, _ = _bin_stats(
        scores, labels, _RELIABILITY_BINS, "quantile"
    )
    return _binned_ece(mean_scores, mean_targets, shares)


def score_metrics(scores, labels):
    """Score a binary positive-class vector or a multiclass matrix."""
    scores = np.asarray(scores)
    labels = np.asarray(labels)
    if (
        scores.ndim not in (1, 2)
        or labels.ndim != 1
        or scores.shape[0] != labels.size
        or not np.isfinite(scores).all()
        or np.any((scores < 0) | (scores > 1))
    ):
        raise ValueError("Expected finite probabilities in [0, 1] for each test row")
    if scores.ndim == 1:
        return {
            "ECE": classwise_ece(scores, labels),
            "ROC AUC": float(roc_auc_score(labels, scores)),
        }
    ece = np.mean([
        classwise_ece(scores[:, index], labels == index) for index in range(scores.shape[1])
    ])
    return {"macro ECE": float(ece), "log loss": float(log_loss(labels, scores))}


class _SharedIsotonicCalibrator(_PooledBinaryCalibrator):
    """Use the binary isotonic fit with the library's shared multiclass mapping."""

    def _fit_binary_calibrator(self, scores, targets):
        return IsotonicCalibrator(max_bins=None).fit(scores, targets)


def calibration_methods(multiclass):
    if multiclass:
        return (
            ("Shared sigmoid (default)", SharedSigmoidCalibrator()),
            ("Temperature scaling", TemperatureScalingCalibrator()),
            ("Shared isotonic (unlimited)", _SharedIsotonicCalibrator()),
            ("Shared piecewise-linear isotonic (unlimited)",
             SharedIsotonicLinearCalibrator(max_bins=None)),
            ("Shared piecewise-linear isotonic (max 10 bins)",
             SharedIsotonicLinearCalibrator(max_bins=10)),
        )
    return (
        ("Sigmoid (logit of probabilities)", SigmoidCalibrator()),
        ("Temperature scaling", BinaryTemperatureScalingCalibrator()),
        ("Isotonic (unlimited)", IsotonicCalibrator(max_bins=None)),
        ("Piecewise-linear isotonic (unlimited)", IsotonicLinearCalibrator(max_bins=None)),
        ("Piecewise-linear isotonic (max 10 bins)", IsotonicLinearCalibrator(max_bins=10)),
    )


def evaluate(model, matrices, labels):
    n_classes = model.classes_.size
    if not np.array_equal(model.classes_, np.arange(n_classes)):
        raise ValueError("Expected probability columns in encoded class order")
    p_cal = model.predict_proba(matrices["calibration"])
    p_test = model.predict_proba(matrices["test"])
    return evaluate_probabilities(p_cal, p_test, labels["calibration"], labels["test"])


def evaluate_probabilities(p_cal, p_test, y_cal, y_test):
    multiclass = p_test.shape[1] > 2
    baseline = score_metrics(p_test if multiclass else p_test[:, 1], y_test)
    if multiclass:
        baseline_correct = np.count_nonzero(p_test.argmax(axis=1) == y_test)
    metrics = {}

    for name, calibrator in calibration_methods(multiclass):
        if multiclass:
            calibrated = calibrator.fit(p_cal, y_cal).predict(p_test)
        else:
            calibrated = calibrator.fit(p_cal[:, 1], y_cal).predict(p_test[:, 1])
        fitted = calibrator
        if isinstance(calibrator, _PooledBinaryCalibrator):
            fitted = calibrator.calibrator_
        intervals, values = None, 2
        if isinstance(fitted, IsotonicCalibrator):
            intervals = np.unique(fitted.y_thresholds_).size
            values = intervals
        elif isinstance(fitted, IsotonicLinearCalibrator):
            intervals = fitted.bin_slopes_.size
            values = 2 * intervals
        elif isinstance(fitted, (BinaryTemperatureScalingCalibrator, TemperatureScalingCalibrator)):
            values = 1
        deltas = {
            metric: value - baseline[metric]
            for metric, value in score_metrics(calibrated, y_test).items()
        }
        if multiclass:
            correct = np.count_nonzero(calibrated.argmax(axis=1) == y_test)
            deltas["accuracy"] = (correct - baseline_correct) / y_test.size
        metrics[name] = CalibrationResult(intervals, values, deltas)
    return baseline, metrics


def markdown_table(headers, rows):
    return "\n".join(
        ["| " + " | ".join(headers) + " |",
         "| " + " | ".join("---" for _ in headers) + " |"]
        + ["| " + " | ".join(map(str, row)) + " |" for row in rows]
    )


def format_delta(value):
    return f"{value:+.8f}" if round(value, 8) else "0"


def render_results(runs, seed, threads):
    description = (
        "All metrics are changes from the same model's uncalibrated test scores. "
        f"ECE uses {_RELIABILITY_BINS} quantile bins, with macro one-vs-rest averaging "
        "for multiclass tasks. Relative ECE changes are percentages of the uncalibrated "
        "ECE. A dash indicates a zero baseline. Multiclass accuracy is top-1 accuracy. "
        "Values that round to zero at eight decimal places are shown as 0. "
        "Parameter counts exclude interval boundaries."
    )
    sections = [
        "# Probability calibration benchmark",
        f"Seed {seed}, {threads} CPU threads.",
        description,
    ]
    for title in dict.fromkeys(run.dataset for run in runs):
        dataset_runs = [run for run in runs if run.dataset == title]
        first_result = next(iter(dataset_runs[0].metrics.values()))
        ece_name = "macro ECE" if "macro ECE" in dataset_runs[0].baseline else "ECE"
        other_metrics = [name for name in first_result.metric_deltas if name != ece_name]
        metric_headers = (f"Δ {ece_name}", f"Δ {ece_name} (%)", *(f"Δ {name}" for name in other_metrics))
        baseline_lines = []
        rows = []
        for run in dataset_runs:
            baseline_ece = run.baseline[ece_name]
            baseline_lines.append(f"- {run.model} uncalibrated {ece_name} = {baseline_ece:.8f}")
            for method, score in run.metrics.items():
                parameters = str(score.n_values)
                if score.n_intervals is not None:
                    parameters = f"{score.n_intervals} intervals, {score.n_values} values"
                delta_ece = score.metric_deltas[ece_name]
                if baseline_ece:
                    percentage = 100.0 * delta_ece / baseline_ece
                    relative_delta = f"{percentage:+.2f}%" if round(percentage, 2) else "0%"
                else:
                    relative_delta = "—"
                rows.append((
                    run.model, method, parameters, format_delta(delta_ece), relative_delta,
                    *(format_delta(score.metric_deltas[name]) for name in other_metrics),
                ))
        sections.append(f"## {title}")
        if title == DATASETS["home-credit"].title:
            sections.append(
                "Models are fitted through November 8, 2019, with early stopping on "
                "November 9–December 30, 2019. Calibration uses April–May 2020, "
                "and the final test uses June–July 2020."
            )
        sections.extend((
            "\n".join(baseline_lines),
            markdown_table(("Model", "Calibration", "Parameters", *metric_headers), rows),
        ))
    return "\n\n".join(sections) + "\n"


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--cache-dir", type=Path, default=Path(gettempdir()) / "calibration-proba-datasets")
    parser.add_argument(
        "--data-dir", type=Path, default=Path(__file__).with_name("data"),
        help="Directory containing the home-credit and otto Kaggle data folders",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    output = args.output or Path(__file__).with_name("results.md")

    runs = []
    for spec in DATASETS.values():
        directory = args.data_dir / spec.filename
        missing = [
            " or ".join(str(directory / name) for name in alternatives)
            for alternatives in spec.local_inputs
            if not any((directory / name).is_file() for name in alternatives)
        ]
        if missing:
            print(f"Skipping {spec.title}. Missing inputs:\n  " + "\n  ".join(missing), flush=True)
            continue
        features, targets = load_dataset(spec, args.cache_dir, args.data_dir)
        matrices, labels = split_and_preprocess(
            features, targets, args.seed, chronological=spec.chronological
        )
        del features, targets
        sizes = tuple(len(labels[split]) for split in SPLITS)
        print(f"{spec.title}: fit/validation/calibration/test = {sizes}", flush=True)
        for name in MODELS:
            print(f"  Fitting {name}", flush=True)
            start = perf_counter()
            model, trees = fit_model(name, matrices, labels, args.seed, args.threads)
            baseline, metrics = evaluate(model, matrices, labels)
            runs.append(Run(spec.title, name, baseline, metrics))
            print(f"  {name}: {trees} trees, {perf_counter() - start:.1f}s", flush=True)
            del model

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        render_results(runs, args.seed, args.threads),
        encoding="utf-8",
    )
    print(f"Wrote {output}", flush=True)


if __name__ == "__main__":
    main()

"""Reproduce the original model's held-out development predictions."""

from dataclasses import dataclass
from math import isclose
from pathlib import Path

import pandas as pd

from src.data import PROJECT_ROOT, verify_checksum
from src.experiment import (
    build_pipeline, check_partition, feature_frame, json_bytes, load_labeled,
    make_splits, read_json, rows_by_id,
)
from src.hw2 import read_hw2_settings
from src.metrics import classification_metrics
from src.thresholds import predict_at_threshold
from src.train import fit_converged


@dataclass(frozen=True)
class BaselineValidation:
    model_config: dict
    data_sha256: str
    splits: dict
    development: pd.DataFrame
    predictions: pd.DataFrame
    fold_metrics: pd.DataFrame
    balanced_accuracy: float


def fit_validation_fold(development: pd.DataFrame, fold: dict,
                        model_config: dict) -> tuple[pd.DataFrame, dict]:
    """Fit one grouped split, supporting a subset of the training passengers."""
    train_ids, validation_ids = fold["train_ids"], fold["validation_ids"]
    used_ids = set(train_ids) | set(validation_ids)
    check_partition(development.loc[development["PassengerId"].isin(used_ids)],
                    train_ids, validation_ids)
    train = rows_by_id(development, train_ids)
    validation = rows_by_id(development, validation_ids)
    estimator = fit_converged(
        build_pipeline(model_config, 1.0, None), feature_frame(train),
        train["Survived"].to_numpy(dtype=int),
    )
    predictions = validation[["PassengerId", "Ticket", "Survived"]].copy()
    predictions["fold"] = fold["fold"]
    predictions["probability"] = estimator.predict_proba(feature_frame(validation))[:, 1]
    predictions["prediction"] = predict_at_threshold(predictions["probability"], 0.5)
    metrics = classification_metrics(
        predictions["Survived"], predictions["prediction"], predictions["probability"],
    )
    return predictions, {
        "fold": fold["fold"], "n_train": len(train), "n_validation": len(validation),
        "n_0": metrics["n_0"], "n_1": metrics["n_1"],
        "balanced_accuracy": metrics["balanced_accuracy"],
    }


def reproduce_validation(data_dir: Path, data_config: Path,
                         model_config_path: Path) -> BaselineValidation:
    """Regenerate the original five validation fits and verify published references."""
    model_config = read_hw2_settings(model_config_path)
    reference = read_json(PROJECT_ROOT / "reports/hw1/run_summary.json")
    frame, data_sha256 = load_labeled(data_dir, data_config)
    if data_sha256 != reference["data_sha256"]:
        raise ValueError("Validation requires the original labeled data")
    splits = make_splits(frame, model_config)
    verify_checksum(json_bytes(splits), reference["files"]["splits.json"], "splits.json")
    development = rows_by_id(frame, splits["development_ids"])

    experiments = pd.read_csv(PROJECT_ROOT / "reports/hw2/experiments.csv",
                              usecols=["id", "validation_balanced_accuracy_mean"],
                              float_precision="round_trip")
    recorded = experiments.loc[experiments["id"] == "baseline", "validation_balanced_accuracy_mean"]
    if len(recorded) != 1:
        raise ValueError("The HW2 experiment table must contain a single baseline row")

    predictions, metric_rows = zip(*(
        fit_validation_fold(development, fold, model_config) for fold in splits["inner_folds"]
    ))
    combined = pd.concat(predictions, ignore_index=True).sort_values("PassengerId", ignore_index=True)
    if combined["PassengerId"].tolist() != sorted(splits["development_ids"]):
        raise ValueError("Validation predictions must cover development passengers exactly once")
    fold_metrics = pd.DataFrame(metric_rows)
    balanced_accuracy = float(fold_metrics["balanced_accuracy"].mean())
    if not isclose(balanced_accuracy, float(recorded.iloc[0]), rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("Validation balanced accuracy differs from the HW2 baseline")
    return BaselineValidation(model_config, data_sha256, splits, development, combined,
                              fold_metrics, balanced_accuracy)

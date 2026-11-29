"""Evaluate the original model across grouped splits and training sizes."""

from dataclasses import dataclass
from fractions import Fraction
from itertools import accumulate
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.experiment import make_inner_folds, rows_by_id
from src.hw3_validation import BaselineValidation, fit_validation_fold


@dataclass(frozen=True)
class RobustnessResults:
    summary: pd.DataFrame
    fold_metrics: pd.DataFrame
    repeat_metrics: pd.DataFrame
    memberships: dict


def read_robustness_settings(path: Path) -> dict:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    for key in ("split_seeds", "training_seeds"):
        seeds = config[key]
        if (not isinstance(seeds, list) or not seeds
                or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds)
                or len(set(seeds)) != len(seeds)):
            raise ValueError(f"{key} must contain distinct unsigned 32-bit seed values")
    fractions = config["training_fractions"]
    if (not isinstance(fractions, list) or not fractions or fractions[0] != 1.0
            or any(type(value) not in (int, float) or not 0 < value <= 1 for value in fractions)
            or any(left <= right for left, right in zip(fractions, fractions[1:]))):
        raise ValueError("training_fractions must decrease from 1.0 and stay positive")
    return config


def _split_signature(folds: list[dict]) -> frozenset:
    return frozenset(frozenset(fold["validation_ids"]) for fold in folds)


def _training_subsets(train: pd.DataFrame, seed: int, fold: int,
                      fractions: list[float]) -> dict[float, list[int]]:
    groups = list(train.groupby("Ticket", sort=True)["PassengerId"].agg(list))
    order = np.random.default_rng([seed, fold]).permutation(len(groups))
    ordered_ids = [passenger for index in order for passenger in groups[index]]
    outcomes = train.set_index("PassengerId").loc[ordered_ids, "Survived"]
    first_with_both_classes = int(np.flatnonzero(outcomes.ne(outcomes.iloc[0]))[0]) + 1
    valid_sizes = [
        size for size in accumulate(len(groups[index]) for index in order)
        if size >= first_with_both_classes
    ]
    subsets = {}
    for fraction in fractions:
        target = Fraction(str(fraction)) * len(train)
        size = min(valid_sizes, key=lambda count: (abs(count - target), count))
        selected = set(ordered_ids[:size])
        subsets[fraction] = train.loc[train["PassengerId"].isin(selected), "PassengerId"].tolist()
    return subsets


def _summarize(check: str, fraction: float, scores: pd.Series, baseline_score: float,
               seed: int | None = None, duplicate_of_seed: int | None = None) -> dict:
    mean = float(scores.mean())
    return {
        "check": check, "seed": seed, "training_fraction": fraction,
        "n_repeats": len(scores), "balanced_accuracy_mean": mean,
        "balanced_accuracy_min": float(scores.min()), "balanced_accuracy_max": float(scores.max()),
        "delta_pp": (mean - baseline_score) * 100, "duplicate_of_seed": duplicate_of_seed,
    }


def run_robustness(baseline: BaselineValidation, config: dict) -> RobustnessResults:
    development = baseline.development
    original_folds = baseline.splits["inner_folds"]
    original_seed = baseline.model_config["seed"]
    if original_seed not in config["split_seeds"]:
        raise ValueError("split_seeds must include the original model seed")

    fold_rows, repeat_rows, summary_rows = [], [], []
    memberships = {"split": [], "training_size": []}
    outcomes = development.set_index("PassengerId")["Survived"]
    original_sizes = {fold["fold"]: len(fold["train_ids"]) for fold in original_folds}
    original_metrics = baseline.fold_metrics.set_index("fold", drop=False).to_dict("index")

    def evaluate(check: str, seed: int | None, fraction: float, folds: list[dict],
                 duplicate_of_seed: int | None = None) -> float:
        settings = {"check": check, "seed": seed, "training_fraction": fraction,
                    "duplicate_of_seed": duplicate_of_seed}
        scores = []
        is_control = ((check == "split" and seed == original_seed)
                      or (check == "training_size" and fraction == 1.0))
        for fold in folds:
            number = fold["fold"]
            if is_control:
                metrics = original_metrics[number]
            else:
                _, metrics = fit_validation_fold(development, fold, baseline.model_config)
            train_outcomes = outcomes.loc[fold["train_ids"]]
            n_train = len(train_outcomes)
            n_train_1 = int(train_outcomes.sum())
            n_train_0 = n_train - n_train_1
            fold_rows.append({
                **settings, **metrics,
                "n_train_0": n_train_0, "n_train_1": n_train_1,
                "train_rate_0": n_train_0 / n_train, "train_rate_1": n_train_1 / n_train,
                "actual_training_fraction": n_train / original_sizes[number]
                if check == "training_size" else 1.0,
            })
            scores.append(metrics["balanced_accuracy"])
        mean = float(pd.Series(scores).mean())
        repeat_rows.append({**settings, "balanced_accuracy": mean})
        return mean

    seen_splits = {}
    unique_scores = []
    for seed in config["split_seeds"]:
        folds = (original_folds if seed == original_seed
                 else make_inner_folds(development, len(original_folds), seed))
        signature = _split_signature(folds)
        duplicate_of_seed = seen_splits.get(signature)
        memberships["split"].append({
            "seed": seed, "folds": folds, "duplicate_of_seed": duplicate_of_seed,
        })
        score = evaluate("split", seed, 1.0, folds, duplicate_of_seed)
        summary_rows.append(_summarize(
            "split", 1.0, pd.Series([score]), baseline.balanced_accuracy, seed, duplicate_of_seed,
        ))
        if duplicate_of_seed is None:
            seen_splits[signature] = seed
            unique_scores.append(score)
    summary_rows.append(_summarize(
        "split", 1.0, pd.Series(unique_scores), baseline.balanced_accuracy,
    ))

    memberships["training_size"].append({
        "seed": None, "training_fraction": 1.0, "folds": original_folds,
    })
    score = evaluate("training_size", None, 1.0, original_folds)
    summary_rows.append(_summarize(
        "training_size", 1.0, pd.Series([score]), baseline.balanced_accuracy,
    ))

    fractions = config["training_fractions"][1:]
    scores_by_fraction = {fraction: [] for fraction in fractions}
    training_by_fold = {
        fold["fold"]: rows_by_id(development, fold["train_ids"]) for fold in original_folds
    }
    for seed in config["training_seeds"]:
        folds_by_fraction = {fraction: [] for fraction in fractions}
        for fold in original_folds:
            number = fold["fold"]
            subsets = _training_subsets(training_by_fold[number], seed, number, fractions)
            for fraction, train_ids in subsets.items():
                folds_by_fraction[fraction].append({**fold, "train_ids": train_ids})
        for fraction, folds in folds_by_fraction.items():
            memberships["training_size"].append({
                "seed": seed, "training_fraction": fraction, "folds": folds,
            })
            score = evaluate("training_size", seed, fraction, folds)
            scores_by_fraction[fraction].append(score)
    for fraction, scores in scores_by_fraction.items():
        summary_rows.append(_summarize(
            "training_size", fraction, pd.Series(scores), baseline.balanced_accuracy,
        ))

    summary, fold_metrics, repeat_metrics = (pd.DataFrame(rows).astype(
        {"seed": "Int64", "duplicate_of_seed": "Int64"}
    ) for rows in (summary_rows, fold_rows, repeat_rows))
    return RobustnessResults(summary, fold_metrics, repeat_metrics, memberships)

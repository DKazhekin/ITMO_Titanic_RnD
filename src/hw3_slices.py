"""Evaluate pooled development predictions by sex and ticket class."""

import pandas as pd

from src.metrics import classification_metrics


def slice_metrics(predictions: pd.DataFrame, development: pd.DataFrame) -> pd.DataFrame:
    """Return class recalls with exact counts for each validation slice."""
    features = {"Sex": ("female", "male"), "Pclass": (1, 2, 3)}
    columns = ["PassengerId", "Survived", "prediction", "probability"]
    joined = predictions[columns].merge(
        development[["PassengerId", *features]], on="PassengerId",
        how="outer", validate="one_to_one", indicator=True,
    )
    if joined["PassengerId"].isna().any() or not joined["_merge"].eq("both").all():
        raise ValueError("Validation predictions must cover development passengers exactly once")

    rows = []
    for feature, values in features.items():
        if not joined[feature].isin(values).all():
            raise ValueError(f"Unexpected or missing values in {feature}")
        for value in values:
            subset = joined.loc[joined[feature] == value]
            row = {
                "feature": feature, "value": value, "n": len(subset),
                "correct_0": 0, "n_0": 0, "correct_1": 0, "n_1": 0,
                "recall_0": None, "recall_1": None, "balanced_accuracy": None,
            }
            if not subset.empty:
                metrics = classification_metrics(
                    subset["Survived"], subset["prediction"], subset["probability"],
                )
                matrix = metrics["confusion_matrix"]
                row["correct_0"], row["correct_1"] = matrix[0][0], matrix[1][1]
                for name in ("n_0", "n_1", "recall_0", "recall_1", "balanced_accuracy"):
                    row[name] = metrics[name]
            rows.append(row)
    return pd.DataFrame(rows)

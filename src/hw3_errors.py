"""Describe recurring errors in the baseline validation predictions."""

import pandas as pd


_FEATURES = ["Sex", "Pclass", "Age", "Fare", "SibSp", "Parch", "Embarked"]
_OUTPUT_COLUMNS = [
    "error_type", "rule", "error_count", "actual_class_count",
    "PassengerId", "Ticket", "fold", "Survived", "prediction", "probability", *_FEATURES,
]


def error_examples(predictions: pd.DataFrame, development: pd.DataFrame) -> pd.DataFrame:
    """Count observed error patterns and attach one fixed passenger example per rule."""
    passengers = predictions.merge(
        development[["PassengerId", "Ticket", "Survived", *_FEATURES]],
        on="PassengerId",
        how="outer",
        suffixes=("", "_source"),
        validate="one_to_one",
        indicator=True,
    )
    if (
        passengers["PassengerId"].isna().any()
        or not passengers["_merge"].eq("both").all()
        or not passengers["Survived"].eq(passengers["Survived_source"]).fillna(False).all()
        or not passengers["Ticket"].eq(passengers["Ticket_source"]).fillna(False).all()
    ):
        raise ValueError("Validation predictions must match development passenger IDs, outcomes and tickets")

    female = passengers["Sex"].eq("female")
    male = passengers["Sex"].eq("male")
    third_class = passengers["Pclass"].eq(3)
    definitions = [
        (
            "third_class_female_deaths",
            "Sex = female; Pclass = 3; Survived = 0; prediction = 1",
            female & third_class, 0, 15,
        ),
        (
            "third_class_male_survivors",
            "Sex = male; Pclass = 3; Survived = 1; prediction = 0",
            male & third_class, 1, 128,
        ),
        (
            "second_or_third_class_boy_survivors",
            "Sex = male; Pclass in {2, 3}; recorded Age < 16; Survived = 1; prediction = 0",
            male & passengers["Pclass"].isin([2, 3]) & passengers["Age"].lt(16), 1, 79,
        ),
        (
            "high_fare_first_class_male_deaths",
            "Sex = male; Pclass = 1; recorded Fare >= 100; Survived = 0; prediction = 1",
            male & passengers["Pclass"].eq(1) & passengers["Fare"].ge(100), 0, 374,
        ),
    ]
    rows = []
    for error_type, rule, cohort, actual, example_id in definitions:
        actual_class = cohort & passengers["Survived"].eq(actual)
        errors = passengers.loc[actual_class & passengers["prediction"].eq(1 - actual)]
        example = errors.loc[errors["PassengerId"].eq(example_id)]
        if example.empty:
            raise ValueError(f"Passenger {example_id} does not match the {error_type} error rule")
        rows.append({
            "error_type": error_type,
            "rule": rule,
            "error_count": len(errors),
            "actual_class_count": int(actual_class.sum()),
            **example.iloc[0][["PassengerId", "Ticket", "fold", "Survived", "prediction",
                               "probability", *_FEATURES]].to_dict(),
        })
    return pd.DataFrame(rows, columns=_OUTPUT_COLUMNS)

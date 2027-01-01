"""
Preprocessing utilities for the Health without Distance malaria project.

The raw-data preparation below follows the transformations used in the
modelling notebooks (04–06), with the same eligibility rules and category
labels. Model-specific imputation and one-hot encoding remain inside the
scikit-learn Pipeline so they are fitted on training data only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# Predictor sets used in the baseline and expanded model specifications.
BASELINE_FEATURES = ["age_group", "sex", "residence", "zone"]
EXPANDED_FEATURES = BASELINE_FEATURES + ["wealth", "net_use"]

# Original DHS variables required to reproduce the modelling dataset.
REQUIRED_COLUMNS = [
    "hml35", "hv105", "hc27", "hv025", "shzone",
    "hv005", "hv021", "hv022", "hv270", "hml12",
]

VALUE_LABELS = {
    "sex": {1: "Male", 2: "Female"},
    "residence": {1: "Urban", 2: "Rural"},
    "zone": {
        1: "Highland epidemic prone",
        2: "Lake endemic",
        3: "Coast endemic",
        4: "Seasonal",
        5: "Low risk",
    },
    "wealth": {
        1: "Poorest",
        2: "Poorer",
        3: "Middle",
        4: "Richer",
        5: "Richest",
    },
    "net_use": {
        0: "Did not sleep under a net",
        1: "Only treated nets",
        2: "Treated and untreated nets",
        3: "Only untreated nets",
    },
}


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert the raw DHS Persons dataframe into the modelling dataset.

    This reproduces the existing notebook rules:
    - retain children aged 0–14 with a valid binary malaria RDT result;
    - create the binary target and three age groups;
    - convert the six-decimal DHS sampling weight;
    - require a positive weight and non-missing PSU and stratum identifiers;
    - map the categorical predictors to the labels used in the notebooks.

    Missing predictor categories are retained as missing values. They are
    imputed later inside the model pipeline, using training data only.

    Parameters
    ----------
    df:
        Raw Persons dataframe loaded with convert_categoricals=False.

    Returns
    -------
    pandas.DataFrame
        Eligible modelling dataset, retaining original columns and adding
        target, age_group, survey_weight, and labelled predictor columns.
    """
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise KeyError(f"Required variables missing from Persons dataset: {missing}")

    data = df.loc[
        df["hml35"].isin([0, 1]) & df["hv105"].between(0, 14)
    ].copy()

    data["target"] = data["hml35"].astype(int)

    age_conditions = [
        data["hv105"].between(0, 4),
        data["hv105"].between(5, 9),
        data["hv105"].between(10, 14),
    ]
    age_labels = ["Under 5 years", "5–9 years", "10–14 years"]

    data["age_group"] = np.select(
        age_conditions,
        age_labels,
        default="Unclassified",
    )
    data["age_group"] = data["age_group"].replace("Unclassified", np.nan)

    data["survey_weight"] = (
        pd.to_numeric(data["hv005"], errors="coerce") / 1_000_000
    )

    data = data.loc[
        data["survey_weight"].notna()
        & data["survey_weight"].gt(0)
        & data["hv021"].notna()
        & data["hv022"].notna()
    ].copy()

    data["sex"] = data["hc27"].map(VALUE_LABELS["sex"])
    data["residence"] = data["hv025"].map(VALUE_LABELS["residence"])
    data["zone"] = data["shzone"].map(VALUE_LABELS["zone"])
    data["wealth"] = data["hv270"].map(VALUE_LABELS["wealth"])
    data["net_use"] = data["hml12"].map(VALUE_LABELS["net_use"])

    return data


def build_preprocessor(feature_names: list[str]) -> ColumnTransformer:
    """
    Build the categorical preprocessing used by all three model families.

    Most-frequent imputation and one-hot encoding are fitted within the
    training pipeline. Unknown categories at prediction time are ignored,
    matching the original notebooks.
    """
    if not feature_names:
        raise ValueError("feature_names must contain at least one predictor.")

    return ColumnTransformer(
        transformers=[
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                list(feature_names),
            )
        ],
        remainder="drop",
    )

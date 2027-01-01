"""
Model-building and training utilities for Health without Distance.

The model configurations and Pipeline step names reproduce the baseline and
expanded models in notebooks 04 (logistic regression), 05 (decision tree),
and 06 (random forest).

Training survey weights are passed to the classifier step using the exact
step names required by scikit-learn Pipeline.fit().
"""

from __future__ import annotations

from typing import Literal

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from .preprocessing import build_preprocessor


ModelName = Literal["logistic_regression", "decision_tree", "random_forest"]

MODEL_STEP_NAMES = {
    "logistic_regression": "logistic_regression",
    "decision_tree": "decision_tree",
    "random_forest": "random_forest",
}


def build_logistic_pipeline(feature_names: list[str]) -> Pipeline:
    """Build the logistic-regression pipeline from Notebook 04."""
    return Pipeline(
        steps=[
            ("preprocessing", build_preprocessor(feature_names)),
            (
                "logistic_regression",
                LogisticRegression(
                    max_iter=2000,
                    solver="lbfgs",
                    class_weight=None,
                    random_state=42,
                ),
            ),
        ]
    )


def build_tree_pipeline(feature_names: list[str]) -> Pipeline:
    """Build the decision-tree pipeline from Notebook 05."""
    return Pipeline(
        steps=[
            ("preprocessing", build_preprocessor(feature_names)),
            (
                "decision_tree",
                DecisionTreeClassifier(
                    criterion="gini",
                    max_depth=4,
                    min_samples_leaf=50,
                    class_weight=None,
                    random_state=42,
                ),
            ),
        ]
    )


def build_random_forest_pipeline(feature_names: list[str]) -> Pipeline:
    """Build the random-forest pipeline from Notebook 06."""
    return Pipeline(
        steps=[
            ("preprocessing", build_preprocessor(feature_names)),
            (
                "random_forest",
                RandomForestClassifier(
                    n_estimators=500,
                    criterion="gini",
                    max_features="sqrt",
                    min_samples_leaf=50,
                    class_weight=None,
                    bootstrap=True,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def build_model(
    model_name: ModelName,
    feature_names: list[str],
) -> Pipeline:
    """
    Build one of the three established model pipelines.

    Parameters
    ----------
    model_name:
        One of: 'logistic_regression', 'decision_tree', 'random_forest'.
    feature_names:
        Predictor columns used by the baseline or expanded specification.
    """
    builders = {
        "logistic_regression": build_logistic_pipeline,
        "decision_tree": build_tree_pipeline,
        "random_forest": build_random_forest_pipeline,
    }

    if model_name not in builders:
        choices = ", ".join(builders)
        raise ValueError(f"Unknown model_name {model_name!r}. Choose from: {choices}.")

    return builders[model_name](feature_names)


def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model_name: ModelName,
    sample_weight: pd.Series | None = None,
) -> Pipeline:
    """
    Build and fit an established model pipeline.

    Pass the normalised training survey weights used in Notebooks 04–06.
    Do not pass test-set weights here.

    Parameters
    ----------
    X_train:
        Training predictors (baseline or expanded feature columns).
    y_train:
        Binary training target.
    model_name:
        Model family to fit.
    sample_weight:
        Optional training sample weights. In the project workflow these are
        the training survey weights normalised to mean 1.

    Returns
    -------
    sklearn.pipeline.Pipeline
        Fitted preprocessing + classifier pipeline.
    """
    if not isinstance(X_train, pd.DataFrame):
        raise TypeError("X_train must be a pandas DataFrame.")
    if X_train.empty:
        raise ValueError("X_train is empty.")
    if len(X_train) != len(y_train):
        raise ValueError("X_train and y_train must contain the same number of rows.")
    if pd.Series(y_train).nunique() < 2:
        raise ValueError("y_train must contain both target classes.")

    model = build_model(model_name, list(X_train.columns))
    fit_kwargs = {}

    if sample_weight is not None:
        if len(sample_weight) != len(X_train):
            raise ValueError("sample_weight and X_train must contain the same number of rows.")
        if pd.Series(sample_weight).isna().any():
            raise ValueError("sample_weight contains missing values.")
        if (pd.Series(sample_weight) < 0).any():
            raise ValueError("sample_weight cannot contain negative values.")

        classifier_step = MODEL_STEP_NAMES[model_name]
        fit_kwargs[f"{classifier_step}__sample_weight"] = sample_weight

    model.fit(X_train, y_train, **fit_kwargs)
    return model

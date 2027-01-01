"""
Evaluation utilities for Health without Distance.

The metric definitions reproduce the evaluation approach in notebooks
04–06 and the healthcare-oriented confusion-matrix analysis in notebook 08.

Both unweighted and survey-weighted evaluation are supported. Supply test
survey weights only when a survey-weighted result is required.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


DEFAULT_THRESHOLD = 0.50


def get_confusion_counts(
    y_true,
    probabilities,
    threshold: float = DEFAULT_THRESHOLD,
    sample_weight=None,
) -> dict:
    """
    Return TN, FP, FN and TP at the selected probability threshold.

    When sample_weight is supplied, the returned counts are weighted totals
    and may therefore be non-integer values.
    """
    predictions = (np.asarray(probabilities) >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
        sample_weight=sample_weight,
    ).ravel()

    return {"TN": tn, "FP": fp, "FN": fn, "TP": tp}


def safe_divide(numerator, denominator):
    """Divide safely, returning NaN when the denominator is zero."""
    return numerator / denominator if denominator != 0 else np.nan


def calculate_health_metrics(confusion_counts: dict) -> dict:
    """
    Calculate healthcare-oriented sensitivity, specificity and precision.

    The formulas follow notebook 08:
    sensitivity = TP / (TP + FN)
    specificity = TN / (TN + FP)
    precision   = TP / (TP + FP)
    """
    tp = confusion_counts["TP"]
    fn = confusion_counts["FN"]
    tn = confusion_counts["TN"]
    fp = confusion_counts["FP"]

    return {
        "Sensitivity": safe_divide(tp, tp + fn),
        "Specificity": safe_divide(tn, tn + fp),
        "Precision_healthcare": safe_divide(tp, tp + fp),
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
    }


def evaluate_predictions(
    y_true,
    probabilities,
    weights=None,
    threshold: float = DEFAULT_THRESHOLD,
) -> dict:
    """
    Calculate discrimination, threshold-based and probability metrics.

    Metric names follow the original logistic-regression evaluation in
    notebook 04. The threshold is configurable; the default is 0.50 as used
    in notebooks 04–06 and 08.
    """
    y_array = np.asarray(y_true)
    probability_array = np.asarray(probabilities)

    if y_array.ndim != 1 or probability_array.ndim != 1:
        raise ValueError("y_true and probabilities must be one-dimensional.")
    if len(y_array) != len(probability_array):
        raise ValueError("y_true and probabilities must have equal length.")
    if len(y_array) == 0:
        raise ValueError("Cannot evaluate empty inputs.")
    if not np.isfinite(probability_array).all():
        raise ValueError("probabilities contain missing or infinite values.")
    if ((probability_array < 0) | (probability_array > 1)).any():
        raise ValueError("probabilities must be between 0 and 1.")
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1.")
    if set(np.unique(y_array)) - {0, 1}:
        raise ValueError("y_true must contain binary labels coded as 0 and 1.")
    if len(np.unique(y_array)) < 2:
        raise ValueError("ROC-AUC and balanced accuracy require both target classes.")

    if weights is not None:
        weight_array = np.asarray(weights)
        if weight_array.ndim != 1 or len(weight_array) != len(y_array):
            raise ValueError("weights must be one-dimensional and match y_true.")
        if not np.isfinite(weight_array).all() or (weight_array < 0).any():
            raise ValueError("weights must be finite and non-negative.")
        weights = weight_array

    predictions = (probability_array >= threshold).astype(int)

    metrics = {
        "ROC_AUC": roc_auc_score(
            y_array, probability_array, sample_weight=weights
        ),
        "Average_precision": average_precision_score(
            y_array, probability_array, sample_weight=weights
        ),
        "Precision": precision_score(
            y_array, predictions, sample_weight=weights, zero_division=0
        ),
        "Recall_sensitivity": recall_score(
            y_array, predictions, sample_weight=weights, zero_division=0
        ),
        "F1": f1_score(
            y_array, predictions, sample_weight=weights, zero_division=0
        ),
        "Balanced_accuracy": balanced_accuracy_score(
            y_array, predictions, sample_weight=weights
        ),
        "Brier_score": brier_score_loss(
            y_array, probability_array, sample_weight=weights
        ),
    }

    confusion_counts = get_confusion_counts(
        y_array,
        probability_array,
        threshold=threshold,
        sample_weight=weights,
    )
    metrics.update(calculate_health_metrics(confusion_counts))
    metrics["Accuracy"] = accuracy_score(
        y_array, predictions, sample_weight=weights
    )
    metrics["Threshold"] = threshold

    return metrics


def evaluate_model(
    model,
    X_test: pd.DataFrame,
    y_test,
    weights=None,
    threshold: float = DEFAULT_THRESHOLD,
) -> dict:
    """
    Generate positive-class probabilities and evaluate a fitted classifier.

    Parameters
    ----------
    model:
        A fitted classifier or fitted sklearn Pipeline with predict_proba().
    X_test:
        Test predictors in the same column structure used for training.
    y_test:
        Binary test target (0 = RDT negative, 1 = RDT positive).
    weights:
        Optional test survey weights. Omit for unweighted evaluation.
    threshold:
        Probability threshold used for threshold-based metrics.

    Returns
    -------
    dict
        Evaluation metrics, healthcare-oriented measures and confusion counts.
    """
    if not hasattr(model, "predict_proba"):
        raise TypeError("model must provide predict_proba(); fit it before evaluation.")

    probabilities = model.predict_proba(X_test)

    if probabilities.ndim != 2 or probabilities.shape[1] != 2:
        raise ValueError("Expected predict_proba() output with two class columns.")

    # Locate the probability column for the positive class (label 1).
    classes = getattr(model, "classes_", None)
    if classes is None and hasattr(model, "named_steps"):
        final_estimator = list(model.named_steps.values())[-1]
        classes = getattr(final_estimator, "classes_", None)

    if classes is None or 1 not in classes:
        raise ValueError("Could not identify positive class 1 in the fitted model.")

    positive_class_index = list(classes).index(1)
    positive_probabilities = probabilities[:, positive_class_index]

    return evaluate_predictions(
        y_test,
        positive_probabilities,
        weights=weights,
        threshold=threshold,
    )

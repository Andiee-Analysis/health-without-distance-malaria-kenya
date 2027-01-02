"""
Prediction interface for the Health Without Distance Phase A prototype.

This module loads the exported model and produces a malaria RDT-positive
probability from the four predictors used by the Phase A baseline model.

It does not load or require the raw KIMS/DHS dataset.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


# Project layout:
# Health without Distance/
# ├── models/
# │   ├── hwd_phase_a_baseline.joblib
# │   └── hwd_phase_a_metadata.json
# └── src/
#     └── predict.py

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "hwd_phase_a_baseline.joblib"
METADATA_PATH = PROJECT_ROOT / "models" / "hwd_phase_a_metadata.json"

BASELINE_FEATURES = ["age_group", "sex", "residence", "zone"]


def load_model(
    model_path: Path | str = MODEL_PATH,
) -> Any:
    """Load the exported Phase A model from disk."""
    model_path = Path(model_path)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}\n"
            "Run `python -m src.export_model` from the project root first."
        )

    return joblib.load(model_path)


def load_metadata(
    metadata_path: Path | str = METADATA_PATH,
) -> dict:
    """Load model metadata, if the metadata file is available."""
    metadata_path = Path(metadata_path)

    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Model metadata not found: {metadata_path}"
        )

    with metadata_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def _positive_class_probability(model: Any, inputs: pd.DataFrame) -> float:
    """Return the predicted probability for target class 1."""
    probabilities = model.predict_proba(inputs)

    # A fitted sklearn Pipeline exposes the final estimator's classes_.
    classes = getattr(model, "classes_", None)
    if classes is None:
        raise AttributeError(
            "The loaded model does not expose classes_. "
            "Check that the exported artifact is a fitted classifier pipeline."
        )

    positive_class_positions = np.flatnonzero(np.asarray(classes) == 1)

    if len(positive_class_positions) != 1:
        raise ValueError(
            f"Could not identify target class 1. Model classes are: {classes}"
        )

    return float(probabilities[0, positive_class_positions[0]])


def predict_from_inputs(
    age_group: str,
    sex: str,
    residence: str,
    zone: str,
    model: Any | None = None,
) -> dict:
    """
    Predict the model-estimated probability of an RDT-positive result.

    Input values must use the same category labels as the training data.
    This function deliberately does not apply a clinical risk threshold.
    """
    input_data = pd.DataFrame(
        [
            {
                "age_group": age_group,
                "sex": sex,
                "residence": residence,
                "zone": zone,
            }
        ],
        columns=BASELINE_FEATURES,
    )

    if model is None:
        model = load_model()

    probability = _positive_class_probability(model, input_data)

    return {
        "estimated_probability": probability,
        "estimated_percentage": probability * 100,
        "input_features": input_data.iloc[0].to_dict(),
        "target_description": "Malaria RDT-positive result (model target)",
        "model_status": "Research prototype; not clinically validated",
        "clinical_use": False,
    }


def predict_from_dataframe(
    input_data: pd.DataFrame,
    model: Any | None = None,
) -> pd.DataFrame:
    """
    Predict RDT-positive probabilities for one or more rows.

    The dataframe must contain the four Phase A predictors. Extra columns
    are ignored; missing required columns raise a clear error.
    """
    missing_features = [
        feature for feature in BASELINE_FEATURES
        if feature not in input_data.columns
    ]

    if missing_features:
        raise ValueError(
            "Missing required predictor columns: "
            + ", ".join(missing_features)
        )

    model_input = input_data[BASELINE_FEATURES].copy()

    if model is None:
        model = load_model()

    probabilities = model.predict_proba(model_input)
    classes = getattr(model, "classes_", None)

    if classes is None:
        raise AttributeError(
            "The loaded model does not expose classes_. "
            "Check that the exported artifact is a fitted classifier pipeline."
        )

    positive_class_positions = np.flatnonzero(np.asarray(classes) == 1)

    if len(positive_class_positions) != 1:
        raise ValueError(
            f"Could not identify target class 1. Model classes are: {classes}"
        )

    result = model_input.copy()
    result["estimated_probability"] = probabilities[
        :, positive_class_positions[0]
    ]
    result["estimated_percentage"] = (
        result["estimated_probability"] * 100
    )

    return result

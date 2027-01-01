"""
Integration test for all three baseline models in Health without Distance.

Run from the project root:
    python test_integration.py

Uses the same eligibility rules, baseline predictors, PSU-grouped 80/20
split (random_state=42), and normalised training survey weights as notebooks
04, 05 and 06. The restricted DHS data is read locally and is not modified.
"""

import os
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src.preprocessing import BASELINE_FEATURES, preprocess_data
from src.train import train_model
from src.evaluate import evaluate_model


DATA_DIR = Path(
    os.getenv(
        "HEALTH_WITHOUT_DISTANCE_DATA_DIR",
        r"C:\Users\wanga\Desktop\Health without Distance\kimsfiles",
    )
)
PERSONS_PATH = DATA_DIR / "KEPR81FL.DTA"

MODELS = [
    ("logistic_regression", "Notebook 04 — Logistic regression"),
    ("decision_tree", "Notebook 05 — Decision tree"),
    ("random_forest", "Notebook 06 — Random forest"),
]


def main():
    if not PERSONS_PATH.exists():
        raise FileNotFoundError(
            f"Could not find {PERSONS_PATH}\n"
            "Set HEALTH_WITHOUT_DISTANCE_DATA_DIR to the folder containing "
            "KEPR81FL.DTA."
        )

    print("\n1. Loading restricted DHS Persons dataset...")
    persons = pd.read_stata(PERSONS_PATH, convert_categoricals=False)
    print(f"Raw dataset: {persons.shape[0]:,} rows × {persons.shape[1]:,} columns")

    print("\n2. Applying reusable preprocessing...")
    data = preprocess_data(persons)
    print(f"Eligible records: {len(data):,}")

    print("\n3. Recreating the common PSU-grouped split...")
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42,
    )
    train_idx, test_idx = next(
        splitter.split(data, data["target"], groups=data["hv021"])
    )
    train = data.iloc[train_idx].copy()
    test = data.iloc[test_idx].copy()

    shared_psus = set(train["hv021"]) & set(test["hv021"])
    if shared_psus:
        raise AssertionError(
            f"PSU leakage: {len(shared_psus)} PSUs occur in both splits."
        )

    X_train = train[BASELINE_FEATURES]
    X_test = test[BASELINE_FEATURES]
    y_train = train["target"]
    y_test = test["target"]

    # Same weight treatment as notebooks 04–06.
    w_train = train["survey_weight"] / train["survey_weight"].mean()
    w_test = test["survey_weight"]

    if y_train.nunique() != 2 or y_test.nunique() != 2:
        raise AssertionError("Both splits must contain both target classes.")

    print(f"Training records: {len(train):,}")
    print(f"Test records: {len(test):,}")
    print(f"Training PSUs: {train['hv021'].nunique():,}")
    print(f"Test PSUs: {test['hv021'].nunique():,}")
    print(f"Shared PSUs: {len(shared_psus)}")

    results = []

    for model_name, notebook_label in MODELS:
        print(f"\n4. Training {notebook_label}...")
        model = train_model(
            X_train,
            y_train,
            model_name=model_name,
            sample_weight=w_train,
        )

        print(f"5. Evaluating {notebook_label}...")
        unweighted = evaluate_model(
            model, X_test, y_test, weights=None, threshold=0.50
        )
        weighted = evaluate_model(
            model, X_test, y_test, weights=w_test, threshold=0.50
        )

        row = {
            "model": model_name,
            "unweighted_ROC_AUC": unweighted["ROC_AUC"],
            "weighted_ROC_AUC": weighted["ROC_AUC"],
            "unweighted_average_precision": unweighted["Average_precision"],
            "weighted_average_precision": weighted["Average_precision"],
            "unweighted_precision_at_0.50": unweighted["Precision"],
            "unweighted_recall_at_0.50": unweighted["Recall_sensitivity"],
            "unweighted_F1_at_0.50": unweighted["F1"],
            "unweighted_balanced_accuracy_at_0.50": unweighted["Balanced_accuracy"],
            "unweighted_Brier_score": unweighted["Brier_score"],
            "weighted_Brier_score": weighted["Brier_score"],
            "unweighted_sensitivity": unweighted["Sensitivity"],
            "unweighted_specificity": unweighted["Specificity"],
            "unweighted_TN": unweighted["TN"],
            "unweighted_FP": unweighted["FP"],
            "unweighted_FN": unweighted["FN"],
            "unweighted_TP": unweighted["TP"],
            "maximum_probability": model.predict_proba(X_test)[:, 1].max(),
            "predicted_positive_at_0.50": int(
                (model.predict_proba(X_test)[:, 1] >= 0.50).sum()
            ),
        }
        results.append(row)

        print(
            f"  Unweighted ROC-AUC: {unweighted['ROC_AUC']:.4f} | "
            f"Weighted ROC-AUC: {weighted['ROC_AUC']:.4f}"
        )
        print(
            f"  Unweighted AP: {unweighted['Average_precision']:.4f} | "
            f"Weighted AP: {weighted['Average_precision']:.4f}"
        )
        print(
            f"  Sensitivity: {unweighted['Sensitivity']:.4f} | "
            f"Specificity: {unweighted['Specificity']:.4f} | "
            f"Predicted positives at 0.50: "
            f"{row['predicted_positive_at_0.50']}"
        )

        results_df = pd.DataFrame(results).set_index("model")

        print("\n" + "=" * 60)
        print("BASELINE MODEL INTEGRATION RESULTS")
        print("=" * 60)

        key_metrics = [
    "unweighted_ROC_AUC",
    "weighted_ROC_AUC",
    "unweighted_average_precision",
    "weighted_average_precision",
    "unweighted_Brier_score",
    "weighted_Brier_score",
    "unweighted_sensitivity",
    "unweighted_specificity",
    "predicted_positive_at_0.50",
]

    for model_name, row in results_df.iterrows():
     print(f"\n{model_name.upper()}")

    for metric in key_metrics:
        print(f"{metric}: {row[metric]:.4f}")

# Save complete results
    results_df.to_csv(
    "baseline_model_integration_results.csv"
)

    print("\nComplete results saved to:")
    print("baseline_model_integration_results.csv")

    print("\nINTEGRATION TEST PASSED")


if __name__ == "__main__":
    main()

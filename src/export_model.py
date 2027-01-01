
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src.preprocessing import preprocess_data, BASELINE_FEATURES
from src.train import train_model


# Project directories
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "KEPR81FL.DTA"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "random_forest_baseline.joblib"


def main():

    # 1. Load restricted data locally
    print("Loading KMIS data...")

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Data file not found: {DATA_PATH}"
        )

    raw_data = pd.read_stata(
        DATA_PATH,
        convert_categoricals=False
    )

    # 2. Apply established preprocessing
    print("Preparing modelling dataset...")

    data = preprocess_data(raw_data)

    # 3. Reproduce the grouped train-test split
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42
    )

    train_idx, test_idx = next(
        splitter.split(data, groups=data["hv021"])
    )

    train_data = data.iloc[train_idx].copy()
    test_data = data.iloc[test_idx].copy()

    # Verify no PSU overlap
    train_psus = set(train_data["hv021"])
    test_psus = set(test_data["hv021"])

    assert train_psus.isdisjoint(test_psus), (
        "PSU overlap detected!"
    )

    # 4. Prepare training variables
    X_train = train_data[BASELINE_FEATURES]
    y_train = train_data["target"]

    # Normalise training survey weights to mean 1
    weights = train_data["survey_weight"]
    w_train = weights / weights.mean()

    # 5. Train the baseline Random Forest
    print("Training baseline Random Forest...")

    model = train_model(
        X_train=X_train,
        y_train=y_train,
        model_name="random_forest",
        sample_weight=w_train
    )

    # 6. Save fitted pipeline locally
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, MODEL_PATH)

    # 7. Report training information
    print("\nModel export successful!")
    print(f"Eligible observations: {len(data):,}")
    print(f"Training observations: {len(train_data):,}")
    print(f"Test observations: {len(test_data):,}")
    print(f"Training PSUs: {len(train_psus):,}")
    print(f"Test PSUs: {len(test_psus):,}")
    print(f"Model saved to: {MODEL_PATH}")


if __name__ == "__main__":
    main()

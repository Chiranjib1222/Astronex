
import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)


BASE_DIR = Path(__file__).resolve().parent

DATASET_FILE = BASE_DIR / "data" / "cme_training_data.csv"
AUDIT_FILE = BASE_DIR / "data" / "enlil_forecast_audit.csv"


def build_pipeline(numeric_features, categorical_features):

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessing = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

    classifier = RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        min_samples_split=4,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    return Pipeline([
        ("preprocessing", preprocessing),
        ("classifier", classifier)
    ])


def evaluate_model(name, X, y, numeric_features, categorical_features):

    model = build_pipeline(
        numeric_features,
        categorical_features
    )

    cv = StratifiedKFold(
        n_splits=3,
        shuffle=True,
        random_state=42
    )

    predictions = cross_val_predict(
        model,
        X,
        y,
        cv=cv
    )

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    print("Accuracy:", round(
        accuracy_score(y, predictions), 4
    ))

    print("Balanced Accuracy:", round(
        balanced_accuracy_score(y, predictions), 4
    ))

    print("Macro F1:", round(
        f1_score(
            y,
            predictions,
            average="macro",
            zero_division=0
        ), 4
    ))

    print("\nClassification Report:")
    print(classification_report(
        y,
        predictions,
        zero_division=0
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(
        y,
        predictions,
        labels=["HIGH", "LOW", "MODERATE"]
    ))

    return predictions


def main():

    print("\nASTRONEX ENLIL FEATURE EXPERIMENT")

    if not DATASET_FILE.exists() or not AUDIT_FILE.exists():
        raise FileNotFoundError(
            "Training dataset or ENLIL audit CSV is missing."
        )

    df = pd.read_csv(DATASET_FILE)
    enlil = pd.read_csv(AUDIT_FILE)

    # Match using NASA CME activity ID
    df["activity_id"] = df["activity_id"].astype(str)
    enlil["activity_id"] = enlil["activity_id"].astype(str)

    combined = df.merge(
        enlil,
        on="activity_id",
        how="inner",
        suffixes=("", "_audit"),
        validate="one_to_one"
    )

    # Only use simulations completed before arrival
    combined = combined[
        combined["timing_status"] == "Completed before arrival"
    ].copy()

    # Convert forecast fields to numeric
    enlil_features = [
        "forecast_kp_90",
        "forecast_kp_135",
        "forecast_kp_180"
    ]

    for column in enlil_features:
        combined[column] = pd.to_numeric(
            combined[column],
            errors="coerce"
        )

    # Remove rows where all three ENLIL forecasts are missing
    combined = combined.dropna(
        subset=enlil_features,
        how="all"
    )

    print("Matched usable records:", len(combined))
    print("\nRisk distribution:")
    print(combined["risk_label"].value_counts())

    if combined["risk_label"].value_counts().min() < 3:
        print(
            "\nNot enough examples in every class "
            "for this experiment."
        )
        return

    base_numeric = [
        "speed",
        "half_angle",
        "latitude",
        "longitude"
    ]

    categorical = ["cme_type"]

    # Existing feature set
    X_base = combined[
        base_numeric + categorical
    ].copy()

    # Existing features plus NASA ENLIL forecasts
    X_enlil = combined[
        base_numeric + categorical + enlil_features
    ].copy()

    y = combined["risk_label"].astype(str)

    print("\nMODEL A: Original CME features")

    predictions_a = evaluate_model(
        "MODEL A - BASELINE",
        X_base,
        y,
        base_numeric,
        categorical
    )

    print("\nMODEL B: CME + ENLIL forecast features")

    predictions_b = evaluate_model(
        "MODEL B - ENLIL FEATURES",
        X_enlil,
        y,
        base_numeric + enlil_features,
        categorical
    )

    print("\n" + "=" * 60)
    print("EXPERIMENT COMPARISON")
    print("=" * 60)

    print(
        "Baseline balanced accuracy:",
        round(balanced_accuracy_score(y, predictions_a), 4)
    )

    print(
        "ENLIL balanced accuracy:",
        round(balanced_accuracy_score(y, predictions_b), 4)
    )

    print(
        "Baseline macro F1:",
        round(f1_score(y, predictions_a, average="macro", zero_division=0), 4)
    )

    print(
        "ENLIL macro F1:",
        round(f1_score(y, predictions_b, average="macro", zero_division=0), 4)
    )

    print("\nIMPORTANT:")
    print(
        "This is a preliminary experiment, not independent "
        "chronological validation."
    )
    print(
        "The dataset contains only three HIGH-risk records."
    )
    print(
        "The audit selected the latest available pre-arrival "
        "simulation, not necessarily the simulation available "
        "at the original prediction time."
    )


if __name__ == "__main__":
    main()

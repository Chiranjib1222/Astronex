
import json
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd

from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = BASE_DIR / "data" / "cme_training_data.csv"

MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_FILE = MODEL_DIR / "astronex_random_forest.joblib"
METADATA_FILE = MODEL_DIR / "training_metadata.json"

NUMERIC_FEATURES = [
    "speed",
    "half_angle",
    "latitude",
    "longitude"
]

CATEGORICAL_FEATURES = [
    "cme_type"
]

TARGET = "risk_label"

EXPECTED_CLASSES = [
    "HIGH",
    "LOW",
    "MODERATE"
]


# --------------------------------------------------
# BUILD MACHINE LEARNING PIPELINE
# --------------------------------------------------

def build_model():

    numeric_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        )
    ])

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore")
        )
    ])

    preprocessing = ColumnTransformer([
        (
            "numeric",
            numeric_pipeline,
            NUMERIC_FEATURES
        ),
        (
            "categorical",
            categorical_pipeline,
            CATEGORICAL_FEATURES
        )
    ])

    classifier = RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        min_samples_split=4,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    model = Pipeline([
        ("preprocessing", preprocessing),
        ("classifier", classifier)
    ])

    return model


# --------------------------------------------------
# TRAINING FUNCTION
# --------------------------------------------------

def train_model():

    print("\n" + "=" * 55)
    print("       ASTRONEX MACHINE LEARNING TRAINING")
    print("=" * 55)

    # ----------------------------------------------
    # 1. LOAD DATASET
    # ----------------------------------------------

    if not DATA_FILE.exists():

        raise FileNotFoundError(
            "Training dataset not found. "
            "Run python ml/dataset.py first."
        )

    df = pd.read_csv(DATA_FILE)

    print("\nDataset loaded successfully.")
    print("Total records:", len(df))

    if len(df) < 30:

        raise ValueError(
            f"Only {len(df)} records found. "
            "Collect more historical data before training."
        )

    # ----------------------------------------------
    # 2. VALIDATE REQUIRED COLUMNS
    # ----------------------------------------------

    required_columns = (
        NUMERIC_FEATURES
        + CATEGORICAL_FEATURES
        + [TARGET]
    )

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:

        raise ValueError(
            f"Missing dataset columns: {missing_columns}"
        )

    df = df.dropna(subset=[TARGET]).copy()

    df[TARGET] = df[TARGET].astype(str).str.upper().str.strip()

    invalid_labels = sorted(
        set(df[TARGET]) - set(EXPECTED_CLASSES)
    )

    if invalid_labels:

        raise ValueError(
            f"Unexpected risk labels found: {invalid_labels}"
        )

    # ----------------------------------------------
    # 3. DISPLAY CLASS DISTRIBUTION
    # ----------------------------------------------

    class_counts = df[TARGET].value_counts()

    print("\nRISK CLASS DISTRIBUTION")
    print("-" * 35)

    for risk in EXPECTED_CLASSES:

        count = int(class_counts.get(risk, 0))

        percentage = (
            count / len(df) * 100
            if len(df) > 0
            else 0
        )

        print(
            f"{risk:10} : {count:4} records "
            f"({percentage:.2f}%)"
        )

    if len(class_counts) < 2:

        raise ValueError(
            "At least two risk classes are required."
        )

    if class_counts.min() < 2:

        raise ValueError(
            "Every risk class needs at least two records "
            "for Leave-One-Out evaluation."
        )

    if class_counts.get("HIGH", 0) < 10:

        warnings.warn(
            "HIGH-risk examples are limited. "
            "HIGH-risk predictions will have substantial uncertainty."
        )

    # ----------------------------------------------
    # 4. PREPARE FEATURES AND TARGET
    # ----------------------------------------------

    X = df[
        NUMERIC_FEATURES + CATEGORICAL_FEATURES
    ].copy()

    y = df[TARGET].copy()

    # ----------------------------------------------
    # 5. BUILD MODEL
    # ----------------------------------------------

    model = build_model()

    # ----------------------------------------------
    # 6. LEAVE-ONE-OUT CROSS-VALIDATION
    # ----------------------------------------------

    print("\nPRELIMINARY MODEL EVALUATION")
    print("-" * 35)

    print(
        "Evaluation method: "
        "Leave-One-Out Cross-Validation"
    )

    print(
        "Each record is tested once while "
        "the remaining records train the model."
    )

    print("\nRunning cross-validation...")

    loo = LeaveOneOut()

    predictions = cross_val_predict(
        model,
        X,
        y,
        cv=loo,
        method="predict",
        n_jobs=1
    )

    # ----------------------------------------------
    # 7. EVALUATION METRICS
    # ----------------------------------------------

    accuracy = accuracy_score(
        y,
        predictions
    )

    labels = sorted(y.unique())

    report_text = classification_report(
        y,
        predictions,
        labels=labels,
        zero_division=0
    )

    report_dict = classification_report(
        y,
        predictions,
        labels=labels,
        zero_division=0,
        output_dict=True
    )

    matrix = confusion_matrix(
        y,
        predictions,
        labels=labels
    )

    print("\nAccuracy:", round(accuracy, 4))

    print("\nCLASSIFICATION REPORT")
    print("-" * 35)
    print(report_text)

    print("CONFUSION MATRIX")
    print("-" * 35)

    print("Class order:", labels)
    print(matrix)

    # ----------------------------------------------
    # 8. TRAIN FINAL MODEL ON ALL RECORDS
    # ----------------------------------------------

    print("\nTRAINING FINAL MODEL...")
    print("-" * 35)

    model.fit(X, y)

    # ----------------------------------------------
    # 9. SAVE TRAINED MODEL
    # ----------------------------------------------

    joblib.dump(model, MODEL_FILE)

    print("\nModel saved successfully.")
    print("Location:", MODEL_FILE)

    print("\nLearned classes:")
    print(list(model.classes_))

    # ----------------------------------------------
    # 10. SAVE TRAINING METADATA
    # ----------------------------------------------

    metadata = {
        "model_name": "ASTRONEX Random Forest",
        "model_type": "Scikit-learn RandomForestClassifier",
        "trained_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "dataset_file": str(DATA_FILE),
        "dataset_records": int(len(df)),

        "features": (
            NUMERIC_FEATURES
            + CATEGORICAL_FEATURES
        ),

        "target": TARGET,

        "classes": [
            str(value)
            for value in model.classes_
        ],

        "class_distribution": {
            str(key): int(value)
            for key, value in class_counts.items()
        },

        "evaluation": {
            "method": "Leave-One-Out Cross-Validation",
            "accuracy": float(accuracy),
            "classification_report": report_dict,
            "confusion_matrix": matrix.tolist(),
            "confusion_matrix_labels": labels
        },

        "limitations": [
            "Small historical training dataset",
            "Only a few HIGH-risk examples",
            "Cross-validation is preliminary",
            "Model scores are not calibrated probabilities",
            "Historical association does not prove CME causation",
            "Not validated for operational space weather forecasting"
        ]
    }

    with open(
        METADATA_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    print("\nTraining metadata saved.")
    print("Location:", METADATA_FILE)

    # ----------------------------------------------
    # 11. TRAINING SUMMARY
    # ----------------------------------------------

    print("\n" + "=" * 55)
    print("          ASTRONEX TRAINING COMPLETE")
    print("=" * 55)

    print("Dataset records:", len(df))
    print("Model accuracy:", round(accuracy * 100, 2), "%")
    print("Model classes:", list(model.classes_))

    print("\nSaved files:")
    print("1.", MODEL_FILE)
    print("2.", METADATA_FILE)

    print(
        "\nIMPORTANT: Evaluation is preliminary. "
        "It does not establish real-world forecasting accuracy."
    )


# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":

    train_model()

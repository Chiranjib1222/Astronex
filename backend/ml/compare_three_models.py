
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from xgboost import XGBClassifier


warnings.filterwarnings("ignore")


# --------------------------------------------------
# PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = (
    BASE_DIR
    / "ml"
    / "data"
    / "cme_training_data_enhanced.csv"
)

EXISTING_RF_MODEL = (
    BASE_DIR
    / "ml"
    / "models"
    / "astronex_random_forest.joblib"
)

RESULTS_DIR = (
    BASE_DIR
    / "ml"
    / "results"
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

RESULTS_FILE = (
    RESULTS_DIR
    / "three_model_comparison.json"
)


# --------------------------------------------------
# FEATURES
# --------------------------------------------------

NUMERIC_FEATURES = [
    "speed",
    "half_angle",
    "latitude",
    "longitude",
]

CATEGORICAL_FEATURES = [
    "cme_type",
]

FEATURES = (
    NUMERIC_FEATURES
    + CATEGORICAL_FEATURES
)

TARGET = "risk_label"

CLASS_ORDER = [
    "HIGH",
    "LOW",
    "MODERATE",
]

# XGBoost integer encoding.
LABEL_TO_NUMBER = {
    label: index
    for index, label in enumerate(CLASS_ORDER)
}

NUMBER_TO_LABEL = {
    index: label
    for label, index in LABEL_TO_NUMBER.items()
}


# --------------------------------------------------
# PREPROCESSING
# --------------------------------------------------

def build_preprocessor():

    numeric_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="median"
                ),
            ),
            (
                "scaler",
                StandardScaler(),
            ),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent"
                ),
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                NUMERIC_FEATURES,
            ),
            (
                "categorical",
                categorical_pipeline,
                CATEGORICAL_FEATURES,
            ),
        ]
    )


# --------------------------------------------------
# DATASET
# --------------------------------------------------

def load_dataset():

    print("\nLoading enhanced CME dataset...")

    if not DATA_FILE.exists():

        raise FileNotFoundError(
            f"Dataset not found: {DATA_FILE}"
        )

    df = pd.read_csv(
        DATA_FILE
    )

    required_columns = (
        FEATURES
        + [
            TARGET,
            "arrival_time",
        ]
    )

    missing = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing:

        raise ValueError(
            f"Missing required columns: {missing}"
        )

    df["arrival_time"] = pd.to_datetime(
        df["arrival_time"],
        utc=True,
        errors="coerce",
    )

    df = df.dropna(
        subset=[
            "arrival_time",
            TARGET,
        ]
    ).copy()

    df = df.sort_values(
        "arrival_time"
    ).reset_index(
        drop=True
    )

    X = df[FEATURES].copy()

    y = df[TARGET].astype(
        str
    ).copy()

    unknown_labels = (
        set(y.unique())
        - set(CLASS_ORDER)
    )

    if unknown_labels:

        raise ValueError(
            f"Unknown risk labels: {unknown_labels}"
        )

    print(
        "Total records:",
        len(df),
    )

    print("\nRisk distribution:")

    print(
        y.value_counts()
    )

    return df, X, y


# --------------------------------------------------
# CHRONOLOGICAL SPLIT
# --------------------------------------------------

def chronological_split(
    df,
    X,
    y,
):

    split_index = int(
        len(df) * 0.80
    )

    if (
        split_index <= 0
        or split_index >= len(df)
    ):

        raise ValueError(
            "Insufficient records for chronological split."
        )

    X_train = X.iloc[
        :split_index
    ]

    X_test = X.iloc[
        split_index:
    ]

    y_train = y.iloc[
        :split_index
    ]

    y_test = y.iloc[
        split_index:
    ]

    print("\nCHRONOLOGICAL VALIDATION")
    print("------------------------")

    print(
        "Training records:",
        len(X_train),
    )

    print(
        "Testing records:",
        len(X_test),
    )

    print(
        "Training period:",
        df["arrival_time"].iloc[0],
        "to",
        df["arrival_time"].iloc[split_index - 1],
    )

    print(
        "Testing period:",
        df["arrival_time"].iloc[split_index],
        "to",
        df["arrival_time"].iloc[-1],
    )

    print("\nTraining distribution:")

    print(
        y_train.value_counts()
    )

    print("\nTesting distribution:")

    print(
        y_test.value_counts()
    )

    return (
        X_train,
        X_test,
        y_train,
        y_test,
    )


# --------------------------------------------------
# SAMPLE WEIGHTS
# --------------------------------------------------

def calculate_sample_weights(y_train):

    class_counts = y_train.value_counts()

    number_of_classes = len(
        class_counts
    )

    weights = y_train.map(
        lambda label: (
            len(y_train)
            / (
                number_of_classes
                * class_counts[label]
            )
        )
    )

    return weights.to_numpy(
        dtype=float
    )


# --------------------------------------------------
# MODEL DEFINITIONS
# --------------------------------------------------

def build_models():

    # Random Forest.
    random_forest = Pipeline(
        steps=[
            (
                "preprocessor",
                build_preprocessor(),
            ),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=10,
                    min_samples_split=4,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    # XGBoost.
    xgboost_model = Pipeline(
        steps=[
            (
                "preprocessor",
                build_preprocessor(),
            ),
            (
                "classifier",
                XGBClassifier(
                    n_estimators=200,
                    max_depth=3,
                    learning_rate=0.03,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    objective="multi:softprob",
                    num_class=len(CLASS_ORDER),
                    eval_metric="mlogloss",
                    reg_lambda=2,
                    random_state=42,
                    n_jobs=2,
                    tree_method="hist",
                ),
            ),
        ]
    )

    # Logistic Regression.
    logistic_regression = Pipeline(
        steps=[
            (
                "preprocessor",
                build_preprocessor(),
            ),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=3000,
                    random_state=42,
                ),
            ),
        ]
    )

    return {
        "Random Forest": random_forest,
        "XGBoost": xgboost_model,
        "Logistic Regression": logistic_regression,
    }


# --------------------------------------------------
# MODEL EVALUATION
# --------------------------------------------------

def evaluate_model(
    name,
    model,
    X_train,
    X_test,
    y_train,
    y_test,
    sample_weights,
):

    print("\n" + "=" * 55)

    print(
        name.upper()
    )

    print("=" * 55)

    # ----------------------------------------------
    # FIT MODEL
    # ----------------------------------------------

    if name == "XGBoost":

        y_fit = y_train.map(
            LABEL_TO_NUMBER
        )

        if y_fit.isna().any():

            raise ValueError(
                "Unknown class label during XGBoost encoding."
            )

        model.fit(
            X_train,
            y_fit.astype(int),
            classifier__sample_weight=sample_weights,
        )

        raw_predictions = model.predict(
            X_test
        )

        predictions = np.array(
            [
                NUMBER_TO_LABEL[int(value)]
                for value in raw_predictions
            ]
        )

    else:

        model.fit(
            X_train,
            y_train,
        )

        predictions = model.predict(
            X_test
        )

    # ----------------------------------------------
    # METRICS
    # ----------------------------------------------

    accuracy = accuracy_score(
        y_test,
        predictions,
    )

    balanced_accuracy = balanced_accuracy_score(
        y_test,
        predictions,
    )

    macro_f1 = f1_score(
        y_test,
        predictions,
        labels=CLASS_ORDER,
        average="macro",
        zero_division=0,
    )

    report = classification_report(
        y_test,
        predictions,
        labels=CLASS_ORDER,
        zero_division=0,
        output_dict=True,
    )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=CLASS_ORDER,
    )

    high_support = int(
        report["HIGH"]["support"]
    )

    high_recall = (
        float(report["HIGH"]["recall"])
        if high_support > 0
        else None
    )

    # ----------------------------------------------
    # DISPLAY
    # ----------------------------------------------

    print(
        f"Accuracy: {accuracy:.4f}"
    )

    print(
        f"Balanced Accuracy: {balanced_accuracy:.4f}"
    )

    print(
        f"Macro F1: {macro_f1:.4f}"
    )

    if high_recall is None:

        print(
            "HIGH Recall: NOT EVALUABLE "
            "(no HIGH test examples)"
        )

    else:

        print(
            f"HIGH Recall: {high_recall:.4f}"
        )

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            predictions,
            labels=CLASS_ORDER,
            zero_division=0,
        )
    )

    print("Confusion Matrix:")

    print(
        matrix
    )

    # ----------------------------------------------
    # RESULT
    # ----------------------------------------------

    return {
        "model": name,
        "accuracy": float(accuracy),
        "balanced_accuracy": float(balanced_accuracy),
        "macro_f1": float(macro_f1),
        "high_risk_recall": high_recall,
        "high_risk_test_support": high_support,
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
        "test_records": len(y_test),
        "test_class_distribution": {
            str(key): int(value)
            for key, value in (
                y_test.value_counts().items()
            )
        },
        "classes": CLASS_ORDER,
    }


# --------------------------------------------------
# EXISTING PRODUCTION MODEL CHECK
# --------------------------------------------------

def check_existing_random_forest(
    X_test,
    y_test,
):

    print("\n" + "=" * 55)

    print(
        "EXISTING PRODUCTION MODEL CHECK"
    )

    print("=" * 55)

    if not EXISTING_RF_MODEL.exists():

        print(
            "Existing production model file not found."
        )

        return None

    try:

        existing_model = joblib.load(
            EXISTING_RF_MODEL
        )

        print(
            "Existing Random Forest model loaded."
        )

        print(
            "Model file:",
            EXISTING_RF_MODEL,
        )

        existing_predictions = (
            existing_model.predict(
                X_test
            )
        )

        accuracy = accuracy_score(
            y_test,
            existing_predictions,
        )

        print(
            "Existing model test accuracy:",
            round(accuracy, 4),
        )

        print(
            "Existing production model was not modified."
        )

        return float(accuracy)

    except Exception as error:

        print(
            "Existing model evaluation skipped:",
            str(error),
        )

        return None


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print(
        "\nASTRONEX THREE-MODEL COMPARISON"
    )

    print("=" * 55)

    # Load dataset.
    df, X, y = load_dataset()

    # Chronological split.
    (
        X_train,
        X_test,
        y_train,
        y_test,
    ) = chronological_split(
        df,
        X,
        y,
    )

    if len(y_train.unique()) < 2:

        raise ValueError(
            "Training data must contain at least two classes."
        )

    # Prepare models.
    models = build_models()

    # XGBoost sample weights.
    sample_weights = calculate_sample_weights(
        y_train
    )

    results = []

    # Evaluate all three models.
    for name, model in models.items():

        try:

            result = evaluate_model(
                name,
                model,
                X_train,
                X_test,
                y_train,
                y_test,
                sample_weights,
            )

            results.append(
                result
            )

        except Exception as error:

            print(
                f"\nERROR evaluating {name}: {error}"
            )

            results.append(
                {
                    "model": name,
                    "success": False,
                    "error": str(error),
                }
            )

    # Check original production model.
    existing_accuracy = (
        check_existing_random_forest(
            X_test,
            y_test,
        )
    )

    # ----------------------------------------------
    # SAVE RESULTS
    # ----------------------------------------------

    output = {
        "project": "ASTRONEX",
        "experiment": (
            "Three Model Chronological Comparison"
        ),
        "dataset_records": len(df),
        "features": FEATURES,
        "target": TARGET,
        "validation": (
            "Chronological 80/20 split"
        ),
        "class_order": CLASS_ORDER,
        "training_records": len(X_train),
        "testing_records": len(X_test),
        "training_class_distribution": {
            str(key): int(value)
            for key, value in (
                y_train.value_counts().items()
            )
        },
        "testing_class_distribution": {
            str(key): int(value)
            for key, value in (
                y_test.value_counts().items()
            )
        },
        "existing_production_rf_accuracy": (
            existing_accuracy
        ),
        "results": results,
        "limitations": [
            "Small historical dataset",
            "Only three HIGH-risk training examples",
            "Current chronological test set contains no HIGH-risk examples",
            "HIGH-risk recall cannot be evaluated on this test set",
            "Results are preliminary",
            "Not a validated operational space-weather forecast",
        ],
    }

    RESULTS_FILE.write_text(
        json.dumps(
            output,
            indent=4,
        ),
        encoding="utf-8",
    )

    # ----------------------------------------------
    # FINAL SUMMARY
    # ----------------------------------------------

    print("\n" + "=" * 55)

    print(
        "COMPARISON COMPLETED"
    )

    print("=" * 55)

    print(
        "Results saved to:"
    )

    print(
        RESULTS_FILE
    )

    successful_results = [
        result
        for result in results
        if "accuracy" in result
    ]

    if successful_results:

        print("\nMODEL SUMMARY")

        summary = pd.DataFrame(
            [
                {
                    "Model": result["model"],
                    "Accuracy": result["accuracy"],
                    "Balanced Accuracy": result["balanced_accuracy"],
                    "Macro F1": result["macro_f1"],
                    "HIGH Recall": (
                        result["high_risk_recall"]
                        if result["high_risk_recall"] is not None
                        else "NOT EVALUABLE"
                    ),
                }
                for result in successful_results
            ]
        )

        print(
            summary.to_string(
                index=False
            )
        )

    else:

        print(
            "No models completed successfully."
        )


if __name__ == "__main__":

    main()

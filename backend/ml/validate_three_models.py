
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from xgboost import XGBClassifier


warnings.filterwarnings("ignore")


# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = BASE_DIR / "data" / "cme_training_data_enhanced.csv"
RESULTS_DIR = BASE_DIR / "results"

RESULTS_FILE = RESULTS_DIR / "time_aware_validation.json"

NUMERIC_FEATURES = [
    "speed",
    "half_angle",
    "latitude",
    "longitude",
]

CATEGORICAL_FEATURES = [
    "cme_type",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

TARGET = "risk_label"

CLASS_ORDER = ["HIGH", "LOW", "MODERATE"]

LABEL_TO_NUMBER = {
    label: index
    for index, label in enumerate(CLASS_ORDER)
}

NUMBER_TO_LABEL = {
    index: label
    for label, index in LABEL_TO_NUMBER.items()
}


# ============================================================
# LOAD DATASET
# ============================================================

def load_dataset():

    print("\nLoading enhanced CME dataset...")

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_FILE}"
        )

    df = pd.read_csv(DATA_FILE)

    required_columns = FEATURES + [
        TARGET,
        "arrival_time",
    ]

    missing = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    df["arrival_time"] = pd.to_datetime(
        df["arrival_time"],
        utc=True,
        errors="coerce",
    )

    df = df.dropna(
        subset=["arrival_time", TARGET]
    )

    df = df.sort_values(
        "arrival_time"
    ).reset_index(drop=True)

    unknown_labels = (
        set(df[TARGET].unique())
        - set(CLASS_ORDER)
    )

    if unknown_labels:
        raise ValueError(
            f"Unexpected risk labels: {unknown_labels}"
        )

    print("Total records:", len(df))

    print("\nRisk distribution:")
    print(df[TARGET].value_counts())

    return df


# ============================================================
# PREPROCESSING
# ============================================================

def build_preprocessor():

    numeric_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median"),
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
                SimpleImputer(strategy="most_frequent"),
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore"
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


# ============================================================
# MODEL FACTORY
# ============================================================

def build_models():

    return {

        "Random Forest": Pipeline(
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
        ),

        "XGBoost": Pipeline(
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
                        num_class=3,
                        eval_metric="mlogloss",
                        reg_lambda=2,
                        random_state=42,
                        n_jobs=2,
                        tree_method="hist",
                    ),
                ),
            ]
        ),

        "Logistic Regression": Pipeline(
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
        ),
    }


# ============================================================
# SAMPLE WEIGHTS FOR XGBOOST
# ============================================================

def calculate_sample_weights(y):

    counts = y.value_counts()

    total = len(y)
    number_of_classes = len(counts)

    weights = {
        label: total / (
            number_of_classes * count
        )
        for label, count in counts.items()
    }

    return np.array(
        [
            weights[label]
            for label in y
        ]
    )


# ============================================================
# EXPANDING-WINDOW SPLITS
# ============================================================

def create_expanding_splits(
    df,
    minimum_train_size=30,
    validation_size=10,
):

    """
    Each validation window occurs strictly after
    its corresponding training window.

    The final 20% of records is reserved as a
    completely untouched chronological test set.
    """

    total_records = len(df)

    final_test_size = max(
        1,
        int(np.ceil(total_records * 0.20))
    )

    development_end = (
        total_records - final_test_size
    )

    splits = []

    train_end = minimum_train_size

    while (
        train_end + validation_size
        <= development_end
    ):

        validation_end = (
            train_end + validation_size
        )

        train_indices = np.arange(
            0,
            train_end,
        )

        validation_indices = np.arange(
            train_end,
            validation_end,
        )

        splits.append(
            (
                train_indices,
                validation_indices,
            )
        )

        train_end = validation_end

    return splits, development_end


# ============================================================
# EVALUATE ONE MODEL ON ONE TIME WINDOW
# ============================================================

def evaluate_fold(
    model_name,
    model,
    X_train,
    y_train,
    X_validation,
    y_validation,
):

    if len(y_train.unique()) < 2:
        raise ValueError(
            "Training window contains fewer than "
            "two risk classes."
        )

    if model_name == "XGBoost":

        y_encoded = y_train.map(
            LABEL_TO_NUMBER
        )

        sample_weights = (
            calculate_sample_weights(y_train)
        )

        model.fit(
            X_train,
            y_encoded,
            classifier__sample_weight=sample_weights,
        )

        predicted_encoded = model.predict(
            X_validation
        )

        predictions = np.array(
            [
                NUMBER_TO_LABEL[int(value)]
                for value in predicted_encoded
            ]
        )

    else:

        model.fit(
            X_train,
            y_train,
        )

        predictions = model.predict(
            X_validation
        )

    accuracy = accuracy_score(
        y_validation,
        predictions,
    )

    balanced_accuracy = (
        balanced_accuracy_score(
            y_validation,
            predictions,
        )
    )

    macro_f1 = f1_score(
        y_validation,
        predictions,
        labels=CLASS_ORDER,
        average="macro",
        zero_division=0,
    )

    high_support = int(
        (y_validation == "HIGH").sum()
    )

    high_recall = None

    if high_support > 0:

        report = classification_report(
            y_validation,
            predictions,
            labels=CLASS_ORDER,
            output_dict=True,
            zero_division=0,
        )

        high_recall = report["HIGH"]["recall"]

    return {
        "accuracy": float(accuracy),
        "balanced_accuracy": float(
            balanced_accuracy
        ),
        "macro_f1": float(macro_f1),
        "high_support": high_support,
        "high_recall": (
            float(high_recall)
            if high_recall is not None
            else None
        ),
    }


# ============================================================
# MAIN VALIDATION
# ============================================================

def main():

    print("\n")
    print("=" * 65)
    print("ASTRONEX EXPANDING-WINDOW VALIDATION")
    print("=" * 65)

    df = load_dataset()

    splits, development_end = (
        create_expanding_splits(df)
    )

    if not splits:
        raise ValueError(
            "Not enough records for expanding-window "
            "validation. Reduce the minimum training "
            "or validation window sizes."
        )

    print("\nVALIDATION CONFIGURATION")
    print("-" * 65)

    print(
        "Development records:",
        development_end,
    )

    print(
        "Reserved final test records:",
        len(df) - development_end,
    )

    print(
        "Expanding validation folds:",
        len(splits),
    )

    results = []

    models_template = build_models()

    for model_name in models_template:

        print("\n")
        print("=" * 65)
        print(model_name.upper())
        print("=" * 65)

        fold_results = []

        for fold_number, (
            train_indices,
            validation_indices,
        ) in enumerate(splits, start=1):

            train_df = df.iloc[
                train_indices
            ]

            validation_df = df.iloc[
                validation_indices
            ]

            X_train = train_df[
                FEATURES
            ]

            y_train = train_df[
                TARGET
            ]

            X_validation = validation_df[
                FEATURES
            ]

            y_validation = validation_df[
                TARGET
            ]

            print(
                f"\nFold {fold_number}"
            )

            print(
                "Training records:",
                len(train_df),
            )

            print(
                "Validation records:",
                len(validation_df),
            )

            print(
                "Validation period:",
                validation_df["arrival_time"].min(),
                "to",
                validation_df["arrival_time"].max(),
            )

            print(
                "Training classes:",
                y_train.value_counts().to_dict(),
            )

            print(
                "Validation classes:",
                y_validation.value_counts().to_dict(),
            )

            model = build_models()[
                model_name
            ]

            try:

                metrics = evaluate_fold(
                    model_name,
                    model,
                    X_train,
                    y_train,
                    X_validation,
                    y_validation,
                )

                metrics["fold"] = fold_number

                fold_results.append(
                    metrics
                )

                high_recall_display = (
                    f"{metrics['high_recall']:.4f}"
                    if metrics["high_recall"] is not None
                    else "NOT EVALUABLE"
                )

                print(
                    f"Accuracy: "
                    f"{metrics['accuracy']:.4f}"
                )

                print(
                    f"Balanced Accuracy: "
                    f"{metrics['balanced_accuracy']:.4f}"
                )

                print(
                    f"Macro F1: "
                    f"{metrics['macro_f1']:.4f}"
                )

                print(
                    f"HIGH Recall: "
                    f"{high_recall_display}"
                )

            except Exception as error:

                print(
                    "Fold evaluation failed:",
                    str(error),
                )

        if fold_results:

            summary = {}

            for metric in [
                "accuracy",
                "balanced_accuracy",
                "macro_f1",
            ]:

                values = [
                    fold[metric]
                    for fold in fold_results
                ]

                summary[metric] = float(
                    np.mean(values)
                )

                summary[f"{metric}_std"] = float(
                    np.std(values)
                )

            evaluated_high_folds = [
                fold["high_recall"]
                for fold in fold_results
                if fold["high_recall"] is not None
            ]

            summary["high_evaluable_folds"] = (
                len(evaluated_high_folds)
            )

            summary["mean_high_recall"] = (
                float(
                    np.mean(evaluated_high_folds)
                )
                if evaluated_high_folds
                else None
            )

            results.append(
                {
                    "model": model_name,
                    "folds": fold_results,
                    "summary": summary,
                }
            )

            print("\nMODEL SUMMARY")

            print(
                "Mean accuracy:",
                round(summary["accuracy"], 4),
            )

            print(
                "Mean balanced accuracy:",
                round(
                    summary["balanced_accuracy"],
                    4,
                ),
            )

            print(
                "Mean macro F1:",
                round(summary["macro_f1"], 4),
            )

            print(
                "HIGH-evaluable folds:",
                summary["high_evaluable_folds"],
            )

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output = {
        "experiment": (
            "ASTRONEX Expanding-Window Validation"
        ),
        "dataset_records": len(df),
        "development_records": development_end,
        "reserved_final_test_records": (
            len(df) - development_end
        ),
        "fold_count": len(splits),
        "features": FEATURES,
        "target": TARGET,
        "class_order": CLASS_ORDER,
        "models": results,
        "limitations": [
            "Small historical dataset",
            "Only three HIGH-risk records",
            "HIGH recall may not be evaluable in every fold",
            "Results are preliminary",
            "Final chronological test period was reserved",
            "Global Kp labels do not prove individual CME causation",
        ],
    }

    with open(
        RESULTS_FILE,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            output,
            file,
            indent=4,
        )

    # ========================================================
    # FINAL COMPARISON
    # ========================================================

    print("\n")
    print("=" * 65)
    print("EXPANDING-WINDOW VALIDATION COMPLETED")
    print("=" * 65)

    if results:

        comparison = []

        for result in results:

            summary = result["summary"]

            comparison.append(
                {
                    "Model": result["model"],
                    "Accuracy": round(
                        summary["accuracy"],
                        4,
                    ),
                    "Balanced Accuracy": round(
                        summary["balanced_accuracy"],
                        4,
                    ),
                    "Macro F1": round(
                        summary["macro_f1"],
                        4,
                    ),
                    "HIGH Evaluations": (
                        summary["high_evaluable_folds"]
                    ),
                }
            )

        comparison_df = pd.DataFrame(
            comparison
        )

        print(
            comparison_df.to_string(
                index=False
            )
        )

    print("\nResults saved to:")
    print(RESULTS_FILE)

    print(
        "\nExisting production models were not modified."
    )


if __name__ == "__main__":
    main()

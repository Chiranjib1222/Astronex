
import json
import warnings
import hashlib
import joblib

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.base import clone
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
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils.class_weight import compute_sample_weight

from xgboost import XGBClassifier


warnings.filterwarnings("ignore")


# ==================================================
# PATHS AND CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = (
    BASE_DIR
    / "ml"
    / "data"
    / "cme_training_data_v2_corrected.csv"
)

RESULT_DIR = BASE_DIR / "ml" / "results"

MODEL_DIR = BASE_DIR / "ml" / "models"

RESULT_FILE = (
    RESULT_DIR
    / "v2_corrected_model_comparison.json"
)

EXPERIMENTAL_MODEL_FILE = (
    MODEL_DIR
    / "astronex_v2_random_forest_experimental.joblib"
)

EXPERIMENTAL_METADATA_FILE = (
    MODEL_DIR
    / "astronex_v2_experimental_metadata.json"
)

RANDOM_STATE = 42

RISK_CLASSES = ["HIGH", "LOW", "MODERATE"]

LABEL_MAP = {
    label: index
    for index, label in enumerate(RISK_CLASSES)
}


# ==================================================
# FEATURE DEFINITIONS
# ==================================================

BASE_NUMERIC_FEATURES = [
    "speed",
    "speed_measured_at_height",
    "half_angle",
    "latitude",
    "longitude",
]

BASE_CATEGORICAL_FEATURES = [
    "cme_type",
    "measurement_technique",
]

ENHANCED_NUMERIC_FEATURES = (
    BASE_NUMERIC_FEATURES
    + [
        "earth_glancing_blow_indicated",
        "earth_impact_indicated",
        "enlil_simulation_available",
        "enlil_impact_status_known",
        "enlil_kp_forecast_available",
        "forecast_kp_90",
        "forecast_kp_135",
        "forecast_kp_180",
    ]
)

ENHANCED_CATEGORICAL_FEATURES = (
    BASE_CATEGORICAL_FEATURES
)

TRACEABILITY_FEATURES = [
    "earth_minor_impact_indicated",
]

TEMPORAL_COLUMNS = [
    "prediction_cutoff",
    "analysis_submission_time",
    "enlil_model_completion_time",
]

FORBIDDEN_FEATURES = [
    "max_kp",
    "mean_kp",
    "kp_observation_count",
    "arrival_time",
    "target_reference_arrival_time",
    "risk_label",
]


# ==================================================
# DATA VALIDATION
# ==================================================

def validate_temporal_integrity(data):

    print("\nValidating prediction-time integrity...")

    cutoff = pd.to_datetime(
        data["prediction_cutoff"],
        utc=True,
        errors="coerce",
    )

    analysis = pd.to_datetime(
        data["analysis_submission_time"],
        utc=True,
        errors="coerce",
    )

    enlil_completion = pd.to_datetime(
        data["enlil_model_completion_time"],
        utc=True,
        errors="coerce",
    )

    if cutoff.isna().any():
        raise ValueError(
            "Invalid or missing prediction_cutoff timestamps."
        )

    if analysis.isna().any():
        raise ValueError(
            "Missing or invalid CME analysis timestamps."
        )

    analysis_errors = int(
        (analysis > cutoff).sum()
    )

    enlil_errors = int(
        (enlil_completion > cutoff).fillna(False).sum()
    )

    print("CME analyses after cutoff:", analysis_errors)
    print("ENLIL completions after cutoff:", enlil_errors)

    if analysis_errors or enlil_errors:
        raise ValueError(
            "Temporal leakage detected. Training stopped."
        )

    print("TEMPORAL VALIDATION: PASS")


def validate_required_columns(data):

    required_columns = list(dict.fromkeys(
        BASE_NUMERIC_FEATURES
        + BASE_CATEGORICAL_FEATURES
        + ENHANCED_NUMERIC_FEATURES
        + TRACEABILITY_FEATURES
        + TEMPORAL_COLUMNS
        + [
            "start_time",
            "risk_label",
            "activity_id",
        ]
    ))

    missing = [
        column
        for column in required_columns
        if column not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    forbidden_used = (
        set(ENHANCED_NUMERIC_FEATURES)
        | set(ENHANCED_CATEGORICAL_FEATURES)
    ) & set(FORBIDDEN_FEATURES)

    if forbidden_used:
        raise ValueError(
            "Forbidden model features detected: "
            f"{sorted(forbidden_used)}"
        )


# ==================================================
# DATA LOADING
# ==================================================

def load_dataset():

    print("\nLoading ASTRONEX V2 corrected dataset...")

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Corrected dataset not found: {DATA_FILE}"
        )

    data = pd.read_csv(DATA_FILE)

    validate_required_columns(data)

    if data["activity_id"].isna().any():
        raise ValueError("Missing CME activity IDs.")

    if data["activity_id"].duplicated().any():
        raise ValueError("Duplicate CME IDs detected.")

    if data["risk_label"].isna().any():
        raise ValueError("Missing risk labels.")

    data["risk_label"] = (
        data["risk_label"]
        .astype(str)
        .str.upper()
        .str.strip()
    )

    invalid_labels = sorted(
        set(data["risk_label"]) - set(RISK_CLASSES)
    )

    if invalid_labels:
        raise ValueError(
            f"Unexpected risk labels: {invalid_labels}"
        )

    validate_temporal_integrity(data)

    data["sort_time"] = pd.to_datetime(
        data["prediction_cutoff"],
        utc=True,
        errors="coerce",
    )

    data = (
        data
        .sort_values("sort_time")
        .reset_index(drop=True)
    )

    print("\nDATASET SUMMARY")
    print("-" * 55)

    print("Dataset:", DATA_FILE.name)
    print("Total records:", len(data))
    print("Unique CME IDs:", data["activity_id"].nunique())

    print("\nRisk distribution:")
    print(data["risk_label"].value_counts())

    print("\nMinor-impact feature included in training: NO")

    if data["risk_label"].value_counts().get("HIGH", 0) < 10:
        print(
            "\nWARNING: Fewer than 10 HIGH-risk records. "
            "High-risk evaluation will be unreliable."
        )

    return data


# ==================================================
# FEATURE PREPARATION
# ==================================================

def prepare_features(data, numeric_features):

    categorical_features = BASE_CATEGORICAL_FEATURES

    selected_features = (
        numeric_features
        + categorical_features
    )

    X = data[selected_features].copy()

    for column in numeric_features:

        series = X[column]

        if series.dtype == object:

            normalized = (
                series
                .astype("string")
                .str.strip()
                .str.lower()
                .map({
                    "true": 1.0,
                    "false": 0.0,
                    "1": 1.0,
                    "0": 0.0,
                })
            )

            numeric = pd.to_numeric(
                series,
                errors="coerce",
            )

            X[column] = numeric.fillna(normalized)

        else:

            X[column] = pd.to_numeric(
                series,
                errors="coerce",
            )

    for column in categorical_features:

        X[column] = (
            X[column]
            .fillna("UNKNOWN")
            .astype(str)
        )

    return X


# ==================================================
# PREPROCESSING
# ==================================================

def build_preprocessor(
    numeric_features,
    categorical_features,
):

    numeric_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="median",
                    add_indicator=True,
                ),
            )
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent",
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
                numeric_features,
            ),
            (
                "categorical",
                categorical_pipeline,
                categorical_features,
            ),
        ],
        remainder="drop",
    )


# ==================================================
# MODEL BUILDING
# ==================================================

def build_models(
    numeric_features,
    categorical_features,
):

    models = {}

    models["Random Forest"] = RandomForestClassifier(
        n_estimators=300,
        max_depth=6,
        min_samples_split=4,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    models["XGBoost"] = XGBClassifier(
        n_estimators=150,
        max_depth=2,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="multi:softprob",
        num_class=len(RISK_CLASSES),
        eval_metric="mlogloss",
        reg_lambda=2,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )

    models["Logistic Regression"] = LogisticRegression(
        max_iter=3000,
        class_weight="balanced",
        C=0.5,
        random_state=RANDOM_STATE,
    )

    preprocessor = build_preprocessor(
        numeric_features,
        categorical_features,
    )

    return {
        name: Pipeline(
            steps=[
                ("preprocessor", clone(preprocessor)),
                ("classifier", model),
            ]
        )
        for name, model in models.items()
    }


# ==================================================
# MODEL FITTING
# ==================================================

def fit_model(model, X_train, y_train, name):

    model = clone(model)

    if name == "XGBoost":

        encoded_y = np.array(
            [
                LABEL_MAP[value]
                for value in y_train
            ],
            dtype=int,
        )

        weights = compute_sample_weight(
            class_weight="balanced",
            y=encoded_y,
        )

        model.fit(
            X_train,
            encoded_y,
            classifier__sample_weight=weights,
        )

    else:

        model.fit(
            X_train,
            y_train,
        )

    return model


# ==================================================
# PREDICTION LABEL NORMALIZATION
# ==================================================

def get_predictions(model, X, model_name):

    predictions = model.predict(X)

    if model_name == "XGBoost":

        predictions = np.asarray(
            predictions,
            dtype=int,
        )

        predictions = np.array(
            [
                RISK_CLASSES[index]
                for index in predictions
            ]
        )

    return predictions


# ==================================================
# METRICS
# ==================================================

def evaluate_predictions(y_true, predictions):

    return {
        "accuracy": float(
            accuracy_score(y_true, predictions)
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, predictions)
        ),

        "macro_f1": float(
            f1_score(
                y_true,
                predictions,
                labels=RISK_CLASSES,
                average="macro",
                zero_division=0,
            )
        ),

        "classification_report": classification_report(
            y_true,
            predictions,
            labels=RISK_CLASSES,
            output_dict=True,
            zero_division=0,
        ),

        "confusion_matrix": confusion_matrix(
            y_true,
            predictions,
            labels=RISK_CLASSES,
        ).tolist(),

        "actual_class_distribution": (
            pd.Series(y_true)
            .value_counts()
            .to_dict()
        ),

        "predicted_class_distribution": (
            pd.Series(predictions)
            .value_counts()
            .to_dict()
        ),
    }


def evaluate_model(model, X, y, model_name):

    predictions = get_predictions(
        model,
        X,
        model_name,
    )

    return evaluate_predictions(
        y,
        predictions,
    )


# ==================================================
# CHRONOLOGICAL VALIDATION
# ==================================================

def run_expanding_validation(
    X,
    y,
    models,
    experiment_name,
):

    print(
        f"\nEXPANDING VALIDATION: {experiment_name}"
    )

    total = len(X)

    initial_train = int(total * 0.55)

    boundaries = np.linspace(
        initial_train,
        total,
        4,
        dtype=int,
    )

    results = {}

    for model_name, original_model in models.items():

        fold_results = []

        print(f"\n{model_name}")

        for fold in range(3):

            train_end = boundaries[fold]
            validation_end = boundaries[fold + 1]

            X_train = X.iloc[:train_end]
            y_train = y.iloc[:train_end]

            X_val = X.iloc[train_end:validation_end]
            y_val = y.iloc[train_end:validation_end]

            if len(X_val) == 0:
                continue

            if y_train.nunique() < 2:

                print(
                    f"Fold {fold + 1}: skipped; "
                    "training has fewer than two classes."
                )

                continue

            fitted = fit_model(
                original_model,
                X_train,
                y_train,
                model_name,
            )

            metrics = evaluate_model(
                fitted,
                X_val,
                y_val,
                model_name,
            )

            metrics["fold"] = fold + 1
            metrics["training_records"] = len(X_train)
            metrics["validation_records"] = len(X_val)

            metrics["training_classes"] = (
                y_train.value_counts().to_dict()
            )

            fold_results.append(metrics)

            print(
                f"Fold {fold + 1}: "
                f"Accuracy={metrics['accuracy']:.4f}, "
                f"Balanced={metrics['balanced_accuracy']:.4f}, "
                f"Macro F1={metrics['macro_f1']:.4f}"
            )

        if fold_results:

            results[model_name] = {
                "folds": fold_results,

                "mean_accuracy": float(
                    np.mean([
                        item["accuracy"]
                        for item in fold_results
                    ])
                ),

                "mean_balanced_accuracy": float(
                    np.mean([
                        item["balanced_accuracy"]
                        for item in fold_results
                    ])
                ),

                "mean_macro_f1": float(
                    np.mean([
                        item["macro_f1"]
                        for item in fold_results
                    ])
                ),
            }

    return results


# ==================================================
# FINAL CHRONOLOGICAL HOLDOUT
# ==================================================

def run_final_holdout(
    X_train,
    y_train,
    X_test,
    y_test,
    models,
):

    print("\nFINAL CHRONOLOGICAL HOLDOUT")

    results = {}

    print("\nActual test class distribution:")
    print(y_test.value_counts())

    high_support = int(
        (y_test == "HIGH").sum()
    )

    if high_support == 0:

        print(
            "\nWARNING: The final holdout contains "
            "no HIGH-risk examples."
        )

        print(
            "HIGH-risk performance cannot be evaluated "
            "on this holdout."
        )

    for model_name, original_model in models.items():

        if y_train.nunique() < 2:

            print(
                f"{model_name}: skipped; "
                "training contains fewer than two classes."
            )

            continue

        fitted = fit_model(
            original_model,
            X_train,
            y_train,
            model_name,
        )

        metrics = evaluate_model(
            fitted,
            X_test,
            y_test,
            model_name,
        )

        metrics["training_records"] = len(X_train)
        metrics["test_records"] = len(X_test)
        metrics["high_risk_test_support"] = high_support

        results[model_name] = metrics

        print(
            f"{model_name}: "
            f"Accuracy={metrics['accuracy']:.4f}, "
            f"Balanced={metrics['balanced_accuracy']:.4f}, "
            f"Macro F1={metrics['macro_f1']:.4f}"
        )

    return results


# ==================================================
# EXPERIMENT RUNNER
# ==================================================

def get_chronological_split(data):

    test_size = max(
        1,
        int(np.ceil(len(data) * 0.20)),
    )

    development_size = len(data) - test_size

    return development_size


def run_experiment(
    data,
    experiment_name,
    numeric_features,
    categorical_features,
):

    print("\n" + "=" * 65)
    print(experiment_name.upper())
    print("=" * 65)

    feature_columns = (
        numeric_features
        + categorical_features
    )

    X = prepare_features(
        data,
        numeric_features,
    )

    y = (
        data["risk_label"]
        .reset_index(drop=True)
    )

    X = X.reset_index(drop=True)

    development_size = get_chronological_split(data)

    X_dev = X.iloc[:development_size]
    y_dev = y.iloc[:development_size]

    X_test = X.iloc[development_size:]
    y_test = y.iloc[development_size:]

    print("Development records:", len(X_dev))
    print("Final test records:", len(X_test))

    print("\nFinal test distribution:")
    print(y_test.value_counts())

    models = build_models(
        numeric_features,
        categorical_features,
    )

    validation_results = run_expanding_validation(
        X_dev,
        y_dev,
        models,
        experiment_name,
    )

    holdout_results = run_final_holdout(
        X_dev,
        y_dev,
        X_test,
        y_test,
        models,
    )

    return {
        "feature_columns": feature_columns,

        "development_records": len(X_dev),

        "final_test_records": len(X_test),

        "development_distribution": (
            y_dev.value_counts().to_dict()
        ),

        "final_test_distribution": (
            y_test.value_counts().to_dict()
        ),

        "expanding_validation": validation_results,

        "final_holdout": holdout_results,
    }


# ==================================================
# EXPERIMENTAL MODEL EXPORT
# ==================================================

def export_experimental_model(data, enhanced_results):

    print("\n" + "=" * 65)
    print("EXPORTING EXPERIMENTAL RANDOM FOREST")
    print("=" * 65)

    development_size = get_chronological_split(data)

    development_data = data.iloc[:development_size].copy()

    X_dev = prepare_features(
        development_data,
        ENHANCED_NUMERIC_FEATURES,
    )

    y_dev = (
        development_data["risk_label"]
        .reset_index(drop=True)
    )

    # Build only the enhanced Random Forest.
    models = build_models(
        ENHANCED_NUMERIC_FEATURES,
        ENHANCED_CATEGORICAL_FEATURES,
    )

    random_forest = models["Random Forest"]

    # Fit using development data only.
    fitted_model = fit_model(
        random_forest,
        X_dev,
        y_dev,
        "Random Forest",
    )

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Save to a separate experimental artifact.
    joblib.dump(
        fitted_model,
        EXPERIMENTAL_MODEL_FILE,
    )

    dataset_hash = hashlib.sha256(
        DATA_FILE.read_bytes()
    ).hexdigest()

    cutoff_values = pd.to_datetime(
        development_data["prediction_cutoff"],
        utc=True,
    )

    validation_metrics = (
        enhanced_results["expanding_validation"]
        .get("Random Forest", {})
    )

    holdout_metrics = (
        enhanced_results["final_holdout"]
        .get("Random Forest", {})
    )

    metadata = {

        "model_name": "ASTRONEX V2 Experimental Random Forest",

        "model_type": "Scikit-learn RandomForestClassifier pipeline",

        "status": "EXPERIMENTAL_NOT_DEPLOYED",

        "model_file": EXPERIMENTAL_MODEL_FILE.name,

        "trained_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "dataset_file": DATA_FILE.name,

        "dataset_sha256": dataset_hash,

        "dataset_records": len(data),

        "development_records": len(development_data),

        "final_holdout_records": (
            len(data) - development_size
        ),

        "training_period": {
            "start_cutoff": str(cutoff_values.min()),
            "end_cutoff": str(cutoff_values.max()),
        },

        "prediction_cutoff_rule": (
            "CME start time + 24 hours"
        ),

        "training_class_distribution": (
            y_dev.value_counts().to_dict()
        ),

        "feature_columns": (
            ENHANCED_NUMERIC_FEATURES
            + ENHANCED_CATEGORICAL_FEATURES
        ),

        "numeric_features": ENHANCED_NUMERIC_FEATURES,

        "categorical_features": (
            ENHANCED_CATEGORICAL_FEATURES
        ),

        "excluded_features": (
            TRACEABILITY_FEATURES
            + FORBIDDEN_FEATURES
        ),

        "preprocessing": {
            "numeric_imputation": "Median",
            "missing_value_indicators": True,
            "categorical_imputation": "Most frequent",
            "categorical_encoding": "OneHotEncoder",
            "unknown_categories": "Ignored safely",
        },

        "classifier_parameters": {
            "n_estimators": 300,
            "max_depth": 6,
            "min_samples_split": 4,
            "min_samples_leaf": 2,
            "class_weight": "balanced",
            "random_state": RANDOM_STATE,
        },

        "expanding_validation": validation_metrics,

        "final_holdout": holdout_metrics,

        "learned_classes": [
            str(value)
            for value in fitted_model.classes_
        ],

        "limitations": [
            "Experimental research model only.",
            "Trained on development records only.",
            "Final chronological holdout was not used for fitting.",
            "Only three HIGH-risk examples exist in the complete dataset.",
            "The final holdout contains no HIGH-risk examples.",
            "HIGH-risk detection cannot be established reliably.",
            "Model scores are not calibrated probabilities.",
            "ENLIL Earth-impact indications do not prove CME causation.",
            "Not approved as an operational space-weather warning system.",
        ],
    }

    with open(
        EXPERIMENTAL_METADATA_FILE,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4,
            default=str,
        )

    print("\nEXPERIMENTAL MODEL SAVED")
    print(EXPERIMENTAL_MODEL_FILE)

    print("\nEXPERIMENTAL METADATA SAVED")
    print(EXPERIMENTAL_METADATA_FILE)

    print("\nTraining records:", len(development_data))
    print("Holdout records excluded:", len(data) - development_size)

    print("\nProduction model was NOT modified.")

    return {
        "status": "EXPERIMENTAL_NOT_DEPLOYED",
        "model_file": str(EXPERIMENTAL_MODEL_FILE),
        "metadata_file": str(EXPERIMENTAL_METADATA_FILE),
        "training_records": len(development_data),
        "holdout_records_excluded": len(data) - development_size,
    }


# ==================================================
# MAIN
# ==================================================

def main():

    print("\nASTRONEX V2 CORRECTED MODEL EXPERIMENT")
    print("=" * 65)

    data = load_dataset()

    # --------------------------------------------------
    # CME-ONLY BASELINE
    # --------------------------------------------------

    baseline = run_experiment(
        data=data,
        experiment_name="CME-only baseline",
        numeric_features=BASE_NUMERIC_FEATURES,
        categorical_features=BASE_CATEGORICAL_FEATURES,
    )

    # --------------------------------------------------
    # CME + ENLIL ENHANCED EXPERIMENT
    # --------------------------------------------------

    enhanced = run_experiment(
        data=data,
        experiment_name="CME + ENLIL corrected enhanced",
        numeric_features=ENHANCED_NUMERIC_FEATURES,
        categorical_features=ENHANCED_CATEGORICAL_FEATURES,
    )

    # --------------------------------------------------
    # EXPORT SEPARATE EXPERIMENTAL MODEL
    # --------------------------------------------------

    export_info = export_experimental_model(
        data,
        enhanced,
    )

    # --------------------------------------------------
    # EXPERIMENT REPORT
    # --------------------------------------------------

    output = {

        "experiment": "ASTRONEX V2 CORRECTED",

        "dataset_file": DATA_FILE.name,

        "dataset_records": len(data),

        "unique_cme_records": (
            data["activity_id"].nunique()
        ),

        "prediction_cutoff": (
            "CME start time + 24 hours"
        ),

        "risk_distribution": (
            data["risk_label"]
            .value_counts()
            .to_dict()
        ),

        "classes": RISK_CLASSES,

        "baseline": baseline,

        "enhanced": enhanced,

        "experimental_model_export": export_info,

        "feature_engineering": {

            "earth_glancing_blow_indicated": (
                "NASA ENLIL isEarthGB indicator"
            ),

            "earth_impact_indicated": (
                "Combined Earth glancing-blow "
                "or minor-impact indication"
            ),

            "earth_minor_impact_indicated": (
                "Retained for traceability; "
                "excluded from model features"
            ),

            "prediction_cutoff_validation": (
                "Passed before training"
            ),
        },

        "limitations": [

            "Only three HIGH-risk records are available.",

            "High-risk recall cannot be reliably estimated.",

            "Chronological validation is essential.",

            "GFZ Kp labels do not prove CME causation.",

            "ENLIL availability is not equivalent "
            "to forecast accuracy.",

            "The current dataset has no positive "
            "Earth minor-impact examples.",

            "The final holdout is small.",

            "The final holdout contains no HIGH-risk "
            "examples if its support is zero.",

            "Model scores are not calibrated probabilities.",

            "The combined Earth-impact and glancing-blow "
            "features currently have identical values "
            "in this dataset.",

            "The experimental model is not deployed.",

            "The exported model was fitted on development "
            "records only; holdout records were excluded.",
        ],
    }

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        RESULT_FILE,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            output,
            file,
            indent=4,
            default=str,
        )

    print("\n" + "=" * 65)
    print("ASTRONEX V2 EXPERIMENT COMPLETED")
    print("=" * 65)

    print("\nResults saved:")
    print(RESULT_FILE)

    print("\nOriginal production model preserved.")

    print("Experimental model exported separately.")

    print("Experimental model is NOT deployed.")


if __name__ == "__main__":
    main()

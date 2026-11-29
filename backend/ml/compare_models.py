
import pandas as pd

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# ==================================================
# CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_FILE = (
    BASE_DIR
    / "data"
    / "cme_training_data_enhanced.csv"
)

RANDOM_STATE = 42

TEST_FRACTION = 0.20

RISK_CLASSES = [
    "HIGH",
    "MODERATE",
    "LOW"
]


# ==================================================
# DATASET LOADING
# ==================================================

def load_dataset():

    if not DATASET_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_FILE}"
        )

    df = pd.read_csv(DATASET_FILE)

    required_columns = [
        "arrival_time",
        "speed",
        "half_angle",
        "latitude",
        "longitude",
        "cme_type",
        "risk_label"
    ]

    missing = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    df["arrival_time"] = pd.to_datetime(
        df["arrival_time"],
        utc=True,
        errors="coerce"
    )

    df = df.dropna(
        subset=["arrival_time", "risk_label"]
    )

    df = df.sort_values(
        "arrival_time"
    ).reset_index(drop=True)

    return df


# ==================================================
# MODEL PIPELINE
# ==================================================

def build_model(numeric_features, categorical_features):

    numeric_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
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
            numeric_features
        ),
        (
            "categorical",
            categorical_pipeline,
            categorical_features
        )
    ])

    classifier = RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        min_samples_split=4,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    return Pipeline([
        ("preprocessing", preprocessing),
        ("classifier", classifier)
    ])


# ==================================================
# EVALUATION
# ==================================================

def evaluate_model(name, train, test, numeric_features):

    categorical_features = ["cme_type"]

    features = (
        numeric_features
        + categorical_features
    )

    X_train = train[features]
    y_train = train["risk_label"]

    X_test = test[features]
    y_test = test["risk_label"]

    model = build_model(
        numeric_features,
        categorical_features
    )

    model.fit(
        X_train,
        y_train
    )

    predictions = model.predict(X_test)

    print("\n" + "=" * 65)
    print(name)
    print("=" * 65)

    print("\nAccuracy:")
    print(round(
        accuracy_score(y_test, predictions),
        4
    ))

    print("\nBalanced accuracy:")
    print(round(
        balanced_accuracy_score(y_test, predictions),
        4
    ))

    print("\nMacro F1:")
    print(round(
        f1_score(
            y_test,
            predictions,
            average="macro",
            zero_division=0
        ),
        4
    ))

    print("\nConfusion matrix:")

    print(
        confusion_matrix(
            y_test,
            predictions,
            labels=RISK_CLASSES
        )
    )

    print("\nClassification report:")

    print(
        classification_report(
            y_test,
            predictions,
            labels=RISK_CLASSES,
            zero_division=0
        )
    )

    print("\nHIGH-risk evaluation:")

    if "HIGH" not in set(y_test):

        print(
            "NOT EVALUABLE: No HIGH-risk events exist in test data."
        )

    else:

        print(
            classification_report(
                y_test,
                predictions,
                labels=["HIGH"],
                zero_division=0
            )
        )

    return model


# ==================================================
# MAIN
# ==================================================

def main():

    print("\nASTRONEX MODEL COMPARISON")
    print("=========================")

    df = load_dataset()

    print("\nTotal records:", len(df))

    print("\nComplete risk distribution:")
    print(df["risk_label"].value_counts())

    split_index = int(
        len(df) * (1 - TEST_FRACTION)
    )

    train = df.iloc[:split_index].copy()
    test = df.iloc[split_index:].copy()

    print("\nCHRONOLOGICAL VALIDATION")

    print("Training records:", len(train))
    print("Testing records:", len(test))

    print(
        "Training period:",
        train["arrival_time"].min(),
        "to",
        train["arrival_time"].max()
    )

    print(
        "Testing period:",
        test["arrival_time"].min(),
        "to",
        test["arrival_time"].max()
    )

    print("\nTraining distribution:")
    print(train["risk_label"].value_counts())

    print("\nTesting distribution:")
    print(test["risk_label"].value_counts())

    # Model A: original CME features.
    original_features = [
        "speed",
        "half_angle",
        "latitude",
        "longitude"
    ]

    # Model B: CME + ENLIL features.
    enhanced_features = [
        "speed",
        "half_angle",
        "latitude",
        "longitude",
        "forecast_kp_90",
        "forecast_kp_135",
        "forecast_kp_180"
    ]

    evaluate_model(
        "MODEL A: CME FEATURES ONLY",
        train,
        test,
        original_features
    )

    evaluate_model(
        "MODEL B: CME + ENLIL FEATURES",
        train,
        test,
        enhanced_features
    )

    print("\n" + "=" * 65)
    print("COMPARISON COMPLETED")
    print("=" * 65)

    print(
        "\nNeither experimental model has replaced the production model."
    )

    print(
        "HIGH-risk prediction remains unvalidated until sufficient "
        "independent HIGH-risk test events are available."
    )


if __name__ == "__main__":
    main()

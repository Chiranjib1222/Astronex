
import json
import joblib
import pandas as pd

from pathlib import Path
from functools import lru_cache


# --------------------------------------------------
# PATH CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "ml" / "models"

MODEL_FILE = (
    MODEL_DIR / "astronex_random_forest.joblib"
)

METADATA_FILE = (
    MODEL_DIR / "training_metadata.json"
)


# --------------------------------------------------
# LOAD TRAINED MODEL
# --------------------------------------------------

@lru_cache(maxsize=1)
def load_model():

    if not MODEL_FILE.exists():

        raise FileNotFoundError(
            "ASTRONEX trained model not found. "
            "Run python ml/train_model.py first."
        )

    return joblib.load(MODEL_FILE)


# --------------------------------------------------
# LOAD TRAINING METADATA
# --------------------------------------------------

@lru_cache(maxsize=1)
def load_training_metadata():

    if not METADATA_FILE.exists():

        return {
            "dataset_records": None,
            "trained_at": None,
            "evaluation": {},
            "class_distribution": {},
            "metadata_available": False
        }

    try:

        with open(
            METADATA_FILE,
            "r",
            encoding="utf-8"
        ) as file:

            metadata = json.load(file)

        return {
            **metadata,
            "metadata_available": True
        }

    except (json.JSONDecodeError, OSError):

        return {
            "dataset_records": None,
            "trained_at": None,
            "evaluation": {},
            "class_distribution": {},
            "metadata_available": False
        }


# --------------------------------------------------
# CME RISK PREDICTION
# --------------------------------------------------

def predict_cme(
    speed,
    half_angle=None,
    latitude=None,
    longitude=None,
    cme_type="Unknown"
):

    # ----------------------------------------------
    # 1. VALIDATE INPUT
    # ----------------------------------------------

    if speed is None:

        raise ValueError(
            "CME speed is required for prediction."
        )

    try:

        speed = float(speed)

    except (TypeError, ValueError):

        raise ValueError(
            "CME speed must be a valid number."
        )

    if speed <= 0:

        raise ValueError(
            "CME speed must be greater than zero."
        )

    # ----------------------------------------------
    # 2. LOAD MODEL AND METADATA
    # ----------------------------------------------

    model = load_model()

    metadata = load_training_metadata()

    # ----------------------------------------------
    # 3. PREPARE INPUT FEATURES
    # ----------------------------------------------

    input_data = pd.DataFrame([{
        "speed": speed,
        "half_angle": half_angle,
        "latitude": latitude,
        "longitude": longitude,
        "cme_type": (
            str(cme_type)
            if cme_type is not None
            else "Unknown"
        )
    }])

    # ----------------------------------------------
    # 4. GENERATE PREDICTION
    # ----------------------------------------------

    prediction = model.predict(
        input_data
    )[0]

    # ----------------------------------------------
    # 5. GET CLASS SCORES
    # ----------------------------------------------

    probabilities = model.predict_proba(
        input_data
    )[0]

    scores = {
        str(label): round(float(score), 4)
        for label, score in zip(
            model.classes_,
            probabilities
        )
    }

    # ----------------------------------------------
    # 6. LOAD MODEL INFORMATION
    # ----------------------------------------------

    evaluation = metadata.get(
        "evaluation",
        {}
    )

    accuracy = evaluation.get(
        "accuracy"
    )

    class_distribution = metadata.get(
        "class_distribution",
        {}
    )

    # ----------------------------------------------
    # 7. RETURN PREDICTION
    # ----------------------------------------------

    return {

        "success": True,

        "model": "ASTRONEX Random Forest",

        "model_type": (
            "Trained Scikit-learn "
            "RandomForestClassifier"
        ),

        "predicted_risk": str(prediction),

        "class_scores": scores,

        "score_note": (
            "Uncalibrated model scores; "
            "not real-world storm probabilities."
        ),

        "model_metadata": {

            "dataset_records": metadata.get(
                "dataset_records"
            ),

            "trained_at": metadata.get(
                "trained_at"
            ),

            "cross_validation_method": (
                evaluation.get("method")
            ),

            "cross_validation_accuracy": accuracy,

            "class_distribution": class_distribution,

            "learned_classes": [
                str(label)
                for label in model.classes_
            ],

            "metadata_available": metadata.get(
                "metadata_available",
                False
            )
        },

        "limitations": [
            "Preliminary historical dataset",
            "Only a few HIGH-risk training examples",
            "Evaluation is not independent chronological validation",
            "Model scores are not calibrated probabilities",
            "Predictions are not confirmed Earth-impact forecasts"
        ]
    }

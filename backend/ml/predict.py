
import joblib
import pandas as pd

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent

MODEL_FILE = BASE_DIR / "models" / "astronex_random_forest.joblib"


def load_model():

    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            "Trained model not found. "
            "Run python ml/train_model.py first."
        )

    return joblib.load(MODEL_FILE)


def predict_cme(
    speed,
    half_angle=None,
    latitude=None,
    longitude=None,
    cme_type="Unknown"
):

    model = load_model()

    input_data = pd.DataFrame([{
        "speed": speed,
        "half_angle": half_angle,
        "latitude": latitude,
        "longitude": longitude,
        "cme_type": cme_type
    }])

    prediction = model.predict(input_data)[0]

    probabilities = model.predict_proba(input_data)[0]

    scores = {
        str(label): round(float(score), 4)
        for label, score in zip(
            model.classes_,
            probabilities
        )
    }

    return {
        "model": "ASTRONEX Random Forest",
        "model_type": "Trained Scikit-learn classifier",
        "predicted_risk": str(prediction),
        "class_scores": scores,
        "score_note": (
            "Class scores are model probabilities, "
            "not calibrated real-world risk probabilities."
        )
    }


if __name__ == "__main__":

    result = predict_cme(
        speed=1200,
        half_angle=45,
        latitude=10,
        longitude=20,
        cme_type="C"
    )

    print("\nASTRONEX PREDICTION")
    print("-------------------")

    for key, value in result.items():
        print(f"{key}: {value}")

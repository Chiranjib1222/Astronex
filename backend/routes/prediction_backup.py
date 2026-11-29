
from fastapi import APIRouter, HTTPException
from datetime import datetime, timezone, timedelta

from services.nasa_service import get_cmes
from services.ml_service import (
    predict_cme,
    load_training_metadata
)

router = APIRouter()


# --------------------------------------------------
# EXTRACT CME INFORMATION AND GENERATE PREDICTION
# --------------------------------------------------

def extract_cme_prediction(event):
    """
    Extract NASA CME information and generate
    an ML-based risk classification.

    NASA ENLIL information is kept separate from
    the Random Forest classification.
    """

    analyses = event.get("cmeAnalyses") or []

    # Prefer the analysis marked as most accurate.
    analysis = next(
        (
            item for item in analyses
            if item.get("isMostAccurate")
        ),
        analyses[0] if analyses else {}
    )

    speed = analysis.get("speed")
    half_angle = analysis.get("halfAngle")
    latitude = analysis.get("latitude")
    longitude = analysis.get("longitude")
    cme_type = analysis.get("type") or "Unknown"

    # ----------------------------------------------
    # NASA ENLIL INFORMATION
    # ----------------------------------------------

    enlil_records = analysis.get("enlilList") or []

    earth_impact = False
    earth_minor_impact = False

    arrival_time = None
    kp_90 = None

    for record in enlil_records:

        earth_impact = (
            earth_impact
            or bool(record.get("isEarthGB"))
        )

        earth_minor_impact = (
            earth_minor_impact
            or bool(record.get("isEarthMinorImpact"))
        )

        if (
            not arrival_time
            and record.get("estimatedShockArrivalTime")
        ):

            arrival_time = record.get(
                "estimatedShockArrivalTime"
            )

        if (
            kp_90 is None
            and record.get("kp_90") is not None
        ):

            kp_90 = record.get("kp_90")

    # ----------------------------------------------
    # MACHINE LEARNING PREDICTION
    # ----------------------------------------------

    if speed is not None:

        ml_result = predict_cme(
            speed=float(speed),
            half_angle=half_angle,
            latitude=latitude,
            longitude=longitude,
            cme_type=cme_type
        )

        risk_level = ml_result["predicted_risk"]

        class_scores = ml_result["class_scores"]

        prediction_message = (
            f"ASTRONEX Random Forest classified this CME "
            f"as {risk_level} risk."
        )

    else:

        ml_result = None

        risk_level = "UNKNOWN"

        class_scores = {}

        prediction_message = (
            "Insufficient CME speed data for ML prediction."
        )

    # ----------------------------------------------
    # RESPONSE
    # ----------------------------------------------

    return {

        "activity_id": event.get("activityID"),

        "start_time": event.get("startTime"),

        "speed_km_s": speed,

        "half_angle": half_angle,

        "latitude": latitude,

        "longitude": longitude,

        "cme_type": cme_type,

        "estimated_arrival_time": arrival_time,

        # NASA ENLIL information.
        "nasa_earth_impact_flag": earth_impact,

        "nasa_minor_earth_impact_flag": earth_minor_impact,

        "estimated_kp_90": kp_90,

        # Random Forest prediction.
        "risk_level": risk_level,

        "risk_score": (
            round(
                max(class_scores.values()) * 100,
                2
            )
            if class_scores
            else None
        ),

        "class_scores": class_scores,

        "prediction": prediction_message,

        "model": (
            ml_result["model"]
            if ml_result
            else "ASTRONEX Random Forest"
        ),

        "model_type": (
            ml_result["model_type"]
            if ml_result
            else "Trained Scikit-learn classifier"
        ),

        "score_note": (
            ml_result["score_note"]
            if ml_result
            else (
                "Prediction unavailable because "
                "CME speed is missing."
            )
        ),

        # Additional training information.
        "model_metadata": (
            ml_result["model_metadata"]
            if ml_result
            else None
        ),

        "limitations": (
            ml_result["limitations"]
            if ml_result
            else [
                "ML prediction unavailable",
                "CME speed is missing"
            ]
        ),

        "nasa_event_link": event.get("link")
    }


# --------------------------------------------------
# CME IMPACT PREDICTION API
# --------------------------------------------------

@router.get("/cme-impact")
def predict_cme_impact():
    """
    Analyze recent NASA DONKI CME events using
    the trained ASTRONEX Random Forest model.
    """

    try:

        # ------------------------------------------
        # DATE RANGE
        # ------------------------------------------

        end_date = datetime.now(timezone.utc).date()

        start_date = end_date - timedelta(days=7)

        # ------------------------------------------
        # FETCH NASA CME EVENTS
        # ------------------------------------------

        events = get_cmes(
            start_date.isoformat(),
            end_date.isoformat()
        )

        # ------------------------------------------
        # GENERATE PREDICTIONS
        # ------------------------------------------

        predictions = [
            extract_cme_prediction(event)
            for event in events
        ]

        # ------------------------------------------
        # SORT BY RISK
        # ------------------------------------------

        risk_order = {
            "HIGH": 0,
            "MODERATE": 1,
            "LOW": 2,
            "UNKNOWN": 3
        }

        predictions.sort(
            key=lambda item: risk_order.get(
                item["risk_level"],
                4
            )
        )

        # ------------------------------------------
        # LOAD ACTUAL TRAINING METADATA
        # ------------------------------------------

        metadata = load_training_metadata()

        evaluation = metadata.get(
            "evaluation",
            {}
        )

        # ------------------------------------------
        # COUNT RISK CATEGORIES
        # ------------------------------------------

        high_count = sum(
            item["risk_level"] == "HIGH"
            for item in predictions
        )

        moderate_count = sum(
            item["risk_level"] == "MODERATE"
            for item in predictions
        )

        low_count = sum(
            item["risk_level"] == "LOW"
            for item in predictions
        )

        unknown_count = sum(
            item["risk_level"] == "UNKNOWN"
            for item in predictions
        )

        # ------------------------------------------
        # API RESPONSE
        # ------------------------------------------

        return {

            "success": True,

            "model": "ASTRONEX Random Forest",

            "model_type": (
                "Trained Scikit-learn "
                "RandomForestClassifier"
            ),

            # Actual dataset size, not hardcoded.
            "dataset_records_used_for_training": (
                metadata.get("dataset_records")
            ),

            "training_metadata": {

                "trained_at": metadata.get(
                    "trained_at"
                ),

                "evaluation_method": evaluation.get(
                    "method"
                ),

                "cross_validation_accuracy": (
                    evaluation.get("accuracy")
                ),

                "class_distribution": metadata.get(
                    "class_distribution",
                    {}
                ),

                "learned_classes": metadata.get(
                    "classes",
                    []
                ),

                "metadata_available": metadata.get(
                    "metadata_available",
                    False
                )
            },

            # Event statistics.
            "total_events_analyzed": len(predictions),

            "high_risk_events": high_count,

            "moderate_risk_events": moderate_count,

            "low_risk_events": low_count,

            "unknown_events": unknown_count,

            # Individual CME predictions.
            "predictions": predictions,

            # Scientific limitations.
            "scientific_note": (
                "ML classifications are based on a preliminary "
                "historical dataset. Cross-validation accuracy "
                "is not independent chronological validation. "
                "Model scores are not calibrated real-world "
                "storm probabilities or confirmed Earth-impact "
                "forecasts. NASA ENLIL flags are reported "
                "separately from ML classifications."
            )
        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=(
                f"CME ML prediction failed: {str(error)}"
            )
        )

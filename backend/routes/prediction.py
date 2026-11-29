
import json
import joblib
import pandas as pd

from pathlib import Path
from functools import lru_cache

from fastapi import APIRouter, HTTPException
from datetime import datetime, timezone, timedelta

from services.nasa_service import get_cmes

from services.ml_service import (
    predict_cme,
    load_training_metadata
)


router = APIRouter()


BASE_DIR = Path(__file__).resolve().parent.parent

V2_MODEL_DIR = BASE_DIR / "ml" / "models"

V2_MODEL_FILE = (
    V2_MODEL_DIR
    / "astronex_v2_random_forest_experimental.joblib"
)

V2_METADATA_FILE = (
    V2_MODEL_DIR
    / "astronex_v2_experimental_metadata.json"
)


# ==================================================
# EXISTING PRODUCTION PREDICTION
# ==================================================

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
# EXISTING PRODUCTION CME IMPACT API
# --------------------------------------------------

@router.get("/cme-impact")
def predict_cme_impact():
    """
    Analyze recent NASA DONKI CME events using
    the original production ASTRONEX model.
    """

    try:

        end_date = datetime.now(timezone.utc).date()

        start_date = end_date - timedelta(days=7)

        events = get_cmes(
            start_date.isoformat(),
            end_date.isoformat()
        )

        predictions = [
            extract_cme_prediction(event)
            for event in (events or [])
        ]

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

        metadata = load_training_metadata()

        evaluation = metadata.get(
            "evaluation",
            {}
        )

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

        return {

            "success": True,

            "model": "ASTRONEX Random Forest",

            "model_type": (
                "Trained Scikit-learn "
                "RandomForestClassifier"
            ),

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

            "total_events_analyzed": len(predictions),

            "high_risk_events": high_count,

            "moderate_risk_events": moderate_count,

            "low_risk_events": low_count,

            "unknown_events": unknown_count,

            "predictions": predictions,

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


# ==================================================
# ASTRONEX V2 EXPERIMENTAL MODEL
# ==================================================

# --------------------------------------------------
# LOAD V2 MODEL AND METADATA
# --------------------------------------------------

@lru_cache(maxsize=1)
def load_v2_model():

    if not V2_MODEL_FILE.exists():

        raise FileNotFoundError(
            "ASTRONEX V2 experimental model not found."
        )

    if not V2_METADATA_FILE.exists():

        raise FileNotFoundError(
            "ASTRONEX V2 experimental metadata not found."
        )

    model = joblib.load(V2_MODEL_FILE)

    with open(
        V2_METADATA_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    if metadata.get("status") != "EXPERIMENTAL_NOT_DEPLOYED":

        raise RuntimeError(
            "Unexpected ASTRONEX V2 model status."
        )

    if not metadata.get("feature_columns"):

        raise RuntimeError(
            "V2 model feature metadata is missing."
        )

    return model, metadata


# --------------------------------------------------
# DATETIME HELPER
# --------------------------------------------------

def v2_parse_datetime(value):

    if not value:
        return None

    try:

        result = datetime.fromisoformat(
            str(value).replace("Z", "+00:00")
        )

        if result.tzinfo is None:

            result = result.replace(
                tzinfo=timezone.utc
            )

        return result.astimezone(timezone.utc)

    except (TypeError, ValueError):

        return None


# --------------------------------------------------
# NUMERIC VALUE HELPER
# --------------------------------------------------

def v2_to_number(value):

    if value is None:
        return None

    try:

        result = float(value)

        if not pd.notna(result):
            return None

        return result

    except (TypeError, ValueError):

        return None


# --------------------------------------------------
# BOOLEAN HELPER
# --------------------------------------------------

def v2_get_boolean(value):

    if isinstance(value, bool):
        return value

    return None


# --------------------------------------------------
# NORMALIZE CME IDS
# --------------------------------------------------

def v2_normalize_cme_ids(value):

    if isinstance(value, list):

        return [
            str(item).strip()
            for item in value
            if item is not None
        ]

    if isinstance(value, str):

        return [value.strip()]

    return []


# --------------------------------------------------
# COMBINE EARTH IMPACT FLAGS
# --------------------------------------------------

def v2_combine_impact_flags(
    glancing_blow,
    minor_impact
):

    if glancing_blow is True:
        return True

    if minor_impact is True:
        return True

    if (
        glancing_blow is False
        and minor_impact is False
    ):
        return False

    return None


# ==================================================
# V2 TEMPORAL DATA VALIDATION
# ==================================================

# --------------------------------------------------
# GET ELIGIBLE CME ANALYSES
# --------------------------------------------------

def v2_get_eligible_analyses(
    cme,
    cutoff
):

    eligible = []

    analyses = cme.get("cmeAnalyses") or []

    for analysis in analyses:

        if not isinstance(analysis, dict):
            continue

        submission_time = v2_parse_datetime(
            analysis.get("submissionTime")
        )

        if submission_time is None:
            continue

        # Reject analyses submitted after cutoff.
        if submission_time > cutoff:
            continue

        eligible.append({

            "analysis": analysis,

            "submission_time": submission_time

        })

    return eligible


# --------------------------------------------------
# SELECT LATEST VALID CME ANALYSIS
# --------------------------------------------------

def v2_select_latest_analysis(eligible):

    valid = []

    for item in eligible:

        speed = v2_to_number(
            item["analysis"].get("speed")
        )

        if speed is None or speed <= 0:
            continue

        valid.append(item)

    if not valid:
        return None

    return max(
        valid,
        key=lambda item: item["submission_time"]
    )


# --------------------------------------------------
# SELECT LATEST ELIGIBLE ENLIL SIMULATION
# --------------------------------------------------

def v2_select_latest_enlil(
    eligible_analyses,
    activity_id,
    cutoff
):

    simulations = []

    for item in eligible_analyses:

        analysis = item["analysis"]

        for simulation in (
            analysis.get("enlilList") or []
        ):

            if not isinstance(simulation, dict):
                continue

            completion_time = v2_parse_datetime(
                simulation.get("modelCompletionTime")
            )

            if completion_time is None:
                continue

            # ENLIL must be completed by cutoff.
            if completion_time > cutoff:
                continue

            linked_ids = v2_normalize_cme_ids(
                simulation.get("cmeIDs")
            )

            if activity_id not in linked_ids:
                continue

            simulations.append({

                "simulation": simulation,

                "completion_time": completion_time,

                "analysis_submission_time": (
                    item["submission_time"]
                )

            })

    if not simulations:
        return None

    return max(
        simulations,
        key=lambda item: item["completion_time"]
    )


# ==================================================
# V2 FEATURE EXTRACTION
# ==================================================

def extract_v2_prediction_features(
    event,
    cutoff
):

    activity_id = event.get("activityID")

    eligible = v2_get_eligible_analyses(
        event,
        cutoff
    )

    selected = v2_select_latest_analysis(
        eligible
    )

    if selected is None:

        return None, {

            "analysis_available": False,

            "reason": (
                "No eligible CME analysis with valid speed."
            )

        }

    analysis = selected["analysis"]

    # Select latest eligible ENLIL simulation
    # across all eligible CME analyses.
    simulation_item = v2_select_latest_enlil(
        eligible,
        activity_id,
        cutoff
    )

    simulation_available = (
        simulation_item is not None
    )

    # ----------------------------------------------
    # DEFAULT EARTH IMPACT VALUES
    # ----------------------------------------------

    glancing_blow = None

    minor_impact = None

    earth_impact = None

    impact_status_known = False

    # ----------------------------------------------
    # DEFAULT FORECAST VALUES
    # ----------------------------------------------

    kp_90 = None

    kp_135 = None

    kp_180 = None

    forecast_available = False

    simulation_completion = None

    enlil_link = None

    # ----------------------------------------------
    # EXTRACT ENLIL INFORMATION
    # ----------------------------------------------

    if simulation_available:

        simulation = simulation_item["simulation"]

        simulation_completion = (
            simulation_item["completion_time"]
        )

        glancing_blow = v2_get_boolean(
            simulation.get("isEarthGB")
        )

        minor_impact = v2_get_boolean(
            simulation.get("isEarthMinorImpact")
        )

        earth_impact = v2_combine_impact_flags(
            glancing_blow,
            minor_impact
        )

        impact_status_known = (
            glancing_blow is not None
            and minor_impact is not None
        )

        kp_90 = v2_to_number(
            simulation.get("kp_90")
        )

        kp_135 = v2_to_number(
            simulation.get("kp_135")
        )

        kp_180 = v2_to_number(
            simulation.get("kp_180")
        )

        forecast_available = any(
            value is not None
            for value in [
                kp_90,
                kp_135,
                kp_180
            ]
        )

        enlil_link = simulation.get("link")

    # ----------------------------------------------
    # EXACT 15 TRAINING FEATURES
    # ----------------------------------------------

    features = {

        "speed": v2_to_number(
            analysis.get("speed")
        ),

        "speed_measured_at_height": v2_to_number(
            analysis.get("speedMeasuredAtHeight")
        ),

        "half_angle": v2_to_number(
            analysis.get("halfAngle")
        ),

        "latitude": v2_to_number(
            analysis.get("latitude")
        ),

        "longitude": v2_to_number(
            analysis.get("longitude")
        ),

        "earth_glancing_blow_indicated": (
            None if glancing_blow is None
            else int(glancing_blow)
        ),

        "earth_impact_indicated": (
            None if earth_impact is None
            else int(earth_impact)
        ),

        "enlil_simulation_available": int(
            simulation_available
        ),

        "enlil_impact_status_known": int(
            impact_status_known
        ),

        "enlil_kp_forecast_available": int(
            forecast_available
        ),

        "forecast_kp_90": kp_90,

        "forecast_kp_135": kp_135,

        "forecast_kp_180": kp_180,

        "cme_type": (
            analysis.get("type") or "Unknown"
        ),

        "measurement_technique": (
            analysis.get("measurementTechnique")
            or "Unknown"
        )

    }

    # ----------------------------------------------
    # AUDIT INFORMATION
    # ----------------------------------------------

    audit = {

        "analysis_available": True,

        "analysis_submission_time": (
            selected["submission_time"].isoformat()
        ),

        "enlil_available": simulation_available,

        "enlil_analysis_submission_time": (
            simulation_item["analysis_submission_time"].isoformat()
            if simulation_available
            else None
        ),

        "enlil_model_completion_time": (
            simulation_completion.isoformat()
            if simulation_completion
            else None
        ),

        "earth_glancing_blow_indicated": (
            glancing_blow
        ),

        "earth_minor_impact_indicated": (
            minor_impact
        ),

        "earth_impact_indicated": (
            earth_impact
        ),

        "enlil_impact_status_known": (
            impact_status_known
        ),

        "enlil_kp_forecast_available": (
            forecast_available
        ),

        "enlil_link": enlil_link

    }

    return features, audit


# ==================================================
# V2 INDIVIDUAL CME PREDICTION
# ==================================================

def predict_cme_v2(
    event,
    model,
    metadata,
    now
):

    activity_id = event.get("activityID")

    start_time = v2_parse_datetime(
        event.get("startTime")
    )

    if start_time is None:
        return None

    # ----------------------------------------------
    # TRAINING CUTOFF RULE
    # ----------------------------------------------

    cutoff = start_time + timedelta(hours=24)

    # Do not predict before the complete
    # 24-hour information window has elapsed.
    if cutoff > now:
        return None

    # ----------------------------------------------
    # EXTRACT FEATURES
    # ----------------------------------------------

    features, audit = extract_v2_prediction_features(
        event,
        cutoff
    )

    if features is None:
        return None

    # ----------------------------------------------
    # VERIFY FEATURE SCHEMA
    # ----------------------------------------------

    feature_columns = metadata["feature_columns"]

    input_data = pd.DataFrame(
        [features],
        columns=feature_columns
    )

    if list(input_data.columns) != feature_columns:

        raise ValueError(
            "V2 model feature schema mismatch."
        )

    # ----------------------------------------------
    # GENERATE PREDICTION
    # ----------------------------------------------

    prediction = str(
        model.predict(input_data)[0]
    )

    scores = model.predict_proba(
        input_data
    )[0]

    class_scores = {

        str(label): round(float(score), 4)

        for label, score in zip(
            model.classes_,
            scores
        )

    }

    return {

        "activity_id": activity_id,

        "start_time": event.get("startTime"),

        "prediction_cutoff": cutoff.isoformat(),

        "speed_km_s": features["speed"],

        "risk_level": prediction,

        "risk_score": round(
            max(class_scores.values()) * 100,
            2
        ),

        "class_scores": class_scores,

        "score_note": (
            "Uncalibrated experimental model scores; "
            "not real-world storm probabilities."
        ),

        # NASA Earth impact information.
        "nasa_earth_impact_flag": (
            audit["earth_impact_indicated"]
        ),

        "nasa_glancing_blow_flag": (
            audit["earth_glancing_blow_indicated"]
        ),

        "nasa_minor_impact_flag": (
            audit["earth_minor_impact_indicated"]
        ),

        # ENLIL forecast information.
        "estimated_kp_90": (
            features["forecast_kp_90"]
        ),

        "estimated_kp_135": (
            features["forecast_kp_135"]
        ),

        "estimated_kp_180": (
            features["forecast_kp_180"]
        ),

        "enlil_available": (
            audit["enlil_available"]
        ),

        "enlil_impact_status_known": (
            audit["enlil_impact_status_known"]
        ),

        "enlil_kp_forecast_available": (
            audit["enlil_kp_forecast_available"]
        ),

        "timestamp_audit": audit,

        "nasa_event_link": event.get("link")

    }


# ==================================================
# ASTRONEX V2 EXPERIMENTAL API
# ==================================================

@router.get("/cme-impact-v2")
def predict_cme_impact_v2():
    """
    Experimental ASTRONEX V2 CME impact prediction.

    Uses the corrected V2 feature schema and
    a separate experimental Random Forest model.

    Does not modify or replace the production model.
    """

    try:

        # ------------------------------------------
        # CURRENT UTC TIME
        # ------------------------------------------

        now = datetime.now(timezone.utc)

        # ------------------------------------------
        # LOAD V2 MODEL
        # ------------------------------------------

        model, metadata = load_v2_model()

        # ------------------------------------------
        # FETCH RECENT NASA CME EVENTS
        # ------------------------------------------

        end_date = now.date()

        start_date = end_date - timedelta(days=7)

        events = get_cmes(
            start_date.isoformat(),
            end_date.isoformat()
        )

        if events is None:
            events = []

        # ------------------------------------------
        # GENERATE V2 PREDICTIONS
        # ------------------------------------------

        predictions = []

        skipped_events = 0

        for event in events:

            if not isinstance(event, dict):

                skipped_events += 1

                continue

            try:

                result = predict_cme_v2(
                    event,
                    model,
                    metadata,
                    now
                )

                if result is None:

                    skipped_events += 1

                    continue

                predictions.append(result)

            except Exception:

                # Keep other CME predictions running.
                skipped_events += 1

        # ------------------------------------------
        # SORT BY PREDICTED RISK
        # ------------------------------------------

        risk_order = {

            "HIGH": 0,

            "MODERATE": 1,

            "LOW": 2

        }

        predictions.sort(
            key=lambda item: risk_order.get(
                item["risk_level"],
                3
            )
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

        # ------------------------------------------
        # VALIDATION METADATA
        # ------------------------------------------

        validation = metadata.get(
            "expanding_validation",
            {}
        )

        holdout = metadata.get(
            "final_holdout",
            {}
        )

        # ------------------------------------------
        # API RESPONSE
        # ------------------------------------------

        return {

            "success": True,

            "experimental": True,

            "deployment_status": metadata.get(
                "status"
            ),

            "model": metadata.get(
                "model_name"
            ),

            "model_type": metadata.get(
                "model_type"
            ),

            "trained_at": metadata.get(
                "trained_at"
            ),

            "prediction_cutoff_rule": metadata.get(
                "prediction_cutoff_rule"
            ),

            # --------------------------------------
            # DATASET INFORMATION
            # --------------------------------------

            "dataset_records": metadata.get(
                "dataset_records"
            ),

            "development_records": metadata.get(
                "development_records"
            ),

            "final_holdout_records": metadata.get(
                "final_holdout_records"
            ),

            "training_class_distribution": (
                metadata.get(
                    "training_class_distribution",
                    {}
                )
            ),

            # --------------------------------------
            # CHRONOLOGICAL VALIDATION
            # --------------------------------------

            "validation": {

                "mean_accuracy": validation.get(
                    "mean_accuracy"
                ),

                "mean_balanced_accuracy": validation.get(
                    "mean_balanced_accuracy"
                ),

                "mean_macro_f1": validation.get(
                    "mean_macro_f1"
                )

            },

            # --------------------------------------
            # FINAL HOLDOUT
            # --------------------------------------

            "final_holdout": {

                "accuracy": holdout.get(
                    "accuracy"
                ),

                "balanced_accuracy": holdout.get(
                    "balanced_accuracy"
                ),

                "macro_f1": holdout.get(
                    "macro_f1"
                ),

                "high_risk_test_support": holdout.get(
                    "high_risk_test_support"
                )

            },

            # --------------------------------------
            # EVENT STATISTICS
            # --------------------------------------

            "total_events_analyzed": len(
                predictions
            ),

            "skipped_events": skipped_events,

            "high_risk_events": high_count,

            "moderate_risk_events": moderate_count,

            "low_risk_events": low_count,

            # --------------------------------------
            # INDIVIDUAL PREDICTIONS
            # --------------------------------------

            "predictions": predictions,

            # --------------------------------------
            # SCIENTIFIC LIMITATIONS
            # --------------------------------------

            "limitations": metadata.get(
                "limitations",
                []
            ),

            "scientific_note": (
                "ASTRONEX V2 is an experimental research model. "
                "Its scores are not calibrated probabilities. "
                "The final chronological holdout contains no "
                "HIGH-risk examples, so HIGH-risk detection "
                "cannot be established. NASA ENLIL indicators "
                "do not establish CME causation. This endpoint "
                "is not an operational space-weather warning system."
            )

        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=(
                f"ASTRONEX V2 prediction failed: {str(error)}"
            )
        )

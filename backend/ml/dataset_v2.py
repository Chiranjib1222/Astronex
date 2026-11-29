
import json
import pandas as pd

from datetime import timedelta
from pathlib import Path


# ==================================================
# CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

NASA_CACHE = DATA_DIR / "nasa_cme_cache.json"

SOURCE_DATASET = (
    DATA_DIR / "cme_training_data_enhanced.csv"
)

# New output files: existing V2 files are preserved.
OUTPUT_FILE = (
    DATA_DIR / "cme_training_data_v2_corrected.csv"
)

AUDIT_FILE = (
    DATA_DIR / "v2_cutoff_audit_corrected.csv"
)

PREDICTION_CUTOFF_HOURS = 24

MIN_RECORDS_TO_SAVE = 10

# Outcome/target fields: never use as model inputs.
TARGET_COLUMNS = [
    "max_kp",
    "mean_kp",
    "kp_observation_count",
    "risk_label",
]

# Corrected model input fields.
# earth_minor_impact_indicated is deliberately retained
# in the dataset but excluded from this feature list
# because it has no positive examples in the current V2 sample.
FEATURE_COLUMNS = [
    "speed",
    "speed_measured_at_height",
    "half_angle",
    "latitude",
    "longitude",
    "cme_type",
    "measurement_technique",
    "earth_glancing_blow_indicated",
    "earth_impact_indicated",
    "enlil_simulation_available",
    "enlil_impact_status_known",
    "enlil_kp_forecast_available",
    "forecast_kp_90",
    "forecast_kp_135",
    "forecast_kp_180",
]


# ==================================================
# FILE HELPERS
# ==================================================

def load_json(path):

    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found: {path}"
        )

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def save_csv_safely(df, output_path):

    temporary_path = output_path.with_suffix(".tmp")

    df.to_csv(
        temporary_path,
        index=False
    )

    temporary_path.replace(output_path)


# ==================================================
# DATE AND VALUE HELPERS
# ==================================================

def parse_datetime(value):

    if not value:
        return None

    result = pd.to_datetime(
        value,
        utc=True,
        errors="coerce"
    )

    if pd.isna(result):
        return None

    return result


def to_number(value):

    if value is None:
        return None

    try:
        result = float(value)

        if pd.isna(result):
            return None

        return result

    except (TypeError, ValueError):
        return None


def normalize_cme_ids(value):

    if isinstance(value, list):
        return [
            str(item).strip()
            for item in value
            if item is not None
        ]

    if isinstance(value, str):
        return [value.strip()]

    return []


def get_boolean(value):

    # Accept only actual JSON booleans.
    # Never interpret strings such as "false" as True.

    if isinstance(value, bool):
        return value

    return None


def combine_earth_impact_flags(
    glancing_blow,
    minor_impact
):
    """
    Combined Earth-impact logic:

    True:
        Either known Earth indicator is True.

    False:
        Both indicators are known and False.

    None:
        Insufficient information to determine status.
    """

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
# NASA CACHE INDEX
# ==================================================

def build_nasa_index(cache):

    records = {}

    total_records = 0

    for batch in cache.values():

        if not isinstance(batch, list):
            continue

        for record in batch:

            if not isinstance(record, dict):
                continue

            activity_id = record.get("activityID")

            if not activity_id:
                continue

            total_records += 1

            existing = records.get(activity_id)

            if existing is None:

                records[activity_id] = record

            else:

                existing_count = len(
                    existing.get("cmeAnalyses") or []
                )

                new_count = len(
                    record.get("cmeAnalyses") or []
                )

                if new_count > existing_count:
                    records[activity_id] = record

    print("NASA cache records processed:", total_records)
    print("Unique NASA CME IDs:", len(records))

    return records


# ==================================================
# ELIGIBLE CME ANALYSIS
# ==================================================

def get_eligible_analyses(cme, cutoff):

    analyses = cme.get("cmeAnalyses") or []

    eligible = []

    for analysis in analyses:

        if not isinstance(analysis, dict):
            continue

        submission_time = parse_datetime(
            analysis.get("submissionTime")
        )

        if submission_time is None:
            continue

        # Analysis must exist by the prediction cutoff.
        if submission_time > cutoff:
            continue

        eligible.append({
            "analysis": analysis,
            "submission_time": submission_time
        })

    return eligible


def select_latest_analysis(eligible):

    valid = []

    for item in eligible:

        analysis = item["analysis"]

        speed = to_number(
            analysis.get("speed")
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


# ==================================================
# ELIGIBLE ENLIL SIMULATION
# ==================================================

def select_latest_enlil_simulation(
    eligible_analyses,
    activity_id,
    cutoff
):

    simulations = []

    for item in eligible_analyses:

        analysis = item["analysis"]

        submission_time = item["submission_time"]

        for simulation in (
            analysis.get("enlilList") or []
        ):

            if not isinstance(simulation, dict):
                continue

            completion_time = parse_datetime(
                simulation.get("modelCompletionTime")
            )

            if completion_time is None:
                continue

            # ENLIL simulation must be completed by cutoff.
            if completion_time > cutoff:
                continue

            linked_ids = normalize_cme_ids(
                simulation.get("cmeIDs")
            )

            if activity_id not in linked_ids:
                continue

            simulations.append({
                "simulation": simulation,
                "completion_time": completion_time,
                "analysis_submission_time": submission_time
            })

    if not simulations:
        return None

    return max(
        simulations,
        key=lambda item: item["completion_time"]
    )


# ==================================================
# FEATURE EXTRACTION
# ==================================================

def extract_v2_features(
    cme,
    activity_id,
    cutoff
):

    eligible_analyses = get_eligible_analyses(
        cme,
        cutoff
    )

    selected_analysis_item = select_latest_analysis(
        eligible_analyses
    )

    if selected_analysis_item is None:

        return None, {
            "analysis_available": False,
            "enlil_available": False,
            "reason": "No eligible CME analysis with valid speed"
        }

    analysis = selected_analysis_item["analysis"]

    submission_time = (
        selected_analysis_item["submission_time"]
    )

    # IMPORTANT:
    # Select ENLIL only from the same selected CME analysis.
    simulation_item = select_latest_enlil_simulation(
        eligible_analyses,
        activity_id,
        cutoff
    )

    simulation_available = simulation_item is not None

    # Earth-impact defaults.
    earth_glancing_blow = None
    earth_minor_impact = None
    earth_impact = None

    impact_status_known = False

    # Forecast defaults.
    forecast_available = False

    forecast_kp_90 = None
    forecast_kp_135 = None
    forecast_kp_180 = None

    completion_time = None
    enlil_link = None
    impact_list = None

    if simulation_available:

        simulation = simulation_item["simulation"]

        completion_time = simulation_item[
            "completion_time"
        ]

        # Dedicated NASA Earth-specific indicators.
        earth_glancing_blow = get_boolean(
            simulation.get("isEarthGB")
        )

        earth_minor_impact = get_boolean(
            simulation.get("isEarthMinorImpact")
        )

        # Combined Earth-impact indicator.
        earth_impact = combine_earth_impact_flags(
            earth_glancing_blow,
            earth_minor_impact
        )

        # Complete status is known only when both
        # Earth-specific source fields are available.
        impact_status_known = (
            earth_glancing_blow is not None
            and earth_minor_impact is not None
        )

        # ENLIL forecast values.
        forecast_kp_90 = to_number(
            simulation.get("kp_90")
        )

        forecast_kp_135 = to_number(
            simulation.get("kp_135")
        )

        forecast_kp_180 = to_number(
            simulation.get("kp_180")
        )

        forecast_available = any(
            value is not None
            for value in [
                forecast_kp_90,
                forecast_kp_135,
                forecast_kp_180
            ]
        )

        enlil_link = simulation.get("link")

        impact_list = json.dumps(
            simulation.get("impactList"),
            ensure_ascii=False
        )

    speed = to_number(
        analysis.get("speed")
    )

    features = {

        "activity_id": activity_id,

        "start_time": cme.get("startTime"),

        "prediction_cutoff": cutoff.isoformat(),

        "analysis_submission_time": (
            submission_time.isoformat()
        ),

        "speed": speed,

        "speed_measured_at_height": to_number(
            analysis.get("speedMeasuredAtHeight")
        ),

        "half_angle": to_number(
            analysis.get("halfAngle")
        ),

        "latitude": to_number(
            analysis.get("latitude")
        ),

        "longitude": to_number(
            analysis.get("longitude")
        ),

        "cme_type": (
            analysis.get("type") or "Unknown"
        ),

        "measurement_technique": (
            analysis.get("measurementTechnique")
            or "Unknown"
        ),

        "enlil_simulation_available": (
            simulation_available
        ),

        "enlil_analysis_submission_time": (
            simulation_item["analysis_submission_time"].isoformat()
            if simulation_available else None
        ),

        "enlil_model_completion_time": (
            completion_time.isoformat()
            if completion_time is not None else None
        ),

        # Individual Earth-specific indicators.
        "earth_glancing_blow_indicated": (
            earth_glancing_blow
        ),

        "earth_minor_impact_indicated": (
            earth_minor_impact
        ),

        # Combined indicator with three-state logic.
        "earth_impact_indicated": (
            earth_impact
        ),

        "enlil_impact_status_known": (
            impact_status_known
        ),

        "enlil_kp_forecast_available": (
            forecast_available
        ),

        "forecast_kp_90": forecast_kp_90,

        "forecast_kp_135": forecast_kp_135,

        "forecast_kp_180": forecast_kp_180,

        "enlil_link": enlil_link,

        "enlil_impact_list": impact_list,
    }

    audit = {

        "analysis_available": True,

        "enlil_available": simulation_available,

        "earth_glancing_blow_indicated": (
            earth_glancing_blow
        ),

        "earth_minor_impact_indicated": (
            earth_minor_impact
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

        "reason": (
            "Eligible CME analysis and linked ENLIL simulation"
            if simulation_available
            else "Eligible CME analysis; no linked ENLIL simulation by cutoff"
        )
    }

    return features, audit


# ==================================================
# DATASET CREATION
# ==================================================

def create_v2_dataset():

    print("\nASTRONEX V2 CORRECTED DATASET BUILDER")
    print("=" * 60)

    print("\nLoading NASA cache...")

    cache = load_json(NASA_CACHE)

    if not isinstance(cache, dict):
        raise RuntimeError(
            "NASA cache must contain a dictionary."
        )

    nasa_index = build_nasa_index(cache)

    print("\nLoading existing enhanced dataset...")

    source = pd.read_csv(SOURCE_DATASET)

    required_columns = [
        "activity_id",
        "start_time",
        "arrival_time",
        "max_kp",
        "mean_kp",
        "kp_observation_count",
        "risk_label",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in source.columns
    ]

    if missing_columns:
        raise RuntimeError(
            f"Source dataset is missing columns: {missing_columns}"
        )

    source = source.drop_duplicates(
        subset=["activity_id"]
    )

    records = []
    audit_records = []

    stats = {

        "source_records": len(source),

        "missing_nasa_cme": 0,

        "missing_start_time": 0,

        "missing_eligible_analysis": 0,

        "eligible_analysis": 0,

        "eligible_enlil_simulation": 0,

        "known_earth_impact_status": 0,

        "numeric_enlil_forecast": 0,

        "excluded_records": 0,
    }

    print("\nApplying fixed 24-hour prediction cutoff...")

    for _, target in source.iterrows():

        activity_id = str(
            target["activity_id"]
        )

        cme = nasa_index.get(activity_id)

        audit = {

            "activity_id": activity_id,

            "risk_label": target["risk_label"],

            "analysis_available": False,

            "enlil_available": False,

            "enlil_impact_status_known": False,

            "enlil_kp_forecast_available": False,

            "reason": None,
        }

        if cme is None:

            stats["missing_nasa_cme"] += 1

            stats["excluded_records"] += 1

            audit["reason"] = "NASA CME not found in cache"

            audit_records.append(audit)

            continue

        start_time = parse_datetime(
            cme.get("startTime")
        )

        if start_time is None:

            stats["missing_start_time"] += 1

            stats["excluded_records"] += 1

            audit["reason"] = "Missing or invalid CME start time"

            audit_records.append(audit)

            continue

        cutoff = start_time + timedelta(
            hours=PREDICTION_CUTOFF_HOURS
        )

        features, feature_audit = extract_v2_features(
            cme,
            activity_id,
            cutoff
        )

        audit.update(feature_audit)

        if features is None:

            stats["missing_eligible_analysis"] += 1

            stats["excluded_records"] += 1

            audit_records.append(audit)

            continue

        stats["eligible_analysis"] += 1

        if features["enlil_simulation_available"]:
            stats["eligible_enlil_simulation"] += 1

        if features["enlil_impact_status_known"]:
            stats["known_earth_impact_status"] += 1

        if features["enlil_kp_forecast_available"]:
            stats["numeric_enlil_forecast"] += 1

        # Existing GFZ-derived outcomes are preserved.
        # They are targets, not model predictors.

        outcome = {

            "target_reference_arrival_time": (
                target["arrival_time"]
            ),

            "max_kp": to_number(
                target["max_kp"]
            ),

            "mean_kp": to_number(
                target["mean_kp"]
            ),

            "kp_observation_count": to_number(
                target["kp_observation_count"]
            ),

            "risk_label": target["risk_label"],

            "label_method": target.get(
                "label_method",
                "Existing GFZ-derived label"
            ),

            "kp_source": target.get(
                "kp_source",
                "GFZ Potsdam"
            ),

            "kp_license": target.get(
                "kp_license",
                "CC BY 4.0"
            ),
        }

        record = {
            **features,
            **outcome
        }

        records.append(record)

        audit_records.append(audit)

    # ==================================================
    # SAVE DETAILED AUDIT
    # ==================================================

    audit_df = pd.DataFrame(audit_records)

    save_csv_safely(
        audit_df,
        AUDIT_FILE
    )

    print("\nDETAILED AUDIT SAVED:")
    print(AUDIT_FILE)

    # ==================================================
    # VALIDATE OUTPUT
    # ==================================================

    if not records:

        print("\nNo eligible V2 records were found.")

        print("No training dataset was saved.")

        return

    df = pd.DataFrame(records)

    df = df.drop_duplicates(
        subset=["activity_id"]
    )

    df = df.sort_values(
        "start_time"
    ).reset_index(drop=True)

    # Verify all declared predictors and targets.
    for column in FEATURE_COLUMNS + TARGET_COLUMNS:

        if column not in df.columns:

            raise RuntimeError(
                f"Missing required V2 column: {column}"
            )

    # Verify the traceability field is retained.
    if "earth_minor_impact_indicated" not in df.columns:

        raise RuntimeError(
            "Missing Earth minor-impact traceability field."
        )

    # Check for target leakage.
    forbidden_features = set(TARGET_COLUMNS).intersection(
        FEATURE_COLUMNS
    )

    if forbidden_features:

        raise RuntimeError(
            f"Target leakage in feature list: {forbidden_features}"
        )

    # ==================================================
    # CUTOFF VALIDATION
    # ==================================================

    print("\n24-HOUR CUTOFF VALIDATION")

    start_times = pd.to_datetime(
        df["start_time"],
        utc=True,
        errors="coerce"
    )

    prediction_cutoffs = pd.to_datetime(
        df["prediction_cutoff"],
        utc=True,
        errors="coerce"
    )

    analysis_times = pd.to_datetime(
        df["analysis_submission_time"],
        utc=True,
        errors="coerce"
    )

    enlil_times = pd.to_datetime(
        df["enlil_model_completion_time"],
        utc=True,
        errors="coerce"
    )

    expected_cutoffs = (
        start_times
        + pd.Timedelta(hours=PREDICTION_CUTOFF_HOURS)
    )

    cutoff_mismatch = (
        prediction_cutoffs != expected_cutoffs
    )

    analysis_after_cutoff = (
        analysis_times > prediction_cutoffs
    ).fillna(False)

    enlil_after_cutoff = (
        enlil_times > prediction_cutoffs
    ).fillna(False)

    print(
        "Prediction cutoff mismatches:",
        int(cutoff_mismatch.sum())
    )

    print(
        "Analysis after cutoff:",
        int(analysis_after_cutoff.sum())
    )

    print(
        "ENLIL completion after cutoff:",
        int(enlil_after_cutoff.sum())
    )

    cutoff_passed = (
        not cutoff_mismatch.any()
        and not analysis_after_cutoff.any()
        and not enlil_after_cutoff.any()
        and prediction_cutoffs.notna().all()
        and analysis_times.notna().all()
    )

    print(
        "CUTOFF RESULT:",
        "PASS" if cutoff_passed else "FAIL"
    )

    if not cutoff_passed:

        raise RuntimeError(
            "Cutoff validation failed. "
            "Corrected dataset will not be saved."
        )

    # ==================================================
    # DATASET REPORT
    # ==================================================

    print("\n" + "=" * 60)

    print("ASTRONEX V2 CORRECTED DATASET REPORT")

    print("=" * 60)

    print("Source records:", stats["source_records"])

    print("Final records:", len(df))

    print("\nAVAILABILITY STATISTICS")

    for key, value in stats.items():

        print(f"{key}: {value}")

    print("\nRISK DISTRIBUTION")

    print(
        df["risk_label"]
        .value_counts()
        .reindex(
            ["HIGH", "MODERATE", "LOW"],
            fill_value=0
        )
        .to_string()
    )

    print("\nENLIL SIMULATION AVAILABILITY")

    print(
        df["enlil_simulation_available"]
        .value_counts(dropna=False)
        .to_string()
    )

    print("\nEARTH GLANCING-BLOW INDICATOR")

    print(
        df["earth_glancing_blow_indicated"]
        .value_counts(dropna=False)
        .to_string()
    )

    print("\nEARTH MINOR-IMPACT INDICATOR")

    print(
        df["earth_minor_impact_indicated"]
        .value_counts(dropna=False)
        .to_string()
    )

    print("\nCOMBINED EARTH-IMPACT INDICATOR")

    print(
        df["earth_impact_indicated"]
        .value_counts(dropna=False)
        .to_string()
    )

    print("\nKNOWN EARTH-IMPACT STATUS")

    print(
        df["enlil_impact_status_known"]
        .value_counts(dropna=False)
        .to_string()
    )

    print("\nEARTH-IMPACT CROSS-TABULATION")

    print(
        pd.crosstab(
            df["earth_impact_indicated"],
            df["enlil_impact_status_known"],
            dropna=False
        )
    )

    print("\nNUMERIC ENLIL FORECAST AVAILABILITY")

    print(
        df["enlil_kp_forecast_available"]
        .value_counts(dropna=False)
        .to_string()
    )

    print("\nINDIVIDUAL ENLIL KP FORECAST COVERAGE")

    for column in [
        "forecast_kp_90",
        "forecast_kp_135",
        "forecast_kp_180"
    ]:

        print(
            f"{column}: "
            f"{df[column].notna().sum()} / {len(df)}"
        )

    print("\nMISSING FEATURE COUNTS")

    for column in FEATURE_COLUMNS:

        print(
            f"{column}: {df[column].isna().sum()}"
        )

    print("\nTARGET LABELS BY RISK")

    print(
        df.groupby("risk_label")["max_kp"]
        .agg(["count", "mean", "min", "max"])
        .round(2)
        .to_string()
    )

    # ==================================================
    # SAVE CORRECTED DATASET
    # ==================================================

    if len(df) < MIN_RECORDS_TO_SAVE:

        print(
            f"\nWARNING: Only {len(df)} records available."
        )

        print(
            "Minimum save threshold:",
            MIN_RECORDS_TO_SAVE
        )

        print("Corrected dataset was not saved.")

        return

    save_csv_safely(
        df,
        OUTPUT_FILE
    )

    print("\n" + "=" * 60)

    print("ASTRONEX V2 CORRECTED DATASET CREATED")

    print("=" * 60)

    print("\nDataset:")
    print(OUTPUT_FILE)

    print("\nDetailed audit:")
    print(AUDIT_FILE)

    print("\nOriginal datasets preserved:")

    print(SOURCE_DATASET)

    print(DATA_DIR / "cme_training_data_v2.csv")

    print("\nNo existing trained model was modified.")

    print("\nDeclared model features:")

    for feature in FEATURE_COLUMNS:

        print(" -", feature)

    print("\nRetained traceability field:")
    print(" - earth_minor_impact_indicated")

    print("\nTarget:")
    print("risk_label")


# ==================================================
# MAIN
# ==================================================

if __name__ == "__main__":
    create_v2_dataset()

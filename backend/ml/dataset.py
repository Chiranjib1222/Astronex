
import json
import time
import requests
import pandas as pd

from datetime import datetime, timedelta, timezone
from pathlib import Path

from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


# ==================================================
# CONFIGURATION
# ==================================================

NASA_BASE_URL = "https://ccmc.gsfc.nasa.gov/DONKI-API/get"
GFZ_BASE_URL = "https://kp.gfz.de/app/json/"

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

DATA_DIR.mkdir(parents=True, exist_ok=True)

# IMPORTANT:
# Save the enhanced dataset separately.
# The existing training dataset remains untouched.
OUTPUT_FILE = DATA_DIR / "cme_training_data_enhanced.csv"

CME_CACHE = DATA_DIR / "nasa_cme_cache.json"
KP_CACHE = DATA_DIR / "gfz_kp_cache.json"

BATCH_DAYS = 7
REQUEST_TIMEOUT = (20, 180)

OBSERVATION_HOURS = 72
MIN_KP_OBSERVATIONS = 20

DEFAULT_MONTHS = 60
MIN_RECORDS_TO_SAVE = 10


# ==================================================
# HTTP SESSION WITH RETRIES
# ==================================================

def create_session():

    retry_strategy = Retry(
        total=5,
        connect=5,
        read=5,
        backoff_factor=2,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
        respect_retry_after_header=True
    )

    adapter = HTTPAdapter(
        max_retries=retry_strategy
    )

    session = requests.Session()

    session.mount("https://", adapter)
    session.mount("http://", adapter)

    session.headers.update({
        "User-Agent": "ASTRONEX-SpaceWeather-Research/2.0"
    })

    return session


# ==================================================
# CACHE HELPERS
# ==================================================

def load_cache(path):

    if not path.exists():
        return {}

    try:
        with open(path, "r", encoding="utf-8") as file:
            cache = json.load(file)

        if isinstance(cache, dict):
            return cache

        print(f"Warning: Unexpected cache format: {path.name}")
        return {}

    except (json.JSONDecodeError, OSError):
        print(f"Warning: Could not read cache {path.name}")
        return {}


def save_cache(path, cache):

    temporary_path = path.with_suffix(".tmp")

    with open(temporary_path, "w", encoding="utf-8") as file:
        json.dump(cache, file)

    temporary_path.replace(path)


def batch_key(start, end):
    return f"{start}|{end}"


# ==================================================
# DATE HELPERS
# ==================================================

def parse_datetime(value):

    if not value:
        return None

    try:
        result = pd.to_datetime(
            value,
            utc=True,
            errors="coerce"
        )

        if pd.isna(result):
            return None

        return result.to_pydatetime()

    except (TypeError, ValueError):
        return None


def get_date_batches(start_date, end_date):

    current = datetime.strptime(
        start_date, "%Y-%m-%d"
    ).date()

    final = datetime.strptime(
        end_date, "%Y-%m-%d"
    ).date()

    while current <= final:

        batch_end = min(
            current + timedelta(days=BATCH_DAYS - 1),
            final
        )

        yield (
            current.strftime("%Y-%m-%d"),
            batch_end.strftime("%Y-%m-%d")
        )

        current = batch_end + timedelta(days=1)


# ==================================================
# NASA CME DOWNLOAD
# ==================================================

def fetch_cmes(start_date, end_date):

    print("\nNASA CME DATA DOWNLOAD")

    cache = load_cache(CME_CACHE)
    session = create_session()

    all_records = []

    try:

        for start, end in get_date_batches(
            start_date,
            end_date
        ):

            key = batch_key(start, end)

            if key in cache:

                print(f"Using cached CME batch: {start} to {end}")

                data = cache[key]

            else:

                print(f"Downloading NASA CME: {start} to {end}")

                response = session.get(
                    f"{NASA_BASE_URL}/CME",
                    params={
                        "startDate": start,
                        "endDate": end
                    },
                    timeout=REQUEST_TIMEOUT
                )

                response.raise_for_status()

                data = response.json()

                if not isinstance(data, list):
                    raise RuntimeError(
                        f"Unexpected NASA response for {start} to {end}"
                    )

                cache[key] = data

                # Save after every completed batch.
                save_cache(CME_CACHE, cache)

                print(f"  Records received: {len(data)}")

                time.sleep(0.3)

            if not isinstance(data, list):
                continue

            all_records.extend(
                item for item in data
                if isinstance(item, dict)
            )

    finally:
        session.close()

    # Remove duplicate activity IDs.
    unique = {}

    for item in all_records:

        activity_id = item.get("activityID")

        if activity_id:
            unique[activity_id] = item

    return list(unique.values())


# ==================================================
# GFZ HISTORICAL KP DOWNLOAD
# ==================================================

def fetch_gfz_kp(start_date, end_date):

    print("\nGFZ HISTORICAL KP DOWNLOAD")

    cache = load_cache(KP_CACHE)
    session = create_session()

    all_records = []

    try:

        for start, end in get_date_batches(
            start_date,
            end_date
        ):

            key = batch_key(start, end)

            if key in cache:

                print(f"Using cached GFZ batch: {start} to {end}")

                data = cache[key]

            else:

                print(f"Downloading GFZ Kp: {start} to {end}")

                response = session.get(
                    GFZ_BASE_URL,
                    params={
                        "start": f"{start}T00:00:00Z",
                        "end": f"{end}T23:59:59Z",
                        "index": "Kp",
                        "status": "def"
                    },
                    timeout=REQUEST_TIMEOUT
                )

                response.raise_for_status()

                payload = response.json()

                if not isinstance(payload, dict):
                    raise RuntimeError(
                        f"Unexpected GFZ response for {start} to {end}"
                    )

                timestamps = payload.get("datetime", [])
                kp_values = payload.get("Kp", [])
                statuses = payload.get("status", [])

                batch_records = []

                for index, timestamp in enumerate(timestamps):

                    if index >= len(kp_values):
                        continue

                    observed_time = parse_datetime(timestamp)

                    if observed_time is None:
                        continue

                    try:
                        kp = float(kp_values[index])
                    except (TypeError, ValueError):
                        continue

                    if not 0 <= kp <= 9:
                        continue

                    status = (
                        statuses[index]
                        if index < len(statuses)
                        else "unknown"
                    )

                    batch_records.append({
                        "datetime": observed_time.isoformat(),
                        "kp": kp,
                        "status": status
                    })

                data = batch_records

                cache[key] = data

                # Save each completed batch.
                save_cache(KP_CACHE, cache)

                print(
                    f"  Measurements received: {len(data)}"
                )

                time.sleep(0.3)

            if isinstance(data, list):
                all_records.extend(data)

    finally:
        session.close()

    if not all_records:
        raise RuntimeError(
            "No valid GFZ Kp measurements were downloaded."
        )

    df = pd.DataFrame(all_records)

    df["datetime"] = pd.to_datetime(
        df["datetime"],
        utc=True,
        errors="coerce"
    )

    df["kp"] = pd.to_numeric(
        df["kp"],
        errors="coerce"
    )

    df = df.dropna(
        subset=["datetime", "kp"]
    )

    df = df[
        (df["kp"] >= 0)
        & (df["kp"] <= 9)
    ]

    df = df.drop_duplicates(
        subset=["datetime"]
    )

    df = df.sort_values(
        "datetime"
    ).reset_index(drop=True)

    return df


# ==================================================
# NUMERIC CONVERSION
# ==================================================

def to_number(value):

    try:

        if value is None:
            return None

        result = float(value)

        if pd.isna(result):
            return None

        return result

    except (TypeError, ValueError):
        return None


# ==================================================
# NASA ENLIL FEATURE EXTRACTION
# ==================================================

def extract_cme_information(cme):

    analyses = cme.get("cmeAnalyses") or []

    if not analyses:
        return None

    # Prefer NASA's most accurate CME analysis.
    analysis = next(
        (
            item for item in analyses
            if isinstance(item, dict)
            and item.get("isMostAccurate") is True
        ),
        next(
            (
                item for item in analyses
                if isinstance(item, dict)
            ),
            None
        )
    )

    if analysis is None:
        return None

    speed = to_number(
        analysis.get("speed")
    )

    if speed is None or speed <= 0:
        return None

    # Collect Earth-impact simulations.
    enlil_records = analysis.get("enlilList") or []

    eligible_simulations = []

    for simulation in enlil_records:

        if not isinstance(simulation, dict):
            continue

        if simulation.get("isEarthGB") is not True:
            continue

        arrival = parse_datetime(
            simulation.get("estimatedShockArrivalTime")
        )

        completion = parse_datetime(
            simulation.get("modelCompletionTime")
        )

        if arrival is None or completion is None:
            continue

        # Prevent using a simulation completed after arrival.
        if completion > arrival:
            continue

        eligible_simulations.append({
            "arrival": arrival,
            "completion": completion,
            "kp_90": to_number(simulation.get("kp_90")),
            "kp_135": to_number(simulation.get("kp_135")),
            "kp_180": to_number(simulation.get("kp_180")),
            "enlil_link": simulation.get("link")
        })

    if not eligible_simulations:
        return None

    # Select the latest eligible pre-arrival simulation.
    selected = max(
        eligible_simulations,
        key=lambda item: item["completion"]
    )

    forecast_values = [
        selected["kp_90"],
        selected["kp_135"],
        selected["kp_180"]
    ]

    forecast_available = any(
        value is not None
        for value in forecast_values
    )

    return {
        "activity_id": cme.get("activityID"),
        "start_time": cme.get("startTime"),
        "arrival_time": selected["arrival"].isoformat(),

        "speed": speed,

        "half_angle": to_number(
            analysis.get("halfAngle")
        ),

        "latitude": to_number(
            analysis.get("latitude")
        ),

        "longitude": to_number(
            analysis.get("longitude")
        ),

        "cme_type": analysis.get("type") or "Unknown",

        "earth_impact_indicated": True,

        # NASA ENLIL forecast features.
        "forecast_kp_90": selected["kp_90"],
        "forecast_kp_135": selected["kp_135"],
        "forecast_kp_180": selected["kp_180"],

        "enlil_forecast_available": forecast_available,

        "enlil_model_completion_time": (
            selected["completion"].isoformat()
        ),

        "enlil_link": selected["enlil_link"],

        "enlil_timing_status": "Completed before arrival"
    }


# ==================================================
# RISK CLASSIFICATION
# ==================================================

def assign_risk_label(max_kp):

    if max_kp < 5:
        return "LOW"

    if max_kp < 7:
        return "MODERATE"

    return "HIGH"


# ==================================================
# OBSERVATION MATCHING
# ==================================================

def create_training_records(cmes, kp_data):

    candidates = []
    seen_ids = set()

    stats = {
        "duplicate_cmes": 0,
        "missing_features": 0,
        "no_earth_arrival_estimate": 0,
        "no_pre_arrival_simulation": 0,
        "incomplete_kp_windows": 0,
        "overlapping_arrival_windows": 0,
        "valid_candidates": 0,
        "missing_enlil_forecasts": 0
    }

    for cme in cmes:

        event_id = cme.get("activityID")

        if not event_id:
            stats["missing_features"] += 1
            continue

        if event_id in seen_ids:
            stats["duplicate_cmes"] += 1
            continue

        seen_ids.add(event_id)

        analyses = cme.get("cmeAnalyses") or []

        if not analyses:
            stats["missing_features"] += 1
            continue

        information = extract_cme_information(cme)

        if information is None:

            has_earth_arrival = any(
                isinstance(item, dict)
                and item.get("isEarthGB") is True
                and item.get("estimatedShockArrivalTime")
                for analysis in analyses
                if isinstance(analysis, dict)
                for item in (
                    analysis.get("enlilList") or []
                )
            )

            if has_earth_arrival:
                stats["no_pre_arrival_simulation"] += 1
            else:
                stats["no_earth_arrival_estimate"] += 1

            continue

        if not information["enlil_forecast_available"]:
            stats["missing_enlil_forecasts"] += 1

        arrival = parse_datetime(
            information["arrival_time"]
        )

        window_end = arrival + timedelta(
            hours=OBSERVATION_HOURS
        )

        window = kp_data[
            (kp_data["datetime"] >= arrival)
            & (kp_data["datetime"] < window_end)
        ]

        if len(window) < MIN_KP_OBSERVATIONS:
            stats["incomplete_kp_windows"] += 1
            continue

        information["max_kp"] = float(
            window["kp"].max()
        )

        information["mean_kp"] = round(
            float(window["kp"].mean()),
            3
        )

        information["kp_observation_count"] = len(window)

        information["risk_label"] = assign_risk_label(
            information["max_kp"]
        )

        information["label_method"] = (
            "72h_post_estimated_arrival_observation"
        )

        information["kp_source"] = "GFZ Potsdam"
        information["kp_license"] = "CC BY 4.0"

        candidates.append(information)

    # Exclude overlapping observation windows.
    candidates.sort(
        key=lambda item: parse_datetime(
            item["arrival_time"]
        )
    )

    overlapping_ids = set()

    for i in range(len(candidates)):

        arrival_a = parse_datetime(
            candidates[i]["arrival_time"]
        )

        for j in range(i + 1, len(candidates)):

            arrival_b = parse_datetime(
                candidates[j]["arrival_time"]
            )

            difference = (
                arrival_b - arrival_a
            ).total_seconds() / 3600

            if difference >= OBSERVATION_HOURS:
                break

            overlapping_ids.add(
                candidates[i]["activity_id"]
            )

            overlapping_ids.add(
                candidates[j]["activity_id"]
            )

    records = []

    for candidate in candidates:

        if candidate["activity_id"] in overlapping_ids:
            stats["overlapping_arrival_windows"] += 1
            continue

        records.append({
            "activity_id": candidate["activity_id"],
            "start_time": candidate["start_time"],
            "arrival_time": candidate["arrival_time"],

            "speed": candidate["speed"],
            "half_angle": candidate["half_angle"],
            "latitude": candidate["latitude"],
            "longitude": candidate["longitude"],
            "cme_type": candidate["cme_type"],

            "earth_impact_indicated": candidate[
                "earth_impact_indicated"
            ],

            "forecast_kp_90": candidate["forecast_kp_90"],
            "forecast_kp_135": candidate["forecast_kp_135"],
            "forecast_kp_180": candidate["forecast_kp_180"],

            "enlil_forecast_available": candidate[
                "enlil_forecast_available"
            ],

            "enlil_model_completion_time": candidate[
                "enlil_model_completion_time"
            ],

            "enlil_link": candidate["enlil_link"],

            "enlil_timing_status": candidate[
                "enlil_timing_status"
            ],

            "max_kp": candidate["max_kp"],
            "mean_kp": candidate["mean_kp"],
            "kp_observation_count": candidate[
                "kp_observation_count"
            ],

            "risk_label": candidate["risk_label"],
            "label_method": candidate["label_method"],
            "kp_source": candidate["kp_source"],
            "kp_license": candidate["kp_license"]
        })

    stats["valid_candidates"] = len(records)

    print("\nMATCHING STATISTICS")
    print("-------------------")

    for name, count in stats.items():
        print(f"{name}: {count}")

    return records


# ==================================================
# DATASET REPORT
# ==================================================

def print_dataset_report(df, total_cmes, kp_data):

    print("\n" + "=" * 60)
    print("ASTRONEX ENHANCED DATASET REPORT")
    print("=" * 60)

    print("Total NASA CME records:", total_cmes)
    print("Total GFZ Kp measurements:", len(kp_data))
    print("Final training records:", len(df))

    print("\nRISK DISTRIBUTION:")

    distribution = df["risk_label"].value_counts().reindex(
        ["HIGH", "MODERATE", "LOW"],
        fill_value=0
    )

    print(distribution.to_string())

    print("\nENLIL FORECAST AVAILABILITY:")

    for column in [
        "forecast_kp_90",
        "forecast_kp_135",
        "forecast_kp_180"
    ]:

        print(
            f"{column}: {df[column].notna().sum()} / {len(df)}"
        )

    print(
        "\nRecords with at least one ENLIL forecast:",
        int(df["enlil_forecast_available"].sum())
    )

    print("\nOBSERVED MAXIMUM Kp BY RISK:")

    print(
        df.groupby("risk_label")["max_kp"]
        .agg(["count", "mean", "min", "max"])
        .round(2)
        .to_string()
    )

    print("\nDATA SOURCES:")
    print("NASA DONKI CME and WSA-ENLIL")
    print("GFZ Potsdam Kp index")
    print("GFZ license: CC BY 4.0")


# ==================================================
# MAIN DATASET COLLECTOR
# ==================================================

def collect_dataset(months=DEFAULT_MONTHS):

    if months < 1:
        raise ValueError("Months must be at least 1.")

    end = datetime.now(
        timezone.utc
    ).date()

    start = end - timedelta(
        days=months * 30
    )

    start_date = start.strftime("%Y-%m-%d")
    end_date = end.strftime("%Y-%m-%d")

    print("\nASTRONEX ENHANCED DATASET COLLECTOR")
    print("----------------------------------")

    print(f"Date range: {start_date} to {end_date}")
    print(f"Collection period: {months} months")

    print("\nDownloading NASA CME records...")

    cmes = fetch_cmes(
        start_date,
        end_date
    )

    if not cmes:
        raise RuntimeError("No NASA CME records were found.")

    print("\nDownloading GFZ historical Kp data...")

    kp_data = fetch_gfz_kp(
        start_date,
        end_date
    )

    print("\nCreating enhanced training records...")

    records = create_training_records(
        cmes,
        kp_data
    )

    if not records:

        print("\nNo sufficiently complete records found.")
        print("Existing datasets have not been replaced.")
        return

    df = pd.DataFrame(records)

    df = df.drop_duplicates(
        subset=["activity_id"]
    )

    df = df.sort_values(
        "arrival_time"
    ).reset_index(drop=True)

    if len(df) < MIN_RECORDS_TO_SAVE:

        print(
            f"\nWARNING: Fewer than {MIN_RECORDS_TO_SAVE} records found."
        )

        print("Enhanced dataset has not been saved.")
        return

    # Save to a separate enhanced dataset.
    temporary_file = OUTPUT_FILE.with_suffix(".tmp")

    df.to_csv(
        temporary_file,
        index=False
    )

    temporary_file.replace(OUTPUT_FILE)

    print_dataset_report(
        df,
        len(cmes),
        kp_data
    )

    print("\n" + "=" * 60)
    print("ENHANCED DATASET CREATED SUCCESSFULLY")
    print("=" * 60)

    print("\nSaved to:")
    print(OUTPUT_FILE)

    print("\nExisting dataset preserved:")
    print(DATA_DIR / "cme_training_data.csv")

    print("\nCache files:")
    print(CME_CACHE)
    print(KP_CACHE)


if __name__ == "__main__":
    collect_dataset(months=DEFAULT_MONTHS)

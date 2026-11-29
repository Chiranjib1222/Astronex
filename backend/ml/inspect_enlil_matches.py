
import json
import pandas as pd
from pathlib import Path


# ============================================================
# ASTRONEX - NASA ENLIL FORECAST AUDIT
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

CACHE_FILE = BASE_DIR / "data" / "nasa_cme_cache.json"
DATASET_FILE = BASE_DIR / "data" / "cme_training_data.csv"
OUTPUT_FILE = BASE_DIR / "data" / "enlil_forecast_audit.csv"


def load_data():
    """Load NASA cache and training dataset."""

    if not CACHE_FILE.exists():
        raise FileNotFoundError(f"NASA cache not found: {CACHE_FILE}")

    if not DATASET_FILE.exists():
        raise FileNotFoundError(f"Training dataset not found: {DATASET_FILE}")

    with CACHE_FILE.open("r", encoding="utf-8") as file:
        cache = json.load(file)

    dataset = pd.read_csv(DATASET_FILE)

    required_columns = [
        "activity_id",
        "risk_label",
        "max_kp"
    ]

    missing = [
        column for column in required_columns
        if column not in dataset.columns
    ]

    if missing:
        raise ValueError(
            f"Training dataset is missing columns: {missing}"
        )

    return cache, dataset


def flatten_nasa_records(cache):
    """Flatten weekly NASA CME cache batches."""

    records = []

    if isinstance(cache, dict):
        batches = cache.values()
    elif isinstance(cache, list):
        batches = [cache]
    else:
        raise ValueError("Unexpected NASA cache format.")

    for batch in batches:
        if not isinstance(batch, list):
            continue

        for record in batch:
            if isinstance(record, dict):
                records.append(record)

    return records


def collect_enlil_simulations(records):
    """Collect Earth-impact ENLIL simulations by CME ID."""

    simulations = {}

    total_simulations = 0
    earth_impact_simulations = 0

    for record in records:

        analyses = record.get("cmeAnalyses") or []

        for analysis in analyses:

            if not isinstance(analysis, dict):
                continue

            enlil_list = analysis.get("enlilList") or []

            for enlil in enlil_list:

                if not isinstance(enlil, dict):
                    continue

                total_simulations += 1

                if enlil.get("isEarthGB") is not True:
                    continue

                earth_impact_simulations += 1

                arrival_value = enlil.get(
                    "estimatedShockArrivalTime"
                )

                if not arrival_value:
                    continue

                completion = pd.to_datetime(
                    enlil.get("modelCompletionTime"),
                    utc=True,
                    errors="coerce"
                )

                arrival = pd.to_datetime(
                    arrival_value,
                    utc=True,
                    errors="coerce"
                )

                cme_ids = enlil.get("cmeIDs") or []

                for cme_id in cme_ids:

                    if not cme_id:
                        continue

                    simulations.setdefault(
                        str(cme_id), []
                    ).append({
                        "completion": completion,
                        "arrival": arrival,
                        "kp_90": enlil.get("kp_90"),
                        "kp_135": enlil.get("kp_135"),
                        "kp_180": enlil.get("kp_180"),
                        "link": enlil.get("link")
                    })

    print("\nNASA ENLIL CACHE STATISTICS:")
    print("Total ENLIL simulation rows:", total_simulations)
    print("Earth-impact simulation rows:", earth_impact_simulations)
    print("Unique CME IDs with eligible Earth-impact simulations:",
          len(simulations))

    return simulations


def select_simulation(candidates):
    """
    Select the latest simulation completed before
    its estimated arrival time.
    """

    eligible = [
        item for item in candidates
        if pd.notna(item["completion"])
        and pd.notna(item["arrival"])
        and item["completion"] <= item["arrival"]
    ]

    if eligible:
        selected = max(
            eligible,
            key=lambda item: item["completion"]
        )

        return selected, "Completed before arrival"

    valid = [
        item for item in candidates
        if pd.notna(item["completion"])
    ]

    if valid:
        selected = max(
            valid,
            key=lambda item: item["completion"]
        )

        return selected, "No pre-arrival simulation"

    return None, "No valid completion timestamp"


def build_audit(dataset, simulations):
    """Match training records to selected ENLIL forecasts."""

    results = []

    for _, training in dataset.iterrows():

        cme_id = str(training["activity_id"])

        candidates = simulations.get(cme_id, [])

        if not candidates:
            continue

        selected, timing_status = select_simulation(
            candidates
        )

        if selected is None:
            continue

        results.append({
            "activity_id": cme_id,
            "risk_label": training["risk_label"],
            "observed_max_kp": training["max_kp"],
            "forecast_kp_90": selected["kp_90"],
            "forecast_kp_135": selected["kp_135"],
            "forecast_kp_180": selected["kp_180"],
            "model_completion": selected["completion"],
            "estimated_arrival": selected["arrival"],
            "timing_status": timing_status,
            "enlil_link": selected["link"]
        })

    return pd.DataFrame(results)


def print_audit_report(result_df):
    """Print forecast availability and comparison statistics."""

    print("\n" + "=" * 65)
    print("ASTRONEX ENLIL FORECAST AUDIT")
    print("=" * 65)

    print("\nTOTAL MATCHED TRAINING RECORDS:", len(result_df))

    if result_df.empty:
        print("\nNo matching simulations could be selected.")
        return

    print("\nSIMULATION TIMING:")
    print(result_df["timing_status"].value_counts().to_string())

    forecast_columns = [
        "forecast_kp_90",
        "forecast_kp_135",
        "forecast_kp_180"
    ]

    print("\nFORECAST Kp AVAILABILITY:")

    for column in forecast_columns:

        available = pd.to_numeric(
            result_df[column],
            errors="coerce"
        ).notna().sum()

        print(
            f"{column}: {available} / {len(result_df)}"
        )

    print("\nFORECASTS COMPARED WITH OBSERVED Kp:")

    display_columns = [
        "risk_label",
        "observed_max_kp",
        "forecast_kp_90",
        "forecast_kp_135",
        "forecast_kp_180"
    ]

    print(
        result_df[display_columns].to_string(index=False)
    )

    print("\nFORECAST SUMMARY BY RISK CLASS:")

    numeric_columns = [
        "observed_max_kp",
        "forecast_kp_90",
        "forecast_kp_135",
        "forecast_kp_180"
    ]

    for column in numeric_columns:
        result_df[column] = pd.to_numeric(
            result_df[column],
            errors="coerce"
        )

    summary = (
        result_df
        .groupby("risk_label")[numeric_columns]
        .agg(["count", "mean", "min", "max"])
        .round(2)
    )

    print(summary.to_string())


def main():

    print("\nStarting ASTRONEX ENLIL audit...")

    cache, dataset = load_data()

    print("Training dataset records:", len(dataset))

    records = flatten_nasa_records(cache)

    print("NASA CME records loaded:", len(records))

    simulations = collect_enlil_simulations(records)

    result_df = build_audit(
        dataset,
        simulations
    )

    print_audit_report(result_df)

    if result_df.empty:
        print("\nNo audit CSV created because no records matched.")
        return

    result_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\n" + "=" * 65)
    print("AUDIT COMPLETED SUCCESSFULLY")
    print("=" * 65)

    print("\nAudit CSV saved to:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    main()

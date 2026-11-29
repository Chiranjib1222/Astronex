
import json
import pandas as pd

from pathlib import Path


CACHE_FILE = Path("ml/data/nasa_cme_cache.json")
DATASET_FILE = Path("ml/data/cme_training_data_enhanced.csv")

CUTOFF_HOURS = 24


def parse_time(value):
    if not value:
        return pd.NaT

    return pd.to_datetime(value, utc=True, errors="coerce")


def main():
    cache = json.loads(
        CACHE_FILE.read_text(encoding="utf-8")
    )

    dataset = pd.read_csv(DATASET_FILE)

    records = {}

    for batch in cache.values():
        if not isinstance(batch, list):
            continue

        for record in batch:
            if isinstance(record, dict):
                activity_id = record.get("activityID")

                if activity_id:
                    records[activity_id] = record

    inspected = 0

    print("ASTRONEX V2 ENLIL LINKAGE INSPECTION")
    print("=" * 55)

    for _, row in dataset.iterrows():
        activity_id = row["activity_id"]
        record = records.get(activity_id)

        if not record:
            continue

        start = parse_time(record.get("startTime"))

        if pd.isna(start):
            continue

        cutoff = start + pd.Timedelta(
            hours=CUTOFF_HOURS
        )

        for analysis in record.get("cmeAnalyses") or []:
            if not isinstance(analysis, dict):
                continue

            submission = parse_time(
                analysis.get("submissionTime")
            )

            if pd.isna(submission) or submission > cutoff:
                continue

            for simulation in analysis.get("enlilList") or []:
                if not isinstance(simulation, dict):
                    continue

                completion = parse_time(
                    simulation.get("modelCompletionTime")
                )

                if pd.isna(completion) or completion > cutoff:
                    continue

                inspected += 1

                print(f"\nRECORD {inspected}")
                print("-" * 55)

                print("Activity ID:", activity_id)
                print("Risk label:", row["risk_label"])
                print("Analysis submission:", submission)
                print("Simulation completion:", completion)

                for key in [
                    "cmeIDs",
                    "isEarthGB",
                    "isEarthMinorImpact",
                    "impactList",
                    "kp_90",
                    "kp_135",
                    "kp_180",
                    "estimatedShockArrivalTime",
                    "modelCompletionTime",
                ]:
                    print(f"{key}: {simulation.get(key)}")

                if inspected >= 8:
                    print("\nInspection limit reached.")
                    return

    print("\nTotal eligible simulations inspected:", inspected)


if __name__ == "__main__":
    main()

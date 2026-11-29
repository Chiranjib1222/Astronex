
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

    records_by_id = {}

    for batch in cache.values():
        if not isinstance(batch, list):
            continue

        for record in batch:
            if isinstance(record, dict):
                activity_id = record.get("activityID")

                if activity_id:
                    records_by_id[activity_id] = record

    results = []

    for _, row in dataset.iterrows():
        activity_id = row["activity_id"]

        record = records_by_id.get(activity_id)

        if not record:
            results.append({
                "activity_id": activity_id,
                "analysis_available": False,
                "enlil_available": False,
                "analysis_count": 0,
                "enlil_count": 0,
            })
            continue

        start = parse_time(record.get("startTime"))

        if pd.isna(start):
            continue

        cutoff = start + pd.Timedelta(
            hours=CUTOFF_HOURS
        )

        eligible_analyses = []

        for analysis in record.get("cmeAnalyses") or []:
            if not isinstance(analysis, dict):
                continue

            submission = parse_time(
                analysis.get("submissionTime")
            )

            if pd.notna(submission) and submission <= cutoff:
                eligible_analyses.append(analysis)

        eligible_analyses.sort(
            key=lambda x: parse_time(
                x.get("submissionTime")
            ),
            reverse=True,
        )

        eligible_simulations = []

        for analysis in eligible_analyses:
            for simulation in analysis.get("enlilList") or []:
                if not isinstance(simulation, dict):
                    continue

                completion = parse_time(
                    simulation.get("modelCompletionTime")
                )

                if pd.notna(completion) and completion <= cutoff:
                    eligible_simulations.append(simulation)

        results.append({
            "activity_id": activity_id,
            "analysis_available": bool(eligible_analyses),
            "enlil_available": bool(eligible_simulations),
            "analysis_count": len(eligible_analyses),
            "enlil_count": len(eligible_simulations),
            "risk_label": row["risk_label"],
        })

    audit = pd.DataFrame(results)

    output = Path(
        "ml/data/v2_cutoff_audit.csv"
    )

    audit.to_csv(output, index=False)

    print("\nASTRONEX V2 CUTOFF AUDIT")
    print("=" * 45)

    print("Total records:", len(audit))

    print(
        "\nEligible CME analyses:",
        int(audit["analysis_available"].sum()),
    )

    print(
        "Eligible ENLIL forecasts:",
        int(audit["enlil_available"].sum()),
    )

    print(
        "\nAnalysis availability:"
    )

    print(
        audit["analysis_available"].value_counts().to_string()
    )

    print(
        "\nENLIL availability:"
    )

    print(
        audit["enlil_available"].value_counts().to_string()
    )

    print(
        "\nAvailability by risk:"
    )

    print(
        audit.groupby(
            "risk_label",
            dropna=False
        )[
            ["analysis_available", "enlil_available"]
        ].sum().to_string()
    )

    print("\nSaved audit:", output)


if __name__ == "__main__":
    main()

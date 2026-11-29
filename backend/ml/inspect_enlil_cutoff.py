
import json
from pathlib import Path
from datetime import datetime, timedelta, timezone


CACHE_FILE = Path("ml/data/nasa_cme_cache.json")
TARGET_CME = "2022-03-02T18:24:00-CME-001"


def parse_time(value):
    if not value:
        return None

    return datetime.fromisoformat(
        value.replace("Z", "+00:00")
    )


def main():
    data = json.loads(
        CACHE_FILE.read_text(encoding="utf-8")
    )

    for batch in data.values():
        if not isinstance(batch, list):
            continue

        for record in batch:
            if record.get("activityID") != TARGET_CME:
                continue

            start = parse_time(record["startTime"])
            cutoff = start + timedelta(hours=24)

            print("CME:", TARGET_CME)
            print("Start:", start)
            print("24-hour cutoff:", cutoff)

            for i, analysis in enumerate(
                record.get("cmeAnalyses") or [], 1
            ):
                if not isinstance(analysis, dict):
                    continue

                submission = parse_time(
                    analysis.get("submissionTime")
                )

                print(f"\nANALYSIS {i}")
                print("-" * 45)

                for key in [
                    "time21_5",
                    "submissionTime",
                    "speed",
                    "speedMeasuredAtHeight",
                    "halfAngle",
                    "latitude",
                    "longitude",
                    "type",
                    "measurementTechnique",
                ]:
                    print(f"{key}: {analysis.get(key)}")

                print(
                    "Analysis submitted by cutoff:",
                    submission is not None
                    and submission <= cutoff
                )

                for j, simulation in enumerate(
                    analysis.get("enlilList") or [], 1
                ):
                    completion = parse_time(
                        simulation.get("modelCompletionTime")
                    )

                    print(f"\nENLIL {i}.{j}")
                    print(
                        "Completion:",
                        simulation.get("modelCompletionTime")
                    )
                    print(
                        "Available by cutoff:",
                        completion is not None
                        and completion <= cutoff
                    )
                    print("Earth GB:", simulation.get("isEarthGB"))
                    print("Kp 90:", simulation.get("kp_90"))
                    print("Kp 135:", simulation.get("kp_135"))
                    print("Kp 180:", simulation.get("kp_180"))

            return

    print("CME not found.")


if __name__ == "__main__":
    main()

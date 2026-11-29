
from fastapi import APIRouter
from datetime import date, timedelta

from services.nasa_service import (
    get_solar_flares,
    get_cmes
)

from services.noaa_service import (
    get_solar_wind_speed,
    get_geomagnetic_kp
)

router = APIRouter(
    prefix="/api/space-weather",
    tags=["Space Weather Overview"]
)


def classify_geomagnetic_risk(kp):
    if kp is None:
        return "Unknown"

    if kp >= 9:
        return "G5 - Extreme"
    elif kp >= 8:
        return "G4 - Severe"
    elif kp >= 7:
        return "G3 - Strong"
    elif kp >= 6:
        return "G2 - Moderate"
    elif kp >= 5:
        return "G1 - Minor"
    else:
        return "No G-level storm"


@router.get("/overview")
def space_weather_overview():

    end_date = date.today()
    start_date = end_date - timedelta(days=7)

    result = {
        "success": True,
        "period": {
            "start_date": start_date.isoformat(),
            "end_date": end_date.isoformat()
        },
        "solar_flares": None,
        "cme_events": None,
        "solar_wind": None,
        "geomagnetic": {
            "latest_kp": None,
            "risk_level": "Unknown",
            "recent_readings": []
        },
        "source_errors": {}
    }

    # NASA Solar Flares
    try:
        result["solar_flares"] = get_solar_flares(
            start_date.isoformat(),
            end_date.isoformat()
        )
    except Exception as error:
        result["source_errors"]["solar_flares"] = str(error)

    # NASA CME Events
    try:
        result["cme_events"] = get_cmes(
            start_date.isoformat(),
            end_date.isoformat()
        )
    except Exception as error:
        result["source_errors"]["cme_events"] = str(error)

    # NOAA Solar Wind
    try:
        result["solar_wind"] = get_solar_wind_speed()
    except Exception as error:
        result["source_errors"]["solar_wind"] = str(error)

    # NOAA Geomagnetic Kp
    try:
        kp_data = get_geomagnetic_kp()

        latest = kp_data[-1] if kp_data else None

        if latest:
            kp_value = float(latest["Kp"])

            result["geomagnetic"] = {
                "latest_kp": kp_value,
                "risk_level": classify_geomagnetic_risk(kp_value),
                "latest_reading": latest,
                "recent_readings": kp_data[-10:]
            }

    except (Exception) as error:
        result["source_errors"]["geomagnetic"] = str(error)

    if len(result["source_errors"]) == 4:
        result["success"] = False

    return result

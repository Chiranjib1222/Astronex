
from fastapi import APIRouter, HTTPException

from services.noaa_service import (
    get_solar_wind_speed,
    get_geomagnetic_kp,
    get_solar_wind_magnetic_field
)

router = APIRouter(
    prefix="/api/noaa",
    tags=["NOAA Space Weather"]
)


@router.get("/solar-wind")
def solar_wind():
    try:
        data = get_solar_wind_speed()

        if data is None:
            return {
                "success": True,
                "message": "No solar-wind data currently available",
                "data": None
            }

        return {
            "success": True,
            "source": "NOAA SWPC",
            "parameter": "Solar Wind Speed",
            "unit": "km/s",
            "data": data
        }

    except Exception as error:
        raise HTTPException(
            status_code=502,
            detail=str(error)
        )


@router.get("/kp-index")
def geomagnetic_kp():
    try:
        data = get_geomagnetic_kp()

        latest = data[-1] if data else None

        return {
            "success": True,
            "source": "NOAA SWPC",
            "parameter": "Planetary Kp Index",
            "count": len(data),
            "latest": latest,
            "readings": data[-10:]
        }

    except Exception as error:
        raise HTTPException(
            status_code=502,
            detail=str(error)
        )


@router.get("/solar-wind/magnetic-field")
def solar_wind_magnetic_field():
    try:
        data = get_solar_wind_magnetic_field()

        if not data.get("success"):
            return {
                "success": False,
                "source": "NOAA SWPC",
                "message": "Magnetic-field data currently unavailable",
                "data": None,
                "error": data.get("error")
            }

        return {
            "success": True,
            "source": "NOAA SWPC",
            "parameter": "Solar Wind Magnetic Field",
            "unit": "nT",
            "data": data
        }

    except Exception as error:
        raise HTTPException(
            status_code=502,
            detail=str(error)
        )

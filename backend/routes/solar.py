
from fastapi import APIRouter, HTTPException
from datetime import date, timedelta

from services.nasa_service import get_solar_flares

router = APIRouter(
    prefix="/api/solar",
    tags=["Solar Activity"]
)


@router.get("/flares")
def solar_flares():

    end_date = date.today()
    start_date = end_date - timedelta(days=7)

    try:
        data = get_solar_flares(
            start_date.isoformat(),
            end_date.isoformat()
        )

        return {
            "success": True,
            "count": len(data),
            "events": data
        }

    except Exception as error:
        raise HTTPException(
            status_code=502,
            detail=str(error)
        )

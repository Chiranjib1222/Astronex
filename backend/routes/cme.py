from fastapi import APIRouter, HTTPException
from datetime import date, timedelta
from services.nasa_service import get_cmes

router = APIRouter(prefix="/api/cme", tags=["CME Events"])


@router.get("/")
def get_cme_events():
    end_date = date.today()
    start_date = end_date - timedelta(days=7)

    try:
        data = get_cmes(
            start_date.isoformat(),
            end_date.isoformat()
        )

        return {
            "success": True,
            "count": len(data),
            "events": data
        }

    except Exception as error:
        raise HTTPException(status_code=502, detail=str(error))
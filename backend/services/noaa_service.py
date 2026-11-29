
import requests


# ==========================================
# NOAA SWPC API ENDPOINTS
# ==========================================

SOLAR_WIND_SPEED_URL = (
    "https://services.swpc.noaa.gov/"
    "products/summary/solar-wind-speed.json"
)

GEOMAGNETIC_KP_URL = (
    "https://services.swpc.noaa.gov/"
    "products/noaa-planetary-k-index.json"
)

MAGNETIC_FIELD_URL = (
    "https://services.swpc.noaa.gov/"
    "products/summary/solar-wind-mag-field.json"
)


# ==========================================
# 1. SOLAR WIND SPEED
# ==========================================

def get_solar_wind_speed():
    """
    Fetch the latest solar-wind speed from NOAA.
    """

    try:
        response = requests.get(
            SOLAR_WIND_SPEED_URL,
            timeout=15
        )

        response.raise_for_status()

        data = response.json()

        if not isinstance(data, list):
            return None

        return data

    except requests.RequestException as error:
        print(f"NOAA Solar Wind Speed Error: {error}")
        return None

    except (ValueError, TypeError) as error:
        print(f"NOAA Solar Wind Speed Data Error: {error}")
        return None


# ==========================================
# 2. GEOMAGNETIC KP INDEX
# ==========================================

def get_geomagnetic_kp():
    """
    Fetch planetary Kp index readings from NOAA.

    Supports dictionary-based and array-based
    JSON responses.
    """

    try:
        response = requests.get(
            GEOMAGNETIC_KP_URL,
            timeout=15
        )

        response.raise_for_status()

        data = response.json()

        if not data:
            return []

        # ----------------------------------
        # Dictionary-based JSON response
        # ----------------------------------

        if isinstance(data[0], dict):

            readings = [
                row for row in data
                if isinstance(row, dict)
                and row.get("time_tag") != "time_tag"
                and row.get("Kp") != "Kp"
            ]

        # ----------------------------------
        # Array-based JSON response
        # ----------------------------------

        elif isinstance(data[0], list):

            headers = data[0]

            readings = []

            for row in data[1:]:

                if not isinstance(row, list):
                    continue

                if len(row) != len(headers):
                    continue

                reading = dict(zip(headers, row))

                readings.append(reading)

        else:
            return []

        return readings

    except requests.RequestException as error:
        print(f"NOAA Kp Index Error: {error}")
        return []

    except (ValueError, TypeError, IndexError) as error:
        print(f"NOAA Kp Index Data Error: {error}")
        return []


# ==========================================
# 3. SOLAR WIND MAGNETIC FIELD
# ==========================================

def get_solar_wind_magnetic_field():
    """
    Fetch the latest solar-wind magnetic-field
    measurements from NOAA.

    Bt     = Total magnetic field strength
    Bz GSM = North/south magnetic-field component
    """

    try:
        response = requests.get(
            MAGNETIC_FIELD_URL,
            timeout=15
        )

        response.raise_for_status()

        data = response.json()

        if not data or not isinstance(data, list):
            return {
                "success": False,
                "error": "No magnetic-field data available"
            }

        latest = data[0]

        return {
            "success": True,
            "source": "NOAA SWPC",
            "timestamp": latest.get("time_tag"),
            "bt": latest.get("bt"),
            "bz_gsm": latest.get("bz_gsm"),
            "unit": "nT"
        }

    except requests.RequestException as error:
        return {
            "success": False,
            "error": str(error)
        }

    except (ValueError, TypeError, IndexError) as error:
        return {
            "success": False,
            "error": str(error)
        }

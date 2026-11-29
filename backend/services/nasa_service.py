
import requests

BASE_URL = "https://ccmc.gsfc.nasa.gov/DONKI-API/get"


def get_solar_flares(start_date, end_date):

    url = f"{BASE_URL}/FLR"

    params = {
        "startDate": start_date,
        "endDate": end_date
    }

    try:
        response = requests.get(
            url,
            params=params,
            timeout=30
        )

        response.raise_for_status()

        return response.json()

    except requests.exceptions.RequestException as error:
        print(f"DONKI API Error: {error}")
        raise Exception(f"NASA DONKI Error: {error}")
def get_cmes(start_date, end_date):
    url = f"{BASE_URL}/CME"

    params = {
        "startDate": start_date,
        "endDate": end_date
    }

    try:
        response = requests.get(url, params=params, timeout=30)
        response.raise_for_status()
        return response.json()

    except requests.exceptions.RequestException as error:
        print(f"DONKI CME API Error: {error}")
        raise Exception(f"NASA DONKI CME Error: {error}")
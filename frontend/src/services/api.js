
const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL ||
  "http://127.0.0.1:8000"
).replace(/\/+$/, "");

// Common API request handler
async function apiRequest(endpoint) {
  const url = `${API_BASE_URL}${endpoint}`;

  try {
    const response = await fetch(url);

    if (!response.ok) {
      throw new Error(
        `Backend error (${response.status}): ${response.statusText}`
      );
    }

    return await response.json();

  } catch (error) {
    console.error(`API request failed: ${url}`, error);

    if (error instanceof TypeError) {
      throw new Error(
        `Unable to connect to ASTRONEX backend. Check backend status, API URL, and CORS configuration.`
      );
    }

    throw error;
  }
}

// Fetch complete space weather overview
export async function getSpaceWeatherOverview() {
  const data = await apiRequest(
    "/api/space-weather/overview"
  );

  console.log("API RESPONSE:", data);
  console.log("API SOLAR WIND:", data.solar_wind);

  return data;
}

// Production CME impact prediction endpoint
export async function getCMEImpactPredictions() {
  return await apiRequest(
    "/api/prediction/cme-impact"
  );
}

// Experimental V2 prediction endpoint
export async function getCMEImpactPredictionsV2() {
  return await apiRequest(
    "/api/prediction/cme-impact-v2"
  );
}

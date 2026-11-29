
const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL ||
  "http://127.0.0.1:8000";

// Fetch complete space weather overview
export async function getSpaceWeatherOverview() {
  const response = await fetch(
    `${API_BASE_URL}/api/space-weather/overview`
  );

  if (!response.ok) {
    throw new Error(`Backend error: ${response.status}`);
  }

  const data = await response.json();

  // Debugging logs for Solar Wind Speed
  console.log("API RESPONSE:", data);
  console.log("API SOLAR WIND:", data.solar_wind);

  return data;
}

// Production CME impact prediction endpoint
export async function getCMEImpactPredictions() {
  const response = await fetch(
    `${API_BASE_URL}/api/prediction/cme-impact`
  );

  if (!response.ok) {
    throw new Error(`Prediction API error: ${response.status}`);
  }

  return await response.json();
}

// Separate experimental V2 endpoint.
// Does not replace the production prediction endpoint.
export async function getCMEImpactPredictionsV2() {
  const response = await fetch(
    `${API_BASE_URL}/api/prediction/cme-impact-v2`
  );

  if (!response.ok) {
    throw new Error(`V2 Prediction API error: ${response.status}`);
  }

  return await response.json();
}

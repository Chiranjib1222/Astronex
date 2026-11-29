
import {
  MapContainer,
  TileLayer,
  CircleMarker,
  Popup,
} from "react-leaflet";

const monitoringStations = [
  {
    name: "New Delhi",
    coordinates: [28.6139, 77.2090],
    role: "Northern India Monitoring",
  },
  {
    name: "Mumbai",
    coordinates: [19.0760, 72.8777],
    role: "Western India Monitoring",
  },
  {
    name: "Kolkata",
    coordinates: [22.5726, 88.3639],
    role: "Eastern India Monitoring",
  },
  {
    name: "Chennai",
    coordinates: [13.0827, 80.2707],
    role: "Southern India Monitoring",
  },
  {
    name: "Bengaluru",
    coordinates: [12.9716, 77.5946],
    role: "Southern India Monitoring",
  },
];

function IndiaMap({ kp }) {
  const kpValue = Number(kp);

  const validKp =
    kp !== null &&
    kp !== undefined &&
    kp !== "" &&
    Number.isFinite(kpValue);

  const markerColor = !validKp
    ? "#94a3b8"
    : kpValue >= 7
    ? "#fb7185"
    : kpValue >= 5
    ? "#fbbf24"
    : "#34d399";

  const monitoringLevel = !validKp
    ? "Data unavailable"
    : kpValue >= 7
    ? "Elevated monitoring"
    : kpValue >= 5
    ? "Increased monitoring"
    : "Routine monitoring";

  return (
    <div className="india-map-wrapper">
      <div className="map-information">
        <div>
          <span className="eyebrow">INDIA MONITORING NETWORK</span>
          <h3>Regional Monitoring Stations</h3>
          <p>
            Five illustrative monitoring locations across India.
          </p>
        </div>

        <div className="map-global-status">
          <span>GLOBAL KP</span>
          <strong>{validKp ? kp : "—"}</strong>
        </div>
      </div>

      <div className="india-map-container">
        <MapContainer
          center={[21.5, 82.0]}
          zoom={4.5}
          minZoom={4}
          maxZoom={9}
          scrollWheelZoom={true}
          className="india-leaflet-map"
        >
          <TileLayer
            attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
            url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
          />

          {monitoringStations.map((station) => (
            <CircleMarker
              key={station.name}
              center={station.coordinates}
              radius={10}
              pathOptions={{
                color: markerColor,
                fillColor: markerColor,
                fillOpacity: 0.85,
                weight: 2,
              }}
            >
              <Popup>
                <div className="station-popup">
                  <strong>{station.name}</strong>
                  <p>{station.role}</p>
                  <p>
                    Monitoring: {monitoringLevel}
                  </p>
                  <small>
                    Global Kp: {validKp ? kp : "Unavailable"}
                  </small>
                  <p>
                    Illustrative location, not a live sensor station.
                  </p>
                </div>
              </Popup>
            </CircleMarker>
          ))}
        </MapContainer>
      </div>

      <div className="map-legend">
        <div>
          <span className="legend-dot routine-dot" />
          Routine
        </div>

        <div>
          <span className="legend-dot watch-dot" />
          Increased monitoring
        </div>

        <div>
          <span className="legend-dot elevated-dot" />
          Elevated monitoring
        </div>
      </div>

      <p className="panel-description">
        Marker colors represent a shared global Kp-based
        monitoring indicator. They do not represent measured
        local space-weather conditions or confirmed impacts.
      </p>
    </div>
  );
}

export default IndiaMap;

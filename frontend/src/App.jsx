
import VideoBackground from "./components/VideoBackground";
import { useEffect, useState } from "react";

import {
  AstronexLogo,
  AstronexSplash,
} from "./components/AstronexBrand";

import {
  Activity,
  Sun,
  Radio,
  Satellite,
  RefreshCw,
  AlertTriangle,
  Gauge,
  Globe2,
  Zap,
} from "lucide-react";

import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
} from "recharts";

import { getSpaceWeatherOverview } from "./services/api";

import IndiaMap from "./components/IndiaMap";
import CMEExplorer from "./components/CMEExplorer";
import SolarActivity from "./components/SolarActivity";
import V2Prediction from "./components/V2Prediction";

import "./App.css";

// ==========================================
// MAIN APPLICATION
// ==========================================

function App() {
  const [weather, setWeather] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [refreshing, setRefreshing] = useState(false);

  // ACTIVE NAVBAR PAGE
  const [activePage, setActivePage] = useState("overview");

  // ========================================
  // MANUAL WEATHER REFRESH
  // ========================================

  async function loadWeather() {
    try {
      setRefreshing(true);
      setError("");

      const data = await getSpaceWeatherOverview();

      setWeather(data);
    } catch (err) {
      setError(
        err.message || "Unable to connect to ASTRONEX backend."
      );
    } finally {
      setLoading(false);
      setRefreshing(false);
    }
  }

  // ========================================
  // INITIAL FETCH + AUTOMATIC REFRESH
  // ========================================

  useEffect(() => {
    let isMounted = true;

    async function fetchWeather() {
      try {
        const data = await getSpaceWeatherOverview();

        if (isMounted) {
          setWeather(data);
          setError("");
        }
      } catch (err) {
        if (isMounted) {
          setError(
            err.message || "Unable to connect to ASTRONEX backend."
          );
        }
      } finally {
        if (isMounted) {
          setLoading(false);
        }
      }
    }

    fetchWeather();

    const interval = setInterval(fetchWeather, 300000);

    return () => {
      isMounted = false;
      clearInterval(interval);
    };
  }, []);

  // ========================================
  // SHARED SPACE WEATHER DATA
  // ========================================

  const solarFlares = weather?.solar_flares || [];
  const cmeEvents = weather?.cme_events || [];

  // SOLAR WIND DATA
  // Supports both array and object API responses.

  const solarWindData = weather?.solar_wind;

  const solarWind = Array.isArray(solarWindData)
    ? solarWindData[0]
    : solarWindData;

  const windSpeedValue = solarWind?.proton_speed;
  const windSpeed = Number(windSpeedValue);

  const validWindSpeed =
    windSpeedValue !== null &&
    windSpeedValue !== undefined &&
    windSpeedValue !== "" &&
    Number.isFinite(windSpeed);

  // GEOMAGNETIC KP DATA

  const kp = weather?.geomagnetic?.latest_kp;
  const kpNumber = Number(kp);

  const validKp =
    kp !== null &&
    kp !== undefined &&
    kp !== "" &&
    Number.isFinite(kpNumber);

  const kpReadings =
    weather?.geomagnetic?.recent_readings || [];

  // ========================================
  // KP CHART DATA
  // ========================================

  const chartData = kpReadings
    .map((reading) => ({
      time: reading.time_tag
        ? new Date(reading.time_tag).toLocaleTimeString([], {
            hour: "2-digit",
            minute: "2-digit",
          })
        : "N/A",
      kp: Number(reading.Kp),
    }))
    .filter((reading) => Number.isFinite(reading.kp));

  // ========================================
  // GEOMAGNETIC RISK
  // ========================================

  const risk =
    weather?.geomagnetic?.risk_level || "Unknown";

  function riskColor() {
    if (risk.includes("G4") || risk.includes("G5")) {
      return "#fb7185";
    }

    if (risk.includes("G2") || risk.includes("G3")) {
      return "#fbbf24";
    }

    if (risk.includes("G1")) {
      return "#38bdf8";
    }

    if (risk === "No G-level storm") {
      return "#34d399";
    }

    return "#94a3b8";
  }

  // ========================================
  // INDIA MONITORING INDICATORS
  // ========================================

  const indiaImpactLevel = !validKp
    ? "Data Unavailable"
    : kpNumber >= 7
    ? "Elevated Monitoring"
    : kpNumber >= 5
    ? "Increased Monitoring"
    : "Routine Monitoring";

  // ========================================
  // INFRASTRUCTURE MONITORING
  // ========================================

  const impactSystems = [
    {
      name: "GPS & Navigation",
      icon: <Globe2 size={20} />,
      status: !validKp
        ? "Unknown"
        : kpNumber >= 7
        ? "Elevated"
        : "Routine",
      description:
        "Monitor possible satellite navigation disturbances.",
    },
    {
      name: "Satellite Operations",
      icon: <Satellite size={20} />,
      status: !validKp
        ? "Unknown"
        : kpNumber >= 7
        ? "Elevated"
        : "Routine",
      description:
        "Monitor spacecraft and satellite operating conditions.",
    },
    {
      name: "Radio Communication",
      icon: <Radio size={20} />,
      status: !validKp
        ? "Unknown"
        : kpNumber >= 5
        ? "Watch"
        : "Routine",
      description:
        "Monitor possible high-frequency radio disruptions.",
    },
    {
      name: "Power Infrastructure",
      icon: <Zap size={20} />,
      status: !validKp
        ? "Unknown"
        : kpNumber >= 7
        ? "Elevated"
        : "Routine",
      description:
        "Monitor geomagnetically induced current risks.",
    },
  ];

  // ========================================
  // PAGE TITLES AND DESCRIPTIONS
  // ========================================

  const pageInfo = {
    overview: {
      title: "Mission Overview",
      description:
        "Monitor solar activity and Earth's space environment.",
    },

    solar: {
      title: "Solar Activity",
      description:
        "Explore solar flares and recent solar activity detected by NASA.",
    },

    cme: {
      title: "CME Events",
      description:
        "Explore coronal mass ejections and available model predictions.",
    },

    geomagnetic: {
      title: "Geomagnetic Data",
      description:
        "Monitor Earth's geomagnetic environment using NOAA observations.",
    },

    v2: {
      title: "Experimental AI Prediction V2",
      description:
        "Explore experimental machine-learning CME classifications and scientific validation.",
    },
  };

  const currentPage =
    pageInfo[activePage] || pageInfo.overview;

  // ==========================================
  // APPLICATION UI
  // ==========================================

  return (
    <div className="app-shell">

      {/* FULL-SCREEN SPACE VIDEO BACKGROUND */}

      <VideoBackground />

      {/* ASTRONEX CINEMATIC SPLASH SCREEN */}

      <AstronexSplash />

      {/* ================================= */}
      {/* HORIZONTAL TOP NAVBAR */}
      {/* ================================= */}

      <header className="main-navbar">

        {/* ASTRONEX BRAND */}

        <div className="navbar-brand">
          <AstronexLogo compact />
        </div>

        {/* EXISTING DASHBOARD NAVIGATION */}

        <nav
          className="navbar-navigation"
          aria-label="Main navigation"
        >

          <button
            type="button"
            className={`navbar-item ${
              activePage === "overview" ? "active" : ""
            }`}
            aria-current={
              activePage === "overview" ? "page" : undefined
            }
            onClick={() => setActivePage("overview")}
          >
            Overview
          </button>

          <button
            type="button"
            className={`navbar-item ${
              activePage === "solar" ? "active" : ""
            }`}
            aria-current={
              activePage === "solar" ? "page" : undefined
            }
            onClick={() => setActivePage("solar")}
          >
            Solar Activity
          </button>

          <button
            type="button"
            className={`navbar-item ${
              activePage === "cme" ? "active" : ""
            }`}
            aria-current={
              activePage === "cme" ? "page" : undefined
            }
            onClick={() => setActivePage("cme")}
          >
            CME Events
          </button>

          <button
            type="button"
            className={`navbar-item ${
              activePage === "geomagnetic" ? "active" : ""
            }`}
            aria-current={
              activePage === "geomagnetic" ? "page" : undefined
            }
            onClick={() => setActivePage("geomagnetic")}
          >
            Geomagnetic Data
          </button>

          <button
            type="button"
            className={`navbar-item ${
              activePage === "v2" ? "active" : ""
            }`}
            aria-current={
              activePage === "v2" ? "page" : undefined
            }
            onClick={() => setActivePage("v2")}
          >
            Experimental V2
          </button>

        </nav>

        {/* SYSTEM STATUS */}

        <div className="navbar-status">
          <span className="status-dot" />
          <span>SYSTEM ONLINE</span>
        </div>

      </header>

      {/* ================================= */}
      {/* MAIN CONTENT */}
      {/* ================================= */}

      <main className="main-content">

        {/* ================================= */}
        {/* PAGE HEADER */}
        {/* ================================= */}

        <header className="topbar">

          <div>

            <div className="eyebrow">
              SPACE WEATHER INTELLIGENCE
            </div>

            <h1>{currentPage.title}</h1>

            <p>{currentPage.description}</p>

          </div>

          {/* HIDE WEATHER REFRESH ON V2 */}

          {activePage !== "v2" && (
            <button
              type="button"
              className="refresh-button"
              onClick={loadWeather}
              disabled={loading || refreshing}
            >

              <RefreshCw
                size={16}
                className={refreshing ? "spin" : ""}
              />

              {refreshing
                ? "Refreshing..."
                : "Refresh Data"}

            </button>
          )}

        </header>

        {/* ================================= */}
        {/* LOADING */}
        {/* ================================= */}

        {loading && activePage !== "v2" && (
          <div className="notice">

            <RefreshCw
              size={18}
              className="spin"
            />

            Connecting to NASA and NOAA data sources...

          </div>
        )}

        {/* ================================= */}
        {/* ERROR */}
        {/* ================================= */}

        {error && activePage !== "v2" && (
          <div className="error-notice">

            <AlertTriangle size={18} />

            {error}

            <button
              type="button"
              onClick={loadWeather}
            >
              Retry
            </button>

          </div>
        )}

        {/* ================================= */}
        {/* EXPERIMENTAL V2 PAGE */}
        {/* INDEPENDENT OF OVERVIEW API */}
        {/* ================================= */}

        {activePage === "v2" && (
          <V2Prediction />
        )}

        {/* ================================= */}
        {/* EXISTING WEATHER PAGES */}
        {/* ================================= */}

        {weather && activePage !== "v2" && (
          <>

            {/* ================================= */}
            {/* OVERVIEW PAGE */}
            {/* ================================= */}

            {activePage === "overview" && (
              <>

                {/* CURRENT SPACE WEATHER STATUS */}

                <section className="status-banner">

                  <div className="status-symbol">
                    <Activity size={22} />
                  </div>

                  <div>

                    <span className="eyebrow">
                      CURRENT SPACE WEATHER STATUS
                    </span>

                    <h2>{risk}</h2>

                    <p>
                      Latest available geomagnetic classification
                      from NOAA Kp data.
                    </p>

                  </div>

                  <div
                    className="risk-indicator"
                    style={{
                      background: riskColor(),
                    }}
                  />

                </section>

                {/* SOURCE ERRORS */}

                {Object.keys(
                  weather.source_errors || {}
                ).length > 0 && (
                  <div className="error-notice">

                    <AlertTriangle size={18} />

                    Some data sources could not be reached.
                    Available data is still displayed.

                  </div>
                )}

                {/* LIVE METRICS */}

                <section className="section-heading">

                  <div>

                    <span className="eyebrow">
                      LIVE DATA FEED
                    </span>

                    <h2>Space Weather Metrics</h2>

                  </div>

                  <span className="live-label">
                    <span className="status-dot" />
                    API CONNECTED
                  </span>

                </section>

                <section className="metrics-grid">

                  <MetricCard
                    icon={<Sun />}
                    label="SOLAR FLARES"
                    value={solarFlares.length}
                    unit="events"
                    description="Last 7 days"
                    color="orange"
                  />

                  <MetricCard
                    icon={<Satellite />}
                    label="CME EVENTS"
                    value={cmeEvents.length}
                    unit="events"
                    description="Last 7 days"
                    color="purple"
                  />

                  <MetricCard
                    icon={<Radio />}
                    label="SOLAR WIND SPEED"
                    value={validWindSpeed ? windSpeed : "—"}
                    unit="km/s"
                    description="Latest available reading"
                    color="blue"
                  />

                  <MetricCard
                    icon={<Gauge />}
                    label="GEOMAGNETIC KP"
                    value={validKp ? kp : "—"}
                    unit="/ 9"
                    description="Latest available reading"
                    color="green"
                  />

                </section>

                {/* RECENT SOLAR FLARES */}

                <section className="panel events-panel">

                  <div className="panel-heading">

                    <div>

                      <span className="eyebrow">
                        RECENT SOLAR ACTIVITY
                      </span>

                      <h3>Latest Solar Flare Events</h3>

                    </div>

                    <button
                      type="button"
                      className="refresh-button"
                      onClick={() => setActivePage("solar")}
                    >
                      View All
                    </button>

                  </div>

                  {solarFlares.length > 0 ? (

                    <div className="event-list">

                      {solarFlares
                        .slice(0, 5)
                        .map((event, index) => (

                          <div
                            className="event-row"
                            key={event.flrID || index}
                          >

                            <div className="event-icon">
                              <Sun size={18} />
                            </div>

                            <div className="event-info">

                              <strong>
                                {event.classType || "Solar flare"}
                              </strong>

                              <span>
                                {event.beginTime
                                  ? new Date(
                                      event.beginTime
                                    ).toLocaleString()
                                  : "Time unavailable"}
                              </span>

                            </div>

                            <span className="event-badge">
                              {event.classType || "FLARE"}
                            </span>

                          </div>

                        ))}

                    </div>

                  ) : (

                    <div className="empty-state">
                      No solar flare events available.
                    </div>

                  )}

                </section>

                {/* CME OVERVIEW */}

                <section className="panel">

                  <div className="panel-heading">

                    <div>

                      <span className="eyebrow">
                        CME MONITORING
                      </span>

                      <h3>Coronal Mass Ejections</h3>

                    </div>

                    <Satellite size={20} />

                  </div>

                  <p className="panel-description">
                    {cmeEvents.length} CME events are available
                    in the current overview data.
                  </p>

                  <button
                    type="button"
                    className="refresh-button"
                    onClick={() => setActivePage("cme")}
                  >
                    Explore CME Events
                  </button>

                </section>

              </>
            )}

            {/* ================================= */}
            {/* SOLAR ACTIVITY PAGE */}
            {/* ================================= */}

            {activePage === "solar" && (
              <SolarActivity
                events={solarFlares}
              />
            )}

            {/* ================================= */}
            {/* CME EVENTS PAGE */}
            {/* ================================= */}

            {activePage === "cme" && (
              <CMEExplorer />
            )}

            {/* ================================= */}
            {/* GEOMAGNETIC DATA PAGE */}
            {/* ================================= */}

            {activePage === "geomagnetic" && (
              <>

                {/* GEOMAGNETIC METRICS */}

                <section className="metrics-grid">

                  <MetricCard
                    icon={<Radio />}
                    label="SOLAR WIND SPEED"
                    value={validWindSpeed ? windSpeed : "—"}
                    unit="km/s"
                    description="Latest available reading"
                    color="blue"
                  />

                  <MetricCard
                    icon={<Gauge />}
                    label="PLANETARY KP INDEX"
                    value={validKp ? kp : "—"}
                    unit="/ 9"
                    description="Latest available reading"
                    color="green"
                  />

                </section>

                {/* CHART AND RISK STATUS */}

                <section className="content-grid">

                  {/* KP HISTORY CHART */}

                  <div className="panel chart-panel">

                    <div className="panel-heading">

                      <div>

                        <span className="eyebrow">
                          NOAA SWPC DATA
                        </span>

                        <h3>Kp Index History</h3>

                      </div>

                      <Activity size={20} />

                    </div>

                    {chartData.length > 0 ? (

                      <div className="chart-container">

                        <ResponsiveContainer
                          width="100%"
                          height="100%"
                        >

                          <LineChart data={chartData}>

                            <CartesianGrid
                              stroke="#263249"
                              strokeDasharray="4 4"
                            />

                            <XAxis
                              dataKey="time"
                              stroke="#8290a8"
                              tick={{
                                fontSize: 11,
                              }}
                            />

                            <YAxis
                              domain={[0, 9]}
                              stroke="#8290a8"
                              tick={{
                                fontSize: 11,
                              }}
                            />

                            <Tooltip
                              contentStyle={{
                                background: "#111b2d",
                                border: "1px solid #334155",
                                borderRadius: 8,
                              }}
                            />

                            <Line
                              type="monotone"
                              dataKey="kp"
                              stroke="#38bdf8"
                              strokeWidth={3}
                              dot={{
                                fill: "#38bdf8",
                                r: 4,
                              }}
                              activeDot={{
                                r: 6,
                              }}
                            />

                          </LineChart>

                        </ResponsiveContainer>

                      </div>

                    ) : (

                      <div className="empty-state">
                        No Kp history is currently available.
                      </div>

                    )}

                  </div>

                  {/* GEOMAGNETIC STATUS */}

                  <div className="panel">

                    <div className="panel-heading">

                      <div>

                        <span className="eyebrow">
                          RISK ASSESSMENT
                        </span>

                        <h3>Geomagnetic Status</h3>

                      </div>

                      <Zap size={20} />

                    </div>

                    <div className="kp-display">

                      <div className="kp-number">
                        {validKp ? kp : "—"}
                      </div>

                      <span>
                        PLANETARY KP INDEX
                      </span>

                    </div>

                    <div
                      className="risk-result"
                      style={{
                        color: riskColor(),
                      }}
                    >
                      {risk}
                    </div>

                    <p className="panel-description">
                      This classification is based on the latest
                      available NOAA planetary Kp reading. It is
                      not a location-specific impact prediction.
                    </p>

                  </div>

                </section>

                {/* INDIA IMPACT MONITOR */}

                <section className="panel india-panel">

                  <div className="panel-heading">

                    <div>

                      <span className="eyebrow">
                        REGIONAL SPACE WEATHER MONITORING
                      </span>

                      <h3>India Impact Monitor</h3>

                    </div>

                    <Globe2 size={22} />

                  </div>

                  <div className="india-summary">

                    <div>

                      <span className="eyebrow">
                        MONITORING LEVEL
                      </span>

                      <h2>{indiaImpactLevel}</h2>

                      <p>
                        Based on the latest global planetary Kp reading.
                      </p>

                    </div>

                    <div className="india-kp">

                      <span>GLOBAL KP</span>

                      <strong>
                        {validKp ? kp : "—"}
                      </strong>

                    </div>

                  </div>

                  {/* INFRASTRUCTURE STATUS */}

                  <div className="impact-grid">

                    {impactSystems.map((system) => (

                      <div
                        className="impact-card"
                        key={system.name}
                      >

                        <div className="impact-card-top">

                          {system.icon}

                          <span
                            className={`impact-status ${system.status.toLowerCase()}`}
                          >
                            {system.status}
                          </span>

                        </div>

                        <h4>{system.name}</h4>

                        <p>{system.description}</p>

                      </div>

                    ))}

                  </div>

                  <p className="panel-description">
                    These are precautionary monitoring indicators,
                    not confirmed disruptions or India-specific
                    impact predictions. Actual impacts depend on
                    additional space-weather conditions and local
                    infrastructure.
                  </p>

                </section>

                {/* INDIA INTERACTIVE MAP */}

                <section className="panel india-map-panel">

                  <div className="panel-heading">

                    <div>

                      <span className="eyebrow">
                        GEOGRAPHIC SPACE WEATHER MONITORING
                      </span>

                      <h3>India Monitoring Network</h3>

                    </div>

                    <Globe2 size={22} />

                  </div>

                  <IndiaMap
                    kp={validKp ? kpNumber : null}
                  />

                </section>

              </>
            )}

            {/* ================================= */}
            {/* FOOTER */}
            {/* ================================= */}

            <footer>

              <span>
                ASTRONEX · SPACE WEATHER INTELLIGENCE
              </span>

              <span>
                Data sources: NASA DONKI · NOAA SWPC
              </span>

            </footer>

          </>
        )}

      </main>

    </div>
  );
}

// ==========================================
// REUSABLE METRIC CARD
// ==========================================

function MetricCard({
  icon,
  label,
  value,
  unit,
  description,
  color,
}) {
  return (

    <div className="metric-card">

      <div className={`metric-icon ${color}`}>
        {icon}
      </div>

      <span className="metric-label">
        {label}
      </span>

      <div className="metric-value">
        {value} <small>{unit}</small>
      </div>

      <span className="metric-description">
        {description}
      </span>

    </div>

  );
}

export default App;

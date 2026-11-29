
import { useEffect, useState } from "react";
import {
  Brain,
  RefreshCw,
  AlertTriangle,
  ShieldCheck,
  Activity,
  Clock,
  ExternalLink,
  Zap,
} from "lucide-react";

import { getCMEImpactPredictions } from "../services/api";

function formatDate(value) {
  if (!value) return "Not available";

  const date = new Date(value);

  if (Number.isNaN(date.getTime())) {
    return "Not available";
  }

  return date.toLocaleString("en-IN", {
    dateStyle: "medium",
    timeStyle: "short",
    timeZone: "Asia/Kolkata",
  });
}

function getRiskClass(level) {
  switch (level) {
    case "HIGH":
      return "prediction-risk-high";
    case "MODERATE":
      return "prediction-risk-moderate";
    case "LOW":
      return "prediction-risk-low";
    default:
      return "prediction-risk-unknown";
  }
}

function Prediction() {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  async function loadPredictions() {
    try {
      setLoading(true);
      setError("");

      const result = await getCMEImpactPredictions();

      if (!result.success) {
        throw new Error("Prediction service returned an unsuccessful response.");
      }

      setData(result);
    } catch (err) {
      setError(err.message || "Unable to load CME predictions.");
    } finally {
      setLoading(false);
    }
  }

 useEffect(() => {
  let cancelled = false;

  async function fetchPredictions() {
    try {
      setError("");

      const result = await getCMEImpactPredictions();

      if (!result.success) {
        throw new Error(
          "Prediction service returned an unsuccessful response."
        );
      }

      if (!cancelled) {
        setData(result);
      }
    } catch (err) {
      if (!cancelled) {
        setError(
          err.message || "Unable to load CME predictions."
        );
      }
    } finally {
      if (!cancelled) {
        setLoading(false);
      }
    }
  }

  fetchPredictions();

  return () => {
    cancelled = true;
  };
}, []);

  if (loading && !data) {
    return (
      <div className="prediction-loading">
        <RefreshCw className="spin" size={30} />
        <p>Analyzing CME events...</p>
      </div>
    );
  }

  if (error && !data) {
    return (
      <section className="panel prediction-error">
        <AlertTriangle size={30} />
        <h3>Prediction service unavailable</h3>
        <p>{error}</p>
        <button onClick={loadPredictions}>
          <RefreshCw size={16} />
          Retry
        </button>
      </section>
    );
  }

  const predictions = data?.predictions || [];

  const lowRiskEvents = Math.max(
    0,
    (data?.total_events_analyzed || 0) -
      (data?.high_risk_events || 0) -
      (data?.moderate_risk_events || 0)
  );

  return (
    <section className="prediction-page">

      <div className="prediction-hero panel">
        <div className="prediction-hero-content">
          <span className="eyebrow">
            ASTRONEX INTELLIGENCE SYSTEM
          </span>

          <h2>
            <Brain size={27} />
            CME Earth Impact Prediction
          </h2>

          <p>
            Analyze NASA CME observations and ENLIL model
            indicators to assess potential Earth-impact risk.
          </p>

          <span className="prediction-model-tag">
            <Activity size={14} />
            {data?.model || "ASTRONEX Prediction Engine"}
          </span>
        </div>

        <button
          className="refresh-button"
          onClick={loadPredictions}
          disabled={loading}
        >
          <RefreshCw size={16} className={loading ? "spin" : ""} />
          {loading ? "Refreshing..." : "Refresh Predictions"}
        </button>
      </div>

      {error && (
        <div className="prediction-inline-error">
          <AlertTriangle size={16} />
          {error}
        </div>
      )}

      <div className="prediction-stat-grid">

        <div className="prediction-stat-card">
          <Activity size={22} />
          <span>Total CME Events</span>
          <strong>{data?.total_events_analyzed ?? 0}</strong>
          <small>Events analyzed</small>
        </div>

        <div className="prediction-stat-card risk-high">
          <AlertTriangle size={22} />
          <span>High Risk</span>
          <strong>{data?.high_risk_events ?? 0}</strong>
          <small>Potential Earth impact</small>
        </div>

        <div className="prediction-stat-card risk-moderate">
          <Zap size={22} />
          <span>Moderate Risk</span>
          <strong>{data?.moderate_risk_events ?? 0}</strong>
          <small>Requires monitoring</small>
        </div>

        <div className="prediction-stat-card risk-low">
          <ShieldCheck size={22} />
          <span>Low Risk</span>
          <strong>{lowRiskEvents}</strong>
          <small>Lower screening score</small>
        </div>

      </div>

      <section className="panel prediction-events-panel">
        <div className="panel-heading">
          <div>
            <span className="eyebrow">NASA DONKI + ENLIL</span>
            <h3>CME Risk Assessment</h3>
          </div>
          <Brain size={23} />
        </div>

        {predictions.length === 0 ? (
          <div className="empty-state">
            No CME prediction records are currently available.
          </div>
        ) : (
          <div className="prediction-event-list">

            {predictions.map((event, index) => (
              <article
                className="prediction-event-card"
                key={event.activity_id || index}
              >
                <div className="prediction-event-top">

                  <div className="prediction-event-icon">
                    <Zap size={21} />
                  </div>

                  <div className="prediction-event-info">
                    <h4>
                      CME Event {index + 1}
                    </h4>

                    <span>
                      {event.activity_id || "Unknown event ID"}
                    </span>
                  </div>

                  <span
                    className={`prediction-risk-badge ${getRiskClass(event.risk_level)}`}
                  >
                    {event.risk_level || "UNKNOWN"}
                  </span>

                </div>

                <div className="prediction-detail-grid">

                  <div>
                    <span>CME Speed</span>
                    <strong>
                      {event.speed_km_s != null
                        ? `${event.speed_km_s} km/s`
                        : "Unavailable"}
                    </strong>
                  </div>

                  <div>
                    <span>Risk Score</span>
                    <strong>
                      {event.risk_score != null
                        ? `${event.risk_score}/100`
                        : "Unavailable"}
                    </strong>
                  </div>

                  <div>
                    <span>Start Time</span>
                    <strong>
                      {formatDate(event.start_time)}
                    </strong>
                  </div>

                  <div>
                    <span>Estimated Arrival</span>
                    <strong>
                      {formatDate(event.estimated_arrival_time)}
                    </strong>
                  </div>

                  <div>
                    <span>Estimated Kp (90°)</span>
                    <strong>
                      {event.estimated_kp_90 ?? "Unavailable"}
                    </strong>
                  </div>

                  <div>
                    <span>NASA Minor Impact Flag</span>
                    <strong>
                      {event.nasa_minor_earth_impact_flag
                        ? "Yes"
                        : "No"}
                    </strong>
                  </div>

                </div>

                <div className="prediction-explanation">
                  <AlertTriangle size={16} />
                  <p>
                    {event.prediction || "No prediction explanation available."}
                  </p>
                </div>

                {event.nasa_event_link && (
                  <a
                    href={event.nasa_event_link}
                    target="_blank"
                    rel="noreferrer"
                    className="prediction-nasa-link"
                  >
                    View NASA Event
                    <ExternalLink size={14} />
                  </a>
                )}

              </article>
            ))}

          </div>
        )}

        <p className="prediction-footer">
          Data source: NASA DONKI and available ENLIL model outputs.
          Risk scores are heuristic screening indicators, not calibrated
          probabilities. Missing arrival estimates do not establish that
          a CME will miss Earth.
        </p>

      </section>

      <div className="prediction-method-note">
        <Clock size={17} />
        <span>
          All displayed dates and times are converted to Indian
          Standard Time (IST).
        </span>
      </div>

    </section>
  );
}

export default Prediction;

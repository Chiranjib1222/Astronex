
import { useEffect, useState } from "react";

import {
  Activity,
  AlertTriangle,
  Brain,
  Clock,
  ExternalLink,
  RefreshCw,
  ShieldCheck,
  Satellite,
  Zap,
} from "lucide-react";

import { getCMEImpactPredictionsV2 } from "../services/api";

import "./V2Prediction.css";

// ==========================================
// HELPER FUNCTIONS
// ==========================================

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

function formatPercent(value) {
  if (value === null || value === undefined) {
    return "N/A";
  }

  const number = Number(value);

  if (!Number.isFinite(number)) {
    return "N/A";
  }

  return `${(number * 100).toFixed(2)}%`;
}

function getRiskClass(level) {
  switch (level) {
    case "HIGH":
      return "v2-risk-high";

    case "MODERATE":
      return "v2-risk-moderate";

    case "LOW":
      return "v2-risk-low";

    default:
      return "v2-risk-unknown";
  }
}

function BooleanStatus({ value }) {
  if (value === true) {
    return <span className="v2-status yes">Yes</span>;
  }

  if (value === false) {
    return <span className="v2-status no">No</span>;
  }

  return <span className="v2-status unknown">Unknown</span>;
}

// ==========================================
// MAIN COMPONENT
// ==========================================

function V2Prediction() {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState("");
  const [filter, setFilter] = useState("ALL");

  // ========================================
  // MANUAL DATA REFRESH
  // ========================================

  async function loadPredictions(isRefresh = false) {
    try {
      if (isRefresh) {
        setRefreshing(true);
      } else {
        setLoading(true);
      }

      setError("");

      const result = await getCMEImpactPredictionsV2();

      if (!result?.success) {
        throw new Error(
          "V2 prediction service returned an unsuccessful response."
        );
      }

      setData(result);
    } catch (err) {
      setError(
        err.message ||
          "Unable to load experimental V2 predictions."
      );
    } finally {
      setLoading(false);
      setRefreshing(false);
    }
  }

  // ========================================
  // INITIAL LOAD + AUTOMATIC REFRESH
  // ========================================

  useEffect(() => {
    let cancelled = false;

    async function fetchPredictions() {
      try {
        const result = await getCMEImpactPredictionsV2();

        if (!result?.success) {
          throw new Error(
            "V2 prediction service returned an unsuccessful response."
          );
        }

        if (!cancelled) {
          setData(result);
          setError("");
        }
      } catch (err) {
        if (!cancelled) {
          setError(
            err.message ||
              "Unable to load experimental V2 predictions."
          );
        }
      } finally {
        if (!cancelled) {
          setLoading(false);
        }
      }
    }

    fetchPredictions();

    const interval = setInterval(() => {
      fetchPredictions();
    }, 300000);

    return () => {
      cancelled = true;
      clearInterval(interval);
    };
  }, []);

  // ========================================
  // DATA PREPARATION
  // ========================================

  const predictions = data?.predictions || [];

  const filteredPredictions =
    filter === "ALL"
      ? predictions
      : predictions.filter(
          (event) => event.risk_level === filter
        );

  const validation = data?.validation || {};
  const holdout = data?.final_holdout || {};
  const distribution =
    data?.training_class_distribution || {};

  // ========================================
  // LOADING SCREEN
  // ========================================

  if (loading && !data) {
    return (
      <div className="v2-loading panel">
        <RefreshCw size={30} className="spin" />

        <h3>Loading ASTRONEX V2...</h3>

        <p>
          Retrieving experimental CME predictions.
        </p>
      </div>
    );
  }

  // ========================================
  // ERROR SCREEN
  // ========================================

  if (error && !data) {
    return (
      <section className="panel v2-error">
        <AlertTriangle size={30} />

        <h3>
          Experimental prediction service unavailable
        </h3>

        <p>{error}</p>

        <button
          className="refresh-button"
          onClick={() => loadPredictions()}
          disabled={loading}
        >
          <RefreshCw size={16} />
          Retry
        </button>
      </section>
    );
  }

  // ========================================
  // DASHBOARD
  // ========================================

  return (
    <section className="v2-page">

      {/* EXPERIMENTAL WARNING */}

      <div className="v2-warning">
        <AlertTriangle size={22} />

        <div>
          <strong>
            EXPERIMENTAL RESEARCH MODEL — NOT OPERATIONAL
          </strong>

          <p>
            This model is for research and evaluation only.
            It is not approved for operational space-weather
            warnings.
          </p>
        </div>
      </div>

      {/* HERO */}

      <section className="panel v2-hero">

        <div>
          <span className="eyebrow">
            ASTRONEX MACHINE LEARNING LAB
          </span>

          <h2>
            <Brain size={28} />
            CME Earth Impact Prediction V2
          </h2>

          <p>
            Experimental Random Forest classification using
            CME observations and information available within
            a fixed 24-hour prediction cutoff.
          </p>

          <div className="v2-model-details">

            <span>
              <Activity size={14} />
              {data?.model || "ASTRONEX V2"}
            </span>

            <span className="v2-deployment-status">
              {data?.deployment_status || "EXPERIMENTAL"}
            </span>

          </div>
        </div>

        <button
          className="refresh-button"
          onClick={() => loadPredictions(true)}
          disabled={refreshing}
        >
          <RefreshCw
            size={16}
            className={refreshing ? "spin" : ""}
          />

          {refreshing ? "Refreshing..." : "Refresh V2"}
        </button>

      </section>

      {/* INLINE ERROR */}

      {error && (
        <div className="v2-inline-error">
          <AlertTriangle size={16} />
          {error}
        </div>
      )}

      {/* PREDICTION SUMMARY */}

      <div className="v2-section-title">
        <div>
          <span className="eyebrow">
            LIVE EXPERIMENTAL OUTPUT
          </span>

          <h3>Prediction Summary</h3>
        </div>
      </div>

      <div className="v2-stat-grid">

        <div className="v2-stat-card">
          <Activity />

          <span>Analyzed Events</span>

          <strong>
            {data?.total_events_analyzed ?? 0}
          </strong>

          <small>V2 predictions generated</small>
        </div>

        <div className="v2-stat-card high">
          <AlertTriangle />

          <span>HIGH Classification</span>

          <strong>
            {data?.high_risk_events ?? 0}
          </strong>

          <small>Experimental class output</small>
        </div>

        <div className="v2-stat-card moderate">
          <Zap />

          <span>MODERATE Classification</span>

          <strong>
            {data?.moderate_risk_events ?? 0}
          </strong>

          <small>Experimental class output</small>
        </div>

        <div className="v2-stat-card low">
          <ShieldCheck />

          <span>LOW Classification</span>

          <strong>
            {data?.low_risk_events ?? 0}
          </strong>

          <small>Experimental class output</small>
        </div>

      </div>

      {/* MODEL DATASET */}

      <section className="panel v2-dataset-panel">

        <div className="panel-heading">

          <div>
            <span className="eyebrow">
              TRAINING INFORMATION
            </span>

            <h3>Model Dataset</h3>
          </div>

          <Brain size={22} />

        </div>

        <div className="v2-dataset-grid">

          <div>
            <span>Total eligible records</span>

            <strong>
              {data?.dataset_records ?? "—"}
            </strong>
          </div>

          <div>
            <span>Development records</span>

            <strong>
              {data?.development_records ?? "—"}
            </strong>
          </div>

          <div>
            <span>Final holdout records</span>

            <strong>
              {data?.final_holdout_records ?? "—"}
            </strong>
          </div>

          <div>
            <span>Skipped events</span>

            <strong>
              {data?.skipped_events ?? "—"}
            </strong>
          </div>

        </div>

        <div className="v2-distribution">

          <h4>Training class distribution</h4>

          <div className="v2-distribution-items">

            {["LOW", "MODERATE", "HIGH"].map((level) => (
              <div key={level}>

                <span className={getRiskClass(level)}>
                  {level}
                </span>

                <strong>
                  {distribution[level] ?? 0}
                </strong>

              </div>
            ))}

          </div>
        </div>

        <p className="v2-muted">
          Trained at: {formatDate(data?.trained_at)}
        </p>

        <p className="v2-muted">
          Prediction cutoff rule:{" "}
          {data?.prediction_cutoff_rule || "Not available"}
        </p>

      </section>

      {/* MODEL VALIDATION */}

      <div className="v2-section-title">
        <div>
          <span className="eyebrow">
            MODEL PERFORMANCE
          </span>

          <h3>Validation & Holdout Results</h3>
        </div>
      </div>

      <section className="v2-validation-grid">

        <div className="panel">

          <h4>Chronological Validation</h4>

          <div className="v2-score-row">
            <span>Mean Accuracy</span>

            <strong>
              {formatPercent(validation.mean_accuracy)}
            </strong>
          </div>

          <div className="v2-score-row">
            <span>Balanced Accuracy</span>

            <strong>
              {formatPercent(
                validation.mean_balanced_accuracy
              )}
            </strong>
          </div>

          <div className="v2-score-row">
            <span>Macro F1</span>

            <strong>
              {formatPercent(validation.mean_macro_f1)}
            </strong>
          </div>

        </div>

        <div className="panel">

          <h4>Final Chronological Holdout</h4>

          <div className="v2-score-row">
            <span>Accuracy</span>

            <strong>
              {formatPercent(holdout.accuracy)}
            </strong>
          </div>

          <div className="v2-score-row">
            <span>Balanced Accuracy</span>

            <strong>
              {formatPercent(holdout.balanced_accuracy)}
            </strong>
          </div>

          <div className="v2-score-row">
            <span>Macro F1</span>

            <strong>
              {formatPercent(holdout.macro_f1)}
            </strong>
          </div>

          <div className="v2-score-row">
            <span>HIGH test support</span>

            <strong>
              {holdout.high_risk_test_support ?? "—"}
            </strong>
          </div>

        </div>

      </section>

      <div className="v2-validation-warning">

        <AlertTriangle size={18} />

        <p>
          The final holdout contains no HIGH-risk examples.
          Therefore, reliable HIGH-risk detection performance
          cannot be established from this evaluation.
        </p>

      </div>

      {/* PREDICTION LIST */}

      <section className="panel v2-events-panel">

        <div className="panel-heading">

          <div>
            <span className="eyebrow">
              NASA DONKI + ENLIL
            </span>

            <h3>Experimental CME Predictions</h3>
          </div>

          <Satellite size={22} />

        </div>

        {/* FILTERS */}

        <div className="v2-filter-bar">

          {["ALL", "HIGH", "MODERATE", "LOW"].map((level) => (
            <button
              key={level}
              className={filter === level ? "active" : ""}
              onClick={() => setFilter(level)}
            >
              {level}
            </button>
          ))}

        </div>

        <p className="v2-result-count">
          Showing {filteredPredictions.length} of{" "}
          {predictions.length} events
        </p>

        {/* EMPTY STATE */}

        {filteredPredictions.length === 0 ? (

          <div className="empty-state">
            No predictions found for this filter.
          </div>

        ) : (

          <div className="v2-event-list">

            {filteredPredictions.map((event, index) => {

              const audit = event.timestamp_audit || {};
              const scores = event.class_scores || {};

              return (
                <article
                  className="v2-event-card"
                  key={event.activity_id || index}
                >

                  {/* EVENT HEADER */}

                  <div className="v2-event-header">

                    <div className="v2-event-heading">

                      <div className="v2-event-icon">
                        <Zap size={20} />
                      </div>

                      <div>
                        <h4>
                          CME Event {index + 1}
                        </h4>

                        <span>
                          {event.activity_id}
                        </span>
                      </div>

                    </div>

                    <span
                      className={`v2-risk-badge ${getRiskClass(
                        event.risk_level
                      )}`}
                    >
                      {event.risk_level || "UNKNOWN"}
                    </span>

                  </div>

                  {/* EVENT DETAILS */}

                  <div className="v2-event-details">

                    <div>
                      <span>CME Speed</span>

                      <strong>
                        {event.speed_km_s != null
                          ? `${event.speed_km_s} km/s`
                          : "Unavailable"}
                      </strong>
                    </div>

                    <div>
                      <span>Start Time (IST)</span>

                      <strong>
                        {formatDate(event.start_time)}
                      </strong>
                    </div>

                    <div>
                      <span>Prediction Cutoff (IST)</span>

                      <strong>
                        {formatDate(event.prediction_cutoff)}
                      </strong>
                    </div>

                    <div>
                      <span>Model Class Score</span>

                      <strong>
                        {event.risk_score != null
                          ? `${Number(event.risk_score).toFixed(2)}/100`
                          : "Unavailable"}
                      </strong>
                    </div>

                  </div>

                  {/* CLASS SCORES */}

                  <div className="v2-class-scores">

                    <h5>Uncalibrated class scores</h5>

                    {["HIGH", "MODERATE", "LOW"].map((level) => {

                      const score = Number(scores[level] ?? 0);

                      const safeScore = Number.isFinite(score)
                        ? Math.max(0, Math.min(100, score * 100))
                        : 0;

                      return (
                        <div
                          className="v2-class-score"
                          key={level}
                        >

                          <span>{level}</span>

                          <div className="v2-score-track">

                            <div
                              className={`v2-score-fill ${getRiskClass(level)}`}
                              style={{
                                width: `${safeScore}%`,
                              }}
                            />

                          </div>

                          <strong>
                            {scores[level] != null
                              ? formatPercent(scores[level])
                              : "N/A"}
                          </strong>

                        </div>
                      );
                    })}

                    <small>
                      {event.score_note ||
                        "These are uncalibrated model scores, not real-world storm probabilities."}
                    </small>

                  </div>

                  {/* NASA / ENLIL FLAGS */}

                  <div className="v2-flags">

                    <h5>NASA / ENLIL indicators</h5>

                    <div>
                      <span>NASA Earth impact flag</span>

                      <BooleanStatus
                        value={event.nasa_earth_impact_flag}
                      />
                    </div>

                    <div>
                      <span>NASA glancing blow flag</span>

                      <BooleanStatus
                        value={event.nasa_glancing_blow_flag}
                      />
                    </div>

                    <div>
                      <span>NASA minor impact flag</span>

                      <BooleanStatus
                        value={event.nasa_minor_impact_flag}
                      />
                    </div>

                    <div>
                      <span>ENLIL available</span>

                      <BooleanStatus
                        value={event.enlil_available}
                      />
                    </div>

                    <div>
                      <span>ENLIL impact status known</span>

                      <BooleanStatus
                        value={event.enlil_impact_status_known}
                      />
                    </div>

                    <div>
                      <span>ENLIL Kp forecast available</span>

                      <BooleanStatus
                        value={event.enlil_kp_forecast_available}
                      />
                    </div>

                  </div>

                  {/* Kp FORECAST */}

                  <div className="v2-forecast-grid">

                    <div>
                      <span>Forecast Kp (90°)</span>

                      <strong>
                        {event.estimated_kp_90 ?? "Unavailable"}
                      </strong>
                    </div>

                    <div>
                      <span>Forecast Kp (135°)</span>

                      <strong>
                        {event.estimated_kp_135 ?? "Unavailable"}
                      </strong>
                    </div>

                    <div>
                      <span>Forecast Kp (180°)</span>

                      <strong>
                        {event.estimated_kp_180 ?? "Unavailable"}
                      </strong>
                    </div>

                  </div>

                  {/* TIMESTAMP AUDIT */}

                  <details className="v2-audit">

                    <summary>
                      <Clock size={15} />
                      View 24-hour timestamp audit
                    </summary>

                    <div className="v2-audit-content">

                      <p>
                        <span>NASA analysis available</span>

                        <BooleanStatus
                          value={audit.analysis_available}
                        />
                      </p>

                      <p>
                        <span>Analysis submission</span>

                        <strong>
                          {formatDate(
                            audit.analysis_submission_time
                          )}
                        </strong>
                      </p>

                      <p>
                        <span>ENLIL submission</span>

                        <strong>
                          {formatDate(
                            audit.enlil_analysis_submission_time
                          )}
                        </strong>
                      </p>

                      <p>
                        <span>ENLIL completion</span>

                        <strong>
                          {formatDate(
                            audit.enlil_model_completion_time
                          )}
                        </strong>
                      </p>

                      <p>
                        <span>Audit Earth impact indicator</span>

                        <BooleanStatus
                          value={audit.earth_impact_indicated}
                        />
                      </p>

                      <p>
                        <span>Audit glancing blow indicator</span>

                        <BooleanStatus
                          value={audit.earth_glancing_blow_indicated}
                        />
                      </p>

                      <p>
                        <span>Audit minor impact indicator</span>

                        <BooleanStatus
                          value={audit.earth_minor_impact_indicated}
                        />
                      </p>

                      <p>
                        <span>Audit ENLIL impact status known</span>

                        <BooleanStatus
                          value={audit.enlil_impact_status_known}
                        />
                      </p>

                      {audit.enlil_link && (
                        <a
                          href={audit.enlil_link}
                          target="_blank"
                          rel="noreferrer"
                        >
                          Open ENLIL analysis{" "}
                          <ExternalLink size={13} />
                        </a>
                      )}

                    </div>

                  </details>

                  {/* NASA LINK */}

                  {event.nasa_event_link && (
                    <a
                      className="v2-nasa-link"
                      href={event.nasa_event_link}
                      target="_blank"
                      rel="noreferrer"
                    >
                      View NASA CME Event
                      <ExternalLink size={14} />
                    </a>
                  )}

                </article>
              );
            })}

          </div>
        )}

      </section>

      {/* SCIENTIFIC LIMITATIONS */}

      <section className="panel v2-limitations">

        <div className="panel-heading">

          <div>
            <span className="eyebrow">
              SCIENTIFIC TRANSPARENCY
            </span>

            <h3>Model Limitations</h3>
          </div>

          <AlertTriangle size={22} />

        </div>

        <ul>
          {(data?.limitations || []).map((item, index) => (
            <li key={index}>
              {item}
            </li>
          ))}
        </ul>

        {data?.scientific_note && (
          <p className="v2-scientific-note">
            {data.scientific_note}
          </p>
        )}

      </section>

      {/* FOOTER */}

      <div className="v2-method-note">
        <Clock size={16} />

        All displayed timestamps are converted to Indian
        Standard Time (IST).
      </div>

    </section>
  );
}

export default V2Prediction;

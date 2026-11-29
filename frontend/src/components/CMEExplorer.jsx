
import { useEffect, useMemo, useState } from "react";
import {
  Activity,
  Search,
  RefreshCw,
  ExternalLink,
  Clock,
  Gauge,
  ChevronDown,
  ChevronUp,
  Satellite,
  AlertTriangle,
} from "lucide-react";

const API_URL = "http://127.0.0.1:8000/api/cme";

function formatDate(value) {
  if (!value) return "Not available";

  const date = new Date(value);

  if (Number.isNaN(date.getTime())) return "Not available";

  return date.toLocaleString("en-IN", {
    dateStyle: "medium",
    timeStyle: "short",
    timeZone: "Asia/Kolkata",
  });
}

function getAnalysis(event) {
  const analyses = event.cmeAnalyses || [];

  return (
    analyses.find((item) => item.isMostAccurate === true) ||
    analyses[0] ||
    null
  );
}

function getModelPredictions(event) {
  const analysis = getAnalysis(event);
  return analysis?.enlilList || [];
}

function getArrivalTime(event) {
  for (const model of getModelPredictions(event)) {
    if (model.estimatedShockArrivalTime) {
      return model.estimatedShockArrivalTime;
    }
  }

  return null;
}

function getImpactStatus(event) {
  const models = getModelPredictions(event);

  if (models.some((model) => model.isEarthGB === true)) {
    return "Earth glancing blow";
  }

  if (models.some((model) => model.isEarthMinorImpact === true)) {
    return "Possible minor Earth impact";
  }

  if (models.length > 0) {
    return "No Earth impact indicated by available model";
  }

  return "No model prediction available";
}

function CMEExplorer() {
  const [events, setEvents] = useState([]);
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState("");
  const [search, setSearch] = useState("");
  const [expandedEvent, setExpandedEvent] = useState(null);
  const [filter, setFilter] = useState("all");

  async function loadEvents(isRefresh = false) {
    try {
      if (isRefresh) {
        setRefreshing(true);
      } else {
        setLoading(true);
      }

      setError("");

      const response = await fetch(API_URL);

      if (!response.ok) {
        throw new Error(`CME API returned status ${response.status}`);
      }

      const data = await response.json();

      if (data.success === false) {
        throw new Error("NASA CME data could not be loaded.");
      }

      const eventList = Array.isArray(data)
        ? data
        : data.events || [];

      setEvents(eventList);
    } catch (err) {
      setError(err.message || "Unable to load CME events.");
    } finally {
      setLoading(false);
      setRefreshing(false);
    }
  }

  useEffect(() => {
    let active = true;

    async function fetchInitialEvents() {
      try {
        const response = await fetch(API_URL);

        if (!response.ok) {
          throw new Error(`CME API returned status ${response.status}`);
        }

        const data = await response.json();

        if (data.success === false) {
          throw new Error("NASA CME data could not be loaded.");
        }

        const eventList = Array.isArray(data)
          ? data
          : data.events || [];

        if (active) {
          setEvents(eventList);
          setError("");
        }
      } catch (err) {
        if (active) {
          setError(err.message || "Unable to load CME events.");
        }
      } finally {
        if (active) {
          setLoading(false);
        }
      }
    }

    fetchInitialEvents();

    return () => {
      active = false;
    };
  }, []);

  const filteredEvents = useMemo(() => {
    const query = search.trim().toLowerCase();

    return events.filter((event) => {
      const analysis = getAnalysis(event);
      const arrival = getArrivalTime(event);

      const searchableText = [
        event.activityID,
        event.sourceLocation,
        event.note,
        analysis?.type,
        analysis?.speed,
        event.activeRegionNum,
      ]
        .filter(Boolean)
        .join(" ")
        .toLowerCase();

      const matchesSearch = !query || searchableText.includes(query);

      const matchesFilter =
        filter === "all" ||
        (filter === "arrival" && Boolean(arrival)) ||
        (filter === "fast" && Number(analysis?.speed) >= 500);

      return matchesSearch && matchesFilter;
    });
  }, [events, search, filter]);

  const analyzedCount = events.filter((event) => getAnalysis(event)).length;

  const fastestSpeed = events.reduce((maximum, event) => {
    const speed = Number(getAnalysis(event)?.speed);
    return Number.isFinite(speed) ? Math.max(maximum, speed) : maximum;
  }, 0);

  if (loading) {
    return (
      <section className="panel cme-explorer">
        <div className="cme-loading">
          <RefreshCw className="spin" size={22} />
          Loading NASA CME events...
        </div>
      </section>
    );
  }

  return (
    <section className="panel cme-explorer">
      <div className="panel-heading">
        <div>
          <span className="eyebrow">NASA DONKI DATA</span>
          <h3>CME Events Explorer</h3>
        </div>

        <button
          className="cme-refresh-button"
          onClick={() => loadEvents(true)}
          disabled={refreshing}
        >
          <RefreshCw
            size={15}
            className={refreshing ? "spin" : ""}
          />
          {refreshing ? "Refreshing..." : "Refresh"}
        </button>
      </div>

      {error && (
        <div className="cme-error">
          <AlertTriangle size={18} />
          <span>{error}</span>
          <button onClick={() => loadEvents(true)}>Retry</button>
        </div>
      )}

      <div className="cme-stat-grid">
        <div className="cme-stat">
          <Activity size={19} />
          <span>Total CME Events</span>
          <strong>{events.length}</strong>
        </div>

        <div className="cme-stat">
          <Satellite size={19} />
          <span>Analyzed Events</span>
          <strong>{analyzedCount}</strong>
        </div>

        <div className="cme-stat">
          <Gauge size={19} />
          <span>Fastest Recorded Speed</span>
          <strong>{fastestSpeed ? `${fastestSpeed} km/s` : "—"}</strong>
        </div>
      </div>

      <div className="cme-toolbar">
        <div className="cme-search">
          <Search size={17} />
          <input
            type="text"
            placeholder="Search event, source, speed..."
            value={search}
            onChange={(event) => setSearch(event.target.value)}
          />
        </div>

        <select
          value={filter}
          onChange={(event) => setFilter(event.target.value)}
          aria-label="Filter CME events"
        >
          <option value="all">All events</option>
          <option value="arrival">Has estimated arrival</option>
          <option value="fast">Speed 500 km/s or higher</option>
        </select>
      </div>

      <div className="cme-results-heading">
        <span>EVENT RECORDS</span>
        <span>{filteredEvents.length} results</span>
      </div>

      {filteredEvents.length === 0 ? (
        <div className="empty-state">
          No CME events match your search or filter.
        </div>
      ) : (
        <div className="cme-event-list">
          {filteredEvents.map((event, index) => {
            const analysis = getAnalysis(event);
            const arrival = getArrivalTime(event);
            const impactStatus = getImpactStatus(event);
            const isExpanded = expandedEvent === event.activityID;

            return (
              <article
                className="cme-event-card"
                key={event.activityID || index}
              >
                <div className="cme-event-main">
                  <div className="cme-event-icon">
                    <Satellite size={20} />
                  </div>

                  <div className="cme-event-content">
                    <div className="cme-event-title-row">
                      <h4>{event.activityID || "CME event"}</h4>
                      <span className="cme-event-type">
                        {analysis?.type || "Unclassified"}
                      </span>
                    </div>

                    <p className="cme-event-date">
                      <Clock size={14} />
                      {formatDate(event.startTime)}
                    </p>

                    <div className="cme-event-metrics">
                      <div>
                        <span>SPEED</span>
                        <strong>
                          {analysis?.speed != null
                            ? `${analysis.speed} km/s`
                            : "Unavailable"}
                        </strong>
                      </div>

                      <div>
                        <span>SOURCE</span>
                        <strong>{event.sourceLocation || "Unknown"}</strong>
                      </div>

                      <div>
                        <span>EARTH ARRIVAL</span>
                        <strong>
                          {arrival ? formatDate(arrival) : "Not available"}
                        </strong>
                      </div>
                    </div>

                    <p className="cme-impact-status">{impactStatus}</p>
                  </div>

                  <button
                    className="cme-expand-button"
                    onClick={() =>
                      setExpandedEvent(isExpanded ? null : event.activityID)
                    }
                    aria-label={
                      isExpanded ? "Collapse event details" : "Expand event details"
                    }
                  >
                    {isExpanded ? (
                      <ChevronUp size={20} />
                    ) : (
                      <ChevronDown size={20} />
                    )}
                  </button>
                </div>

                {isExpanded && (
                  <div className="cme-event-details">
                    <h5>NASA Event Analysis</h5>

                    <p>
                      {event.note || "No event note provided by NASA."}
                    </p>

                    <div className="cme-detail-grid">
                      <div>
                        <span>Active Region</span>
                        <strong>{event.activeRegionNum ?? "Unavailable"}</strong>
                      </div>

                      <div>
                        <span>Measurement Method</span>
                        <strong>
                          {analysis?.measurementTechnique || "Unavailable"}
                        </strong>
                      </div>

                      <div>
                        <span>Analysis Time</span>
                        <strong>{formatDate(analysis?.time21_5)}</strong>
                      </div>

                      <div>
                        <span>Estimated Arrival</span>
                        <strong>
                          {arrival ? formatDate(arrival) : "No estimate"}
                        </strong>
                      </div>
                    </div>

                    <p className="cme-impact-status">
                      Model assessment: {impactStatus}
                    </p>

                    <div className="cme-links">
                      {event.link && (
                        <a href={event.link} target="_blank" rel="noreferrer">
                          NASA CME Record <ExternalLink size={13} />
                        </a>
                      )}

                      {analysis?.link && (
                        <a href={analysis.link} target="_blank" rel="noreferrer">
                          CME Analysis <ExternalLink size={13} />
                        </a>
                      )}

                      {getModelPredictions(event).map((model, modelIndex) => (
                        model.link ? (
                          <a
                            href={model.link}
                            target="_blank"
                            rel="noreferrer"
                            key={model.link || modelIndex}
                          >
                            WSA-ENLIL Model <ExternalLink size={13} />
                          </a>
                        ) : null
                      ))}
                    </div>

                    <p className="cme-disclaimer">
                      Arrival and impact information is shown only when supplied
                      by the available NASA model record. A missing estimate
                      does not mean that an impact is impossible.
                    </p>
                  </div>
                )}
              </article>
            );
          })}
        </div>
      )}

      <p className="cme-footer-note">
        Data: NASA Community Coordinated Modeling Center DONKI.
        Event speeds are analysis measurements, not direct predictions of
        Earth impact severity.
      </p>
    </section>
  );
}

export default CMEExplorer;

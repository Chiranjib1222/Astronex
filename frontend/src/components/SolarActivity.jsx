
import { useMemo, useState } from "react";
import {
  Sun,
  Search,
  ExternalLink,
  ChevronDown,
  ChevronUp,
  Activity,
  Zap,
} from "lucide-react";

function getFlareClass(classType) {
  const match = String(classType || "").trim().toUpperCase().match(/^([ABCMX])/);
  return match ? match[1] : "UNKNOWN";
}

function getClassColor(flareClass) {
  const colors = {
    A: "flare-a",
    B: "flare-b",
    C: "flare-c",
    M: "flare-m",
    X: "flare-x",
  };

  return colors[flareClass] || "flare-unknown";
}

function formatDate(value) {
  if (!value) return "Unavailable";

  const date = new Date(value);

  if (Number.isNaN(date.getTime())) return "Unavailable";

  return date.toLocaleString("en-IN", {
    dateStyle: "medium",
    timeStyle: "short",
    timeZone: "Asia/Kolkata",
  });
}

function SolarActivity({ events = [] }) {
  const [search, setSearch] = useState("");
  const [filter, setFilter] = useState("ALL");
  const [expandedEvent, setExpandedEvent] = useState(null);

  const flareCounts = useMemo(() => {
    const counts = {
      total: events.length,
      A: 0,
      B: 0,
      C: 0,
      M: 0,
      X: 0,
      unknown: 0,
    };

    events.forEach((event) => {
      const flareClass = getFlareClass(event.classType);

      if (counts[flareClass] !== undefined) {
        counts[flareClass] += 1;
      } else {
        counts.unknown += 1;
      }
    });

    return counts;
  }, [events]);

  const filteredEvents = useMemo(() => {
    const query = search.trim().toLowerCase();

    return events
      .filter((event) => {
        const flareClass = getFlareClass(event.classType);

        const searchableText = [
          event.flrID,
          event.classType,
          event.sourceLocation,
          event.activeRegionNum,
          event.note,
        ]
          .filter(Boolean)
          .join(" ")
          .toLowerCase();

        const matchesSearch =
          !query || searchableText.includes(query);

        const matchesFilter =
          filter === "ALL" || flareClass === filter;

        return matchesSearch && matchesFilter;
      })
      .sort((a, b) => {
        return new Date(b.beginTime || 0) - new Date(a.beginTime || 0);
      });
  }, [events, search, filter]);

  return (
    <section className="solar-explorer">

      {/* STATISTICS */}

      <div className="solar-stat-grid">
        <div className="solar-stat-card">
          <Sun size={21} />
          <span>Total Flares</span>
          <strong>{flareCounts.total}</strong>
          <small>Available event records</small>
        </div>

        <div className="solar-stat-card">
          <Activity size={21} />
          <span>C-Class Flares</span>
          <strong>{flareCounts.C}</strong>
          <small>Moderate intensity</small>
        </div>

        <div className="solar-stat-card">
          <Zap size={21} />
          <span>M-Class Flares</span>
          <strong>{flareCounts.M}</strong>
          <small>Strong intensity</small>
        </div>

        <div className="solar-stat-card">
          <Zap size={21} />
          <span>X-Class Flares</span>
          <strong>{flareCounts.X}</strong>
          <small>Highest standard class</small>
        </div>
      </div>

      {/* CLASSIFICATION GUIDE */}

      <section className="panel solar-guide">
        <div className="panel-heading">
          <div>
            <span className="eyebrow">SOLAR FLARE SCALE</span>
            <h3>Flare Classification</h3>
          </div>
          <Sun size={22} />
        </div>

        <div className="flare-scale">
          {[
            { name: "A", description: "Very low" },
            { name: "B", description: "Low" },
            { name: "C", description: "Moderate" },
            { name: "M", description: "Strong" },
            { name: "X", description: "Extreme" },
          ].map((item) => (
            <div className="flare-scale-item" key={item.name}>
              <span className={`flare-badge ${getClassColor(item.name)}`}>
                {item.name}
              </span>
              <strong>{item.description}</strong>
            </div>
          ))}
        </div>

        <p className="panel-description">
          Each letter represents a tenfold increase in peak
          X-ray intensity. The number following the letter
          indicates intensity within that class.
        </p>
      </section>

      {/* EVENT EXPLORER */}

      <section className="panel solar-events-panel">
        <div className="panel-heading">
          <div>
            <span className="eyebrow">NASA DONKI DATA</span>
            <h3>Solar Flare Event Explorer</h3>
          </div>
          <Sun size={22} />
        </div>

        <div className="solar-toolbar">
          <div className="solar-search">
            <Search size={17} />
            <input
              type="text"
              placeholder="Search class, event ID, source..."
              value={search}
              onChange={(event) => setSearch(event.target.value)}
            />
          </div>

          <select
            value={filter}
            onChange={(event) => setFilter(event.target.value)}
            aria-label="Filter solar flare class"
          >
            <option value="ALL">All classes</option>
            <option value="A">A-Class</option>
            <option value="B">B-Class</option>
            <option value="C">C-Class</option>
            <option value="M">M-Class</option>
            <option value="X">X-Class</option>
          </select>
        </div>

        <div className="solar-results-heading">
          <span>FLARE RECORDS</span>
          <span>{filteredEvents.length} results</span>
        </div>

        {filteredEvents.length === 0 ? (
          <div className="empty-state">
            No solar flare events match your search or filter.
          </div>
        ) : (
          <div className="solar-event-list">
            {filteredEvents.map((event, index) => {
              const flareClass = getFlareClass(event.classType);
              const isExpanded = expandedEvent === (event.flrID || index);
              const eventKey = event.flrID || index;

              return (
                <article
                  className="solar-event-card"
                  key={eventKey}
                >
                  <div className="solar-event-main">
                    <div className="solar-event-icon">
                      <Sun size={21} />
                    </div>

                    <div className="solar-event-content">
                      <div className="solar-event-title">
                        <h4>{event.classType || "Solar flare"}</h4>

                        <span className={`flare-badge ${getClassColor(flareClass)}`}>
                          {flareClass}
                        </span>
                      </div>

                      <p>
                        Start: {formatDate(event.beginTime)}
                      </p>

                      <div className="solar-event-meta">
                        <span>
                          Region: {event.activeRegionNum ?? "Unknown"}
                        </span>
                        <span>
                          Source: {event.sourceLocation || "Unknown"}
                        </span>
                      </div>
                    </div>

                    <button
                      className="solar-expand-button"
                      onClick={() =>
                        setExpandedEvent(isExpanded ? null : eventKey)
                      }
                      aria-label={
                        isExpanded ? "Collapse event" : "Expand event"
                      }
                    >
                      {isExpanded ? (
                        <ChevronUp size={19} />
                      ) : (
                        <ChevronDown size={19} />
                      )}
                    </button>
                  </div>

                  {isExpanded && (
                    <div className="solar-event-details">
                      <h5>Solar Flare Details</h5>

                      <div className="solar-detail-grid">
                        <div>
                          <span>Event ID</span>
                          <strong>{event.flrID || "Unavailable"}</strong>
                        </div>

                        <div>
                          <span>Peak Time</span>
                          <strong>{formatDate(event.peakTime)}</strong>
                        </div>

                        <div>
                          <span>End Time</span>
                          <strong>{formatDate(event.endTime)}</strong>
                        </div>

                        <div>
                          <span>Active Region</span>
                          <strong>{event.activeRegionNum ?? "Unavailable"}</strong>
                        </div>
                      </div>

                      {event.note && (
                        <p className="solar-event-note">{event.note}</p>
                      )}

                      {event.link && (
                        <a
                          className="solar-nasa-link"
                          href={event.link}
                          target="_blank"
                          rel="noreferrer"
                        >
                          View NASA Event Record
                          <ExternalLink size={14} />
                        </a>
                      )}
                    </div>
                  )}
                </article>
              );
            })}
          </div>
        )}

        <p className="solar-footer-note">
          Source: NASA Community Coordinated Modeling Center DONKI.
          Event classifications are based on solar X-ray intensity.
        </p>
      </section>
    </section>
  );
}

export default SolarActivity;

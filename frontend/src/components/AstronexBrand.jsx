
import { useEffect, useState } from "react";
import "./AstronexBrand.css";

// ==========================================
// ASTRONEX ANIMATED SOLAR UNIVERSE LOGO
// ==========================================

export function AstronexLogo({ compact = false }) {
  return (
    <div className={`astronex-brand ${compact ? "compact" : ""}`}>
      <div className="astronex-logo">
        <div className="logo-orbit logo-orbit-one">
          <span className="orbit-planet planet-one" />
        </div>

        <div className="logo-orbit logo-orbit-two">
          <span className="orbit-planet planet-two" />
        </div>

        <div className="logo-orbit logo-orbit-three">
          <span className="orbit-planet planet-three" />
        </div>

        <div className="logo-orbit logo-orbit-four">
          <span className="orbit-planet planet-four" />
        </div>

        <div className="logo-sun">
          <div className="logo-sun-core" />
          <div className="logo-sun-corona" />
        </div>

        <div className="logo-center-glow" />
      </div>

      <div className="astronex-wordmark">
        <h2>ASTRONEX</h2>
        {!compact && (
          <span>SPACE WEATHER INTELLIGENCE</span>
        )}
      </div>
    </div>
  );
}

// ==========================================
// APPLICATION SPLASH SCREEN
// ==========================================

export function AstronexSplash() {
  const [visible, setVisible] = useState(true);
  const [exiting, setExiting] = useState(false);

  useEffect(() => {
    const exitTimer = setTimeout(() => {
      setExiting(true);
    }, 2300);

    const hideTimer = setTimeout(() => {
      setVisible(false);
    }, 2900);

    return () => {
      clearTimeout(exitTimer);
      clearTimeout(hideTimer);
    };
  }, []);

  if (!visible) return null;

  return (
    <div
      className={`astronex-splash ${exiting ? "splash-exit" : ""}`}
      aria-label="ASTRONEX loading screen"
    >
      <div className="splash-stars" />
      <div className="splash-nebula" />

      <div className="splash-content">
        <AstronexLogo />

        <div className="splash-divider" />

        <p className="splash-subtitle">
          AI-POWERED SPACE WEATHER INTELLIGENCE
        </p>

        <div className="splash-loading">
          <span />
          <span />
          <span />
        </div>

        <p className="splash-status">
          INITIALIZING SOLAR SYSTEM
        </p>
      </div>

      <div className="splash-footer">
        ASTRONEX · EXPLORING THE UNIVERSE
      </div>
    </div>
  );
}


import "./VideoBackground.css";

export default function VideoBackground() {
  return (
    <video
      className="video-background"
      autoPlay
      muted
      loop
      playsInline
      preload="auto"
      aria-hidden="true"
    >
      <source
        src="/videos/space-background.mp4"
        type="video/mp4"
      />
    </video>
  );
}

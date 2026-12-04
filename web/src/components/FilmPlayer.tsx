import { useEffect, useRef, useState } from 'react';
import {
  FILM_DURATION_SEC,
  FILM_FPS,
  FILM_TOTAL_FRAMES,
  STORYBOARD_SHOTS,
  findShotForTime,
  formatFrameBadge,
  formatSeconds,
  type StoryboardShot,
} from '../data/storyboard';
import { CameraIcon, FilmIcon, PlayIcon } from './Icons';

export interface FilmPlayerProps {
  filmUrl: string | null;
  onSelectShotCamera: (cameraPreset: string) => void;
}

export function FilmPlayer({ filmUrl, onSelectShotCamera }: FilmPlayerProps) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const [selectedShotId, setSelectedShotId] = useState<string>('S01');
  const [currentTime, setCurrentTime] = useState<number>(0);
  const [syncCamera, setSyncCamera] = useState<boolean>(true);
  const [mediaError, setMediaError] = useState<boolean>(false);

  // Reset mediaError whenever a new non-null filmUrl arrives from /api/scene
  useEffect(() => {
    setMediaError(false);
  }, [filmUrl]);

  const hasPlayableFilm = Boolean(filmUrl && !mediaError);
  const currentFrame = Math.min(
    FILM_TOTAL_FRAMES - 1,
    Math.max(0, Math.floor((currentTime + 1e-4) * FILM_FPS))
  );
  const activeShot: StoryboardShot =
    STORYBOARD_SHOTS.find((s) => s.id === selectedShotId) ?? STORYBOARD_SHOTS[0];

  const handleJumpToShot = (shot: StoryboardShot) => {
    const exactSec = shot.startFrame / FILM_FPS + 0.002;
    setSelectedShotId(shot.id);
    setCurrentTime(exactSec);

    const video = videoRef.current;
    if (video && hasPlayableFilm && video.readyState >= 1) {
      try {
        video.currentTime = exactSec;
      } catch {
        // Ignore seek constraint before metadata completes
      }
    }

    if (syncCamera && shot.cameraPreset) {
      onSelectShotCamera(shot.cameraPreset);
    }
  };

  const handleTimeUpdate = () => {
    const video = videoRef.current;
    if (!video) return;
    const t = video.currentTime;
    setCurrentTime(t);
    const matched = findShotForTime(t);
    if (matched.id !== selectedShotId) {
      setSelectedShotId(matched.id);
    }
  };

  return (
    <section id="film" className="lab-section" aria-labelledby="film-heading">
      <div className="section-header">
        <div>
          <h2 id="film-heading" className="section-title">
            35.0s Showcase Film &amp; 20-Shot Storyboard (S01–S20)
          </h2>
          <p className="section-subtitle">
            Exact 24.0 fps, 840-frame reproduction timeline across 4 elemental acts, wide finale dolly-out, and Gemini 4 Neon end card. Click any shot to seek playback and fly the 3D bench camera.
          </p>
        </div>
        <label className="sync-toggle" htmlFor="film-sync-camera">
          <input
            id="film-sync-camera"
            type="checkbox"
            checked={syncCamera}
            onChange={(e) => setSyncCamera(e.target.checked)}
          />
          <span>Sync 3D Camera on Shot Jump</span>
        </label>
      </div>

      <div className="film-layout">
        <div className="film-player-col">
          <div className="video-frame">
            {filmUrl ? (
              <>
                <video
                  ref={videoRef}
                  id="reproduction-film-video"
                  className="lab-video"
                  controls
                  preload="metadata"
                  playsInline
                  src={filmUrl}
                  onTimeUpdate={handleTimeUpdate}
                  onError={() => setMediaError(true)}
                />
                {mediaError && (
                  <div className="video-unrendered-overlay" role="status">
                    <FilmIcon size={28} />
                    <p className="empty-title">Video Codec Preview Unavailable in This Browser</p>
                    <p className="empty-sub">
                      The 35.0s MP4 artifact is available at <code>{filmUrl}</code>. Selecting any{' '}
                      <strong>S01–S20</strong> shot below previews its timing and 3D camera live.
                    </p>
                  </div>
                )}
              </>
            ) : (
              <div className="video-unrendered-overlay" role="status">
                <FilmIcon size={28} />
                <p className="empty-title">35.0s MP4 Film Not Yet Rendered</p>
                <p className="empty-sub">
                  Run <code>scripts/build_and_render_via_mcp.py</code> to render and mux the 840-frame 48 kHz stereo reproduction film. Selecting any <strong>S01–S20</strong> shot below previews its timing and 3D camera live.
                </p>
              </div>
            )}
          </div>

          {/* 24 fps telemetry bar */}
          <div className="timecode-bar">
            <div className="timecode-metrics mono-readout">
              <span className="tc-pill" style={{ borderColor: activeShot.accentHex }}>
                {activeShot.id}
              </span>
              <span>{formatFrameBadge(currentFrame)} / f839</span>
              <span>
                {formatSeconds(currentTime)} / {formatSeconds(FILM_DURATION_SEC)}
              </span>
              <span>24.0 fps</span>
            </div>
            {activeShot.cameraPreset && (
              <button
                type="button"
                className="btn btn-mini btn-ghost"
                onClick={() => onSelectShotCamera(activeShot.cameraPreset!)}
              >
                <CameraIcon size={12} />
                <span>Jump 3D View to {activeShot.cameraPreset}</span>
              </button>
            )}
          </div>

          {/* Active shot narrative telemetry card */}
          <article className="shot-detail-card">
            <div className="shot-detail-top">
              <span className="shot-act-badge" style={{ color: activeShot.accentHex }}>
                {activeShot.act}
              </span>
              <span className="mono-readout shot-range">
                {formatFrameBadge(activeShot.startFrame)}–{formatFrameBadge(activeShot.endFrame)} ·{' '}
                {formatSeconds(activeShot.startSec)}–{formatSeconds(activeShot.endSec)} ({activeShot.durationSec.toFixed(2)}s)
              </span>
            </div>
            <h3 className="shot-detail-title">
              {activeShot.id} — {activeShot.title}
            </h3>
            <p className="shot-detail-desc">{activeShot.visualDescription}</p>
            <div className="shot-detail-meta">
              <span>
                <strong>Framing:</strong> {activeShot.framing}
              </span>
              <span>
                <strong>Audio:</strong> {activeShot.audioCue}
              </span>
            </div>
          </article>
        </div>

        {/* Interactive 20-Shot Storyboard Jump Strip */}
        <div className="storyboard-list-col" role="list" aria-label="20-Shot Storyboard Jump Strip">
          {STORYBOARD_SHOTS.map((shot) => {
            const isCurrent = shot.id === selectedShotId;
            return (
              <div key={shot.id} role="listitem" className="storyboard-listitem">
                <button
                  id={`shot-jump-${shot.id}`}
                  type="button"
                  aria-current={isCurrent ? 'true' : undefined}
                  className={`shot-row ${isCurrent ? 'is-current' : ''}`}
                  onClick={() => handleJumpToShot(shot)}
                >
                  <span
                    className="shot-accent-bar"
                    style={{ backgroundColor: shot.accentHex }}
                    aria-hidden="true"
                  />
                  <span className="shot-row-id mono-readout">{shot.id}</span>
                  <span className="shot-row-main">
                    <span className="shot-row-title">
                      {shot.title}
                      {shot.isHeroPlate && <span className="hero-star">HERO</span>}
                    </span>
                    <span className="shot-row-sub">
                      {shot.act} · {formatFrameBadge(shot.startFrame)}–{formatFrameBadge(shot.endFrame)}
                    </span>
                  </span>
                  <span className="shot-row-time mono-readout">
                    {formatSeconds(shot.startSec)}
                    <PlayIcon size={10} />
                  </span>
                </button>
              </div>
            );
          })}
        </div>
      </div>
    </section>
  );
}

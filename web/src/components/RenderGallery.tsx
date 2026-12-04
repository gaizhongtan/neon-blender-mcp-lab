import { useCallback, useRef } from 'react';
import type { PointerEvent as ReactPointerEvent, KeyboardEvent as ReactKeyboardEvent } from 'react';
import type { RenderArtifact } from '../api/client';
import { HERO_PLATE_SHOT_IDS, STORYBOARD_SHOTS, type HeroPlateShotId } from '../data/storyboard';
import { CameraIcon, DownloadIcon, LayersIcon, SplitCompareIcon } from './Icons';

export type StageViewMode = 'webgl' | 'split' | 'cycles';

const SHOT_LOOKUP = new Map(STORYBOARD_SHOTS.map((s) => [s.id, s]));

const HERO_CAMERA_ALIASES: Record<HeroPlateShotId, readonly string[]> = {
  S02: ['S02'],
  S04: ['S04', 'argon_closeup'],
  S08: ['S08', 'carbon_closeup'],
  S12: ['S12', 'hydrogen_closeup'],
  S14: ['S14', 'triptych_maxres'],
  S16: ['S16'],
  S18: ['S18', 'neon_closeup'],
  S19: ['S19', 'hero_wide'],
  S20: ['S20'],
};

export function matchHeroPlate(shotId: HeroPlateShotId, renders: RenderArtifact[]): RenderArtifact | null {
  const aliases = HERO_CAMERA_ALIASES[shotId];
  const exactCamera = renders.find((r) =>
    aliases.some((alias) => r.camera.toLowerCase() === alias.toLowerCase())
  );
  if (exactCamera) return exactCamera;

  const pattern = new RegExp(`(?:^|[_\\-\\s])${shotId}(?:$|[_\\-\\s.])`, 'i');
  return renders.find((r) => pattern.test(r.name) || pattern.test(r.camera)) ?? null;
}

export interface CyclesStageOverlayProps {
  mode: StageViewMode;
  plate: RenderArtifact | null;
  splitPct: number;
  onSplitChange: (nextPct: number) => void;
  onRequestRender?: () => void;
  isOnline: boolean;
  isRendering: boolean;
}

export function CyclesStageOverlay({
  mode,
  plate,
  splitPct,
  onSplitChange,
  onRequestRender,
  isOnline,
  isRendering,
}: CyclesStageOverlayProps) {
  const overlayRef = useRef<HTMLDivElement | null>(null);
  const draggingRef = useRef(false);

  const updateFromClientX = useCallback(
    (clientX: number) => {
      const box = overlayRef.current?.getBoundingClientRect();
      if (!box || box.width <= 0) return;
      const pct = Math.round(((clientX - box.left) / box.width) * 100);
      onSplitChange(Math.max(0, Math.min(100, pct)));
    },
    [onSplitChange]
  );

  if (mode === 'webgl') return null;

  if (!plate) {
    return (
      <div className="stage-cycles-empty" role="status">
        <LayersIcon size={24} />
        <p className="empty-title">No Cycles CPU Render Plate Selected Yet</p>
        <p className="empty-sub">
          Trigger a Cycles CPU preview or hero render to compare photorealistic OIDN + AgX lighting directly against live WebGL 3D.
        </p>
        {onRequestRender && (
          <button
            type="button"
            className="btn btn-brass"
            onClick={onRequestRender}
            disabled={!isOnline || isRendering}
          >
            <CameraIcon size={14} />
            <span>{isRendering ? 'Rendering…' : 'Render Cycles Plate'}</span>
          </button>
        )}
      </div>
    );
  }

  const handlePointerDown = (e: ReactPointerEvent<HTMLDivElement>) => {
    draggingRef.current = true;
    e.currentTarget.setPointerCapture(e.pointerId);
    updateFromClientX(e.clientX);
  };

  const handlePointerMove = (e: ReactPointerEvent<HTMLDivElement>) => {
    if (!draggingRef.current) return;
    updateFromClientX(e.clientX);
  };

  const handlePointerUp = (e: ReactPointerEvent<HTMLDivElement>) => {
    draggingRef.current = false;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
  };

  const handleKeyDown = (e: ReactKeyboardEvent<HTMLDivElement>) => {
    if (e.key === 'ArrowLeft') {
      e.preventDefault();
      onSplitChange(Math.max(0, splitPct - 5));
    } else if (e.key === 'ArrowRight') {
      e.preventDefault();
      onSplitChange(Math.min(100, splitPct + 5));
    } else if (e.key === 'Home') {
      e.preventDefault();
      onSplitChange(0);
    } else if (e.key === 'End') {
      e.preventDefault();
      onSplitChange(100);
    }
  };

  const clipStyle =
    mode === 'split'
      ? { clipPath: `inset(0 ${100 - splitPct}% 0 0)` }
      : undefined;

  return (
    <div
      ref={overlayRef}
      className={`stage-cycles-overlay mode-${mode}`}
      aria-label={mode === 'split' ? 'Split Cycles vs WebGL Comparator' : 'Cycles Render Plate Viewer'}
    >
      <img
        src={plate.url}
        alt={`Cycles CPU render plate ${plate.camera} (${plate.width}x${plate.height})`}
        className="stage-cycles-img"
        style={clipStyle}
        draggable={false}
      />

      {mode === 'split' && (
        <>
          <div className="split-badge split-badge-left">Cycles CPU · {plate.camera}</div>
          <div className="split-badge split-badge-right">WebGL 3D · Live</div>
          <div
            id="cycles-split-slider"
            className="split-divider"
            style={{ left: `${splitPct}%` }}
            role="slider"
            tabIndex={0}
            aria-label="Compare Cycles render against WebGL 3D"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={splitPct}
            onPointerDown={handlePointerDown}
            onPointerMove={handlePointerMove}
            onPointerUp={handlePointerUp}
            onPointerCancel={handlePointerUp}
            onKeyDown={handleKeyDown}
          >
            <span className="split-handle">
              <SplitCompareIcon size={14} />
            </span>
          </div>
        </>
      )}

      {mode === 'cycles' && (
        <div className="cycles-meta-bar">
          <span>
            <strong>{plate.name}</strong> · {plate.camera} · {plate.width}×{plate.height}
            {plate.samples ? ` · ${plate.samples} spp` : ''}
          </span>
          <a href={plate.url} download={plate.name} className="cycles-download-link">
            <DownloadIcon size={13} />
            <span>{plate.sha256 ? plate.sha256.slice(0, 10) : 'PNG'}</span>
          </a>
        </div>
      )}
    </div>
  );
}

export interface RenderGalleryProps {
  renders: RenderArtifact[];
  selectedPlateUrl: string | null;
  stageMode: StageViewMode;
  isOnline: boolean;
  isRendering: boolean;
  onSelectPlate: (plate: RenderArtifact, nextMode: StageViewMode) => void;
  onRenderShot: (camera: string) => void;
}

export function RenderGallery({
  renders,
  selectedPlateUrl,
  stageMode,
  isOnline,
  isRendering,
  onSelectPlate,
  onRenderShot,
}: RenderGalleryProps) {
  const matchedUrls = new Set<string>();
  const heroSlots = HERO_PLATE_SHOT_IDS.map((shotId) => {
    const plate = matchHeroPlate(shotId, renders);
    if (plate) matchedUrls.add(plate.url);
    return { shotId, shot: SHOT_LOOKUP.get(shotId), plate };
  });

  const extraSessionRenders = renders.filter((r) => !matchedUrls.has(r.url));

  return (
    <section id="gallery" className="lab-section" aria-labelledby="gallery-heading">
      <div className="section-header">
        <div>
          <h2 id="gallery-heading" className="section-title">
            Cycles CPU Render Plates &amp; WebGL Comparator
          </h2>
          <p className="section-subtitle">
            9 canonical 1280×720 hero stills (OIDN + AgX - Punchy + Blender 5.2 Fog Glow) plus live session renders. Select any rendered plate to inspect or split-compare over the live Three.js viewport.
          </p>
        </div>
        <div className="section-meta-pills">
          <span className="spec-tag">{renders.length} Rendered {renders.length === 1 ? 'Plate' : 'Plates'}</span>
          <span className="spec-tag">Stage: {stageMode.toUpperCase()}</span>
        </div>
      </div>

      <div className="plate-grid">
        {heroSlots.map(({ shotId, shot, plate }) => {
          const isSelected = Boolean(plate && plate.url === selectedPlateUrl);
          const accent = shot?.accentHex ?? '#c8a256';

          return (
            <article
              key={shotId}
              className={`plate-card ${isSelected ? 'is-selected' : ''} ${plate ? 'has-image' : 'is-empty'}`}
            >
              <div className="plate-accent-bar" style={{ backgroundColor: accent }} aria-hidden="true" />
              <div className="plate-thumb">
                {plate ? (
                  <img
                    src={plate.url}
                    alt={`${shotId} ${shot?.title ?? ''} Cycles render`}
                    loading="lazy"
                    className="plate-img"
                  />
                ) : (
                  <div className="plate-placeholder">
                    <span className="plate-placeholder-id">{shotId}</span>
                    <span className="plate-placeholder-frame">
                      {shot ? `f${String(shot.startFrame).padStart(3, '0')}–f${String(shot.endFrame).padStart(3, '0')}` : ''}
                    </span>
                    <span className="plate-placeholder-note">Awaiting Cycles render</span>
                  </div>
                )}
              </div>

              <div className="plate-body">
                <div className="plate-head">
                  <span className="plate-id">{shotId}</span>
                  <span className="plate-res mono-readout">
                    {plate ? `${plate.width}×${plate.height}` : '1280×720'}
                  </span>
                </div>
                <h3 className="plate-title">{shot?.title ?? shotId}</h3>
                <p className="plate-desc">{shot?.framing ?? ''}</p>

                <div className="plate-actions">
                  {plate ? (
                    <>
                      <button
                        type="button"
                        className="btn btn-mini btn-brass"
                        onClick={() => onSelectPlate(plate, 'split')}
                      >
                        <SplitCompareIcon size={12} />
                        <span>Split Compare</span>
                      </button>
                      <button
                        type="button"
                        className="btn btn-mini btn-ghost"
                        onClick={() => onSelectPlate(plate, 'cycles')}
                      >
                        <span>Plate</span>
                      </button>
                    </>
                  ) : (
                    <button
                      type="button"
                      className="btn btn-mini btn-secondary"
                      disabled={!isOnline || isRendering || shotId === 'S20'}
                      onClick={() => onRenderShot(shotId)}
                      title={
                        shotId === 'S20'
                          ? 'S20 2D Brand Card is generated by scripts/build_and_render_via_mcp.py'
                          : isOnline
                            ? `Render ${shotId} via POST /api/render`
                            : 'Connect Workbench API to render'
                      }
                    >
                      <CameraIcon size={12} />
                      <span>{shotId === 'S20' ? 'Pipeline Card' : 'Render Plate'}</span>
                    </button>
                  )}
                </div>
              </div>
            </article>
          );
        })}
      </div>

      {extraSessionRenders.length > 0 && (
        <div className="session-renders-block">
          <h3 className="subsection-title">Session Renders</h3>
          <div className="session-strip">
            {extraSessionRenders.map((plate) => {
              const isSelected = plate.url === selectedPlateUrl;
              return (
                <div key={`${plate.url}-${plate.sha256}`} className={`session-card ${isSelected ? 'is-selected' : ''}`}>
                  <img src={plate.url} alt={`Session render ${plate.name}`} className="session-thumb" loading="lazy" />
                  <div className="session-info">
                    <div className="session-name">{plate.name}</div>
                    <div className="session-meta mono-readout">
                      {plate.camera} · {plate.width}×{plate.height}
                      {plate.sha256 ? ` · ${plate.sha256.slice(0, 8)}` : ''}
                    </div>
                    <div className="plate-actions">
                      <button
                        type="button"
                        className="btn btn-mini btn-brass"
                        onClick={() => onSelectPlate(plate, 'split')}
                      >
                        Split
                      </button>
                      <button
                        type="button"
                        className="btn btn-mini btn-ghost"
                        onClick={() => onSelectPlate(plate, 'cycles')}
                      >
                        Inspect
                      </button>
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}
    </section>
  );
}

import { useEffect, useRef } from 'react';
import type { ElementId, ExportResponse, LabPreset, StationPatchRequest, StationState } from '../api/client';
import { BENCH_CAMERA_PRESETS, SHOT_CAMERA_PRESETS } from '../data/cameras';
import { ELEMENT_METADATA, ELEMENT_ORDER, LAB_PRESETS } from '../data/mcpCatalog';
import { BoltIcon, CameraIcon, CubeIcon, DownloadIcon, FlameIcon, SparklesIcon } from './Icons';

export interface CameraPresetBarProps {
  activeCamera: string;
  onSelectCamera: (presetId: string) => void;
  disabled?: boolean;
}

export function CameraPresetBar({ activeCamera, onSelectCamera, disabled = false }: CameraPresetBarProps) {
  const isShotCamera = SHOT_CAMERA_PRESETS.some((p) => p.id === activeCamera);

  return (
    <div className="camera-bar" role="region" aria-label="Camera Presets">
      <div className="camera-bar-label">
        <CameraIcon size={14} />
        <span>Camera</span>
      </div>
      <div className="camera-chip-group">
        {BENCH_CAMERA_PRESETS.map((preset) => {
          const isActive = activeCamera === preset.id;
          return (
            <button
              key={preset.id}
              id={`cam-preset-${preset.id}`}
              type="button"
              className={`chip-btn ${isActive ? 'is-active' : ''}`}
              onClick={() => onSelectCamera(preset.id)}
              disabled={disabled}
              aria-pressed={isActive}
              title={preset.notes}
            >
              {preset.shortLabel}
            </button>
          );
        })}
      </div>
      <label className="shot-select-wrap" htmlFor="shot-camera-select">
        <span className="sr-only">Storyboard Shot Camera</span>
        <select
          id="shot-camera-select"
          className="lab-select compact-select"
          value={isShotCamera ? activeCamera : ''}
          onChange={(e) => {
            if (e.target.value) onSelectCamera(e.target.value);
          }}
          disabled={disabled}
          aria-label="Select Storyboard Shot Camera S01 to S19"
        >
          <option value="">Shot S01–S19…</option>
          {SHOT_CAMERA_PRESETS.map((shot) => (
            <option key={shot.id} value={shot.id}>
              {shot.label}
            </option>
          ))}
        </select>
      </label>
    </div>
  );
}

export interface ElementControlsProps {
  stations: Record<ElementId, StationState>;
  selectedPreset: LabPreset;
  isOnline: boolean;
  isBuilding: boolean;
  isRendering: boolean;
  isExporting: 'glb' | 'blend' | null;
  renderStatusMsg: { tone: 'busy' | 'ok' | 'error' | 'progress'; text: string } | null;
  lastExport: (ExportResponse & { format: 'glb' | 'blend' }) | null;
  onSelectPreset: (preset: LabPreset) => void;
  onBuildScene: () => void;
  onStationLocalChange: (element: ElementId, patch: Partial<StationState>) => void;
  onStationCommit: (element: ElementId, patch: StationPatchRequest) => void;
  onTriggerRender: (preset: 'preview' | 'hero') => void;
  onExport: (format: 'glb' | 'blend') => void;
}

function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 B';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function ElementControls({
  stations,
  selectedPreset,
  isOnline,
  isBuilding,
  isRendering,
  isExporting,
  renderStatusMsg,
  lastExport,
  onSelectPreset,
  onBuildScene,
  onStationLocalChange,
  onStationCommit,
  onTriggerRender,
  onExport,
}: ElementControlsProps) {
  const debounceTimers = useRef<Partial<Record<ElementId, number>>>({});
  const pendingPatches = useRef<Partial<Record<ElementId, StationPatchRequest>>>({});

  useEffect(() => {
    return () => {
      for (const timer of Object.values(debounceTimers.current)) {
        if (timer !== undefined) window.clearTimeout(timer);
      }
    };
  }, []);

  const scheduleSliderCommit = (element: ElementId, patch: StationPatchRequest) => {
    pendingPatches.current[element] = {
      ...(pendingPatches.current[element] ?? {}),
      ...patch,
    };
    const existing = debounceTimers.current[element];
    if (existing !== undefined) {
      window.clearTimeout(existing);
    }
    debounceTimers.current[element] = window.setTimeout(() => {
      const merged = pendingPatches.current[element];
      delete debounceTimers.current[element];
      delete pendingPatches.current[element];
      if (merged) {
        onStationCommit(element, merged);
      }
    }, 180);
  };

  return (
    <aside className="control-rack" aria-label="Scene & Elemental Station Controls">
      {/* Scene Preset + Build / Render / Export Console */}
      <div className="rack-card">
        <div className="rack-card-header">
          <h2 className="panel-title">Scene &amp; Cycles Console</h2>
          <span className="spec-tag">{isOnline ? 'Live Bridge' : 'Demo Local'}</span>
        </div>

        <div className="preset-row">
          <label className="sr-only" htmlFor="scene-preset-select">
            Lab Scene Preset
          </label>
          <select
            id="scene-preset-select"
            className="lab-select"
            value={selectedPreset}
            onChange={(e) => onSelectPreset(e.target.value as LabPreset)}
          >
            {LAB_PRESETS.map((p) => (
              <option key={p.id} value={p.id}>
                {p.label}
              </option>
            ))}
          </select>
          <button
            id="btn-build-scene"
            type="button"
            className="btn btn-primary"
            onClick={onBuildScene}
            disabled={!isOnline || isBuilding}
            title={isOnline ? 'Invoke POST /api/scene/build + export GLB' : 'Connect Workbench API to build in Blender'}
          >
            <CubeIcon size={14} />
            <span>{isBuilding ? 'Building…' : 'Build Scene'}</span>
          </button>
        </div>

        <div className="action-grid">
          <button
            id="btn-render-preview"
            type="button"
            className="btn btn-brass"
            onClick={() => onTriggerRender('preview')}
            disabled={!isOnline || isRendering}
            title="Cycles CPU 640×360 preview render"
          >
            <SparklesIcon size={14} />
            <span>{isRendering ? 'Rendering…' : 'Render Preview'}</span>
          </button>
          <button
            id="btn-render-hero"
            type="button"
            className="btn btn-secondary"
            onClick={() => onTriggerRender('hero')}
            disabled={!isOnline || isRendering}
            title="Cycles CPU 1280×720 hero render + OIDN + Fog Glow"
          >
            <CameraIcon size={14} />
            <span>Render Hero</span>
          </button>
          <button
            id="btn-export-glb"
            type="button"
            className="btn btn-ghost"
            onClick={() => onExport('glb')}
            disabled={!isOnline || isExporting !== null}
          >
            <DownloadIcon size={14} />
            <span>{isExporting === 'glb' ? 'Exporting…' : 'Export .GLB'}</span>
          </button>
          <button
            id="btn-export-blend"
            type="button"
            className="btn btn-ghost"
            onClick={() => onExport('blend')}
            disabled={!isOnline || isExporting !== null}
          >
            <DownloadIcon size={14} />
            <span>{isExporting === 'blend' ? 'Exporting…' : 'Export .BLEND'}</span>
          </button>
        </div>

        {renderStatusMsg && (
          <div
            className={`inline-notice notice-${renderStatusMsg.tone}`}
            role={renderStatusMsg.tone === 'error' ? 'alert' : 'status'}
            aria-live="polite"
          >
            {renderStatusMsg.text}
          </div>
        )}

        {lastExport && lastExport.download_url && (
          <div className="export-receipt">
            <span className="receipt-label">
              Exported <strong>.{lastExport.format.toUpperCase()}</strong> ({formatBytes(lastExport.bytes)})
            </span>
            <a
              href={lastExport.download_url}
              download
              className="receipt-link"
              title={`SHA-256: ${lastExport.sha256}`}
            >
              Download · {lastExport.sha256 ? lastExport.sha256.slice(0, 10) : 'ready'}
            </a>
          </div>
        )}
      </div>

      {/* 4 Elemental Station Cards */}
      <div className="stations-stack">
        {ELEMENT_ORDER.map((id) => {
          const meta = ELEMENT_METADATA[id];
          const state = stations[id];
          const isDischarge = meta.mode === 'discharge';

          return (
            <article
              key={id}
              className={`station-card station-${id} ${state.enabled ? 'is-enabled' : 'is-off'}`}
              data-element={id}
            >
              <div className="station-head">
                <div className="station-id-block">
                  <div className="station-title-row">
                    <span className="tape-chip" aria-hidden="true">
                      {meta.name}
                    </span>
                    <span className="formula-tag">{meta.formula}</span>
                    <span
                      className={`pilot-jewel ${state.enabled ? 'is-lit' : ''}`}
                      style={{
                        backgroundColor: state.enabled ? meta.accentHex : undefined,
                        boxShadow: state.enabled ? `0 0 10px ${meta.accentHex}` : undefined,
                      }}
                      aria-hidden="true"
                    />
                  </div>
                  <div className="station-sub">
                    {isDischarge ? <BoltIcon size={12} /> : <FlameIcon size={12} />}
                    <span>{meta.apparatusLabel}</span>
                  </div>
                </div>

                <button
                  id={`toggle-station-${id}`}
                  type="button"
                  role="switch"
                  aria-checked={state.enabled}
                  aria-label={`Toggle ${meta.name} station`}
                  className={`hw-switch ${state.enabled ? 'is-on' : ''}`}
                  onClick={() => {
                    const existingTimer = debounceTimers.current[id];
                    if (existingTimer !== undefined) {
                      window.clearTimeout(existingTimer);
                      delete debounceTimers.current[id];
                    }
                    const buffered = pendingPatches.current[id];
                    delete pendingPatches.current[id];

                    const currentIntensity = buffered?.intensity ?? state.intensity;
                    const currentVoltage = buffered?.voltage_kv ?? state.voltage_kv;
                    const nextEnabled = !state.enabled;
                    const nextIntensity =
                      nextEnabled && currentIntensity < 0.1
                        ? meta.defaultState.intensity
                        : currentIntensity;
                    const nextVoltage =
                      isDischarge && nextEnabled && currentVoltage < 0.5 ? 5.0 : currentVoltage;

                    onStationLocalChange(id, {
                      enabled: nextEnabled,
                      intensity: nextIntensity,
                      voltage_kv: nextVoltage,
                    });

                    const togglePatch: StationPatchRequest = {
                      enabled: nextEnabled,
                      intensity: nextIntensity,
                      ...(isDischarge ? { voltage_kv: nextVoltage } : {}),
                    };
                    onStationCommit(id, {
                      ...(buffered ?? {}),
                      ...togglePatch,
                    });
                  }}
                >
                  <span className="hw-switch-track">
                    <span className="hw-switch-thumb" />
                  </span>
                  <span className="hw-switch-label">{state.enabled ? 'ON' : 'OFF'}</span>
                </button>
              </div>

              <div className="station-sliders">
                <div className="slider-field">
                  <div className="slider-meta">
                    <label htmlFor={`slider-${id}-intensity`}>Intensity</label>
                    <span className="mono-readout">{state.intensity.toFixed(2)}×</span>
                  </div>
                  <input
                    id={`slider-${id}-intensity`}
                    type="range"
                    min={0}
                    max={3}
                    step={0.05}
                    value={state.intensity}
                    aria-label={`${meta.name} intensity`}
                    className="lab-range"
                    style={{ accentColor: meta.accentHex }}
                    onChange={(e) => {
                      const val = Number(e.target.value);
                      onStationLocalChange(id, { intensity: val });
                      scheduleSliderCommit(id, { intensity: val });
                    }}
                  />
                </div>

                {isDischarge ? (
                  <div className="slider-field">
                    <div className="slider-meta">
                      <label htmlFor={`slider-${id}-voltage`}>Voltage</label>
                      <span className="mono-readout">{state.voltage_kv.toFixed(1)} kV</span>
                    </div>
                    <input
                      id={`slider-${id}-voltage`}
                      type="range"
                      min={0}
                      max={10}
                      step={0.1}
                      value={state.voltage_kv}
                      aria-label={`${meta.name} voltage kV`}
                      className="lab-range"
                      style={{ accentColor: meta.accentHex }}
                      onChange={(e) => {
                        const val = Number(e.target.value);
                        onStationLocalChange(id, { voltage_kv: val });
                        scheduleSliderCommit(id, { voltage_kv: val });
                      }}
                    />
                  </div>
                ) : (
                  <div className="slider-field">
                    <div className="slider-meta">
                      <label htmlFor={`slider-${id}-turbulence`}>Turbulence</label>
                      <span className="mono-readout">{state.flame_turbulence.toFixed(2)}</span>
                    </div>
                    <input
                      id={`slider-${id}-turbulence`}
                      type="range"
                      min={0}
                      max={3}
                      step={0.05}
                      value={state.flame_turbulence}
                      aria-label={`${meta.name} flame turbulence`}
                      className="lab-range"
                      style={{ accentColor: meta.accentHex }}
                      onChange={(e) => {
                        const val = Number(e.target.value);
                        onStationLocalChange(id, { flame_turbulence: val });
                        scheduleSliderCommit(id, { flame_turbulence: val });
                      }}
                    />
                  </div>
                )}
              </div>

              <div className="station-footer">
                <span>{meta.wavelengthLabel}</span>
                <span className="mono-readout">X={meta.xMeters >= 0 ? `+${meta.xMeters.toFixed(2)}` : meta.xMeters.toFixed(2)}m</span>
              </div>
            </article>
          );
        })}
      </div>
    </aside>
  );
}

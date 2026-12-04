import { Component, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { ErrorInfo, ReactNode } from 'react';
import {
  WorkbenchApiError,
  WorkbenchEventSocket,
  buildScene,
  exportSceneArtifact,
  getHealth,
  getMcpLogs,
  getMcpTools,
  getScene,
  normalizeAuditLogEntry,
  patchStation,
  setCameraView,
  toRelativeArtifactUrl,
  triggerRender,
  type ElementId,
  type ExportResponse,
  type HealthResponse,
  type LabPreset,
  type McpAuditLogEntry,
  type McpToolDefinition,
  type RenderArtifact,
  type StationPatchRequest,
  type StationState,
  type WsConnectionStatus,
  type WsEventMessage,
} from './api/client';
import { LAB_PRESETS, createDefaultStations } from './data/mcpCatalog';
import { LabViewport3D } from './components/LabViewport3D';
import { CameraPresetBar, ElementControls } from './components/ElementControls';
import { CyclesStageOverlay, RenderGallery, type StageViewMode } from './components/RenderGallery';
import { FilmPlayer } from './components/FilmPlayer';
import { McpInspector, type LiveEventFeedItem } from './components/McpInspector';
import {
  AlertIcon,
  CubeIcon,
  GeminiSparkleIcon,
  LayersIcon,
  RefreshIcon,
  SparklesIcon,
  SplitCompareIcon,
} from './components/Icons';

interface ErrorBoundaryState {
  hasError: boolean;
  message: string;
}

class WorkbenchErrorBoundary extends Component<{ children: ReactNode }, ErrorBoundaryState> {
  state: ErrorBoundaryState = { hasError: false, message: '' };

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return { hasError: true, message: error?.message || 'Unexpected UI error' };
  }

  componentDidCatch(_error: Error, _info: ErrorInfo): void {
    // Contained by boundary UI without throwing uncaught pageerror
  }

  render() {
    if (this.state.hasError) {
      return (
        <div className="boundary-fallback" role="alert">
          <h1>Workbench Recovery Mode</h1>
          <p>{this.state.message}</p>
          <button
            type="button"
            className="btn btn-primary"
            onClick={() => this.setState({ hasError: false, message: '' })}
          >
            Reload Interface
          </button>
        </div>
      );
    }
    return this.props.children;
  }
}

function auditEntryToFeedItem(entry: McpAuditLogEntry): LiveEventFeedItem {
  return {
    id: entry.id,
    kind: 'mcp_call',
    timestamp: entry.timestamp,
    title: entry.tool_name,
    source: entry.source,
    isError: entry.is_error,
    durationMs: entry.duration_ms,
    summary: entry.error_message || entry.summary,
    details: {
      arguments: entry.arguments,
      is_error: entry.is_error,
      duration_ms: entry.duration_ms,
      ...(entry.error_message ? { error_message: entry.error_message } : {}),
    },
  };
}

function mergeFeedItems(existing: LiveEventFeedItem[], incoming: LiveEventFeedItem[]): LiveEventFeedItem[] {
  const seen = new Set<string>();
  const combined: LiveEventFeedItem[] = [];
  for (const item of [...incoming, ...existing]) {
    if (seen.has(item.id)) continue;
    seen.add(item.id);
    combined.push(item);
    if (combined.length >= 200) break;
  }
  return combined;
}

function WorkbenchShell() {
  const [backendMode, setBackendMode] = useState<'probing' | 'online' | 'offline'>('probing');
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [wsStatus, setWsStatus] = useState<WsConnectionStatus>('idle');

  const [stations, setStations] = useState<Record<ElementId, StationState>>(createDefaultStations);
  const [selectedPreset, setSelectedPreset] = useState<LabPreset>('full_lit');
  const [activeCamera, setActiveCamera] = useState<string>('hero_wide');
  const [glbUrl, setGlbUrl] = useState<string | null>(null);
  const [glbRevision, setGlbRevision] = useState<number>(1);
  const [filmUrl, setFilmUrl] = useState<string | null>(null);
  const [renders, setRenders] = useState<RenderArtifact[]>([]);
  const [selectedPlateUrl, setSelectedPlateUrl] = useState<string | null>(null);

  const [stageMode, setStageMode] = useState<StageViewMode>('webgl');
  const [splitPct, setSplitPct] = useState<number>(50);
  const [bloomEnabled, setBloomEnabled] = useState<boolean>(true);
  const [resetSignal, setResetSignal] = useState<number>(0);

  const [mcpTools, setMcpTools] = useState<McpToolDefinition[]>([]);
  const [auditFeed, setAuditFeed] = useState<LiveEventFeedItem[]>([]);

  const [isBuilding, setIsBuilding] = useState<boolean>(false);
  const [isRendering, setIsRendering] = useState<boolean>(false);
  const [isExporting, setIsExporting] = useState<'glb' | 'blend' | null>(null);
  const [renderStatusMsg, setRenderStatusMsg] = useState<{
    tone: 'busy' | 'ok' | 'error' | 'progress';
    text: string;
  } | null>(null);
  const [lastExport, setLastExport] = useState<(ExportResponse & { format: 'glb' | 'blend' }) | null>(null);

  const socketRef = useRef<WorkbenchEventSocket | null>(null);
  const connectSeqRef = useRef<number>(0);
  const stationsRef = useRef(stations);
  stationsRef.current = stations;

  const isOnline = backendMode === 'online';

  const selectedPlate = useMemo<RenderArtifact | null>(() => {
    if (renders.length === 0) return null;
    if (selectedPlateUrl) {
      const exact = renders.find((r) => r.url === selectedPlateUrl);
      if (exact) return exact;
    }
    return renders[0];
  }, [renders, selectedPlateUrl]);

  const refreshSceneFromServer = useCallback(async (bumpGlb = false) => {
    try {
      const scene = await getScene();
      setStations(scene.stations);
      if (scene.active_camera) setActiveCamera(scene.active_camera);
      setGlbUrl(scene.glb_url);
      if (bumpGlb) setGlbRevision((r) => r + 1);
      setFilmUrl(scene.film_url);
      setRenders(scene.renders);
      if (scene.renders.length > 0) {
        setSelectedPlateUrl((prev) =>
          prev && scene.renders.some((r) => r.url === prev) ? prev : scene.renders[0].url
        );
      }
    } catch {
      // Keep current state intact on transient refresh errors
    }
  }, []);

  const refreshLogsFromServer = useCallback(async () => {
    try {
      const entries = await getMcpLogs(100);
      setAuditFeed((prev) => mergeFeedItems(prev, entries.map(auditEntryToFeedItem)));
    } catch {
      // Silent fallback
    }
  }, []);

  const handleWsEvent = useCallback(
    (evt: WsEventMessage) => {
      const payload = evt.payload || {};

      if (evt.type === 'mcp_call') {
        const normalized = normalizeAuditLogEntry(
          {
            ...payload,
            timestamp: typeof payload.timestamp === 'string' ? payload.timestamp : evt.timestamp,
          },
          'ws-mcp'
        );
        if (normalized) {
          setAuditFeed((prev) => mergeFeedItems(prev, [auditEntryToFeedItem(normalized)]));
          return;
        }
      }

      if (evt.type === 'render_progress') {
        const pct = typeof payload.progress === 'number' ? Math.round(payload.progress * 100) : null;
        const msg =
          typeof payload.message === 'string'
            ? payload.message
            : pct !== null
              ? `Cycles CPU render progress: ${pct}%`
              : 'Cycles CPU render in progress…';
        setRenderStatusMsg({ tone: 'progress', text: msg });
      } else if (evt.type === 'render_complete') {
        const cam = typeof payload.camera === 'string' ? payload.camera : 'plate';
        const imgUrl = toRelativeArtifactUrl(payload.image_url ?? payload.url);
        setRenderStatusMsg({ tone: 'ok', text: `Cycles render complete (${cam}).` });
        setIsRendering(false);
        if (imgUrl) {
          setSelectedPlateUrl(imgUrl);
        }
        void refreshSceneFromServer(false);
      } else if (evt.type === 'scene_updated') {
        const bumpGlb = Boolean(
          payload.glb_url || payload.action === 'build' || payload.action === 'export'
        );
        void refreshSceneFromServer(bumpGlb);
      } else if (evt.type === 'bridge_status') {
        const hasActiveJob = 'active_job' in payload;
        const nextActiveJob =
          hasActiveJob
            ? typeof payload.active_job === 'string' ||
              (typeof payload.active_job === 'object' &&
                payload.active_job !== null &&
                !Array.isArray(payload.active_job))
              ? (payload.active_job as string | Record<string, unknown>)
              : null
            : undefined;
        setHealth((prev) => ({
          status: typeof payload.status === 'string' ? payload.status : prev?.status ?? 'ok',
          blender_connected:
            typeof payload.blender_connected === 'boolean'
              ? payload.blender_connected
              : prev?.blender_connected ?? false,
          blender_version:
            typeof payload.blender_version === 'string'
              ? payload.blender_version
              : prev?.blender_version ?? '',
          daemon_pid: typeof payload.daemon_pid === 'number' ? payload.daemon_pid : prev?.daemon_pid ?? null,
          oidn_available:
            typeof payload.oidn_available === 'boolean' ? payload.oidn_available : prev?.oidn_available ?? false,
          active_job: hasActiveJob ? (nextActiveJob ?? null) : prev?.active_job ?? null,
          artifacts_dir: prev?.artifacts_dir ?? 'artifacts',
          safe_mode: prev?.safe_mode,
        }));
      }

      const feedItem: LiveEventFeedItem = {
        id: `ws-${evt.type}-${evt.timestamp}-${Math.random().toString(36).slice(2, 7)}`,
        kind: 'ws_event',
        timestamp: evt.timestamp,
        title: evt.type,
        source: 'ws/events',
        isError: Boolean(payload.is_error || payload.error),
        summary:
          typeof payload.message === 'string'
            ? payload.message
            : typeof payload.summary === 'string'
              ? payload.summary
              : `Received ${evt.type} event`,
        details: payload,
      };
      setAuditFeed((prev) => mergeFeedItems(prev, [feedItem]));
    },
    [refreshSceneFromServer]
  );

  const closeActiveSocket = useCallback(() => {
    socketRef.current?.close();
    socketRef.current = null;
  }, []);

  const transitionToOffline = useCallback(() => {
    connectSeqRef.current += 1;
    closeActiveSocket();
    setHealth(null);
    setBackendMode('offline');
    setWsStatus('offline');
  }, [closeActiveSocket]);

  const connectBackend = useCallback(async () => {
    const seq = ++connectSeqRef.current;
    closeActiveSocket();
    setBackendMode('probing');

    try {
      const healthData = await getHealth(4000);
      if (seq !== connectSeqRef.current) return;
      setHealth(healthData);
      setBackendMode('online');

      // Hydrate scene, MCP tools, and audit logs in parallel once health gate passes
      const [sceneRes, toolsRes, logsRes] = await Promise.allSettled([
        getScene(),
        getMcpTools(),
        getMcpLogs(100),
      ]);
      if (seq !== connectSeqRef.current) return;

      if (sceneRes.status === 'fulfilled') {
        const s = sceneRes.value;
        setStations(s.stations);
        if (s.active_camera) setActiveCamera(s.active_camera);
        setGlbUrl(s.glb_url);
        setFilmUrl(s.film_url);
        setRenders(s.renders);
        if (s.renders.length > 0) {
          setSelectedPlateUrl(s.renders[0].url);
        }
      }

      if (toolsRes.status === 'fulfilled' && toolsRes.value.length > 0) {
        setMcpTools(toolsRes.value);
      }

      if (logsRes.status === 'fulfilled') {
        setAuditFeed((prev) => mergeFeedItems(prev, logsRes.value.map(auditEntryToFeedItem)));
      }

      if (seq !== connectSeqRef.current) return;
      closeActiveSocket();

      const ws = new WorkbenchEventSocket({
        onStatus: (status) => {
          if (seq !== connectSeqRef.current) return;
          setWsStatus(status);
        },
        onEvent: (evt) => {
          if (seq !== connectSeqRef.current) return;
          handleWsEvent(evt);
        },
      });
      socketRef.current = ws;
      ws.connect();
    } catch {
      if (seq !== connectSeqRef.current) return;
      // Clean offline transition without firing doomed WS or 404 artifact requests
      closeActiveSocket();
      setHealth(null);
      setBackendMode('offline');
      setWsStatus('offline');
      setGlbUrl(null);
      setFilmUrl(null);
    }
  }, [closeActiveSocket, handleWsEvent]);

  useEffect(() => {
    void connectBackend();
    return () => {
      connectSeqRef.current += 1;
      closeActiveSocket();
    };
  }, [closeActiveSocket, connectBackend]);

  const handleSelectPreset = (preset: LabPreset) => {
    setSelectedPreset(preset);
    const found = LAB_PRESETS.find((p) => p.id === preset);
    if (found) {
      setStations({
        argon: { ...found.stations.argon },
        carbon: { ...found.stations.carbon },
        hydrogen: { ...found.stations.hydrogen },
        neon: { ...found.stations.neon },
      });
      setActiveCamera(found.recommendedCamera);
    }
  };

  const handleBuildScene = async () => {
    if (!isOnline) return;
    setIsBuilding(true);
    setRenderStatusMsg({ tone: 'progress', text: `Building "${selectedPreset}" in Blender 5.2 & exporting GLB…` });
    try {
      await buildScene({
        preset: selectedPreset,
        stations,
        export_glb: true,
        reset_scene: true,
      });
      await refreshSceneFromServer(true);
      setRenderStatusMsg({ tone: 'ok', text: `Scene "${selectedPreset}" built and synced to 3D viewport.` });
    } catch (err) {
      if (err instanceof WorkbenchApiError && err.kind === 'busy') {
        setRenderStatusMsg({ tone: 'busy', text: err.message });
      } else if (err instanceof WorkbenchApiError && err.kind === 'offline') {
        transitionToOffline();
        setRenderStatusMsg({ tone: 'error', text: err.message });
      } else {
        setRenderStatusMsg({
          tone: 'error',
          text: err instanceof Error ? err.message : 'Failed to build Blender scene.',
        });
      }
    } finally {
      setIsBuilding(false);
    }
  };

  const handleStationLocalChange = useCallback((element: ElementId, patch: Partial<StationState>) => {
    setStations((prev) => ({
      ...prev,
      [element]: {
        ...prev[element],
        ...patch,
      },
    }));
  }, []);

  const handleStationCommit = useCallback(
    async (element: ElementId, patch: StationPatchRequest) => {
      if (!isOnline) return;
      try {
        const updated = await patchStation(element, patch, stationsRef.current[element]);
        setStations((prev) => ({
          ...prev,
          [element]: updated,
        }));
      } catch (err) {
        if (err instanceof WorkbenchApiError && err.kind === 'busy') {
          setRenderStatusMsg({ tone: 'busy', text: err.message });
        } else if (err instanceof WorkbenchApiError && err.kind === 'offline') {
          transitionToOffline();
        }
      }
    },
    [isOnline, transitionToOffline]
  );

  const handleSelectCamera = useCallback(
    async (presetId: string) => {
      setActiveCamera(presetId);
      if (!isOnline) return;
      try {
        await setCameraView({ preset: presetId });
      } catch (err) {
        if (err instanceof WorkbenchApiError && err.kind === 'offline') {
          transitionToOffline();
        }
      }
    },
    [isOnline, transitionToOffline]
  );

  const handleTriggerRender = useCallback(
    async (preset: 'preview' | 'hero', cameraOverride?: string) => {
      if (!isOnline) return;
      const targetCam = cameraOverride || activeCamera;
      setIsRendering(true);
      setRenderStatusMsg({
        tone: 'progress',
        text: `Rendering ${preset === 'hero' ? '1280×720 Hero' : '640×360 Preview'} Cycles CPU (${targetCam})…`,
      });

      try {
        const res = await triggerRender({
          camera: targetCam,
          preset,
          width: preset === 'hero' ? 1280 : 640,
          height: preset === 'hero' ? 720 : 360,
          samples: preset === 'hero' ? 64 : 24,
          glare: true,
          denoise: true,
        });

        if (res.image_url) {
          const newPlate: RenderArtifact = {
            name: res.image_url.split('/').pop() || `${res.render_id}.png`,
            url: res.image_url,
            camera: res.camera,
            width: res.width,
            height: res.height,
            sha256: res.sha256,
            created_at: new Date().toISOString(),
            samples: res.samples,
          };
          setRenders((prev) => [newPlate, ...prev.filter((r) => r.url !== newPlate.url)]);
          setSelectedPlateUrl(newPlate.url);
        }

        setRenderStatusMsg({
          tone: 'ok',
          text: `Cycles render complete (${res.camera}, ${res.width}×${res.height}) in ${(res.duration_ms / 1000).toFixed(1)}s.`,
        });
      } catch (err) {
        if (err instanceof WorkbenchApiError && err.kind === 'busy') {
          setRenderStatusMsg({ tone: 'busy', text: err.message });
        } else if (err instanceof WorkbenchApiError && err.kind === 'offline') {
          transitionToOffline();
          setRenderStatusMsg({ tone: 'error', text: err.message });
        } else {
          setRenderStatusMsg({
            tone: 'error',
            text: err instanceof Error ? err.message : 'Render request failed.',
          });
        }
      } finally {
        setIsRendering(false);
      }
    },
    [activeCamera, isOnline, transitionToOffline]
  );

  const handleExport = async (format: 'glb' | 'blend') => {
    if (!isOnline) return;
    setIsExporting(format);
    try {
      const res = await exportSceneArtifact({
        format,
        output_name: format === 'glb' ? 'neon_elements_lab.glb' : 'neon_elements_lab.blend',
      });
      setLastExport({ ...res, format });
      if (format === 'glb' && res.download_url) {
        setGlbUrl(res.download_url);
        setGlbRevision((r) => r + 1);
      }
      setRenderStatusMsg({ tone: 'ok', text: `Exported .${format.toUpperCase()} artifact cleanly.` });
    } catch (err) {
      if (err instanceof WorkbenchApiError && err.kind === 'busy') {
        setRenderStatusMsg({ tone: 'busy', text: err.message });
      } else if (err instanceof WorkbenchApiError && err.kind === 'offline') {
        transitionToOffline();
        setRenderStatusMsg({ tone: 'error', text: err.message });
      } else {
        setRenderStatusMsg({
          tone: 'error',
          text: err instanceof Error ? err.message : `Failed to export .${format}.`,
        });
      }
    } finally {
      setIsExporting(null);
    }
  };

  const handleSelectPlateFromGallery = (plate: RenderArtifact, nextMode: StageViewMode) => {
    setSelectedPlateUrl(plate.url);
    setStageMode(nextMode);
    const stageEl = document.getElementById('stage');
    stageEl?.scrollIntoView({ behavior: 'smooth', block: 'start' });
  };

  return (
    <div className="workbench-app">
      {/* Top Instrument Header */}
      <header className="lab-header">
        <div className="header-brand">
          <GeminiSparkleIcon size={24} className="brand-sparkle" />
          <div className="brand-titles">
            <h1 className="brand-h1">Gemini Elements 3D: Gemini 4 Neon</h1>
            <span className="brand-cn">Blender MCP 实验台</span>
          </div>
        </div>

        <nav className="header-nav" aria-label="Workbench Sections">
          <a href="#stage" className="nav-link">3D Stage</a>
          <a href="#gallery" className="nav-link">Cycles Plates</a>
          <a href="#film" className="nav-link">20-Shot Film</a>
          <a href="#mcp" className="nav-link">MCP Inspector</a>
        </nav>

        <div className="header-status">
          <span
            className={`status-pill ${
              isOnline && health?.blender_connected
                ? 'pill-ok'
                : isOnline
                  ? 'pill-warn'
                  : 'pill-offline'
            }`}
          >
            <span className="status-dot" />
            {isOnline
              ? health?.blender_connected
                ? `Blender ${health.blender_version || '5.2'}`
                : 'API Online · Bridge Standby'
              : backendMode === 'probing'
                ? 'Probing API…'
                : 'Offline Demo'}
          </span>

          {isOnline && health?.oidn_available && (
            <span className="status-pill pill-neutral">OIDN</span>
          )}

          <span className={`status-pill ${wsStatus === 'connected' ? 'pill-ok' : 'pill-neutral'}`}>
            WS: {wsStatus}
          </span>

          <button
            id="btn-reconnect-backend"
            type="button"
            className="btn btn-mini btn-ghost"
            onClick={() => void connectBackend()}
            title="Re-probe /api/health and reconnect WebSocket"
          >
            <RefreshIcon size={13} />
            <span>Reconnect</span>
          </button>
        </div>
      </header>

      {/* Non-blocking Offline Demo Preview Banner */}
      {backendMode === 'offline' && (
        <div id="offline-demo-banner" className="offline-banner" role="status" aria-live="polite">
          <div className="offline-banner-text">
            <AlertIcon size={16} />
            <span>
              <strong>Backend Offline / Demo Preview</strong> — Interactive Three.js 4-station dark laboratory active locally. Start the Workbench API server (<code>python -m workbench_api</code>) and click Reconnect for live Blender 5.2 Cycles renders &amp; MCP execution.
            </span>
          </div>
          <button type="button" className="btn btn-mini btn-brass" onClick={() => void connectBackend()}>
            Reconnect
          </button>
        </div>
      )}

      <main className="lab-main">
        {/* Section 1: Hero 3D Viewport & Elemental Control Rack */}
        <section id="stage" className="stage-grid" aria-label="Interactive 3D Stage and Elemental Controls">
          <div className="stage-primary">
            <div className="stage-toolbar">
              <div className="mode-switcher" role="group" aria-label="Viewport Comparison Mode">
                <button
                  id="mode-btn-webgl"
                  type="button"
                  className={`mode-btn ${stageMode === 'webgl' ? 'is-active' : ''}`}
                  aria-pressed={stageMode === 'webgl'}
                  onClick={() => setStageMode('webgl')}
                >
                  <CubeIcon size={13} />
                  <span>WebGL 3D</span>
                </button>
                <button
                  id="mode-btn-split"
                  type="button"
                  className={`mode-btn ${stageMode === 'split' ? 'is-active' : ''}`}
                  aria-pressed={stageMode === 'split'}
                  onClick={() => setStageMode('split')}
                >
                  <SplitCompareIcon size={13} />
                  <span>Split Compare</span>
                </button>
                <button
                  id="mode-btn-cycles"
                  type="button"
                  className={`mode-btn ${stageMode === 'cycles' ? 'is-active' : ''}`}
                  aria-pressed={stageMode === 'cycles'}
                  onClick={() => setStageMode('cycles')}
                >
                  <LayersIcon size={13} />
                  <span>Cycles Plate</span>
                </button>
              </div>

              <div className="stage-tools-right">
                <button
                  id="btn-toggle-bloom"
                  type="button"
                  className={`chip-btn ${bloomEnabled ? 'is-active' : ''}`}
                  aria-pressed={bloomEnabled}
                  onClick={() => setBloomEnabled((b) => !b)}
                >
                  <SparklesIcon size={12} />
                  <span>Bloom {bloomEnabled ? 'ON' : 'OFF'}</span>
                </button>
                <button
                  id="btn-reset-camera"
                  type="button"
                  className="chip-btn"
                  onClick={() => {
                    setActiveCamera('hero_wide');
                    setResetSignal((n) => n + 1);
                  }}
                >
                  Reset View
                </button>
              </div>
            </div>

            <div className="stage-frame">
              <LabViewport3D
                stations={stations}
                activeCamera={activeCamera}
                glbUrl={glbUrl}
                glbRevision={glbRevision}
                bloomEnabled={bloomEnabled}
                resetSignal={resetSignal}
              />
              <CyclesStageOverlay
                mode={stageMode}
                plate={selectedPlate}
                splitPct={splitPct}
                onSplitChange={setSplitPct}
                onRequestRender={() => void handleTriggerRender('preview')}
                isOnline={isOnline}
                isRendering={isRendering}
              />
            </div>

            <CameraPresetBar activeCamera={activeCamera} onSelectCamera={(id) => void handleSelectCamera(id)} />

            <div className="bench-telemetry-strip" aria-label="Live 4-Station Physics Telemetry">
              <div className={`telemetry-cell ${stations.argon.enabled ? 'is-on' : ''}`}>
                <span className="telemetry-dot" style={{ backgroundColor: '#8a6bff' }} />
                <span className="telemetry-name">Argon (Ar)</span>
                <span className="mono-readout telemetry-val">
                  {stations.argon.enabled ? `${stations.argon.voltage_kv.toFixed(1)} kV · 4.2 Torr` : 'STANDBY'}
                </span>
              </div>
              <div className={`telemetry-cell ${stations.carbon.enabled ? 'is-on' : ''}`}>
                <span className="telemetry-dot" style={{ backgroundColor: '#ff9e2c' }} />
                <span className="telemetry-name">Carbon (CH₄)</span>
                <span className="mono-readout telemetry-val">
                  {stations.carbon.enabled ? `C₂ Swan · ${stations.carbon.intensity.toFixed(2)}×` : 'VALVE SHUT'}
                </span>
              </div>
              <div className={`telemetry-cell ${stations.hydrogen.enabled ? 'is-on' : ''}`}>
                <span className="telemetry-dot" style={{ backgroundColor: '#5c9dff' }} />
                <span className="telemetry-name">Hydrogen (H₂)</span>
                <span className="mono-readout telemetry-val">
                  {stations.hydrogen.enabled ? `Jet · ${stations.hydrogen.intensity.toFixed(2)}×` : 'VALVE SHUT'}
                </span>
              </div>
              <div className={`telemetry-cell ${stations.neon.enabled ? 'is-on' : ''}`}>
                <span className="telemetry-dot" style={{ backgroundColor: '#ff3520' }} />
                <span className="telemetry-name">Neon (Ne)</span>
                <span className="mono-readout telemetry-val">
                  {stations.neon.enabled ? `${stations.neon.voltage_kv.toFixed(1)} kV · 5.5 Torr` : 'UNLIT GLASS'}
                </span>
              </div>
            </div>
          </div>

          <ElementControls
            stations={stations}
            selectedPreset={selectedPreset}
            isOnline={isOnline}
            isBuilding={isBuilding}
            isRendering={isRendering}
            isExporting={isExporting}
            renderStatusMsg={renderStatusMsg}
            lastExport={lastExport}
            onSelectPreset={handleSelectPreset}
            onBuildScene={() => void handleBuildScene()}
            onStationLocalChange={handleStationLocalChange}
            onStationCommit={(el, patch) => void handleStationCommit(el, patch)}
            onTriggerRender={(preset) => void handleTriggerRender(preset)}
            onExport={(fmt) => void handleExport(fmt)}
          />
        </section>

        {/* Section 2: Cycles CPU Render Plates Gallery */}
        <RenderGallery
          renders={renders}
          selectedPlateUrl={selectedPlate?.url ?? null}
          stageMode={stageMode}
          isOnline={isOnline}
          isRendering={isRendering}
          onSelectPlate={handleSelectPlateFromGallery}
          onRenderShot={(cam) => void handleTriggerRender('hero', cam)}
        />

        {/* Section 3: 35.0s Reproduction Film & 20-Shot Storyboard */}
        <FilmPlayer
          filmUrl={filmUrl}
          onSelectShotCamera={(cam) => {
            setStageMode('webgl');
            void handleSelectCamera(cam);
          }}
        />

        {/* Section 4: Live MCP Tool Inspector & Audit Stream */}
        <McpInspector
          tools={mcpTools}
          auditFeed={auditFeed}
          isOnline={isOnline}
          wsStatus={wsStatus}
          onRefreshLogs={() => void refreshLogsFromServer()}
          onToolExecuted={(entry) =>
            setAuditFeed((prev) => mergeFeedItems(prev, [auditEntryToFeedItem(entry)]))
          }
        />
      </main>

      <footer className="lab-footer">
        <span>Gemini Elements 3D: Gemini 4 Neon — Blender MCP 实验台</span>
        <span className="mono-readout">
          Blender 5.2.5 LTS · MCP SDK v2 · Three.js ACESFilmic + Bloom · 4-Station Lab Bench
        </span>
      </footer>
    </div>
  );
}

export default function App() {
  return (
    <WorkbenchErrorBoundary>
      <WorkbenchShell />
    </WorkbenchErrorBoundary>
  );
}

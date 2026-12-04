import { STORYBOARD_SHOTS } from '../data/storyboard';
import { createDefaultStations } from '../data/mcpCatalog';

export type ElementId = 'argon' | 'carbon' | 'hydrogen' | 'neon';

export type LabPreset =
  | 'full_lit'
  | 'triptych_unlit_neon'
  | 'argon_solo'
  | 'all_off'
  | 'animated_20shot';

export type CameraPreset =
  | 'hero_wide'
  | 'triptych_maxres'
  | 'argon_closeup'
  | 'carbon_closeup'
  | 'hydrogen_closeup'
  | 'neon_closeup'
  | 'overhead'
  | 'S01'
  | 'S02'
  | 'S03'
  | 'S04'
  | 'S05'
  | 'S06'
  | 'S07'
  | 'S08'
  | 'S09'
  | 'S10'
  | 'S11'
  | 'S12'
  | 'S13'
  | 'S14'
  | 'S15'
  | 'S16'
  | 'S17'
  | 'S18'
  | 'S19';

export type ApiErrorKind = 'offline' | 'busy' | 'timeout' | 'validation' | 'server';

export class WorkbenchApiError extends Error {
  readonly kind: ApiErrorKind;
  readonly status: number | null;
  readonly detail: unknown;

  constructor(
    kind: ApiErrorKind,
    message: string,
    status: number | null = null,
    detail?: unknown
  ) {
    super(message);
    this.name = 'WorkbenchApiError';
    this.kind = kind;
    this.status = status;
    this.detail = detail;
  }
}

export interface HealthResponse {
  status: string;
  blender_connected: boolean;
  blender_version: string;
  daemon_pid: number | null;
  oidn_available: boolean;
  active_job: string | Record<string, unknown> | null;
  artifacts_dir: string;
  safe_mode?: boolean;
}

export interface StationState {
  enabled: boolean;
  intensity: number;
  voltage_kv: number;
  flame_turbulence: number;
}

export interface RenderArtifact {
  name: string;
  url: string;
  camera: string;
  width: number;
  height: number;
  sha256: string;
  created_at: string;
  samples?: number;
  frame?: number | null;
}

export interface ApiStoryboardShot {
  shot: string;
  act: string;
  start_frame: number;
  end_frame: number;
  start_sec: number;
  end_sec: number;
  duration_sec: number;
  camera: string;
  label: string;
  summary: string;
  audio_cue: string;
}

export interface SceneStateResponse {
  built: boolean;
  stations: Record<ElementId, StationState>;
  active_camera: string;
  cameras: string[];
  glb_url: string | null;
  blend_url: string | null;
  film_url: string | null;
  renders: RenderArtifact[];
  storyboard_shots: ApiStoryboardShot[];
}

export interface SceneBuildRequest {
  preset?: LabPreset;
  stations?: Partial<Record<ElementId, Partial<StationState>>>;
  export_glb?: boolean;
  reset_scene?: boolean;
}

export interface StationPatchRequest {
  enabled?: boolean;
  intensity?: number;
  voltage_kv?: number;
  flame_turbulence?: number;
  refresh_glb?: boolean;
}

export interface CameraRequest {
  preset?: CameraPreset | string;
  location?: [number, number, number];
  target?: [number, number, number];
  lens_mm?: number;
  dof_fstop?: number;
}

export interface CameraResponse {
  active_camera: string;
  raw?: unknown;
}

export interface RenderRequest {
  camera?: string;
  frame?: number;
  preset?: 'preview' | 'hero';
  width?: number;
  height?: number;
  samples?: number;
  glare?: boolean;
  denoise?: boolean;
}

export interface RenderResponse {
  render_id: string;
  image_url: string;
  duration_ms: number;
  camera: string;
  width: number;
  height: number;
  samples: number;
  sha256: string;
}

export interface ExportRequest {
  format: 'glb' | 'blend';
  output_name?: string;
}

export interface ExportResponse {
  download_url: string;
  bytes: number;
  sha256: string;
}

export interface McpToolAnnotations {
  readOnlyHint?: boolean;
  destructiveHint?: boolean;
  idempotentHint?: boolean;
  openWorldHint?: boolean;
}

export interface McpToolDefinition {
  name: string;
  title?: string;
  description?: string;
  inputSchema: {
    type?: string;
    title?: string;
    properties?: Record<string, Record<string, unknown>>;
    required?: string[];
  };
  annotations?: McpToolAnnotations;
}

export interface McpTextContent {
  type: 'text';
  text: string;
}

export interface McpImageContent {
  type: 'image';
  data: string;
  mimeType: string;
}

export type McpContentBlock =
  | McpTextContent
  | McpImageContent
  | { type: string; [key: string]: unknown };

export interface McpCallResponse {
  isError: boolean;
  content: McpContentBlock[];
  structuredContent: Record<string, unknown> | null;
  duration_ms: number;
}

export interface McpAuditLogEntry {
  id: string;
  timestamp: string;
  source: string;
  tool_name: string;
  arguments: Record<string, unknown>;
  is_error: boolean;
  duration_ms: number;
  error_message: string | null;
  summary: string;
}

export type WsEventType =
  | 'mcp_call'
  | 'render_progress'
  | 'render_complete'
  | 'scene_updated'
  | 'bridge_status';

export interface WsEventMessage {
  type: WsEventType | string;
  timestamp: string;
  payload: Record<string, unknown>;
}

export type WsConnectionStatus = 'idle' | 'connecting' | 'connected' | 'reconnecting' | 'offline';

const ELEMENTS: readonly ElementId[] = ['argon', 'carbon', 'hydrogen', 'neon'];

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function asString(value: unknown, fallback = ''): string {
  return typeof value === 'string' ? value : fallback;
}

function asNumber(value: unknown, fallback = 0): number {
  if (typeof value === 'number' && Number.isFinite(value)) return value;
  if (typeof value === 'string' && value.trim() !== '') {
    const parsed = Number(value);
    if (Number.isFinite(parsed)) return parsed;
  }
  return fallback;
}

function asBoolean(value: unknown, fallback = false): boolean {
  return typeof value === 'boolean' ? value : fallback;
}

/**
 * Normalize artifact URLs to clean same-origin root-relative `/artifacts/...` or `/api/...` paths,
 * rejecting protocol-relative URLs, backslashes, ASCII control chars, external origins, and path traversal escapes.
 */
export function toRelativeArtifactUrl(rawUrl: unknown): string | null {
  if (typeof rawUrl !== 'string') return null;
  if (/[\u0000-\u001f\u007f]/.test(rawUrl)) return null;

  const trimmed = rawUrl.trim();
  if (!trimmed) return null;
  if (trimmed.includes('\\') || trimmed.startsWith('//')) return null;

  const candidate = trimmed.startsWith('artifacts/') ? `/${trimmed}` : trimmed;

  try {
    const parsed = new URL(candidate, window.location.origin);
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') return null;
    if (parsed.origin !== window.location.origin) return null;
    if (parsed.pathname.startsWith('/artifacts/') || parsed.pathname.startsWith('/api/')) {
      return `${parsed.pathname}${parsed.search}`;
    }
  } catch {
    // Fall through to safe rejection
  }
  return null;
}

/**
 * Derive WebSocket endpoint dynamically from `window.location` — zero hardcoded hostnames or ports.
 */
export function buildWebSocketUrl(path = '/ws/events'): string {
  const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  const cleanPath = path.startsWith('/') ? path : `/${path}`;
  return `${proto}//${window.location.host}${cleanPath}`;
}

function extractErrorMessage(body: unknown, fallback: string): string {
  if (typeof body === 'string' && body.trim()) return body.trim();
  if (isRecord(body)) {
    if (typeof body.detail === 'string' && body.detail.trim()) return body.detail.trim();
    if (isRecord(body.detail) && typeof body.detail.message === 'string') return body.detail.message;
    if (typeof body.message === 'string' && body.message.trim()) return body.message.trim();
    if (typeof body.error === 'string' && body.error.trim()) return body.error.trim();
  }
  return fallback;
}

interface RequestOptions {
  method?: 'GET' | 'POST' | 'PATCH';
  body?: unknown;
  timeoutMs?: number;
  allowJsonErrorBody?: boolean;
}

async function requestJson(path: string, options: RequestOptions = {}): Promise<{ status: number; data: unknown }> {
  const { method = 'GET', body, timeoutMs = 8000, allowJsonErrorBody = false } = options;
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);

  let response: Response;
  try {
    response = await fetch(path, {
      method,
      headers: {
        Accept: 'application/json',
        ...(body !== undefined ? { 'Content-Type': 'application/json' } : {}),
      },
      body: body !== undefined ? JSON.stringify(body) : undefined,
      signal: controller.signal,
      cache: 'no-store',
    });
  } catch (err) {
    window.clearTimeout(timer);
    if (err instanceof DOMException && err.name === 'AbortError') {
      throw new WorkbenchApiError('timeout', `Request timed out after ${Math.round(timeoutMs / 1000)}s`, null);
    }
    throw new WorkbenchApiError('offline', 'Workbench backend is unreachable.', null);
  } finally {
    window.clearTimeout(timer);
  }

  const contentType = (response.headers.get('content-type') || '').toLowerCase();
  const isJson = contentType.includes('application/json') || contentType.includes('+json');

  let parsedBody: unknown = null;
  if (isJson) {
    try {
      parsedBody = await response.json();
    } catch {
      parsedBody = null;
    }
  } else {
    try {
      parsedBody = await response.text();
    } catch {
      parsedBody = null;
    }
  }

  if (response.status === 409) {
    throw new WorkbenchApiError(
      'busy',
      extractErrorMessage(
        parsedBody,
        'Render busy (HTTP 409): another Blender job is currently running. Please wait for completion.'
      ),
      409,
      parsedBody
    );
  }

  if (response.status === 502 || response.status === 503 || response.status === 504) {
    if (allowJsonErrorBody && isJson && isRecord(parsedBody) && ('isError' in parsedBody || 'content' in parsedBody)) {
      return { status: response.status, data: parsedBody };
    }
    throw new WorkbenchApiError(
      'offline',
      extractErrorMessage(parsedBody, `Backend unavailable (HTTP ${response.status}).`),
      response.status,
      parsedBody
    );
  }

  if (!response.ok) {
    if (allowJsonErrorBody && isJson && isRecord(parsedBody) && ('isError' in parsedBody || 'content' in parsedBody)) {
      return { status: response.status, data: parsedBody };
    }
    if (response.status === 404 && !isJson) {
      throw new WorkbenchApiError('offline', 'API endpoint not served by current host.', 404);
    }
    const kind: ApiErrorKind = response.status === 400 || response.status === 422 ? 'validation' : 'server';
    throw new WorkbenchApiError(
      kind,
      extractErrorMessage(parsedBody, `Request failed with HTTP ${response.status}.`),
      response.status,
      parsedBody
    );
  }

  if (!isJson) {
    // Guard against static preview SPA fallback returning 200 text/html for /api/* routes.
    throw new WorkbenchApiError(
      'offline',
      'Received non-JSON response from host (static preview mode without Workbench API).',
      response.status
    );
  }

  return { status: response.status, data: parsedBody };
}

function normalizeStationState(raw: unknown, fallback: StationState): StationState {
  if (!isRecord(raw)) return { ...fallback };
  return {
    enabled: asBoolean(raw.enabled, fallback.enabled),
    intensity: asNumber(raw.intensity, fallback.intensity),
    voltage_kv: asNumber(raw.voltage_kv, fallback.voltage_kv),
    flame_turbulence: asNumber(raw.flame_turbulence, fallback.flame_turbulence),
  };
}

function normalizeRenderArtifact(raw: unknown): RenderArtifact | null {
  if (!isRecord(raw)) return null;
  const url = toRelativeArtifactUrl(raw.url ?? raw.image_url);
  if (!url) return null;
  const name = asString(raw.name, url.split('/').pop() || 'render.png');
  return {
    name,
    url,
    camera: asString(raw.camera, 'hero_wide'),
    width: asNumber(raw.width, 1280),
    height: asNumber(raw.height, 720),
    sha256: asString(raw.sha256, ''),
    created_at: asString(raw.created_at ?? raw.modified_at, ''),
    samples: raw.samples !== undefined ? asNumber(raw.samples) : undefined,
    frame: typeof raw.frame === 'number' ? raw.frame : null,
  };
}

function normalizeStoryboardShots(raw: unknown): ApiStoryboardShot[] {
  if (Array.isArray(raw) && raw.length > 0) {
    const normalized: ApiStoryboardShot[] = [];
    for (const item of raw) {
      if (!isRecord(item)) continue;
      const shot = asString(item.shot ?? item.id);
      if (!shot) continue;
      const startFrame = asNumber(item.start_frame ?? item.frame_start ?? item.startFrame, 0);
      const endFrame = asNumber(item.end_frame ?? item.frame_end ?? item.endFrame, startFrame);
      const startSec = asNumber(item.start_sec ?? item.startSec, Number((startFrame / 24).toFixed(2)));
      const endSec = asNumber(item.end_sec ?? item.endSec, Number(((endFrame + 1) / 24).toFixed(2)));
      normalized.push({
        shot,
        act: asString(item.act, ''),
        start_frame: startFrame,
        end_frame: endFrame,
        start_sec: startSec,
        end_sec: endSec,
        duration_sec: asNumber(item.duration_sec ?? item.durationSec, Number((endSec - startSec).toFixed(2))),
        camera: asString(item.camera ?? item.cameraPreset, shot === 'S20' ? '' : shot),
        label: asString(item.label ?? item.title, shot),
        summary: asString(item.summary ?? item.description ?? item.visualDescription, ''),
        audio_cue: asString(item.audio_cue ?? item.audioCue, ''),
      });
    }
    if (normalized.length > 0) return normalized;
  }

  return STORYBOARD_SHOTS.map((s) => ({
    shot: s.id,
    act: s.act,
    start_frame: s.startFrame,
    end_frame: s.endFrame,
    start_sec: s.startSec,
    end_sec: s.endSec,
    duration_sec: s.durationSec,
    camera: s.cameraPreset ?? '',
    label: s.title,
    summary: s.visualDescription,
    audio_cue: s.audioCue,
  }));
}

export function normalizeHealth(raw: unknown): HealthResponse {
  const data = isRecord(raw) ? raw : {};
  return {
    status: asString(data.status, 'ok'),
    blender_connected: asBoolean(data.blender_connected, false),
    blender_version: asString(data.blender_version, ''),
    daemon_pid: typeof data.daemon_pid === 'number' ? data.daemon_pid : null,
    oidn_available: asBoolean(data.oidn_available, false),
    active_job:
      typeof data.active_job === 'string' || isRecord(data.active_job) ? data.active_job : null,
    artifacts_dir: asString(data.artifacts_dir, 'artifacts'),
    safe_mode: typeof data.safe_mode === 'boolean' ? data.safe_mode : undefined,
  };
}

export function normalizeScene(raw: unknown): SceneStateResponse {
  const data = isRecord(raw) ? raw : {};
  const defaults = createDefaultStations();
  const rawStations = isRecord(data.stations) ? data.stations : {};

  const stations: Record<ElementId, StationState> = {
    argon: normalizeStationState(rawStations.argon, defaults.argon),
    carbon: normalizeStationState(rawStations.carbon, defaults.carbon),
    hydrogen: normalizeStationState(rawStations.hydrogen, defaults.hydrogen),
    neon: normalizeStationState(rawStations.neon, defaults.neon),
  };

  const cameras: string[] = [];
  if (Array.isArray(data.cameras)) {
    for (const item of data.cameras) {
      if (typeof item === 'string' && item.trim()) {
        cameras.push(item.trim());
      } else if (isRecord(item) && typeof item.name === 'string' && item.name.trim()) {
        cameras.push(item.name.trim());
      }
    }
  }

  const renders: RenderArtifact[] = [];
  if (Array.isArray(data.renders)) {
    for (const item of data.renders) {
      const normalized = normalizeRenderArtifact(item);
      if (normalized) renders.push(normalized);
    }
  }

  return {
    built: asBoolean(data.built, false),
    stations,
    active_camera: asString(data.active_camera, 'hero_wide'),
    cameras,
    glb_url: toRelativeArtifactUrl(data.glb_url),
    blend_url: toRelativeArtifactUrl(data.blend_url),
    film_url: toRelativeArtifactUrl(data.film_url),
    renders,
    storyboard_shots: normalizeStoryboardShots(data.storyboard_shots),
  };
}

export function normalizeMcpTools(raw: unknown): McpToolDefinition[] {
  const list = Array.isArray(raw)
    ? raw
    : isRecord(raw) && Array.isArray(raw.tools)
      ? raw.tools
      : [];

  const tools: McpToolDefinition[] = [];
  for (const item of list) {
    if (!isRecord(item) || typeof item.name !== 'string') continue;
    const rawSchema = isRecord(item.inputSchema)
      ? item.inputSchema
      : isRecord(item.input_schema)
        ? item.input_schema
        : {};
    const rawAnnotations = isRecord(item.annotations) ? item.annotations : undefined;
    tools.push({
      name: item.name,
      title: typeof item.title === 'string' ? item.title : undefined,
      description: typeof item.description === 'string' ? item.description : undefined,
      inputSchema: {
        type: typeof rawSchema.type === 'string' ? rawSchema.type : 'object',
        title: typeof rawSchema.title === 'string' ? rawSchema.title : undefined,
        properties: isRecord(rawSchema.properties)
          ? (rawSchema.properties as Record<string, Record<string, unknown>>)
          : {},
        required: Array.isArray(rawSchema.required)
          ? rawSchema.required.filter((x): x is string => typeof x === 'string')
          : [],
      },
      annotations: rawAnnotations
        ? {
            readOnlyHint: asBoolean(rawAnnotations.readOnlyHint ?? rawAnnotations.read_only_hint, false),
            destructiveHint: asBoolean(rawAnnotations.destructiveHint ?? rawAnnotations.destructive_hint, false),
            idempotentHint: asBoolean(rawAnnotations.idempotentHint ?? rawAnnotations.idempotent_hint, false),
            openWorldHint: asBoolean(rawAnnotations.openWorldHint ?? rawAnnotations.open_world_hint, false),
          }
        : undefined,
    });
  }
  return tools;
}

export function normalizeMcpCall(raw: unknown): McpCallResponse {
  const data = isRecord(raw) ? raw : {};
  const rawContent = Array.isArray(data.content) ? data.content : [];
  const content: McpContentBlock[] = [];

  for (const block of rawContent) {
    if (!isRecord(block)) continue;
    const type = asString(block.type, 'text');
    if (type === 'image') {
      content.push({
        type: 'image',
        data: asString(block.data, ''),
        mimeType: asString(block.mimeType ?? block.mime_type, 'image/png'),
      });
    } else if (type === 'text') {
      content.push({
        type: 'text',
        text: asString(block.text, ''),
      });
    } else {
      content.push({ ...block, type });
    }
  }

  const structured = isRecord(data.structuredContent)
    ? data.structuredContent
    : isRecord(data.structured_content)
      ? data.structured_content
      : null;

  return {
    isError: asBoolean(data.isError ?? data.is_error, false),
    content,
    structuredContent: structured,
    duration_ms: asNumber(data.duration_ms ?? data.durationMs, 0),
  };
}

export function normalizeAuditLogEntry(raw: unknown, fallbackIdPrefix = 'audit'): McpAuditLogEntry | null {
  if (!isRecord(raw)) return null;
  const toolName = asString(raw.tool_name ?? raw.name ?? raw.tool, '');
  if (!toolName) return null;
  const timestamp = asString(raw.timestamp, new Date().toISOString());
  const id = asString(raw.id, `${fallbackIdPrefix}-${timestamp}-${toolName}`);
  const args = isRecord(raw.arguments) ? raw.arguments : {};
  const isError = asBoolean(raw.is_error ?? raw.isError, false);
  const errorMsg =
    typeof raw.error_message === 'string'
      ? raw.error_message
      : typeof raw.errorMessage === 'string'
        ? raw.errorMessage
        : null;
  return {
    id,
    timestamp,
    source: asString(raw.source, 'direct_api'),
    tool_name: toolName,
    arguments: args,
    is_error: isError,
    duration_ms: asNumber(raw.duration_ms ?? raw.durationMs, 0),
    error_message: errorMsg,
    summary: asString(raw.summary, isError ? errorMsg || 'Tool error' : 'OK'),
  };
}

export function normalizeMcpLogs(raw: unknown): McpAuditLogEntry[] {
  const list = Array.isArray(raw)
    ? raw
    : isRecord(raw) && Array.isArray(raw.logs)
      ? raw.logs
      : isRecord(raw) && Array.isArray(raw.entries)
        ? raw.entries
        : isRecord(raw) && Array.isArray(raw.items)
          ? raw.items
          : [];

  const out: McpAuditLogEntry[] = [];
  for (let i = 0; i < list.length; i += 1) {
    const entry = normalizeAuditLogEntry(list[i], `log-${i}`);
    if (entry) out.push(entry);
  }
  return out;
}

export async function getHealth(timeoutMs = 4000): Promise<HealthResponse> {
  const { data } = await requestJson('/api/health', { timeoutMs });
  return normalizeHealth(data);
}

export async function getScene(): Promise<SceneStateResponse> {
  const { data } = await requestJson('/api/scene', { timeoutMs: 8000 });
  return normalizeScene(data);
}

export async function buildScene(req: SceneBuildRequest): Promise<SceneStateResponse | Record<string, unknown>> {
  const { data } = await requestJson('/api/scene/build', {
    method: 'POST',
    body: req,
    timeoutMs: 180000,
  });
  if (isRecord(data) && isRecord(data.scene)) {
    return normalizeScene(data.scene);
  }
  if (isRecord(data) && 'stations' in data && 'built' in data) {
    return normalizeScene(data);
  }
  return isRecord(data) ? data : {};
}

export async function patchStation(
  element: ElementId,
  patch: StationPatchRequest,
  fallback: StationState
): Promise<StationState> {
  const { data } = await requestJson(`/api/stations/${element}`, {
    method: 'PATCH',
    body: patch,
    timeoutMs: 30000,
  });

  if (isRecord(data)) {
    if (isRecord(data.station)) {
      return normalizeStationState(data.station, fallback);
    }
    if (isRecord(data.stations) && isRecord(data.stations[element])) {
      return normalizeStationState(data.stations[element], fallback);
    }
    if ('enabled' in data || 'intensity' in data || 'voltage_kv' in data || 'flame_turbulence' in data) {
      return normalizeStationState(data, fallback);
    }
  }
  return {
    enabled: patch.enabled ?? fallback.enabled,
    intensity: patch.intensity ?? fallback.intensity,
    voltage_kv: patch.voltage_kv ?? fallback.voltage_kv,
    flame_turbulence: patch.flame_turbulence ?? fallback.flame_turbulence,
  };
}

export async function setCameraView(req: CameraRequest): Promise<CameraResponse> {
  const { data } = await requestJson('/api/camera', {
    method: 'POST',
    body: req,
    timeoutMs: 30000,
  });
  const active = isRecord(data)
    ? asString(data.active_camera ?? data.camera ?? data.preset, req.preset ?? 'hero_wide')
    : req.preset ?? 'hero_wide';
  return { active_camera: active, raw: data };
}

export async function triggerRender(req: RenderRequest): Promise<RenderResponse> {
  const { data } = await requestJson('/api/render', {
    method: 'POST',
    body: req,
    timeoutMs: 180000,
  });
  const obj = isRecord(data) ? data : {};
  const imageUrl = toRelativeArtifactUrl(obj.image_url ?? obj.url) || '';
  return {
    render_id: asString(obj.render_id, `render-${Date.now()}`),
    image_url: imageUrl,
    duration_ms: asNumber(obj.duration_ms, 0),
    camera: asString(obj.camera, req.camera ?? 'hero_wide'),
    width: asNumber(obj.width, req.width ?? 640),
    height: asNumber(obj.height, req.height ?? 360),
    samples: asNumber(obj.samples, req.samples ?? 24),
    sha256: asString(obj.sha256, ''),
  };
}

export async function exportSceneArtifact(req: ExportRequest): Promise<ExportResponse> {
  const { data } = await requestJson('/api/export', {
    method: 'POST',
    body: req,
    timeoutMs: 60000,
  });
  const obj = isRecord(data) ? data : {};
  const downloadUrl = toRelativeArtifactUrl(obj.download_url ?? obj.url) || '';
  return {
    download_url: downloadUrl,
    bytes: asNumber(obj.bytes, 0),
    sha256: asString(obj.sha256, ''),
  };
}

export async function getMcpTools(): Promise<McpToolDefinition[]> {
  const { data } = await requestJson('/api/mcp/tools', { timeoutMs: 8000 });
  return normalizeMcpTools(data);
}

export async function callMcpTool(
  name: string,
  args: Record<string, unknown>
): Promise<McpCallResponse> {
  const { data } = await requestJson('/api/mcp/call', {
    method: 'POST',
    body: { name, arguments: args },
    timeoutMs: 180000,
    allowJsonErrorBody: true,
  });
  return normalizeMcpCall(data);
}

export async function getMcpLogs(limit = 100): Promise<McpAuditLogEntry[]> {
  const clamped = Math.max(1, Math.min(500, Math.floor(limit)));
  const { data } = await requestJson(`/api/mcp/logs?limit=${clamped}`, { timeoutMs: 8000 });
  return normalizeMcpLogs(data);
}

export function isElementId(value: string): value is ElementId {
  return (ELEMENTS as readonly string[]).includes(value);
}

const BACKOFF_DELAYS_MS = [1000, 2000, 4000, 8000, 15000] as const;

export interface WorkbenchSocketCallbacks {
  onStatus: (status: WsConnectionStatus) => void;
  onEvent: (event: WsEventMessage) => void;
}

/**
 * Resilient WebSocket client for `/ws/events` with dynamic origin derivation,
 * bounded exponential backoff (1s -> 2s -> 4s -> 8s -> 15s, max 5 retries),
 * and zero `console.error` emissions.
 */
export class WorkbenchEventSocket {
  private ws: WebSocket | null = null;
  private reconnectTimer: number | null = null;
  private retryCount = 0;
  private closedManually = false;
  private readonly callbacks: WorkbenchSocketCallbacks;
  private readonly path: string;

  constructor(callbacks: WorkbenchSocketCallbacks, path = '/ws/events') {
    this.callbacks = callbacks;
    this.path = path;
  }

  connect(): void {
    this.closedManually = false;
    this.retryCount = 0;
    this.clearReconnectTimer();
    this.openSocket();
  }

  close(): void {
    this.closedManually = true;
    this.clearReconnectTimer();
    if (this.ws) {
      try {
        this.ws.onopen = null;
        this.ws.onmessage = null;
        this.ws.onerror = null;
        this.ws.onclose = null;
        this.ws.close(1000, 'Workbench unmount');
      } catch {
        // Ignore close race
      }
      this.ws = null;
    }
    this.callbacks.onStatus('idle');
  }

  private clearReconnectTimer(): void {
    if (this.reconnectTimer !== null) {
      window.clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
  }

  private openSocket(): void {
    if (this.closedManually) return;
    if (this.ws && (this.ws.readyState === WebSocket.OPEN || this.ws.readyState === WebSocket.CONNECTING)) {
      return;
    }

    this.callbacks.onStatus(this.retryCount === 0 ? 'connecting' : 'reconnecting');

    let socket: WebSocket;
    try {
      socket = new WebSocket(buildWebSocketUrl(this.path));
    } catch {
      this.scheduleReconnect();
      return;
    }

    this.ws = socket;

    socket.onopen = () => {
      this.retryCount = 0;
      this.callbacks.onStatus('connected');
    };

    socket.onmessage = (evt) => {
      if (typeof evt.data !== 'string') return;
      try {
        const parsed = JSON.parse(evt.data) as unknown;
        if (!isRecord(parsed) || typeof parsed.type !== 'string') return;
        const msg: WsEventMessage = {
          type: parsed.type,
          timestamp: asString(parsed.timestamp, new Date().toISOString()),
          payload: isRecord(parsed.payload) ? parsed.payload : {},
        };
        this.callbacks.onEvent(msg);
      } catch {
        // Ignore malformed non-JSON frames silently
      }
    };

    socket.onerror = () => {
      // Never log console.error; close handler manages bounded retry cleanly.
    };

    socket.onclose = () => {
      this.ws = null;
      if (this.closedManually) return;
      this.scheduleReconnect();
    };
  }

  private scheduleReconnect(): void {
    if (this.closedManually) return;
    if (this.retryCount >= BACKOFF_DELAYS_MS.length) {
      this.callbacks.onStatus('offline');
      return;
    }
    const baseDelay = BACKOFF_DELAYS_MS[this.retryCount];
    const jitter = Math.floor(Math.random() * 250);
    this.retryCount += 1;
    this.callbacks.onStatus('reconnecting');
    this.clearReconnectTimer();
    this.reconnectTimer = window.setTimeout(() => {
      this.reconnectTimer = null;
      this.openSocket();
    }, baseDelay + jitter);
  }
}

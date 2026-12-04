import { useEffect, useMemo, useRef, useState } from 'react';
import type {
  McpAuditLogEntry,
  McpCallResponse,
  McpImageContent,
  McpTextContent,
  McpToolDefinition,
  WsConnectionStatus,
} from '../api/client';
import { WorkbenchApiError, callMcpTool } from '../api/client';
import { CANONICAL_MCP_TOOLS, getDefaultArgsTemplate } from '../data/mcpCatalog';
import { AlertIcon, PlayIcon, RefreshIcon, TerminalIcon } from './Icons';

export interface LiveEventFeedItem {
  id: string;
  kind: 'mcp_call' | 'ws_event';
  timestamp: string;
  title: string;
  source: string;
  isError: boolean;
  durationMs?: number;
  summary: string;
  details: Record<string, unknown>;
}

export interface McpInspectorProps {
  tools: McpToolDefinition[];
  auditFeed: LiveEventFeedItem[];
  isOnline: boolean;
  wsStatus: WsConnectionStatus;
  onRefreshLogs: () => void;
  onToolExecuted?: (entry: McpAuditLogEntry) => void;
}

type FeedFilter = 'all' | 'mcp' | 'errors' | 'events';

interface ParsedErrorDetails {
  code: string | null;
  message: string;
  line: number | null;
  rule: string | null;
}

const SAFE_RASTER_IMAGE_MIME_RE = /^(image\/png|image\/jpeg|image\/jpg|image\/webp|image\/gif)$/i;
const SAFE_BASE64_DATA_RE = /^[A-Za-z0-9+/=\s]+$/;

function asRecordObj(value: unknown): Record<string, unknown> | null {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : null;
}

function extractMcpErrorDetails(response: McpCallResponse): ParsedErrorDetails {
  const sc = asRecordObj(response.structuredContent);
  if (sc) {
    const scDetails = asRecordObj(sc.details);
    const code =
      typeof sc.error_code === 'string'
        ? sc.error_code
        : typeof scDetails?.error_code === 'string'
          ? scDetails.error_code
          : null;
    const msg =
      typeof sc.message === 'string'
        ? sc.message
        : typeof sc.error === 'string'
          ? sc.error
          : typeof scDetails?.message === 'string'
            ? scDetails.message
            : '';
    const line =
      typeof sc.line === 'number'
        ? sc.line
        : typeof scDetails?.line === 'number'
          ? scDetails.line
          : null;
    const rule =
      typeof sc.rule === 'string'
        ? sc.rule
        : typeof scDetails?.rule === 'string'
          ? scDetails.rule
          : null;
    if (msg || code) {
      return { code, message: msg || 'MCP tool returned an error.', line, rule };
    }
  }

  for (const block of response.content) {
    if (block.type === 'text' && typeof (block as McpTextContent).text === 'string') {
      const rawText = (block as McpTextContent).text.trim();
      if (!rawText) continue;
      try {
        const parsed = asRecordObj(JSON.parse(rawText));
        if (parsed) {
          const parsedDetails = asRecordObj(parsed.details);
          return {
            code:
              typeof parsed.error_code === 'string'
                ? parsed.error_code
                : typeof parsedDetails?.error_code === 'string'
                  ? parsedDetails.error_code
                  : null,
            message:
              typeof parsed.message === 'string'
                ? parsed.message
                : typeof parsed.error === 'string'
                  ? parsed.error
                  : typeof parsedDetails?.message === 'string'
                    ? parsedDetails.message
                    : rawText,
            line:
              typeof parsed.line === 'number'
                ? parsed.line
                : typeof parsedDetails?.line === 'number'
                  ? parsedDetails.line
                  : null,
            rule:
              typeof parsed.rule === 'string'
                ? parsed.rule
                : typeof parsedDetails?.rule === 'string'
                  ? parsedDetails.rule
                  : null,
          };
        }
      } catch {
        return { code: null, message: rawText, line: null, rule: null };
      }
    }
  }

  return { code: null, message: 'MCP tool reported isError: true.', line: null, rule: null };
}

function formatResultOutput(response: McpCallResponse): string {
  if (response.structuredContent) {
    return JSON.stringify(response.structuredContent, null, 2);
  }
  const texts = response.content
    .filter((b): b is McpTextContent => b.type === 'text' && typeof b.text === 'string')
    .map((b) => {
      try {
        return JSON.stringify(JSON.parse(b.text), null, 2);
      } catch {
        return b.text;
      }
    });
  if (texts.length > 0) {
    return texts.join('\n\n');
  }
  return JSON.stringify(response, null, 2);
}

export function McpInspector({
  tools,
  auditFeed,
  isOnline,
  wsStatus,
  onRefreshLogs,
  onToolExecuted,
}: McpInspectorProps) {
  const effectiveTools = useMemo(
    () => (tools.length > 0 ? tools : [...CANONICAL_MCP_TOOLS]),
    [tools]
  );

  const [selectedToolName, setSelectedToolName] = useState<string>(effectiveTools[0]?.name ?? 'blender_health');
  const [argsText, setArgsText] = useState<string>(() =>
    effectiveTools[0] ? getDefaultArgsTemplate(effectiveTools[0]) : '{}'
  );
  const [isInvoking, setIsInvoking] = useState<boolean>(false);
  const [errorBanner, setErrorBanner] = useState<ParsedErrorDetails | null>(null);
  const [lastResult, setLastResult] = useState<McpCallResponse | null>(null);
  const [feedFilter, setFeedFilter] = useState<FeedFilter>('all');
  const wsStatusRef = useRef<WsConnectionStatus>(wsStatus);
  wsStatusRef.current = wsStatus;

  const selectedTool = useMemo(
    () => effectiveTools.find((t) => t.name === selectedToolName) ?? effectiveTools[0],
    [effectiveTools, selectedToolName]
  );

  useEffect(() => {
    if (!effectiveTools.some((t) => t.name === selectedToolName) && effectiveTools[0]) {
      setSelectedToolName(effectiveTools[0].name);
      setArgsText(getDefaultArgsTemplate(effectiveTools[0]));
    }
  }, [effectiveTools, selectedToolName]);

  const handleSelectTool = (nextName: string) => {
    setSelectedToolName(nextName);
    const nextTool = effectiveTools.find((t) => t.name === nextName);
    if (nextTool) {
      setArgsText(getDefaultArgsTemplate(nextTool));
    }
    setErrorBanner(null);
  };

  const handleFormatJson = () => {
    try {
      const parsed = JSON.parse(argsText || '{}') as unknown;
      if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) {
        setErrorBanner({
          code: 'INVALID_JSON',
          message: 'Invalid JSON arguments: expected a JSON object {...}.',
          line: null,
          rule: null,
        });
        return;
      }
      setArgsText(JSON.stringify(parsed, null, 2));
      setErrorBanner(null);
    } catch (err) {
      setErrorBanner({
        code: 'INVALID_JSON',
        message: `Invalid JSON arguments: ${err instanceof Error ? err.message : 'syntax error'}`,
        line: null,
        rule: null,
      });
    }
  };

  const handleInvoke = async () => {
    setErrorBanner(null);

    let parsedArgs: Record<string, unknown>;
    try {
      const raw = JSON.parse(argsText.trim() || '{}') as unknown;
      if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) {
        setErrorBanner({
          code: 'INVALID_JSON',
          message: 'Invalid JSON arguments: expected a JSON object {...}.',
          line: null,
          rule: null,
        });
        return;
      }
      parsedArgs = raw as Record<string, unknown>;
    } catch (err) {
      setErrorBanner({
        code: 'INVALID_JSON',
        message: `Invalid JSON arguments: ${err instanceof Error ? err.message : 'syntax error'}`,
        line: null,
        rule: null,
      });
      return;
    }

    // Never fake MCP tool execution when backend is offline!
    if (!isOnline) {
      setLastResult(null);
      setErrorBanner({
        code: 'BACKEND_OFFLINE',
        message:
          'Cannot execute MCP tool while backend is offline. Start the Workbench API server (python -m workbench_api) and click Reconnect.',
        line: null,
        rule: null,
      });
      return;
    }

    setIsInvoking(true);
    try {
      const result = await callMcpTool(selectedTool.name, parsedArgs);
      setLastResult(result);

      const parsedErr = result.isError ? extractMcpErrorDetails(result) : null;
      if (parsedErr) {
        setErrorBanner(parsedErr);
      }

      // Only append an optimistic local audit entry when WS is not connected;
      // while WS is connected, the authoritative server `mcp_call` broadcast populates the stream once.
      if (wsStatusRef.current !== 'connected') {
        onToolExecuted?.({
          id: `local-${Date.now()}-${selectedTool.name}`,
          timestamp: new Date().toISOString(),
          source: 'direct_api',
          tool_name: selectedTool.name,
          arguments: parsedArgs,
          is_error: result.isError,
          duration_ms: result.duration_ms,
          error_message: parsedErr ? parsedErr.message : null,
          summary: parsedErr ? parsedErr.message : `Returned ${result.content.length} block(s)`,
        });
      }
    } catch (err) {
      setLastResult(null);
      if (err instanceof WorkbenchApiError) {
        setErrorBanner({
          code: err.kind.toUpperCase(),
          message: err.message,
          line: null,
          rule: null,
        });
      } else {
        setErrorBanner({
          code: 'REQUEST_ERROR',
          message: err instanceof Error ? err.message : 'Failed to invoke MCP tool.',
          line: null,
          rule: null,
        });
      }
    } finally {
      setIsInvoking(false);
    }
  };

  const inlineImages = useMemo<McpImageContent[]>(() => {
    if (!lastResult) return [];
    const safe: McpImageContent[] = [];
    for (const b of lastResult.content) {
      if (b.type !== 'image' || typeof b.data !== 'string' || typeof b.mimeType !== 'string') {
        continue;
      }
      const mime = b.mimeType.trim();
      const data = b.data.trim();
      if (!data || !SAFE_RASTER_IMAGE_MIME_RE.test(mime) || !SAFE_BASE64_DATA_RE.test(data)) {
        continue;
      }
      safe.push({
        type: 'image',
        mimeType: mime.toLowerCase(),
        data: data.replace(/\s+/g, ''),
      });
    }
    return safe;
  }, [lastResult]);

  const filteredFeed = useMemo(() => {
    return auditFeed.filter((item) => {
      if (feedFilter === 'mcp') return item.kind === 'mcp_call';
      if (feedFilter === 'errors') return item.isError;
      if (feedFilter === 'events') return item.kind === 'ws_event';
      return true;
    });
  }, [auditFeed, feedFilter]);

  return (
    <section id="mcp" className="lab-section" aria-labelledby="mcp-heading">
      <div className="section-header">
        <div>
          <h2 id="mcp-heading" className="section-title">
            MCP Tool Inspector &amp; Live JSON-RPC Audit Stream
          </h2>
          <p className="section-subtitle">
            Inspect and execute all {effectiveTools.length} Blender MCP tools through <code>POST /api/mcp/call</code> with AST Safe Mode diagnostics, inline PNG render previews, and real-time <code>/ws/events</code> telemetry.
          </p>
        </div>
        <div className="section-meta-pills">
          <span className={`spec-tag ${isOnline ? 'tag-ok' : 'tag-warn'}`}>
            {isOnline ? 'Live MCP Catalog' : 'Reference Schema (Offline)'}
          </span>
          <span className="spec-tag">WS: {wsStatus}</span>
        </div>
      </div>

      <div className="mcp-layout">
        {/* Left: Tool Caller & Structured Output */}
        <div className="mcp-caller-card">
          <div className="mcp-tool-bar">
            <label className="mcp-label" htmlFor="mcp-tool-select">
              <TerminalIcon size={14} />
              <span>MCP Tool ({effectiveTools.length})</span>
            </label>
            <select
              id="mcp-tool-select"
              className="lab-select"
              value={selectedTool?.name ?? ''}
              onChange={(e) => handleSelectTool(e.target.value)}
            >
              {effectiveTools.map((tool) => (
                <option key={tool.name} value={tool.name}>
                  {tool.name}
                  {tool.title ? ` — ${tool.title}` : ''}
                </option>
              ))}
            </select>
          </div>

          {selectedTool && (
            <div className="mcp-tool-meta">
              <p className="mcp-tool-desc">{selectedTool.description || 'Blender MCP tool'}</p>
              <div className="mcp-annotations">
                {selectedTool.annotations?.readOnlyHint && <span className="ann-pill ann-ro">Read-Only</span>}
                {selectedTool.annotations?.idempotentHint && <span className="ann-pill ann-idem">Idempotent</span>}
                {selectedTool.annotations?.destructiveHint && <span className="ann-pill ann-dest">Destructive</span>}
                {(selectedTool.inputSchema?.required?.length ?? 0) > 0 && (
                  <span className="ann-pill ann-req">
                    Required: {selectedTool.inputSchema.required?.join(', ')}
                  </span>
                )}
              </div>
            </div>
          )}

          <div className="mcp-editor-block">
            <div className="mcp-editor-head">
              <label htmlFor="mcp-args-input" className="mcp-label">
                Arguments (JSON Object)
              </label>
              <button type="button" className="btn btn-mini btn-ghost" onClick={handleFormatJson}>
                Format JSON
              </button>
            </div>
            <textarea
              id="mcp-args-input"
              className="mcp-textarea"
              rows={6}
              spellCheck={false}
              value={argsText}
              onChange={(e) => setArgsText(e.target.value)}
              aria-label="MCP tool JSON arguments"
            />
          </div>

          <div className="mcp-invoke-row">
            <button
              id="btn-mcp-invoke"
              type="button"
              className="btn btn-primary"
              onClick={handleInvoke}
              disabled={isInvoking}
            >
              <PlayIcon size={12} />
              <span>{isInvoking ? 'Executing…' : `Invoke ${selectedTool?.name ?? 'Tool'}`}</span>
            </button>
            {lastResult && (
              <span className={`result-badge mono-readout ${lastResult.isError ? 'badge-err' : 'badge-ok'}`}>
                {lastResult.isError ? 'isError: true' : 'OK'} · {Math.round(lastResult.duration_ms)} ms
              </span>
            )}
          </div>

          {errorBanner && (
            <div className="mcp-error-banner" role="alert" aria-live="assertive">
              <AlertIcon size={16} />
              <div className="mcp-error-body">
                <div className="mcp-error-head">
                  <strong>{errorBanner.code ? `MCP Error (${errorBanner.code})` : 'MCP Execution Error'}</strong>
                  {errorBanner.line !== null && (
                    <span className="mono-readout">Line {errorBanner.line}</span>
                  )}
                  {errorBanner.rule && <span className="mono-readout">Rule: {errorBanner.rule}</span>}
                </div>
                <p className="mcp-error-msg">{errorBanner.message}</p>
              </div>
            </div>
          )}

          {inlineImages.length > 0 && (
            <div className="mcp-image-strip">
              {inlineImages.map((img, idx) => (
                <figure key={idx} className="mcp-image-figure">
                  <img
                    src={`data:${img.mimeType};base64,${img.data}`}
                    alt={`MCP inline preview ${idx + 1}`}
                    className="mcp-inline-img"
                  />
                  <figcaption className="mono-readout">Inline ImageContent ({img.mimeType})</figcaption>
                </figure>
              ))}
            </div>
          )}

          {lastResult && (
            <div className="mcp-result-box">
              <div className="mcp-result-head">
                <span>Response Payload</span>
                <span className="mono-readout">{lastResult.content.length} content block(s)</span>
              </div>
              <pre className="mcp-pre">{formatResultOutput(lastResult)}</pre>
            </div>
          )}
        </div>

        {/* Right: Live Streaming Audit Feed */}
        <div className="mcp-feed-card">
          <div className="mcp-feed-head">
            <div className="feed-filters" role="group" aria-label="Filter audit stream">
              {(
                [
                  ['all', 'All'],
                  ['mcp', 'MCP Calls'],
                  ['errors', 'Errors'],
                  ['events', 'WS Events'],
                ] as const
              ).map(([key, label]) => (
                <button
                  key={key}
                  type="button"
                  className={`chip-btn ${feedFilter === key ? 'is-active' : ''}`}
                  onClick={() => setFeedFilter(key)}
                >
                  {label}
                </button>
              ))}
            </div>
            <button
              type="button"
              className="btn btn-mini btn-ghost"
              onClick={onRefreshLogs}
              disabled={!isOnline}
              title="Reload GET /api/mcp/logs"
            >
              <RefreshIcon size={12} />
              <span>Sync</span>
            </button>
          </div>

          <div className="audit-list" role="log" aria-live="polite" aria-label="Live MCP and WebSocket Audit Stream">
            {filteredFeed.length === 0 ? (
              <div className="audit-empty">
                {isOnline
                  ? 'No audit events matching this filter yet. Invoke a tool or control a station to observe live traces.'
                  : 'Offline Demo Preview — live audit stream activates automatically once Workbench API is connected.'}
              </div>
            ) : (
              filteredFeed.map((entry) => (
                <details key={entry.id} className={`audit-item ${entry.isError ? 'is-error' : ''}`}>
                  <summary className="audit-summary">
                    <span className={`audit-dot ${entry.isError ? 'dot-err' : entry.kind === 'mcp_call' ? 'dot-ok' : 'dot-brass'}`} />
                    <span className="audit-title">{entry.title}</span>
                    <span className="audit-src mono-readout">{entry.source}</span>
                    {entry.durationMs !== undefined && (
                      <span className="audit-dur mono-readout">{Math.round(entry.durationMs)}ms</span>
                    )}
                    <span className="audit-time mono-readout">
                      {entry.timestamp.includes('T') ? entry.timestamp.slice(11, 19) : entry.timestamp}
                    </span>
                  </summary>
                  <div className="audit-body">
                    <p className="audit-desc">{entry.summary}</p>
                    <pre className="mcp-pre compact-pre">{JSON.stringify(entry.details, null, 2)}</pre>
                  </div>
                </details>
              ))
            )}
          </div>
        </div>
      </div>
    </section>
  );
}

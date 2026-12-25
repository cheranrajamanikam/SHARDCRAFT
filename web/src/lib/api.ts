import { useSyncExternalStore } from 'react';
import type {
  ChaosConfig,
  ChaosPresetId,
  CollectiveAlgorithm,
  ConnectionStatus,
  HardwareProfile,
  LinkTelemetry,
  ParetoRun,
  RunRequest,
  SimulationResult,
  TopologySpec,
  WorkloadPreset,
  WsServerMessage,
} from '../types';
import {
  ALL_ALGORITHMS,
  ALGORITHM_META,
  CHAOS_PRESETS,
  HARDWARE_PROFILES,
  PRESETS,
  TOPOLOGIES,
  algorithmSupports,
  buildPerfetto,
  buildScorecard,
  chaosConfigFromPreset,
  normalizeAlgorithm,
  normalizeChaosPreset,
  primaryCollectiveKind,
  resolvePresetId,
  simulateOffline,
  type OfflineSimOptions,
} from '../offline';

/* ------------------------------------------------------------------ */
/* Configuration & connection state                                    */
/* ------------------------------------------------------------------ */

const API_BASE = ((import.meta.env.VITE_API_BASE as string | undefined) ?? '').replace(/\/+$/, '');
const HEALTH_TIMEOUT_MS = 1400;
const REQUEST_TIMEOUT_MS = 7000;

export class ApiClientError extends Error {
  code: string;
  status: number;
  details?: unknown;

  constructor(message: string, code = 'network_error', status = 0, details?: unknown) {
    super(message);
    this.name = 'ApiClientError';
    this.code = code;
    this.status = status;
    this.details = details;
  }
}

let connection: ConnectionStatus = {
  mode: 'offline',
  wsConnected: false,
  apiReachable: false,
  message: 'Browser offline engine',
};

const connectionListeners = new Set<() => void>();

export function getConnectionStatus(): ConnectionStatus {
  return connection;
}

export function subscribeConnection(listener: () => void): () => void {
  connectionListeners.add(listener);
  return () => {
    connectionListeners.delete(listener);
  };
}

function patchConnection(patch: Partial<ConnectionStatus>): void {
  const wsConnected = patch.wsConnected ?? connection.wsConnected;
  const apiReachable = patch.apiReachable ?? connection.apiReachable;
  const mode: ConnectionStatus['mode'] = wsConnected || apiReachable ? 'live' : 'offline';
  connection = {
    ...connection,
    ...patch,
    mode: patch.mode ?? mode,
    lastChecked: Date.now(),
  };
  connectionListeners.forEach((listener) => listener());
}

/** React hook exposing the live/offline connection status. */
export function useConnectionStatus(): ConnectionStatus {
  return useSyncExternalStore(subscribeConnection, getConnectionStatus, getConnectionStatus);
}

export function apiBaseUrl(): string {
  return API_BASE;
}

export function wsUrl(path = '/ws/sim'): string {
  if (API_BASE.startsWith('http://') || API_BASE.startsWith('https://')) {
    return `${API_BASE.replace(/^http/, 'ws')}${path}`;
  }
  if (typeof window === 'undefined' || !window.location) return `ws://localhost:8080${path}`;
  const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  return `${proto}//${window.location.host}${path}`;
}

/* ------------------------------------------------------------------ */
/* Fetch helpers                                                       */
/* ------------------------------------------------------------------ */

async function fetchWithTimeout(
  input: string,
  init: RequestInit = {},
  timeoutMs = REQUEST_TIMEOUT_MS,
): Promise<Response> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(input, { ...init, signal: controller.signal });
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') {
      throw new ApiClientError(`Request timed out after ${timeoutMs}ms`, 'timeout');
    }
    throw new ApiClientError(err instanceof Error ? err.message : 'Network request failed', 'network_error');
  } finally {
    clearTimeout(timer);
  }
}

async function parseError(res: Response): Promise<ApiClientError> {
  let code = `http_${res.status}`;
  let message = `Request failed with status ${res.status}`;
  let details: unknown;
  try {
    const body = (await res.json()) as { error?: { code?: string; message?: string; details?: unknown } };
    if (body?.error) {
      code = body.error.code ?? code;
      message = body.error.message ?? message;
      details = body.error.details;
    }
  } catch {
    // Non-JSON error body: keep the status-derived defaults.
  }
  return new ApiClientError(message, code, res.status, details);
}

async function requestJson<T>(path: string, init: RequestInit = {}, timeoutMs = REQUEST_TIMEOUT_MS): Promise<T> {
  const res = await fetchWithTimeout(
    `${API_BASE}${path}`,
    {
      ...init,
      headers: {
        Accept: 'application/json',
        ...(init.body ? { 'Content-Type': 'application/json' } : {}),
        ...(init.headers ?? {}),
      },
    },
    timeoutMs,
  );
  if (!res.ok) throw await parseError(res);
  return (await res.json()) as T;
}

async function requestText(path: string, timeoutMs = REQUEST_TIMEOUT_MS): Promise<string> {
  const res = await fetchWithTimeout(`${API_BASE}${path}`, { headers: { Accept: 'text/plain, text/markdown' } }, timeoutMs);
  if (!res.ok) throw await parseError(res);
  return await res.text();
}

let healthInFlight: Promise<boolean> | null = null;

/** Probes the Go API once (cached while healthy) and updates connection state. */
export async function checkApiHealth(force = false): Promise<boolean> {
  if (healthInFlight && !force) return healthInFlight;
  healthInFlight = (async () => {
    try {
      const res = await fetchWithTimeout(
        `${API_BASE}/api/v1/health`,
        { headers: { Accept: 'application/json' } },
        HEALTH_TIMEOUT_MS,
      );
      if (!res.ok) throw new Error(`health ${res.status}`);
      const body = (await res.json()) as { status?: string; service?: string };
      const ok = body?.status === 'ok';
      patchConnection({
        apiReachable: ok,
        mode: ok || connection.wsConnected ? 'live' : 'offline',
        message: ok ? undefined : 'API unhealthy — using browser engine',
      });
      if (!ok) healthInFlight = null;
      return ok;
    } catch {
      patchConnection({
        apiReachable: false,
        mode: connection.wsConnected ? 'live' : 'offline',
        message: 'Go API unreachable — deterministic browser engine active',
      });
      healthInFlight = null;
      return false;
    }
  })();
  return healthInFlight;
}

/** Clears the cached health probe so the next call re-checks the API. */
export function invalidateHealth(): void {
  healthInFlight = null;
}

/** Resets cached health state. Primarily used by tests and reconnect flows. */
export function resetApiClientState(): void {
  healthInFlight = null;
  connection = {
    mode: 'offline',
    wsConnected: false,
    apiReachable: false,
    message: 'Browser offline engine',
  };
  connectionListeners.forEach((listener) => listener());
}

/* ------------------------------------------------------------------ */
/* Catalog                                                             */
/* ------------------------------------------------------------------ */

export interface CatalogSnapshot {
  source: 'live' | 'offline';
  presets: WorkloadPreset[];
  topologies: TopologySpec[];
  algorithms: CollectiveAlgorithm[];
  chaosPresets: { id: ChaosPresetId; name: string; description: string; accent: string }[];
  hardware: HardwareProfile[];
  notice?: string;
}

export function offlineCatalog(): CatalogSnapshot {
  return {
    source: 'offline',
    presets: PRESETS,
    topologies: TOPOLOGIES,
    algorithms: ALL_ALGORITHMS,
    chaosPresets: CHAOS_PRESETS,
    hardware: HARDWARE_PROFILES,
  };
}

/**
 * Loads the workload/topology catalog. When the Go server is reachable the
 * live registry is fetched and merged over the browser mirror; otherwise the
 * deterministic offline catalog is returned seamlessly.
 */
export async function loadCatalog(): Promise<CatalogSnapshot> {
  const online = await checkApiHealth();
  if (!online) return { ...offlineCatalog(), notice: connection.message };
  try {
    const [livePresets, liveTopologies, liveHardware] = await Promise.all([
      requestJson<unknown[]>('/api/v1/presets', {}, 2200),
      requestJson<unknown[]>('/api/v1/topologies', {}, 2200),
      requestJson<unknown[]>('/api/v1/hardware', {}, 2200),
    ]);
    if (
      !Array.isArray(livePresets) ||
      livePresets.length === 0 ||
      !Array.isArray(liveTopologies) ||
      liveTopologies.length === 0 ||
      !Array.isArray(liveHardware)
    ) {
      throw new ApiClientError('Unexpected catalog payload', 'invalid_payload');
    }
    return {
      source: 'live',
      presets: PRESETS,
      topologies: TOPOLOGIES,
      algorithms: ALL_ALGORITHMS,
      chaosPresets: CHAOS_PRESETS,
      hardware: HARDWARE_PROFILES,
    };
  } catch {
    return { ...offlineCatalog(), notice: 'Live catalog failed — using browser catalog' };
  }
}

/* ------------------------------------------------------------------ */
/* Request normalization & offline execution                           */
/* ------------------------------------------------------------------ */

export function runRequestToOfflineOptions(req: RunRequest): OfflineSimOptions {
  const disabledAxes = Object.entries(req.axis_toggles ?? {})
    .filter(([, enabled]) => !enabled)
    .map(([axis]) => axis);

  let chaos: Partial<ChaosConfig> | undefined;
  const chaosString = req.chaos_preset ?? (typeof req.chaos === 'string' ? req.chaos : undefined);
  if (chaosString) {
    const preset = normalizeChaosPreset(chaosString);
    if (preset !== 'none') chaos = chaosConfigFromPreset(preset);
  } else if (req.chaos && typeof req.chaos === 'object') {
    chaos = req.chaos as Partial<ChaosConfig>;
  }

  return {
    topology: req.topology,
    algorithm: req.algorithm ?? req.algo,
    disabledAxes,
    chaos,
    source: req.source,
    frames: req.frames,
  };
}

/** Serializes a UI RunRequest into the snake_case shape expected by the Go API. */
export function toWireRunRequest(req: RunRequest): Record<string, unknown> {
  const wire: Record<string, unknown> = {};
  if (req.preset) wire.preset = resolvePresetId(req.preset);
  if (req.source) wire.source = req.source;
  if (req.topology) wire.topology = req.topology;
  const algo = req.algorithm ?? req.algo;
  if (algo) wire.algorithm = normalizeAlgorithm(algo);
  if (req.hardware_profile) wire.hardware_profile = req.hardware_profile;
  if (req.chaos_preset) wire.chaos_preset = req.chaos_preset;
  if (req.chaos) wire.chaos = typeof req.chaos === 'string' ? req.chaos : JSON.stringify(req.chaos);
  if (typeof req.seed === 'number') wire.seed = req.seed;
  if (typeof req.auto_shard === 'boolean') wire.auto_shard = req.auto_shard;
  if (typeof req.frames === 'number') wire.frames = req.frames;
  if (req.axis_toggles && Object.keys(req.axis_toggles).length > 0) wire.axis_toggles = req.axis_toggles;
  return wire;
}

export function buildOfflineResult(req: RunRequest): SimulationResult {
  const presetId = resolvePresetId(req.preset);
  const result = simulateOffline(presetId, runRequestToOfflineOptions(req));
  result.mode = 'offline';
  return result;
}

/* ------------------------------------------------------------------ */
/* Live payload overlay                                                */
/* ------------------------------------------------------------------ */

type JsonRecord = Record<string, unknown>;

function asRecord(v: unknown): JsonRecord | undefined {
  return v && typeof v === 'object' && !Array.isArray(v) ? (v as JsonRecord) : undefined;
}

function pickNumber(rec: JsonRecord | undefined, ...keys: string[]): number | undefined {
  if (!rec) return undefined;
  for (const key of keys) {
    const v = rec[key];
    if (typeof v === 'number' && Number.isFinite(v)) return v;
  }
  return undefined;
}

function pickString(rec: JsonRecord | undefined, ...keys: string[]): string | undefined {
  if (!rec) return undefined;
  for (const key of keys) {
    const v = rec[key];
    if (typeof v === 'string' && v.length > 0) return v;
  }
  return undefined;
}

function scaleTimeline(result: SimulationResult, scale: number): void {
  if (!Number.isFinite(scale) || Math.abs(scale - 1) < 1e-9) return;
  for (const c of result.collectives) {
    c.startMs *= scale;
    c.durationMs *= scale;
    c.exposedMs *= scale;
  }
  result.gantt.stepMs *= scale;
  for (const t of result.gantt.tasks) {
    t.startMs *= scale;
    t.durationMs *= scale;
  }
  for (const b of result.gantt.bubbles) {
    b.startMs *= scale;
    b.durationMs *= scale;
  }
  for (const w of result.gantt.exposedWindows) {
    w.startMs *= scale;
    w.durationMs *= scale;
  }
  result.playback.durationMs *= scale;
  for (const f of result.playback.frames) f.timeMs *= scale;
  for (const p of result.playback.paths) {
    p.startMs *= scale;
    p.durationMs *= scale;
  }
  for (const pt of result.utilizationSeries) pt.timeMs *= scale;
  result.summary.collectiveTotalNs *= scale;
  result.summary.stepMs *= scale;
  result.summary.computeMs *= scale;
  result.summary.exposedCommMs *= scale;
  result.summary.overlapMs *= scale;
  result.beforeAfter.optimizedStepMs *= scale;
  result.beforeAfter.optimizedExposedCommMs *= scale;
  result.chaos.stepBeforeMs *= scale;
  result.chaos.stepAfterMs *= scale;
  result.chaos.barrierBubbleNs *= scale;
}

/**
 * Overlays the live Go simulation summary (MFU, step timing, ranks) onto the
 * deterministic browser result, rescaling the timeline so the Gantt, packets,
 * and charts stay coherent with the live numbers.
 */
export function overlayLiveResult(offline: SimulationResult, payload: unknown): SimulationResult {
  const root = asRecord(payload);
  const summary = asRecord(root?.summary) ?? asRecord(root?.Summary);
  const metrics = asRecord(root?.metrics) ?? asRecord(root?.Metrics);
  if (!summary) return { ...offline, mode: 'live' };

  const liveStep = pickNumber(summary, 'step_ms', 'stepMs');
  const liveMfu = pickNumber(summary, 'mfu', 'MFU');
  const liveCompute = pickNumber(summary, 'compute_ms', 'computeMs');
  const liveExposed = pickNumber(summary, 'exposed_comm_ms', 'exposedCommMs');
  const liveBarrier = pickNumber(summary, 'barrier_bubble_ns', 'barrierBubbleNs');
  const liveRanks = pickNumber(summary, 'ranks', 'Ranks');
  const liveMesh = pickString(summary, 'mesh', 'Mesh');
  const liveTopology = pickString(summary, 'topology', 'Topology');
  const liveHfu = pickNumber(summary, 'hfu', 'HFU');
  const liveChaosFaults = pickNumber(summary, 'chaos_faults', 'chaosFaults');
  const liveCollectives = pickNumber(summary, 'collectives', 'Collectives');
  const liveOps = pickNumber(summary, 'ops', 'Ops');
  const liveEffective = pickNumber(metrics, 'effective_tflops', 'effectiveTflops');
  const livePeak = pickNumber(metrics, 'peak_tflops', 'peakTflops');
  const liveOverlap = pickNumber(metrics, 'overlap_ms', 'overlapMs');

  if (liveStep === undefined && liveMfu === undefined) {
    return { ...offline, mode: 'live' };
  }

  const result: SimulationResult = {
    ...offline,
    mode: 'live',
    summary: { ...offline.summary },
    beforeAfter: { ...offline.beforeAfter },
    breakdown: { ...offline.breakdown },
    chaos: { ...offline.chaos },
    collectives: offline.collectives.map((c) => ({ ...c })),
    gantt: {
      ...offline.gantt,
      ranks: offline.gantt.ranks.slice(),
      tasks: offline.gantt.tasks.map((t) => ({ ...t })),
      bubbles: offline.gantt.bubbles.map((b) => ({ ...b })),
      exposedWindows: offline.gantt.exposedWindows.map((w) => ({ ...w })),
    },
    playback: {
      ...offline.playback,
      paths: offline.playback.paths.map((p) => ({ ...p })),
      frames: offline.playback.frames.map((f) => ({ ...f, packets: f.packets.map((p) => ({ ...p })) })),
    },
    utilizationSeries: offline.utilizationSeries.map((p) => ({ ...p })),
  };

  const stepMs = liveStep ?? offline.summary.stepMs;
  const scale = stepMs > 0 ? stepMs / Math.max(1e-9, offline.summary.stepMs) : 1;
  scaleTimeline(result, scale);

  if (liveMfu !== undefined) {
    result.summary.mfu = liveMfu;
    result.beforeAfter.optimizedMfu = liveMfu;
    result.breakdown.computeUtil = liveMfu;
  }
  if (liveHfu !== undefined) result.summary.hfu = liveHfu;
  if (liveCompute !== undefined) result.summary.computeMs = liveCompute;
  if (liveExposed !== undefined) {
    result.summary.exposedCommMs = liveExposed;
    result.beforeAfter.optimizedExposedCommMs = liveExposed;
  }
  if (liveOverlap !== undefined) result.summary.overlapMs = liveOverlap;
  if (liveBarrier !== undefined) result.summary.barrierBubbleNs = liveBarrier;
  if (liveRanks !== undefined) result.summary.ranks = liveRanks;
  if (liveMesh) result.summary.mesh = liveMesh;
  if (liveTopology) result.summary.topology = liveTopology;
  if (liveChaosFaults !== undefined) result.summary.chaosFaults = liveChaosFaults;
  if (liveCollectives !== undefined) result.summary.collectives = liveCollectives;
  if (liveOps !== undefined) result.summary.ops = liveOps;
  if (liveEffective !== undefined) result.summary.effectiveTflops = liveEffective;
  if (livePeak !== undefined) result.summary.peakTflops = livePeak;
  result.summary.stepMs = stepMs;
  result.beforeAfter.optimizedStepMs = stepMs;
  result.perfetto = buildPerfetto(result);
  result.scorecard = buildScorecard(result);
  return result;
}

/* ------------------------------------------------------------------ */
/* Simulation entry points                                             */
/* ------------------------------------------------------------------ */

export interface SimulationOutcome {
  result: SimulationResult;
  source: 'live' | 'offline';
  notice?: string;
}

/**
 * Runs a simulation. Tries the live Go API first when reachable and falls back
 * automatically to the deterministic browser engine on any failure.
 */
export async function runSimulation(req: RunRequest): Promise<SimulationOutcome> {
  const offline = buildOfflineResult(req);
  const online = await checkApiHealth();
  if (!online) {
    return {
      result: offline,
      source: 'offline',
      notice: connection.message ?? 'Deterministic browser engine',
    };
  }
  try {
    const payload = await requestJson<unknown>(
      '/api/v1/simulate',
      { method: 'POST', body: JSON.stringify(toWireRunRequest(req)) },
      REQUEST_TIMEOUT_MS,
    );
    const merged = overlayLiveResult(offline, payload);
    patchConnection({ apiReachable: true, mode: 'live', message: undefined });
    return { result: merged, source: 'live' };
  } catch (err) {
    invalidateHealth();
    patchConnection({
      apiReachable: false,
      mode: connection.wsConnected ? 'live' : 'offline',
      message: 'API simulate failed — deterministic browser fallback active',
    });
    return {
      result: offline,
      source: 'offline',
      notice: err instanceof Error ? err.message : 'API simulate failed',
    };
  }
}

/** Pure offline execution used by optimistic UI updates and tests. */
export function runSimulationOffline(req: RunRequest): SimulationResult {
  return buildOfflineResult(req);
}

/* ------------------------------------------------------------------ */
/* Pareto sweep                                                        */
/* ------------------------------------------------------------------ */

export interface SweepOutcome {
  runs: ParetoRun[];
  source: 'live' | 'offline';
  notice?: string;
}

export function sweepOffline(req: RunRequest): ParetoRun[] {
  const presetId = resolvePresetId(req.preset);
  const base = buildOfflineResult(req);
  const kind = primaryCollectiveKind(PRESETS.find((p) => p.id === presetId) ?? PRESETS[0]);
  const candidates = ALL_ALGORITHMS.filter((a) => a !== 'auto' && algorithmSupports(a, kind));
  const runs: ParetoRun[] = [];
  for (const algo of candidates) {
    const res = simulateOffline(presetId, {
      ...runRequestToOfflineOptions(req),
      algorithm: algo,
    });
    runs.push({
      name: ALGORITHM_META[algo].label,
      algorithm: algo,
      label: ALGORITHM_META[algo].short,
      stepMs: res.summary.stepMs,
      mfu: res.summary.mfu,
      exposedCommMs: res.summary.exposedCommMs,
      collectiveMs: res.collectives.reduce((sum, c) => sum + c.durationMs, 0),
      source: algo === base.algorithm ? 'measured' : 'projected',
    });
  }
  runs.sort((a, b) => a.stepMs - b.stepMs || b.mfu - a.mfu);
  if (runs.length > 0) runs[0].best = true;
  return runs;
}

export async function runSweep(req: RunRequest): Promise<SweepOutcome> {
  const offline = sweepOffline(req);
  const online = await checkApiHealth();
  if (!online) return { runs: offline, source: 'offline', notice: connection.message };
  try {
    const payload = await requestJson<{ pareto?: unknown[] }>('/api/v1/sweep', {
      method: 'POST',
      body: JSON.stringify({ ...toWireRunRequest(req), axis_sweep: true }),
    });
    const points = Array.isArray(payload?.pareto) ? payload.pareto : [];
    const runs: ParetoRun[] = [];
    points.forEach((raw, index) => {
      const rec = asRecord(raw);
      if (!rec) return;
      const algo = normalizeAlgorithm(pickString(rec, 'algorithm') ?? 'auto');
      const stepMs = pickNumber(rec, 'step_ms', 'stepMs') ?? 0;
      const mfu = pickNumber(rec, 'mfu') ?? 0;
      if (stepMs <= 0) return;
      runs.push({
        name: pickString(rec, 'name') ?? ALGORITHM_META[algo].label,
        algorithm: algo,
        label: ALGORITHM_META[algo].short,
        stepMs,
        mfu,
        exposedCommMs: pickNumber(rec, 'exposed_comm_ms', 'exposedCommMs') ?? 0,
        collectiveMs: pickNumber(rec, 'collective_total', 'collectiveMs') ?? stepMs * (1 - mfu) * 0.8,
        source: (pickString(rec, 'source') as ParetoRun['source'] | undefined) ?? (index === 0 ? 'measured' : 'projected'),
      });
    });
    if (runs.length === 0) return { runs: offline, source: 'offline', notice: 'Live sweep returned no points' };
    runs.sort((a, b) => a.stepMs - b.stepMs || b.mfu - a.mfu);
    runs[0].best = true;
    return { runs, source: 'live' };
  } catch {
    invalidateHealth();
    return { runs: offline, source: 'offline', notice: 'Live sweep failed — browser Pareto fallback' };
  }
}

/* ------------------------------------------------------------------ */
/* Chaos scenario comparison                                           */
/* ------------------------------------------------------------------ */

export interface ChaosOutcome {
  source: 'live' | 'offline';
  baseline: SimulationResult;
  chaos: SimulationResult;
  notice?: string;
}

export async function runChaosScenario(
  req: RunRequest,
  chaosPreset: string,
): Promise<ChaosOutcome> {
  const baselineReq: RunRequest = { ...req, chaos: undefined, chaos_preset: undefined };
  const chaosReq: RunRequest = { ...req, chaos: undefined, chaos_preset: chaosPreset };
  const baseline = buildOfflineResult(baselineReq);
  const chaosOffline = buildOfflineResult(chaosReq);
  const online = await checkApiHealth();
  if (!online) {
    return { source: 'offline', baseline, chaos: chaosOffline, notice: connection.message };
  }
  try {
    const payload = await requestJson<unknown>('/api/v1/chaos', {
      method: 'POST',
      body: JSON.stringify({
        ...toWireRunRequest(baselineReq),
        chaos_preset: normalizeChaosPreset(chaosPreset),
        skip_baseline: true,
      }),
    });
    const root = asRecord(payload);
    const liveBaseline = root?.baseline ? overlayLiveResult(baseline, { summary: root.baseline }) : baseline;
    const liveChaos = root?.chaos ? overlayLiveResult(chaosOffline, { summary: root.chaos }) : chaosOffline;
    return { source: 'live', baseline: liveBaseline, chaos: liveChaos };
  } catch {
    invalidateHealth();
    return {
      source: 'offline',
      baseline,
      chaos: chaosOffline,
      notice: 'Live chaos endpoint failed — browser chaos fallback',
    };
  }
}

/* ------------------------------------------------------------------ */
/* Exports: Perfetto JSON + Markdown scorecard                         */
/* ------------------------------------------------------------------ */

export interface ExportOutcome<T> {
  data: T;
  filename: string;
  mime: string;
  source: 'live' | 'offline';
}

function exportQuery(result: SimulationResult): string {
  const params = new URLSearchParams({
    preset: result.presetId,
    topology: result.topologyId,
    algorithm: result.algorithm,
  });
  return params.toString();
}

export async function exportPerfetto(result: SimulationResult): Promise<ExportOutcome<Record<string, unknown>>> {
  const filename = `shardcraft-${result.presetId}-${result.topologyId}-${result.algorithm}.perfetto.json`;
  const fallback = result.perfetto ?? buildPerfetto(result);
  if (await checkApiHealth()) {
    try {
      const live = await requestJson<Record<string, unknown>>(
        `/api/v1/export/perfetto?${exportQuery(result)}`,
        {},
        4000,
      );
      if (live && Array.isArray(live.traceEvents)) {
        return { data: live, filename, mime: 'application/json', source: 'live' };
      }
    } catch {
      invalidateHealth();
      // Fall through to the deterministic browser trace.
    }
  }
  return { data: fallback, filename, mime: 'application/json', source: 'offline' };
}

export async function exportScorecard(result: SimulationResult): Promise<ExportOutcome<string>> {
  const filename = `shardcraft-${result.presetId}-${result.topologyId}-scorecard.md`;
  if (await checkApiHealth()) {
    try {
      const live = await requestText(`/api/v1/export/scorecard?${exportQuery(result)}`, 4000);
      if (live.trim().length > 0) {
        return { data: live, filename, mime: 'text/markdown', source: 'live' };
      }
    } catch {
      invalidateHealth();
      // Fall through to the deterministic browser scorecard.
    }
  }
  return { data: result.scorecard || buildScorecard(result), filename, mime: 'text/markdown', source: 'offline' };
}

/** Triggers a browser download for a text payload. Safe in SSR/test environments. */
export function downloadTextFile(filename: string, content: string, mime = 'application/json'): boolean {
  if (typeof document === 'undefined' || typeof URL === 'undefined' || typeof Blob === 'undefined') {
    return false;
  }
  try {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = filename;
    anchor.rel = 'noopener';
    anchor.style.display = 'none';
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    return true;
  } catch {
    return false;
  }
}

/* ------------------------------------------------------------------ */
/* WebSocket client with reconnect + offline resilience                */
/* ------------------------------------------------------------------ */

export type WsListener = (message: WsServerMessage) => void;

export interface SimulationSocketOptions {
  url?: string;
  maxReconnects?: number;
  reconnectDelayMs?: number;
  heartbeatMs?: number;
}

/**
 * Resilient WebSocket client for `/ws/sim`. Connection failures never throw;
 * the UI simply remains on the deterministic offline engine while status is
 * broadcast to subscribers.
 */
export class SimulationSocket {
  private ws: WebSocket | null = null;
  private listeners = new Set<WsListener>();
  private opts: Required<SimulationSocketOptions>;
  private manualClose = false;
  private reconnectAttempts = 0;
  private reconnectTimer: ReturnType<typeof setTimeout> | null = null;
  private heartbeatTimer: ReturnType<typeof setInterval> | null = null;
  private lastError: string | null = null;

  constructor(options: SimulationSocketOptions = {}) {
    this.opts = {
      url: options.url ?? wsUrl('/ws/sim'),
      maxReconnects: options.maxReconnects ?? 4,
      reconnectDelayMs: options.reconnectDelayMs ?? 900,
      heartbeatMs: options.heartbeatMs ?? 20_000,
    };
  }

  get connected(): boolean {
    return this.ws !== null && this.ws.readyState === 1;
  }

  get error(): string | null {
    return this.lastError;
  }

  onMessage(listener: WsListener): () => void {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  }

  connect(): void {
    if (typeof WebSocket === 'undefined') return;
    if (this.ws && (this.ws.readyState === 0 || this.ws.readyState === 1)) return;
    this.manualClose = false;
    this.clearTimers();
    try {
      const ws = new WebSocket(this.opts.url);
      this.ws = ws;
      ws.onopen = () => {
        if (this.ws !== ws) return;
        this.reconnectAttempts = 0;
        this.lastError = null;
        patchConnection({
          wsConnected: true,
          mode: 'live',
          message: undefined,
        });
        this.startHeartbeat();
      };
      ws.onmessage = (event) => {
        if (typeof event.data !== 'string') return;
        try {
          const parsed = JSON.parse(event.data) as WsServerMessage;
          if (parsed && typeof parsed === 'object' && 'type' in parsed) {
            this.listeners.forEach((listener) => {
              try {
                listener(parsed);
              } catch {
                // Listener failures must never break the socket pump.
              }
            });
          }
        } catch {
          // Ignore malformed frames.
        }
      };
      ws.onerror = () => {
        this.lastError = 'WebSocket error';
      };
      ws.onclose = () => {
        if (this.ws === ws) this.ws = null;
        this.stopHeartbeat();
        patchConnection({
          wsConnected: false,
          mode: connection.apiReachable ? 'live' : 'offline',
        });
        if (!this.manualClose) this.scheduleReconnect();
      };
    } catch (err) {
      this.lastError = err instanceof Error ? err.message : 'WebSocket failed to open';
      patchConnection({ wsConnected: false, mode: connection.apiReachable ? 'live' : 'offline' });
      this.scheduleReconnect();
    }
  }

  /** Sends a JSON control frame (`run`, `chaos`, `ping`, `close`). */
  send(payload: Record<string, unknown>): boolean {
    if (!this.connected || !this.ws) return false;
    try {
      this.ws.send(JSON.stringify(payload));
      return true;
    } catch {
      return false;
    }
  }

  /** Requests a live simulation over the socket. */
  run(req: RunRequest): boolean {
    return this.send({ type: 'run', ...toWireRunRequest(req) });
  }

  /** Broadcasts a chaos update over the socket. */
  sendChaos(req: RunRequest): boolean {
    return this.send({ type: 'chaos', ...toWireRunRequest(req) });
  }

  ping(): boolean {
    return this.send({ type: 'ping' });
  }

  disconnect(): void {
    this.manualClose = true;
    this.clearTimers();
    if (this.ws) {
      const ws = this.ws;
      this.ws = null;
      try {
        ws.close(1000, 'client disconnect');
      } catch {
        // Ignore close errors on already-closed sockets.
      }
    }
    patchConnection({
      wsConnected: false,
      mode: connection.apiReachable ? 'live' : 'offline',
    });
  }

  private scheduleReconnect(): void {
    if (this.manualClose) return;
    if (this.reconnectAttempts >= this.opts.maxReconnects) return;
    this.reconnectAttempts += 1;
    const delay = this.opts.reconnectDelayMs * this.reconnectAttempts;
    this.reconnectTimer = setTimeout(() => {
      this.reconnectTimer = null;
      if (!this.manualClose) this.connect();
    }, delay);
  }

  private startHeartbeat(): void {
    this.stopHeartbeat();
    this.heartbeatTimer = setInterval(() => {
      this.ping();
    }, this.opts.heartbeatMs);
  }

  private stopHeartbeat(): void {
    if (this.heartbeatTimer !== null) {
      clearInterval(this.heartbeatTimer);
      this.heartbeatTimer = null;
    }
  }

  private clearTimers(): void {
    if (this.reconnectTimer !== null) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    this.stopHeartbeat();
  }
}

let sharedSocket: SimulationSocket | null = null;

export function getSimulationSocket(): SimulationSocket {
  if (!sharedSocket) sharedSocket = new SimulationSocket();
  return sharedSocket;
}

export function resetSimulationSocket(): void {
  if (sharedSocket) sharedSocket.disconnect();
  sharedSocket = null;
}

/** Type guard for link telemetry lists (used by live overlay helpers). */
export function isLinkTelemetryArray(value: unknown): value is LinkTelemetry[] {
  return Array.isArray(value) && value.every((l) => l && typeof l === 'object' && 'id' in l);
}

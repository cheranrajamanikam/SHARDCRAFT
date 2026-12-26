import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  SimulationSocket,
  checkApiHealth,
  exportPerfetto,
  exportScorecard,
  getConnectionStatus,
  invalidateHealth,
  loadCatalog,
  offlineCatalog,
  overlayLiveResult,
  resetApiClientState,
  runSimulation,
  runSimulationOffline,
  runSweep,
  subscribeConnection,
  toWireRunRequest,
  wsUrl,
} from './api';
import { PRESETS } from '../offline';

function jsonResponse(body: unknown, status = 200): Response {
  return {
    ok: status >= 200 && status < 300,
    status,
    json: async () => body,
    text: async () => JSON.stringify(body),
  } as unknown as Response;
}

function textResponse(text: string, status = 200): Response {
  return {
    ok: status >= 200 && status < 300,
    status,
    json: async () => ({ text }),
    text: async () => text,
  } as unknown as Response;
}

const REQ = { preset: 'llama-405b', topology: 'nvl72', algorithm: 'pat' } as const;

beforeEach(() => {
  resetApiClientState();
  vi.restoreAllMocks();
});

afterEach(() => {
  resetApiClientState();
  vi.unstubAllGlobals();
});

describe('offline catalog and health fallback', () => {
  it('exposes a complete deterministic offline catalog', () => {
    const catalog = offlineCatalog();
    expect(catalog.source).toBe('offline');
    expect(catalog.presets).toHaveLength(12);
    expect(catalog.presets).toEqual(PRESETS);
    expect(catalog.topologies.length).toBeGreaterThanOrEqual(4);
    expect(catalog.algorithms).toContain('pat');
    expect(catalog.chaosPresets.some((p) => p.id === 'moe-hot-expert')).toBe(true);
    expect(catalog.hardware.length).toBeGreaterThan(0);
  });

  it('marks healthy live API, caches probe, and notifies subscribers', async () => {
    const fetchMock = vi.fn(async () => jsonResponse({ status: 'ok', service: 'shardcraft' }));
    vi.stubGlobal('fetch', fetchMock);
    const listener = vi.fn();
    const unsubscribe = subscribeConnection(listener);

    await expect(checkApiHealth(true)).resolves.toBe(true);
    expect(getConnectionStatus().mode).toBe('live');
    expect(getConnectionStatus().apiReachable).toBe(true);
    expect(getConnectionStatus().wsConnected).toBe(false);
    expect(listener).toHaveBeenCalledTimes(1);
    expect(fetchMock).toHaveBeenCalledTimes(1);

    await expect(checkApiHealth()).resolves.toBe(true);
    expect(fetchMock).toHaveBeenCalledTimes(1);

    invalidateHealth();
    await expect(checkApiHealth()).resolves.toBe(true);
    expect(fetchMock).toHaveBeenCalledTimes(2);
    unsubscribe();
  });

  it('falls back to offline mode when the Go API is unreachable', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => {
      throw new Error('connect ECONNREFUSED');
    }));
    await expect(checkApiHealth()).resolves.toBe(false);
    const status = getConnectionStatus();
    expect(status.mode).toBe('offline');
    expect(status.apiReachable).toBe(false);
    expect(status.message).toBeTruthy();

    const catalog = await loadCatalog();
    expect(catalog.source).toBe('offline');
    expect(catalog.presets).toHaveLength(12);
    expect(catalog.notice).toBeTruthy();
  });

  it('loads the live catalog when all catalog endpoints respond', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes('/api/v1/health')) return jsonResponse({ status: 'ok' });
        if (url.includes('/api/v1/presets')) return jsonResponse([{ id: 'llama-405b' }]);
        if (url.includes('/api/v1/topologies')) return jsonResponse([{ id: 'nvl72' }]);
        if (url.includes('/api/v1/hardware')) return jsonResponse([{ id: 'gb300' }]);
        return jsonResponse({}, 404);
      }),
    );
    const catalog = await loadCatalog();
    expect(catalog.source).toBe('live');
    expect(catalog.presets).toHaveLength(12);
    expect(catalog.notice).toBeUndefined();
  });
});

describe('runSimulation automatic offline fallback', () => {
  it('serves the offline engine when health checks fail', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => {
      throw new Error('offline');
    }));
    const outcome = await runSimulation(REQ);
    expect(outcome.source).toBe('offline');
    expect(outcome.notice).toBeTruthy();
    expect(outcome.result.mode).toBe('offline');
    expect(outcome.result.presetId).toBe('llama-405b');
    expect(outcome.result.summary.mfu).toBeGreaterThan(0);
  });

  it('overlays live Go summary values when the API is healthy', async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.includes('/api/v1/health')) return jsonResponse({ status: 'ok' });
      if (url.includes('/api/v1/simulate')) {
        expect(init?.method).toBe('POST');
        const sent = JSON.parse(String(init?.body));
        expect(sent.preset).toBe('llama-405b');
        expect(sent.algorithm).toBe('pat');
        return jsonResponse({
          summary: {
            step_ms: 2,
            compute_ms: 0.84,
            exposed_comm_ms: 0.7,
            mfu: 0.42,
            hfu: 0.58,
            ranks: 72,
            mesh: 'data=4 x tensor=8 x pipeline=2',
            collectives: 5,
            barrier_bubble_ns: 1000,
          },
          metrics: { effective_tflops: 945, peak_tflops: 2250, overlap_ms: 0.3 },
        });
      }
      return jsonResponse({}, 404);
    });
    vi.stubGlobal('fetch', fetchMock);

    const outcome = await runSimulation(REQ);
    expect(outcome.source).toBe('live');
    expect(outcome.result.mode).toBe('live');
    expect(outcome.result.id).toMatch(/^llama-405b-nvl72-pat-/);
    expect(outcome.result.summary.mfu).toBe(0.42);
    expect(outcome.result.summary.stepMs).toBe(2);
    expect(outcome.result.summary.effectiveTflops).toBe(945);
    expect(outcome.result.summary.ranks).toBe(72);
    expect(outcome.result.beforeAfter.optimizedMfu).toBe(0.42);
    expect(outcome.result.scorecard).toContain('Architecture & MFU Scorecard');
    expect(getConnectionStatus().mode).toBe('live');
  });

  it('falls back to offline when the live simulate request fails', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes('/api/v1/health')) return jsonResponse({ status: 'ok' });
        return jsonResponse({ error: { code: 'compile_error', message: 'boom' } }, 500);
      }),
    );
    const outcome = await runSimulation(REQ);
    expect(outcome.source).toBe('offline');
    expect(outcome.result.mode).toBe('offline');
    expect(outcome.notice).toBeTruthy();
    expect(getConnectionStatus().apiReachable).toBe(false);
    expect(getConnectionStatus().mode).toBe('offline');
  });

  it('rescales the offline timeline in overlayLiveResult without mutating input', () => {
    const offline = runSimulationOffline(REQ);
    const beforeStep = offline.summary.stepMs;
    const beforeCollectives = offline.collectives.map((c) => c.durationMs);
    const merged = overlayLiveResult(offline, {
      summary: { step_ms: beforeStep * 2, mfu: 0.5, ranks: 72 },
    });
    expect(merged.id).toBe(offline.id);
    expect(merged.mode).toBe('live');
    expect(merged.summary.stepMs).toBeCloseTo(beforeStep * 2, 5);
    expect(merged.summary.mfu).toBe(0.5);
    expect(merged.collectives[0].durationMs).toBeCloseTo(beforeCollectives[0] * 2, 5);
    expect(offline.summary.stepMs).toBe(beforeStep);
    expect(overlayLiveResult(offline, {}).mode).toBe('live');
  });
});

describe('exports, sweeps, request serialization and socket', () => {
  it('falls back to deterministic Perfetto and scorecard exports offline', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => {
      throw new Error('offline');
    }));
    const result = runSimulationOffline(REQ);
    const perfetto = await exportPerfetto(result);
    expect(perfetto.source).toBe('offline');
    expect(perfetto.mime).toBe('application/json');
    expect(Array.isArray(perfetto.data.traceEvents)).toBe(true);

    const scorecard = await exportScorecard(result);
    expect(scorecard.source).toBe('offline');
    expect(scorecard.filename).toMatch(/scorecard\.md$/);
    expect(scorecard.data).toContain('Architecture & MFU Scorecard');
  });

  it('prefers live Perfetto and scorecard endpoints when reachable', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL) => {
        const url = String(input);
        if (url.includes('/api/v1/health')) return jsonResponse({ status: 'ok' });
        if (url.includes('/api/v1/export/perfetto')) {
          return jsonResponse({ traceEvents: [{ name: 'live-trace', ph: 'X' }] });
        }
        if (url.includes('/api/v1/export/scorecard')) return textResponse('# Live Scorecard');
        return jsonResponse({}, 404);
      }),
    );
    const result = runSimulationOffline(REQ);
    const perfetto = await exportPerfetto(result);
    expect(perfetto.source).toBe('live');
    expect(perfetto.data.traceEvents).toHaveLength(1);
    const scorecard = await exportScorecard(result);
    expect(scorecard.source).toBe('live');
    expect(scorecard.data).toBe('# Live Scorecard');
  });

  it('runs sweeps offline with Pareto ordering', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => {
      throw new Error('offline');
    }));
    const outcome = await runSweep(REQ);
    expect(outcome.source).toBe('offline');
    expect(outcome.runs.length).toBeGreaterThanOrEqual(2);
    expect(outcome.runs[0].best).toBe(true);
    expect(outcome.notice).toBeTruthy();
  });

  it('serializes UI requests into snake_case wire payloads', () => {
    const wire = toWireRunRequest({
      preset: 'deepseek',
      topology: 'nvl72',
      algorithm: 'pairwise-alltoall',
      chaos_preset: 'moe-hot-expert',
      axis_toggles: { data: true, expert: false },
      frames: 48,
      seed: 7,
    });
    expect(wire.preset).toBe('deepseek-moe');
    expect(wire.algorithm).toBe('pairwise-alltoall');
    expect(wire.chaos_preset).toBe('moe-hot-expert');
    expect(wire.axis_toggles).toEqual({ data: true, expert: false });
    expect(wire.frames).toBe(48);
    expect(wire.seed).toBe(7);
  });

  it('drives connection state and frames through SimulationSocket', () => {
    class FakeWebSocket {
      static instances: FakeWebSocket[] = [];
      url: string;
      readyState = 0;
      onopen: (() => void) | null = null;
      onmessage: ((event: { data: string }) => void) | null = null;
      onerror: (() => void) | null = null;
      onclose: (() => void) | null = null;
      sent: string[] = [];
      closed = false;
      constructor(url: string) {
        this.url = url;
        FakeWebSocket.instances.push(this);
      }
      send(data: string) {
        this.sent.push(data);
      }
      close() {
        this.closed = true;
        this.readyState = 3;
      }
    }
    vi.stubGlobal('WebSocket', FakeWebSocket as unknown as typeof WebSocket);

    const socket = new SimulationSocket({ url: 'ws://localhost/ws/sim', heartbeatMs: 60_000, maxReconnects: 0 });
    expect(wsUrl('/ws/sim')).toContain('/ws/sim');
    expect(socket.send({ type: 'ping' })).toBe(false);
    socket.connect();
    const ws = FakeWebSocket.instances[0];
    expect(ws.url).toBe('ws://localhost/ws/sim');
    ws.readyState = 1;
    ws.onopen?.();
    expect(socket.connected).toBe(true);
    expect(getConnectionStatus().wsConnected).toBe(true);
    expect(getConnectionStatus().mode).toBe('live');

    const frames: unknown[] = [];
    const off = socket.onMessage((msg) => frames.push(msg));
    ws.onmessage?.({ data: JSON.stringify({ type: 'hello', service: 'shardcraft', protocol: 1, presets: [] }) });
    ws.onmessage?.({ data: 'not-json' });
    expect(frames).toHaveLength(1);
    expect(frames[0]).toMatchObject({ type: 'hello', service: 'shardcraft' });

    expect(socket.run(REQ)).toBe(true);
    expect(JSON.parse(ws.sent[0])).toMatchObject({ type: 'run', preset: 'llama-405b' });
    expect(socket.ping()).toBe(true);
    off();
    socket.disconnect();
    expect(socket.connected).toBe(false);
    expect(getConnectionStatus().wsConnected).toBe(false);
    expect(getConnectionStatus().mode).toBe('offline');
  });
});

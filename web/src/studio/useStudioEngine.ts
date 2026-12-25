import { useCallback, useEffect, useMemo, useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import {
  ALL_ALGORITHMS,
  CHAOS_PRESETS,
  PRESETS,
  TOPOLOGIES,
  chaosConfigFromPreset,
  classifyChaosPreset,
  isChaosActive,
  mergeChaosConfig,
  normalizeAlgorithm,
  normalizeChaosPreset,
  normalizeTopologyId,
  resolvePresetId,
} from '../offline';
import {
  runSimulation,
  runSimulationOffline,
  runSweep,
  useConnectionStatus,
} from '../lib/api';
import type { ConnectionStatus } from '../types';
import type {
  ChaosConfig,
  ChaosPresetId,
  CollectiveAlgorithm,
  ParetoRun,
  RunRequest,
  SimulationResult,
  TopologyId,
} from '../types';
import { isStudioView } from './types';
import type { CameraPreset, StudioView } from './types';

export interface StudioEngine {
  presetId: string;
  topologyId: TopologyId;
  algorithm: CollectiveAlgorithm;
  chaosPreset: ChaosPresetId;
  chaosConfig: ChaosConfig;
  disabledAxes: string[];
  view: StudioView;
  result: SimulationResult;
  source: 'offline' | 'live';
  notice?: string;
  loadingLive: boolean;
  repropagating: boolean;
  paretoRuns: ParetoRun[];
  paretoSource: 'offline' | 'live';
  sweeping: boolean;
  sweepPareto: () => void;
  connection: ConnectionStatus;
  playbackTimeMs: number;
  playing: boolean;
  speed: number;
  selectedChip: number | null;
  selectedLinkId: string | null;
  cameraPreset: CameraPreset;
  setPreset: (id: string) => void;
  setTopology: (id: string) => void;
  setAlgorithm: (algo: string) => void;
  setChaosPreset: (preset: string) => void;
  updateChaos: (patch: Partial<ChaosConfig>) => void;
  toggleAxis: (axis: string) => void;
  resetAxes: () => void;
  setView: (view: StudioView) => void;
  setPlaybackTime: (timeMs: number) => void;
  setPlaying: (playing: boolean) => void;
  togglePlaying: () => void;
  setSpeed: (speed: number) => void;
  selectChip: (chip: number | null) => void;
  selectLink: (linkId: string | null) => void;
  setCameraPreset: (preset: CameraPreset) => void;
  refreshLive: () => void;
  reloadToken: number;
}

function initialDisabledAxes(param: string | null): string[] {
  if (!param) return [];
  return param
    .split(',')
    .map((s) => s.trim().toLowerCase())
    .filter(Boolean);
}

/**
 * Central Studio engine hook. Owns catalog selections, URL deep-link sync,
 * instantaneous offline re-simulation with seamless live-API overlay, axis
 * toggles, chaos configuration, selection, camera preset, and playback clock.
 */
export function useStudioEngine(): StudioEngine {
  const [searchParams, setSearchParams] = useSearchParams();
  const connection = useConnectionStatus();
  const [reloadToken, setReloadToken] = useState(0);

  const [presetId, setPresetId] = useState<string>(() => resolvePresetId(searchParams.get('preset')));
  const [topologyId, setTopologyId] = useState<TopologyId>(() => {
    const preset = PRESETS.find((p) => p.id === resolvePresetId(searchParams.get('preset'))) ?? PRESETS[0];
    return normalizeTopologyId(searchParams.get('topology') ?? preset.topology);
  });
  const [algorithm, setAlgorithmState] = useState<CollectiveAlgorithm>(() => {
    const preset = PRESETS.find((p) => p.id === resolvePresetId(searchParams.get('preset'))) ?? PRESETS[0];
    return normalizeAlgorithm(searchParams.get('algorithm') ?? preset.algorithm);
  });
  const [chaosPreset, setChaosPresetState] = useState<ChaosPresetId>(() =>
    normalizeChaosPreset(searchParams.get('chaos')),
  );
  const [chaosConfig, setChaosConfig] = useState<ChaosConfig>(() =>
    chaosConfigFromPreset(normalizeChaosPreset(searchParams.get('chaos'))),
  );
  const [disabledAxes, setDisabledAxes] = useState<string[]>(() =>
    initialDisabledAxes(searchParams.get('axis')),
  );
  const [view, setViewState] = useState<StudioView>(() => {
    const v = searchParams.get('view');
    return isStudioView(v) ? v : 'mesh';
  });

  const initialPreset = useMemo(
    () => PRESETS.find((p) => p.id === presetId) ?? PRESETS[0],
    [presetId],
  );
  const activeAxes = useMemo(() => initialPreset.mesh.axes.map((a) => a.name), [initialPreset]);

  const request = useMemo<RunRequest>(() => {
    const axisToggles: Record<string, boolean> = {};
    for (const axis of activeAxes) axisToggles[axis] = !disabledAxes.includes(axis);
    return {
      preset: presetId,
      topology: topologyId,
      algorithm,
      chaos: isChaosActive(chaosConfig) ? chaosConfig : undefined,
      axis_toggles: axisToggles,
    };
  }, [presetId, topologyId, algorithm, chaosConfig, disabledAxes, activeAxes]);

  const chaosKey = JSON.stringify(chaosConfig);
  const disabledKey = disabledAxes.join(',');
  const requestKey = `${presetId}|${topologyId}|${algorithm}|${chaosKey}|${disabledKey}|${reloadToken}`;

  const [result, setResult] = useState<SimulationResult>(() => runSimulationOffline(request));
  const [source, setSource] = useState<'offline' | 'live'>('offline');
  const [notice, setNotice] = useState<string | undefined>(undefined);
  const [loadingLive, setLoadingLive] = useState(false);
  const [repropagating, setRepropagating] = useState(false);
  const [paretoOverride, setParetoOverride] = useState<ParetoRun[] | null>(null);
  const [paretoSource, setParetoSource] = useState<'offline' | 'live'>('offline');
  const [sweeping, setSweeping] = useState(false);

  // Instant offline re-simulation + debounced live overlay.
  useEffect(() => {
    const offline = runSimulationOffline(request);
    setResult(offline);
    setSource('offline');
    setNotice(undefined);
    setPlaybackTimeMs(0);
    setRepropagating(true);
    setParetoOverride(null);
    setParetoSource('offline');
    const repropTimer = window.setTimeout(() => setRepropagating(false), 520);

    let cancelled = false;
    setLoadingLive(true);
    const timer = window.setTimeout(() => {
      runSimulation(request)
        .then((outcome) => {
          if (cancelled) return;
          setResult((prev) => (prev.id === offline.id ? outcome.result : prev));
          setSource(outcome.source);
          setNotice(outcome.notice);
        })
        .catch(() => {
          /* offline result is already displayed */
        })
        .finally(() => {
          if (!cancelled) setLoadingLive(false);
        });
    }, 90);

    return () => {
      cancelled = true;
      window.clearTimeout(timer);
      window.clearTimeout(repropTimer);
    };
    // request is rebuilt from the primitive keys below
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [requestKey]);

  // Keep deep links in sync with cockpit state.
  useEffect(() => {
    const next = new URLSearchParams();
    next.set('preset', presetId);
    next.set('topology', topologyId);
    next.set('algorithm', algorithm);
    if (chaosPreset !== 'none') next.set('chaos', chaosPreset);
    if (view !== 'mesh') next.set('view', view);
    if (disabledAxes.length > 0) next.set('axis', disabledAxes.join(','));
    const current = searchParams.toString();
    const desired = next.toString();
    if (current !== desired) {
      setSearchParams(next, { replace: true });
    }
  }, [presetId, topologyId, algorithm, chaosPreset, view, disabledAxes, searchParams, setSearchParams]);

  // Selection, camera and playback state.
  const [selectedChip, setSelectedChip] = useState<number | null>(0);
  const [selectedLinkId, setSelectedLinkId] = useState<string | null>(null);
  const [cameraPreset, setCameraPreset] = useState<CameraPreset>('isometric');
  const [playing, setPlayingState] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [playbackTimeMs, setPlaybackTimeMs] = useState(0);

  const duration = Math.max(1e-6, result.playback.durationMs || result.summary.stepMs || 1);

  // Playback clock: rAF-driven, paused when reduced-motion or tab hidden.
  useEffect(() => {
    if (!playing) return;
    let raf = 0;
    let last = typeof performance !== 'undefined' ? performance.now() : Date.now();
    const tick = (now: number) => {
      const dt = Math.min(120, Math.max(0, now - last));
      last = now;
      setPlaybackTimeMs((prev) => {
        const next = prev + dt * speed;
        if (next >= duration) return next % duration;
        return next;
      });
      raf = window.requestAnimationFrame(tick);
    };
    raf = window.requestAnimationFrame(tick);
    return () => window.cancelAnimationFrame(raf);
  }, [playing, speed, duration]);

  const setPreset = useCallback((id: string) => {
    const resolved = resolvePresetId(id);
    const preset = PRESETS.find((p) => p.id === resolved) ?? PRESETS[0];
    setPresetId(preset.id);
    setTopologyId(preset.topology);
    setAlgorithmState(preset.algorithm);
    setDisabledAxes([]);
    setPlaybackTimeMs(0);
    setPlayingState(false);
  }, []);

  const setTopology = useCallback((id: string) => {
    setTopologyId(normalizeTopologyId(id));
    setPlaybackTimeMs(0);
  }, []);

  const setAlgorithm = useCallback((algo: string) => {
    setAlgorithmState(normalizeAlgorithm(algo));
    setPlaybackTimeMs(0);
  }, []);

  const setChaosPreset = useCallback((presetInput: string) => {
    const preset = normalizeChaosPreset(presetInput);
    setChaosPresetState(preset);
    setChaosConfig(chaosConfigFromPreset(preset));
  }, []);

  const updateChaos = useCallback((patch: Partial<ChaosConfig>) => {
    setChaosConfig((prev) => {
      const next = mergeChaosConfig({ ...prev, ...patch });
      setChaosPresetState(classifyChaosPreset(next));
      return next;
    });
  }, []);

  const toggleAxis = useCallback(
    (axis: string) => {
      setDisabledAxes((prev) =>
        prev.includes(axis) ? prev.filter((a) => a !== axis) : [...prev, axis],
      );
      setPlaybackTimeMs(0);
    },
    [],
  );

  const resetAxes = useCallback(() => {
    setDisabledAxes([]);
    setPlaybackTimeMs(0);
  }, []);

  const setView = useCallback((next: StudioView) => {
    setViewState(next);
  }, []);

  const setPlaybackTime = useCallback(
    (timeMs: number) => {
      const clamped = Math.max(0, Math.min(duration, Number.isFinite(timeMs) ? timeMs : 0));
      setPlaybackTimeMs(clamped);
    },
    [duration],
  );

  const setPlaying = useCallback((next: boolean) => setPlayingState(next), []);
  const togglePlaying = useCallback(() => setPlayingState((p) => !p), []);

  const selectChip = useCallback((chip: number | null) => {
    setSelectedChip(chip);
    if (chip !== null) setSelectedLinkId(null);
  }, []);

  const selectLink = useCallback((linkId: string | null) => {
    setSelectedLinkId(linkId);
    if (linkId !== null) setSelectedChip(null);
  }, []);

  const sweepPareto = useCallback(() => {
    setSweeping(true);
    runSweep(request)
      .then((outcome) => {
        setParetoOverride(outcome.runs);
        setParetoSource(outcome.source);
      })
      .catch(() => {
        /* keep current sweep */
      })
      .finally(() => setSweeping(false));
  }, [request]);

  const refreshLive = useCallback(() => setReloadToken((n) => n + 1), []);

  return {
    presetId,
    topologyId,
    algorithm,
    chaosPreset,
    chaosConfig,
    disabledAxes,
    view,
    result,
    source,
    notice,
    loadingLive,
    repropagating,
    paretoRuns: paretoOverride ?? result.pareto,
    paretoSource,
    sweeping,
    sweepPareto,
    connection,
    playbackTimeMs,
    playing,
    speed,
    selectedChip,
    selectedLinkId,
    cameraPreset,
    setPreset,
    setTopology,
    setAlgorithm,
    setChaosPreset,
    updateChaos,
    toggleAxis,
    resetAxes,
    setView,
    setPlaybackTime,
    setPlaying,
    togglePlaying,
    setSpeed,
    selectChip,
    selectLink,
    setCameraPreset,
    refreshLive,
    reloadToken,
  };
}

export const CHAOS_PRESET_LIST = CHAOS_PRESETS;
export const ALL_ALGORITHM_OPTIONS = ALL_ALGORITHMS;
export const TOPOLOGY_OPTIONS = TOPOLOGIES;
export const PRESET_OPTIONS = PRESETS;

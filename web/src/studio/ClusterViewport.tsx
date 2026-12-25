import { useEffect, useRef, useState } from 'react';
import { Box, Cpu, Eye, Link2, Monitor, MousePointer2, Orbit, RotateCcw } from 'lucide-react';
import type { LucideIcon } from 'lucide-react';
import type { CameraPreset } from './types';
import { getTopology } from '../offline';
import type { LinkTelemetry, SimulationResult } from '../types';
import { FallbackCanvas } from './three/FallbackCanvas';
import { SceneManager, isWebGLSupported } from './three/SceneManager';

export interface ClusterViewportProps {
  className?: string;
  topologyLabel?: string;
  result?: SimulationResult;
  selectedChip?: number | null;
  onSelectChip?: (index: number | null) => void;
  selectedLinkId?: string | null;
  onSelectLink?: (linkId: string | null) => void;
  playbackTimeMs?: number;
  cameraPreset?: CameraPreset;
  onCameraPreset?: (preset: CameraPreset) => void;
}

const CAMERA_BUTTONS: { id: CameraPreset; label: string; icon: LucideIcon }[] = [
  { id: 'isometric', label: 'Isometric view', icon: Box },
  { id: 'top', label: 'Top-down Torus view', icon: Eye },
  { id: 'rack', label: 'Rack front view', icon: Monitor },
  { id: 'reset', label: 'Reset camera', icon: RotateCcw },
  { id: 'orbit', label: 'Auto-orbit', icon: Orbit },
];

type ViewportStatus = 'initializing' | 'webgl' | 'fallback';

const STATUS_TONE: Record<LinkTelemetry['status'], string> = {
  healthy: 'border-[#B4F558]/25 bg-[#0F291E]/60 text-[#B4F558]',
  congested: 'border-[#FF2E74]/30 bg-[#FF0F5B]/12 text-[#FF8FB3]',
  throttled: 'border-[#F59E0B]/30 bg-[#F59E0B]/12 text-[#FCD34D]',
  down: 'border-red-500/30 bg-red-500/12 text-red-300',
};

function InspectorCard({
  result,
  chip,
  link,
  hovered,
}: {
  result: SimulationResult;
  chip: number | null;
  link: LinkTelemetry | null;
  hovered: boolean;
}) {
  if (chip !== null) {
    const topo = getTopology(result.topologyId);
    const totalChips = Math.max(topo.chips, 1);
    const incident = result.links.filter((l) => l.srcIndex === chip || l.dstIndex === chip);
    const maxUtil = incident.reduce((acc, l) => Math.max(acc, l.utilization), 0);
    const maxCong = incident.reduce((acc, l) => Math.max(acc, l.congestion), 0);
    const downCount = incident.filter((l) => l.status === 'down').length;
    let rank = -1;
    for (let r = 0; r < result.summary.ranks; r++) {
      const device = Math.floor((r * totalChips) / Math.max(1, result.summary.ranks));
      if (device === chip) {
        rank = r;
        break;
      }
    }
    return (
      <div className="pointer-events-none absolute bottom-9 right-4 z-20 w-[228px] rounded-2xl border border-white/[0.1] bg-[#080b0e]/94 p-3 shadow-[0_24px_60px_-20px_rgba(0,0,0,1)] backdrop-blur-2xl">
        <div className="flex items-center justify-between gap-2">
          <span className="sc-mono-caps flex items-center gap-1.5 text-[8px] text-white/42">
            <Cpu size={11} className="text-[#FF5C8D]" /> Chip Inspector
          </span>
          <span className="sc-mono rounded-md border border-white/[0.08] bg-white/[0.04] px-1.5 py-0.5 text-[8px] text-white/42">
            {hovered ? 'hover' : 'selected'}
          </span>
        </div>
        <p className="sc-mono mt-2 text-[17px] font-bold leading-none text-white">
          Chip <span className="text-[#FF5C8D]">#{chip}</span>
        </p>
        <p className="sc-mono mt-1 text-[9px] text-white/38">
          {rank >= 0 ? `rank ${rank} · ` : ''}device {chip} of {topo.chips} on {topo.shortName}
        </p>
        <dl className="sc-mono mt-2.5 grid grid-cols-3 gap-1.5 border-t border-white/[0.06] pt-2 text-[9px]">
          <div>
            <dt className="text-white/32">LINKS</dt>
            <dd className="mt-0.5 text-white/82">{incident.length}</dd>
          </div>
          <div>
            <dt className="text-white/32">MAX UTIL</dt>
            <dd className="mt-0.5 text-[#B4F558]">{(maxUtil * 100).toFixed(0)}%</dd>
          </div>
          <div>
            <dt className="text-white/32">CONGEST</dt>
            <dd className={`mt-0.5 ${maxCong > 0.55 ? 'text-[#FF8FB3]' : 'text-white/82'}`}>
              {(maxCong * 100).toFixed(0)}%
            </dd>
          </div>
        </dl>
        {downCount > 0 ? (
          <p className="sc-mono mt-2 rounded-lg border border-red-500/25 bg-red-500/10 px-2 py-1 text-[8.5px] text-red-300">
            {downCount} link{downCount > 1 ? 's' : ''} down at this chip
          </p>
        ) : null}
      </div>
    );
  }

  if (link) {
    return (
      <div className="pointer-events-none absolute bottom-9 right-4 z-20 w-[236px] rounded-2xl border border-white/[0.1] bg-[#080b0e]/94 p-3 shadow-[0_24px_60px_-20px_rgba(0,0,0,1)] backdrop-blur-2xl">
        <div className="flex items-center justify-between gap-2">
          <span className="sc-mono-caps flex items-center gap-1.5 text-[8px] text-white/42">
            <Link2 size={11} className="text-[#38BDF8]" /> Link Inspector
          </span>
          <span className={`sc-mono-caps rounded-full border px-1.5 py-0.5 text-[7.5px] ${STATUS_TONE[link.status]}`}>
            {link.status}
          </span>
        </div>
        <p className="sc-mono mt-2 text-[12px] font-semibold leading-tight text-white">
          {link.src} <span className="text-white/35">→</span> {link.dst}
        </p>
        <p className="sc-mono mt-1 truncate text-[8.5px] text-white/36" title={link.id}>
          {link.id} · {link.kind}
        </p>
        <dl className="sc-mono mt-2.5 grid grid-cols-2 gap-x-3 gap-y-1.5 border-t border-white/[0.06] pt-2 text-[9px]">
          <div className="flex justify-between">
            <dt className="text-white/32">BW</dt>
            <dd className="text-white/82">{link.bandwidthGBs.toFixed(0)} GB/s</dd>
          </div>
          <div className="flex justify-between">
            <dt className="text-white/32">LAT</dt>
            <dd className="text-white/82">{link.latencyNs.toFixed(0)} ns</dd>
          </div>
          <div className="flex justify-between">
            <dt className="text-white/32">UTIL</dt>
            <dd className="text-[#B4F558]">{(link.utilization * 100).toFixed(0)}%</dd>
          </div>
          <div className="flex justify-between">
            <dt className="text-white/32">CONG</dt>
            <dd className={link.congestion > 0.55 ? 'text-[#FF8FB3]' : 'text-white/82'}>
              {(link.congestion * 100).toFixed(0)}%
            </dd>
          </div>
        </dl>
        {link.fault ? (
          <p className="sc-mono mt-2 rounded-lg border border-[#FF2E74]/25 bg-[#FF0F5B]/10 px-2 py-1 text-[8.5px] text-[#FF8FB3]">
            {link.fault}
          </p>
        ) : null}
      </div>
    );
  }

  return (
    <div className="pointer-events-none absolute bottom-9 right-4 z-20 hidden w-[212px] rounded-2xl border border-white/[0.07] bg-[#080b0e]/82 p-2.5 backdrop-blur-xl sm:block">
      <p className="sc-mono text-[8.5px] leading-relaxed text-white/34">
        Hover or click a chip / fabric link to inspect telemetry.
      </p>
    </div>
  );
}

/**
 * Hosts the Studio's 3D fabric viewport. Attempts a real WebGLRenderer via
 * SceneManager and gracefully falls back when WebGL is unavailable (or when
 * the canvas context is mocked to null in headless environments).
 */
export function ClusterViewport({
  className = '',
  topologyLabel = 'Fabric viewport',
  result,
  selectedChip = null,
  onSelectChip,
  selectedLinkId = null,
  onSelectLink,
  playbackTimeMs = 0,
  cameraPreset = 'isometric',
  onCameraPreset,
}: ClusterViewportProps) {
  const topology = result ? getTopology(result.topologyId) : null;
  const hostRef = useRef<HTMLDivElement | null>(null);
  const managerRef = useRef<SceneManager | null>(null);
  const selectChipRef = useRef(onSelectChip);
  const selectLinkRef = useRef(onSelectLink);
  selectChipRef.current = onSelectChip;
  selectLinkRef.current = onSelectLink;

  const [status, setStatus] = useState<ViewportStatus>('initializing');
  const [hoverChip, setHoverChip] = useState<number | null>(null);
  const [hoverLink, setHoverLink] = useState<string | null>(null);
  const [orbitOn, setOrbitOn] = useState(false);

  useEffect(() => {
    const host = hostRef.current;
    if (!host) return;
    if (!isWebGLSupported()) {
      setStatus('fallback');
      return;
    }
    let manager: SceneManager | null = null;
    try {
      manager = new SceneManager(host);
      managerRef.current = manager;
      manager.setInspectCallbacks({
        onHoverChip: (index) => setHoverChip(index),
        onHoverLink: (linkId) => setHoverLink(linkId),
        onSelectChip: (index) => selectChipRef.current?.(index),
        onSelectLink: (linkId) => selectLinkRef.current?.(linkId),
      });
      manager.start();
      setStatus('webgl');
    } catch {
      manager?.dispose();
      setStatus('fallback');
    }
    return () => {
      managerRef.current = null;
      manager?.dispose();
    };
  }, []);

  // Apply camera focus presets (Auto-Orbit is toggled imperatively).
  useEffect(() => {
    const manager = managerRef.current;
    if (!manager || status !== 'webgl' || cameraPreset === 'orbit') return;
    manager.setCameraPreset(cameraPreset);
    setOrbitOn(false);
  }, [cameraPreset, status]);

  // Push simulation + selection updates into the live WebGL scene.
  useEffect(() => {
    const manager = managerRef.current;
    if (!manager || !result) return;
    manager.setSimulation(result, selectedChip);
    manager.setPlaybackTime(playbackTimeMs);
    manager.setSelectedLink(selectedLinkId);
  }, [result, selectedChip, selectedLinkId, playbackTimeMs, status]);

  const resolvedLink =
    hoverLink !== null
      ? (result?.links.find((l) => l.id === hoverLink) ?? null)
      : selectedLinkId !== null
        ? (result?.links.find((l) => l.id === selectedLinkId) ?? null)
        : null;
  const inspectorChip = hoverChip !== null ? hoverChip : resolvedLink ? null : selectedChip;
  const inspectorHovered = hoverChip !== null || hoverLink !== null;

  return (
    <section
      aria-label="3D cluster fabric viewport"
      className={[
        'studio-panel relative isolate flex min-h-[430px] flex-col overflow-hidden rounded-[1.6rem]',
        className,
      ].join(' ')}
    >
      {/* Viewport header overlay */}
      <div className="pointer-events-none absolute inset-x-0 top-0 z-20 flex items-start justify-between gap-3 bg-gradient-to-b from-[#07090b]/90 via-[#07090b]/40 to-transparent px-4 pb-8 pt-3.5">
        <div>
          <div className="flex items-center gap-2">
            <span className="grid size-7 place-items-center rounded-lg border border-white/[0.09] bg-white/[0.045] text-[#FF5C8D]">
              <Box size={14} strokeWidth={1.9} />
            </span>
            <div>
              <p className="sc-mono-caps text-[8.5px] text-white/38">3D Cluster Fabric</p>
              <p className="text-[12.5px] font-semibold leading-tight text-white/86">{topologyLabel}</p>
            </div>
          </div>
        </div>
        <span className="sc-mono inline-flex items-center gap-1.5 rounded-full border border-white/[0.08] bg-black/30 px-2.5 py-1 text-[8.5px] text-white/45 backdrop-blur-xl">
          <Orbit size={10} />
          drag · orbit · scroll · zoom
        </span>
      </div>

      {/* Canvas host */}
      <div ref={hostRef} className="relative z-10 min-h-[430px] flex-1" data-testid="scene-host" />

      {status === 'fallback' && topology ? (
        <FallbackCanvas
          topology={topology}
          links={result?.links}
          activeRanks={result?.summary.ranks}
          selectedChip={selectedChip}
          onSelectChip={onSelectChip}
        />
      ) : status === 'fallback' ? (
        <div className="absolute inset-0 z-10 flex flex-col items-center justify-center gap-3 bg-[radial-gradient(ellipse_at_center,rgba(16,185,129,0.08),transparent_65%)] px-6 text-center">
          <span className="grid size-12 place-items-center rounded-2xl border border-white/[0.08] bg-white/[0.035] text-white/45">
            <MousePointer2 size={20} strokeWidth={1.6} />
          </span>
          <div>
            <p className="text-[13.5px] font-semibold text-white/80">2D Canvas fallback active</p>
            <p className="sc-mono mt-1.5 text-[10px] text-white/36">
              The fallback renderer takes over without interrupting the cockpit.
            </p>
          </div>
        </div>
      ) : null}

      {/* Camera focus presets */}
      <div
        role="group"
        aria-label="Camera focus presets"
        className="absolute right-3 top-20 z-20 flex flex-col gap-1 rounded-2xl border border-white/[0.08] bg-[#080b0e]/82 p-1 backdrop-blur-xl"
      >
        {CAMERA_BUTTONS.map((btn) => {
          const Icon = btn.icon;
          const active = btn.id === 'orbit' ? orbitOn : cameraPreset === btn.id && !orbitOn;
          return (
            <button
              key={btn.id}
              type="button"
              title={btn.label}
              aria-label={btn.label}
              aria-pressed={active}
              onClick={() => {
                if (btn.id === 'orbit') {
                  managerRef.current?.setCameraPreset('orbit');
                  setOrbitOn((v) => !v);
                  onCameraPreset?.('orbit');
                } else {
                  setOrbitOn(false);
                  onCameraPreset?.(btn.id);
                }
              }}
              className={[
                'grid size-7 place-items-center rounded-lg transition-colors outline-none',
                active ? 'bg-[#FF0F5B]/16 text-[#FF5C8D]' : 'text-white/38 hover:bg-white/[0.06] hover:text-white/82',
              ].join(' ')}
            >
              <Icon size={13} strokeWidth={active ? 2.2 : 1.8} />
            </button>
          );
        })}
      </div>

      {result ? (
        <InspectorCard result={result} chip={inspectorChip} link={resolvedLink} hovered={inspectorHovered} />
      ) : null}

      {status === 'webgl' ? (
        <div className="pointer-events-none absolute bottom-3 left-4 z-20 flex items-center gap-2">
          <span className="size-1.5 rounded-full bg-[#B4F558] shadow-[0_0_10px_rgba(180,245,88,0.9)]" />
          <span className="sc-mono-caps text-[8px] text-white/38">WebGLRenderer · DPR ≤ 2 · OrbitControls</span>
        </div>
      ) : null}
    </section>
  );
}

export default ClusterViewport;

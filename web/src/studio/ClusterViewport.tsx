import { useEffect, useRef, useState } from 'react';
import { Box, MousePointer2, Orbit } from 'lucide-react';
import { getTopology } from '../offline';
import type { SimulationResult } from '../types';
import { FallbackCanvas } from './three/FallbackCanvas';
import { SceneManager, isWebGLSupported } from './three/SceneManager';

export interface ClusterViewportProps {
  className?: string;
  topologyLabel?: string;
  result?: SimulationResult;
  selectedChip?: number | null;
  onSelectChip?: (index: number | null) => void;
  playbackTimeMs?: number;
}

type ViewportStatus = 'initializing' | 'webgl' | 'fallback';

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
  playbackTimeMs = 0,
}: ClusterViewportProps) {
  const topology = result ? getTopology(result.topologyId) : null;
  const hostRef = useRef<HTMLDivElement | null>(null);
  const managerRef = useRef<SceneManager | null>(null);
  const [status, setStatus] = useState<ViewportStatus>('initializing');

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

  // Push simulation + selection updates into the live WebGL scene.
  useEffect(() => {
    if (!managerRef.current || !result) return;
    managerRef.current.setSimulation(result, selectedChip);
    managerRef.current.setPlaybackTime(playbackTimeMs);
  }, [result, selectedChip, playbackTimeMs]);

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

import { useEffect, useRef } from 'react';
import { generateTopologyLinks, mapRankToDevice, topologyDevicePositions } from '../../offline';
import type { LinkTelemetry, TopologySpec } from '../../types';

export interface FallbackCanvasProps {
  topology: TopologySpec;
  links?: LinkTelemetry[];
  activeRanks?: number;
  /** External playback clock in ms. When omitted the fallback animates locally. */
  timeMs?: number;
  selectedChip?: number | null;
  onSelectChip?: (index: number | null) => void;
}

interface ProjectedChip {
  x: number;
  y: number;
  index: number;
  active: boolean;
  heat: number;
}

const LINK_COLORS: Record<LinkTelemetry['status'], string> = {
  healthy: 'rgba(148, 163, 184, 0.24)',
  congested: 'rgba(255, 46, 116, 0.82)',
  throttled: 'rgba(245, 158, 11, 0.78)',
  down: 'rgba(239, 68, 68, 0.32)',
};

function linkColor(link: LinkTelemetry): string {
  if (link.status === 'healthy' && link.congestion > 0.55) return 'rgba(255, 99, 132, 0.55)';
  return LINK_COLORS[link.status] ?? LINK_COLORS.healthy;
}

/**
 * 2D Canvas graceful fallback renderer. Used when WebGL is unavailable
 * (headless CI, software-blocked browsers, mocked canvas contexts). Draws an
 * isometric projection of the active topology, congestion-colored links,
 * per-chip utilization heat and animated packet dots — with click selection.
 */
export function FallbackCanvas({
  topology,
  links,
  activeRanks,
  timeMs,
  selectedChip = null,
  onSelectChip,
}: FallbackCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const chipsRef = useRef<ProjectedChip[]>([]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const host = canvas.parentElement;
    const resolvedLinks = links && links.length > 0 ? links : generateTopologyLinks(topology);
    const positions = topologyDevicePositions(topology);
    const totalChips = positions.length;
    const rankCount = Math.max(1, Math.min(totalChips, activeRanks ?? totalChips));
    const activeSet = new Set<number>();
    for (let r = 0; r < rankCount; r++) activeSet.add(mapRankToDevice(r, rankCount, totalChips));

    const heatByChip = new Array<number>(totalChips).fill(0.2);
    for (const link of resolvedLinks) {
      const heat = Math.min(1, Math.max(link.utilization, link.congestion));
      if (link.srcIndex >= 0 && link.srcIndex < totalChips) {
        heatByChip[link.srcIndex] = Math.max(heatByChip[link.srcIndex], heat);
      }
      if (link.dstIndex >= 0 && link.dstIndex < totalChips) {
        heatByChip[link.dstIndex] = Math.max(heatByChip[link.dstIndex], heat);
      }
    }

    let width = 0;
    let height = 0;
    let dpr = 1;
    let raf = 0;
    let disposed = false;
    const startedAt = typeof performance !== 'undefined' ? performance.now() : Date.now();

    const resize = () => {
      const rect = host?.getBoundingClientRect();
      width = Math.max(1, Math.floor(rect?.width ?? 640));
      height = Math.max(1, Math.floor(rect?.height ?? 430));
      dpr = Math.min(2, typeof window !== 'undefined' ? window.devicePixelRatio || 1 : 1);
      canvas.width = Math.floor(width * dpr);
      canvas.height = Math.floor(height * dpr);
      canvas.style.width = `${width}px`;
      canvas.style.height = `${height}px`;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    };

    const chipPositions: { x: number; y: number }[] = [];

    const computeProjection = () => {
      const cos = Math.cos(0.62);
      const sin = Math.sin(0.62);
      const raw = positions.map(([x, y, z]) => ({
        rx: x * cos - z * sin,
        ry: (x * sin + z * cos) * 0.54 - y * 0.92,
      }));
      let minX = Infinity;
      let maxX = -Infinity;
      let minY = Infinity;
      let maxY = -Infinity;
      for (const p of raw) {
        minX = Math.min(minX, p.rx);
        maxX = Math.max(maxX, p.rx);
        minY = Math.min(minY, p.ry);
        maxY = Math.max(maxY, p.ry);
      }
      const spanX = Math.max(1, maxX - minX);
      const spanY = Math.max(1, maxY - minY);
      const padX = Math.max(42, width * 0.08);
      const padY = Math.max(64, height * 0.15);
      const scale = Math.min((width - padX * 2) / spanX, (height - padY * 2) / spanY);
      const cx = width / 2;
      const cy = height / 2 + 6;
      const midX = (minX + maxX) / 2;
      const midY = (minY + maxY) / 2;
      return raw.map((p) => ({
        x: cx + (p.rx - midX) * scale,
        y: cy + (p.ry - midY) * scale,
      }));
    };

    const draw = (now: number) => {
      if (disposed) return;
      const t = typeof timeMs === 'number' ? timeMs : ((now - startedAt) / 1000) % 4;
      const projected = chipPositions.length === totalChips ? chipPositions : computeProjection();
      if (chipPositions.length !== totalChips) {
        chipPositions.push(...projected);
      }

      ctx.clearRect(0, 0, width, height);

      // Subtle radial stage glow
      const glow = ctx.createRadialGradient(width / 2, height / 2, 20, width / 2, height / 2, Math.max(width, height) * 0.62);
      glow.addColorStop(0, 'rgba(16, 185, 129, 0.09)');
      glow.addColorStop(0.55, 'rgba(255, 15, 91, 0.035)');
      glow.addColorStop(1, 'rgba(5, 6, 7, 0)');
      ctx.fillStyle = glow;
      ctx.fillRect(0, 0, width, height);

      // Links
      for (const link of resolvedLinks) {
        const a = projected[link.srcIndex];
        const b = projected[link.dstIndex];
        if (!a || !b) continue;
        ctx.beginPath();
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
        ctx.strokeStyle = linkColor(link);
        ctx.lineWidth = link.status === 'congested' ? 1.8 : link.status === 'throttled' ? 1.4 : 0.85;
        ctx.setLineDash(link.status === 'down' ? [4, 5] : []);
        ctx.stroke();
        ctx.setLineDash([]);

        // Animated packet dots along busy links
        if (link.status !== 'down' && (link.utilization > 0.35 || link.status === 'congested')) {
          const phase = (t * 0.55 + (link.srcIndex * 0.137 + link.dstIndex * 0.071)) % 1;
          const px = a.x + (b.x - a.x) * phase;
          const py = a.y + (b.y - a.y) * phase;
          ctx.beginPath();
          ctx.arc(px, py, link.status === 'congested' ? 2.4 : 1.8, 0, Math.PI * 2);
          ctx.fillStyle = link.status === 'congested' ? '#FFE3EC' : link.status === 'throttled' ? '#FDE68A' : '#BBF7D0';
          ctx.fill();
        }
      }

      // Chips by depth (painter's order)
      const order = projected
        .map((p, i) => ({ ...p, index: i, active: activeSet.has(i), heat: heatByChip[i] ?? 0.2 }))
        .sort((a, b) => a.y - b.y);
      chipsRef.current = order;

      for (const chip of order) {
        const isSelected = selectedChip === chip.index;
        const size = topology.kind === 'nvl72' ? 8.5 : topology.chips > 128 ? 6.5 : 8.5;
        const heat = Math.max(0.12, Math.min(1, chip.heat));
        const fill = !chip.active
          ? 'rgba(148, 163, 184, 0.16)'
          : heat > 0.78
            ? '#FF2E74'
            : heat > 0.52
              ? '#F59E0B'
              : heat > 0.32
                ? '#B4F558'
                : '#34D399';

        if (chip.active) {
          const halo = ctx.createRadialGradient(chip.x, chip.y, 1, chip.x, chip.y, size * 3.2);
          halo.addColorStop(0, heat > 0.78 ? 'rgba(255, 46, 116, 0.34)' : 'rgba(52, 211, 153, 0.24)');
          halo.addColorStop(1, 'rgba(0, 0, 0, 0)');
          ctx.fillStyle = halo;
          ctx.fillRect(chip.x - size * 3.2, chip.y - size * 3.2, size * 6.4, size * 6.4);
        }

        ctx.beginPath();
        ctx.roundRect(chip.x - size / 2, chip.y - size / 2, size, size, 2.2);
        ctx.fillStyle = fill;
        ctx.globalAlpha = chip.active ? 0.94 : 0.55;
        ctx.fill();
        ctx.globalAlpha = 1;
        ctx.strokeStyle = isSelected ? '#FFFFFF' : 'rgba(0, 0, 0, 0.55)';
        ctx.lineWidth = isSelected ? 2 : 0.8;
        ctx.stroke();

        if (isSelected) {
          ctx.beginPath();
          ctx.arc(chip.x, chip.y, size * 1.55, 0, Math.PI * 2);
          ctx.strokeStyle = 'rgba(255, 255, 255, 0.82)';
          ctx.lineWidth = 1.2;
          ctx.stroke();
        }

        if (totalChips <= 24 || isSelected) {
          ctx.font = '8px "JetBrains Mono", monospace';
          ctx.fillStyle = isSelected ? '#FFFFFF' : 'rgba(255,255,255,0.38)';
          ctx.textAlign = 'center';
          ctx.fillText(String(chip.index), chip.x, chip.y - size - 3);
        }
      }

      // HUD corner legend
      ctx.font = '8.5px "JetBrains Mono", monospace';
      ctx.textAlign = 'left';
      ctx.fillStyle = 'rgba(255,255,255,0.34)';
      ctx.fillText(`2D FALLBACK · ${topology.shortName.toUpperCase()} · ${rankCount}/${totalChips} CHIPS`, 16, height - 18);
      ctx.textAlign = 'right';
      ctx.fillStyle = 'rgba(255,255,255,0.26)';
      ctx.fillText('CANVAS 2D · CLICK A CHIP TO INSPECT', width - 16, height - 18);

      raf = window.requestAnimationFrame(draw);
    };

    resize();
    draw(startedAt);

    let observer: ResizeObserver | null = null;
    if (typeof ResizeObserver !== 'undefined' && host) {
      observer = new ResizeObserver(() => {
        resize();
        chipPositions.length = 0;
      });
      observer.observe(host);
    } else {
      window.addEventListener('resize', resize);
    }

    return () => {
      disposed = true;
      if (raf) window.cancelAnimationFrame(raf);
      observer?.disconnect();
      window.removeEventListener('resize', resize);
    };
  }, [topology, links, activeRanks, timeMs, selectedChip]);

  return (
    <canvas
      ref={canvasRef}
      data-testid="fallback-canvas"
      className="absolute inset-0 z-10 h-full w-full"
      style={{ width: '100%', height: '100%' }}
      aria-label={`2D fallback view of ${topology.name}`}
      role="img"
      onClick={(event) => {
        if (!onSelectChip) return;
        const rect = event.currentTarget.getBoundingClientRect();
        const x = event.clientX - rect.left;
        const y = event.clientY - rect.top;
        let best: ProjectedChip | null = null;
        let bestDist = 18;
        for (const chip of chipsRef.current) {
          const d = Math.hypot(chip.x - x, chip.y - y);
          if (d < bestDist) {
            bestDist = d;
            best = chip;
          }
        }
        onSelectChip(best ? (best as ProjectedChip).index : null);
      }}
    />
  );
}

export default FallbackCanvas;

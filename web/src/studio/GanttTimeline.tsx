import { useCallback, useEffect, useRef, useState } from 'react';
import { GanttChartSquare, Maximize2, Minus, Pause, Play, Plus } from 'lucide-react';
import type { GanttStream, SimulationResult } from '../types';
import { LegendMarker } from './LegendMarker';
import type { LegendShape } from './LegendMarker';

export interface GanttTimelineProps {
  result: SimulationResult;
  playbackTimeMs?: number;
  onScrub?: (timeMs: number) => void;
  playing?: boolean;
  onTogglePlay?: () => void;
  speed?: number;
  onSpeedChange?: (speed: number) => void;
  className?: string;
}

const SPEED_OPTIONS = [0.5, 1, 2, 4];

const LABEL_W = 46;
const TOP_PAD = 22;
const BOTTOM_PAD = 8;
const MIN_ZOOM = 1;
const MAX_ZOOM = 12;

const STREAM_FILL: Record<GanttStream, string> = {
  compute: 'rgba(52, 211, 153, 0.36)',
  collective: 'rgba(56, 189, 248, 0.34)',
  exposed: 'rgba(255, 46, 116, 0.34)',
  bubble: 'rgba(245, 158, 11, 0.26)',
};

const STREAM_STROKE: Record<GanttStream, string> = {
  compute: 'rgba(52, 211, 153, 0.78)',
  collective: 'rgba(56, 189, 248, 0.8)',
  exposed: 'rgba(255, 46, 116, 0.9)',
  bubble: 'rgba(245, 158, 11, 0.72)',
};

const STREAM_LEGEND: { id: GanttStream; label: string; color: string; shape: LegendShape }[] = [
  { id: 'compute', label: 'Compute', color: '#34D399', shape: 'circle' },
  { id: 'collective', label: 'Collective', color: '#38BDF8', shape: 'diamond' },
  { id: 'exposed', label: 'Exposed comm', color: '#FF2E74', shape: 'stripe' },
  { id: 'bubble', label: 'Bubble / stall', color: '#F59E0B', shape: 'triangle' },
];

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function niceTickStep(span: number, targetTicks = 6): number {
  const raw = span / Math.max(1, targetTicks);
  const mag = Math.pow(10, Math.floor(Math.log10(Math.max(1e-9, raw))));
  const norm = raw / mag;
  const step = norm <= 1 ? 1 : norm <= 2 ? 2 : norm <= 5 ? 5 : 10;
  return step * mag;
}

/**
 * Zoomable multi-rank Compute vs Collective Overlap Gantt canvas timeline.
 * Renders per-rank lanes (compute tasks, collective ops, exposed windows and
 * bubbles) on a DPR-aware 2D canvas with wheel zoom around the cursor,
 * drag-to-pan, zoom controls and click-to-scrub.
 */
export function GanttTimeline({
  result,
  playbackTimeMs = 0,
  onScrub,
  playing = false,
  onTogglePlay,
  speed = 1,
  onSpeedChange,
  className = '',
}: GanttTimelineProps) {
  const { gantt } = result;
  const stepMs = Math.max(0.001, gantt.stepMs || result.summary.stepMs);
  const rankList = gantt.ranks.length > 0 ? gantt.ranks : [0];

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const hostRef = useRef<HTMLDivElement | null>(null);
  const sizeRef = useRef({ width: 800, height: 260 });
  const viewRef = useRef({ zoom: 1, viewStart: 0 });
  const dragRef = useRef<{ x: number; viewStart: number; moved: boolean } | null>(null);
  const hoverRef = useRef<{ x: number; y: number } | null>(null);
  const scrubRef = useRef(onScrub);
  scrubRef.current = onScrub;

  const [zoom, setZoom] = useState(1);
  const [viewStart, setViewStart] = useState(0);
  const [hover, setHover] = useState<{ x: number; y: number; text: string } | null>(null);
  const [, forceResize] = useState(0);

  viewRef.current.zoom = zoom;
  viewRef.current.viewStart = viewStart;

  const viewSpan = stepMs / zoom;

  const setView = useCallback(
    (nextZoom: number, nextStart: number) => {
      const z = clamp(nextZoom, MIN_ZOOM, MAX_ZOOM);
      const span = stepMs / z;
      setZoom(z);
      setViewStart(clamp(nextStart, 0, Math.max(0, stepMs - span)));
    },
    [stepMs],
  );

  const zoomAround = useCallback(
    (factor: number, anchorX?: number) => {
      const current = viewRef.current;
      const nextZoom = clamp(current.zoom * factor, MIN_ZOOM, MAX_ZOOM);
      const nextSpan = stepMs / nextZoom;
      const { width } = sizeRef.current;
      const plotW = Math.max(1, width - LABEL_W - 14);
      const px = anchorX !== undefined ? clamp(anchorX, LABEL_W, LABEL_W + plotW) : LABEL_W + plotW / 2;
      const anchorTime = current.viewStart + ((px - LABEL_W) / plotW) * (stepMs / current.zoom);
      const nextStart = anchorTime - ((px - LABEL_W) / plotW) * nextSpan;
      setView(nextZoom, nextStart);
    },
    [setView, stepMs],
  );

  // Reset zoom/pan whenever the simulation schedule changes.
  useEffect(() => {
    setZoom(1);
    setViewStart(0);
  }, [result.id, result.timestamp, stepMs]);

  // Canvas sizing (DPR-aware)
  useEffect(() => {
    const host = hostRef.current;
    const canvas = canvasRef.current;
    if (!host || !canvas) return;
    const apply = () => {
      const rect = host.getBoundingClientRect();
      const width = Math.max(280, Math.floor(rect.width || 800));
      const height = Math.max(180, Math.floor(rect.height || 260));
      const dpr = Math.min(2, typeof window !== 'undefined' ? window.devicePixelRatio || 1 : 1);
      sizeRef.current = { width, height };
      canvas.width = Math.floor(width * dpr);
      canvas.height = Math.floor(height * dpr);
      canvas.style.width = `${width}px`;
      canvas.style.height = `${height}px`;
      forceResize((n) => n + 1);
    };
    apply();
    let observer: ResizeObserver | null = null;
    if (typeof ResizeObserver !== 'undefined') {
      observer = new ResizeObserver(apply);
      observer.observe(host);
    } else {
      window.addEventListener('resize', apply);
    }
    return () => {
      observer?.disconnect();
      window.removeEventListener('resize', apply);
    };
  }, []);

  // Non-passive wheel zoom
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const onWheel = (event: WheelEvent) => {
      if (!event.ctrlKey && Math.abs(event.deltaY) < 1) return;
      event.preventDefault();
      const rect = canvas.getBoundingClientRect();
      const x = event.clientX - rect.left;
      zoomAround(event.deltaY < 0 ? 1.22 : 1 / 1.22, x);
    };
    canvas.addEventListener('wheel', onWheel, { passive: false });
    return () => canvas.removeEventListener('wheel', onWheel);
  }, [zoomAround]);

  // Main canvas draw
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const { width, height } = sizeRef.current;
    const dpr = Math.min(2, typeof window !== 'undefined' ? window.devicePixelRatio || 1 : 1);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    const plotX = LABEL_W;
    const plotW = Math.max(10, width - LABEL_W - 14);
    const plotY = TOP_PAD;
    const plotH = Math.max(10, height - TOP_PAD - BOTTOM_PAD);
    const span = stepMs / zoom;
    const start = clamp(viewStart, 0, Math.max(0, stepMs - span));
    const timeToX = (t: number) => plotX + ((t - start) / span) * plotW;
    const rowH = plotH / rankList.length;

    // Plot background
    ctx.fillStyle = 'rgba(8, 11, 14, 0.72)';
    ctx.fillRect(plotX, plotY, plotW, plotH);

    // Ruler ticks + vertical grid lines
    const tickStep = niceTickStep(span, Math.max(3, Math.floor(plotW / 90)));
    const firstTick = Math.ceil(start / tickStep) * tickStep;
    ctx.font = '9px "JetBrains Mono", monospace';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    for (let t = firstTick; t <= start + span + 1e-9; t += tickStep) {
      const x = timeToX(t);
      if (x < plotX - 0.5 || x > plotX + plotW + 0.5) continue;
      ctx.strokeStyle = 'rgba(255,255,255,0.055)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(Math.round(x) + 0.5, plotY);
      ctx.lineTo(Math.round(x) + 0.5, plotY + plotH);
      ctx.stroke();
      ctx.fillStyle = 'rgba(255,255,255,0.36)';
      const decimals = tickStep < 1 ? 2 : tickStep < 10 ? 1 : 0;
      ctx.fillText(`${t.toFixed(decimals)}ms`, x, TOP_PAD / 2 + 1);
    }

    // Rank lane separators + labels
    for (let r = 0; r < rankList.length; r++) {
      const rank = rankList[r];
      const y = plotY + r * rowH;
      if (r > 0) {
        ctx.strokeStyle = 'rgba(255,255,255,0.045)';
        ctx.beginPath();
        ctx.moveTo(plotX, Math.round(y) + 0.5);
        ctx.lineTo(plotX + plotW, Math.round(y) + 0.5);
        ctx.stroke();
      }
      ctx.fillStyle = 'rgba(255,255,255,0.42)';
      ctx.font = '9px "JetBrains Mono", monospace';
      ctx.textAlign = 'right';
      ctx.fillText(`R${rank}`, plotX - 8, y + rowH / 2);
    }

    // Task bars + overlays clipped to plot area
    ctx.save();
    ctx.beginPath();
    ctx.rect(plotX, plotY, plotW, plotH);
    ctx.clip();

    // Exposed communication gap bands (crimson vertical washes)
    for (const win of gantt.exposedWindows) {
      const x1 = timeToX(win.startMs);
      const x2 = timeToX(win.startMs + win.durationMs);
      if (x2 < plotX || x1 > plotX + plotW) continue;
      const gx = Math.max(plotX, x1);
      const gw = Math.max(1.5, Math.min(plotX + plotW, x2) - gx);
      const wash = ctx.createLinearGradient(0, plotY, 0, plotY + plotH);
      wash.addColorStop(0, 'rgba(255, 46, 116, 0.16)');
      wash.addColorStop(1, 'rgba(255, 46, 116, 0.05)');
      ctx.fillStyle = wash;
      ctx.fillRect(gx, plotY, gw, plotH);
      ctx.strokeStyle = 'rgba(255, 46, 116, 0.5)';
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(Math.round(gx) + 0.5, plotY);
      ctx.lineTo(Math.round(gx) + 0.5, plotY + plotH);
      ctx.moveTo(Math.round(gx + gw) - 0.5, plotY);
      ctx.lineTo(Math.round(gx + gw) - 0.5, plotY + plotH);
      ctx.stroke();
      ctx.setLineDash([]);
      if (gw > 46) {
        ctx.font = '7.5px "JetBrains Mono", monospace';
        ctx.textAlign = 'left';
        ctx.textBaseline = 'top';
        ctx.fillStyle = 'rgba(255, 143, 179, 0.88)';
        ctx.fillText('EXPOSED GAP', gx + 4, plotY + 3);
      }
    }

    const tasksByRank = new Map<number, typeof gantt.tasks>();
    for (const task of gantt.tasks) {
      const list = tasksByRank.get(task.rank);
      if (list) list.push(task);
      else tasksByRank.set(task.rank, [task]);
    }

    for (let r = 0; r < rankList.length; r++) {
      const rank = rankList[r];
      const tasks = tasksByRank.get(rank) ?? [];
      const laneY = plotY + r * rowH;
      const barH = Math.max(6, Math.min(14, rowH - 10));
      const computeH = Math.round(barH * 0.58);
      for (const task of tasks) {
        const x1 = timeToX(task.startMs);
        const x2 = timeToX(task.startMs + task.durationMs);
        if (x2 < plotX || x1 > plotX + plotW) continue;
        const w = Math.max(1.5, x2 - x1);
        if (task.stream === 'compute') {
          const cy = laneY + 4;
          ctx.fillStyle = STREAM_FILL.compute;
          ctx.strokeStyle = STREAM_STROKE.compute;
          ctx.lineWidth = 0.8;
          ctx.beginPath();
          ctx.roundRect(x1, cy, w, computeH, 2.5);
          ctx.fill();
          ctx.stroke();
        } else if (task.stream === 'collective') {
          const cy = laneY + 6 + computeH;
          const h = Math.max(5, barH - computeH);
          const critical = task.severity === 'critical';
          const warning = task.severity === 'warning';
          ctx.fillStyle = critical ? 'rgba(255, 46, 116, 0.55)' : warning ? 'rgba(245, 158, 11, 0.4)' : STREAM_FILL.collective;
          ctx.strokeStyle = critical ? '#FF2E74' : warning ? '#F59E0B' : STREAM_STROKE.collective;
          ctx.lineWidth = critical ? 1.2 : 0.8;
          ctx.beginPath();
          ctx.roundRect(x1, cy, w, h, 2.5);
          ctx.fill();
          ctx.stroke();
        } else {
          // exposed + bubble windows occupy the lower strip
          const cy = laneY + 6 + computeH;
          const h = Math.max(5, barH - computeH);
          ctx.fillStyle = STREAM_FILL[task.stream];
          ctx.strokeStyle = STREAM_STROKE[task.stream];
          ctx.lineWidth = 0.9;
          ctx.setLineDash(task.stream === 'bubble' ? [3, 2] : []);
          ctx.beginPath();
          ctx.roundRect(x1, cy, w, h, 2.5);
          ctx.fill();
          ctx.stroke();
          ctx.setLineDash([]);
        }
      }
    }

    // Crimson pipeline / straggler bubbles
    for (const bubble of gantt.bubbles) {
      const bx1 = timeToX(bubble.startMs);
      const bx2 = timeToX(bubble.startMs + bubble.durationMs);
      if (bx2 < plotX || bx1 > plotX + plotW) continue;
      const rowIdx = rankList.indexOf(bubble.rank);
      const lane = rowIdx >= 0 ? rowIdx : 0;
      const cx = clamp((bx1 + bx2) / 2, plotX + 8, plotX + plotW - 8);
      const cy = plotY + lane * rowH + rowH * 0.5;
      const rx = clamp((bx2 - bx1) / 2 + 6, 9, 22);
      const ry = clamp(rowH * 0.34, 7, 11);
      const pulse = 0.72 + 0.28 * Math.sin(playbackTimeMs * 0.9 + lane);
      ctx.save();
      ctx.shadowColor = `rgba(255, 46, 116, ${0.65 * pulse})`;
      ctx.shadowBlur = 12;
      ctx.fillStyle = 'rgba(255, 15, 91, 0.88)';
      ctx.strokeStyle = 'rgba(255, 227, 236, 0.92)';
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.ellipse(cx, cy, rx, ry, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.restore();
      // Exclamation glyph
      ctx.fillStyle = '#FFFFFF';
      ctx.font = 'bold 9px "JetBrains Mono", monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText('!', cx, cy + 0.5);
      // Cause caption
      const caption = bubble.cause.length > 18 ? `${bubble.cause.slice(0, 17)}...` : bubble.cause;
      ctx.font = '7.5px "JetBrains Mono", monospace';
      ctx.textAlign = 'left';
      ctx.textBaseline = 'bottom';
      const capX = clamp(cx + rx + 4, plotX + 4, plotX + plotW - 90);
      ctx.fillStyle = 'rgba(255, 143, 179, 0.88)';
      ctx.fillText(caption, capX, cy - ry + 2);
    }

    // Playhead
    const playX = timeToX(clamp(playbackTimeMs, 0, stepMs));
    if (playX >= plotX && playX <= plotX + plotW) {
      ctx.strokeStyle = '#FFFFFF';
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.moveTo(playX, plotY);
      ctx.lineTo(playX, plotY + plotH);
      ctx.stroke();
      ctx.fillStyle = '#FF2E74';
      ctx.beginPath();
      ctx.moveTo(playX - 4.5, plotY - 1);
      ctx.lineTo(playX + 4.5, plotY - 1);
      ctx.lineTo(playX, plotY + 5);
      ctx.closePath();
      ctx.fill();
    }

    ctx.restore();

    // Plot frame
    ctx.strokeStyle = 'rgba(255,255,255,0.08)';
    ctx.lineWidth = 1;
    ctx.strokeRect(plotX + 0.5, plotY + 0.5, plotW - 1, plotH - 1);

    // Hovered task tooltip
    const hoverPos = hoverRef.current;
    if (hoverPos && hoverPos.x >= plotX && hoverPos.x <= plotX + plotW && hoverPos.y >= plotY && hoverPos.y <= plotY + plotH) {
      const row = Math.floor((hoverPos.y - plotY) / rowH);
      const rank = rankList[clamp(row, 0, rankList.length - 1)];
      const t = start + ((hoverPos.x - plotX) / plotW) * span;
      const hit = (tasksByRank.get(rank) ?? []).find(
        (task) => t >= task.startMs && t <= task.startMs + task.durationMs,
      );
      if (hit) {
        const text = `${hit.label} · ${hit.durationMs.toFixed(2)} ms · R${hit.rank}`;
        ctx.font = '9.5px "JetBrains Mono", monospace';
        const textW = ctx.measureText(text).width + 14;
        const bx = clamp(hoverPos.x + 12, plotX + 4, plotX + plotW - textW - 4);
        const by = clamp(hoverPos.y - 26, plotY + 4, plotY + plotH - 24);
        ctx.fillStyle = 'rgba(8, 11, 14, 0.95)';
        ctx.strokeStyle = 'rgba(255,255,255,0.14)';
        ctx.beginPath();
        ctx.roundRect(bx, by, textW, 20, 7);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = 'rgba(255,255,255,0.86)';
        ctx.textAlign = 'left';
        ctx.textBaseline = 'middle';
        ctx.fillText(text, bx + 7, by + 10.5);
      }
    }
  }, [gantt, rankList, stepMs, zoom, viewStart, playbackTimeMs, hover, result.id]);

  const handlePointerDown = (event: React.PointerEvent<HTMLCanvasElement>) => {
    const rect = event.currentTarget.getBoundingClientRect();
    const x = event.clientX - rect.left;
    if (x < LABEL_W) return;
    dragRef.current = { x: event.clientX, viewStart, moved: false };
    event.currentTarget.setPointerCapture(event.pointerId);
  };

  const handlePointerMove = (event: React.PointerEvent<HTMLCanvasElement>) => {
    const rect = event.currentTarget.getBoundingClientRect();
    const x = event.clientX - rect.left;
    const y = event.clientY - rect.top;
    const drag = dragRef.current;
    if (drag) {
      const dx = event.clientX - drag.x;
      if (Math.abs(dx) > 3) drag.moved = true;
      if (drag.moved && zoom > 1) {
        const plotW = Math.max(1, sizeRef.current.width - LABEL_W - 14);
        const span = stepMs / zoom;
        const next = drag.viewStart - (dx / plotW) * span;
        setViewStart(clamp(next, 0, Math.max(0, stepMs - span)));
        hoverRef.current = null;
        setHover(null);
        return;
      }
    }
    hoverRef.current = { x, y };
    const plotX = LABEL_W;
    const plotW = Math.max(10, sizeRef.current.width - LABEL_W - 14);
    if (x >= plotX && x <= plotX + plotW) {
      const span = stepMs / zoom;
      const t = viewStart + ((x - plotX) / plotW) * span;
      setHover({ x, y, text: t.toFixed(2) });
    } else {
      setHover(null);
    }
  };

  const handlePointerUp = (event: React.PointerEvent<HTMLCanvasElement>) => {
    const drag = dragRef.current;
    dragRef.current = null;
    try {
      event.currentTarget.releasePointerCapture(event.pointerId);
    } catch {
      /* pointer capture may already be released */
    }
    if (!drag) return;
    const rect = event.currentTarget.getBoundingClientRect();
    const x = event.clientX - rect.left;
    const plotW = Math.max(10, sizeRef.current.width - LABEL_W - 14);
    if (!drag.moved && x >= LABEL_W && x <= LABEL_W + plotW) {
      const span = stepMs / zoom;
      const t = clamp(viewStart + ((x - LABEL_W) / plotW) * span, 0, stepMs);
      scrubRef.current?.(t);
    }
  };

  const handlePointerLeave = () => {
    hoverRef.current = null;
    setHover(null);
  };

  const pctZoom = Math.round(((zoom - MIN_ZOOM) / (MAX_ZOOM - MIN_ZOOM)) * 100);

  return (
    <section
      aria-label="Multi-rank overlap Gantt timeline"
      data-testid="gantt-timeline"
      className={['studio-panel overflow-hidden rounded-[1.4rem] p-4', className].join(' ')}
    >
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="flex items-center gap-2">
          <span className="grid size-7 place-items-center rounded-lg border border-white/[0.08] bg-white/[0.04] text-[#38BDF8]">
            <GanttChartSquare size={14} strokeWidth={2} />
          </span>
          <div>
            <p className="sc-mono-caps text-[8px] text-white/38">Overlap Timeline</p>
            <p className="text-[12.5px] font-semibold leading-tight text-white/86">
              Compute vs Collective Gantt · {rankList.length} ranks
            </p>
          </div>
        </div>

        <div className="flex items-center gap-1.5">
          <span className="sc-mono hidden items-center gap-1 rounded-full border border-[#FF2E74]/22 bg-[#FF0F5B]/8 px-2 py-1 text-[8.5px] text-[#FF8FB3] md:inline-flex">
            {gantt.exposedWindows.length} gaps &middot; {gantt.bubbles.length} bubbles
          </span>
          <span className="sc-mono hidden rounded-full border border-white/[0.07] bg-black/25 px-2 py-1 text-[8.5px] text-white/42 sm:inline">
            {zoom.toFixed(1)}× · {viewStart.toFixed(1)}–{(viewStart + viewSpan).toFixed(1)} ms
          </span>
          <div className="flex items-center gap-1 rounded-xl border border-white/[0.08] bg-[#0b0e11]/80 p-1">
            <button
              type="button"
              aria-label="Zoom out Gantt"
              onClick={() => zoomAround(1 / 1.4)}
              disabled={zoom <= MIN_ZOOM + 1e-6}
              className="grid size-6 place-items-center rounded-lg text-white/55 transition-colors hover:bg-white/[0.07] hover:text-white disabled:opacity-30"
            >
              <Minus size={12} />
            </button>
            <span className="sc-mono w-10 text-center text-[9px] text-white/58">{pctZoom}%</span>
            <button
              type="button"
              aria-label="Zoom in Gantt"
              onClick={() => zoomAround(1.4)}
              disabled={zoom >= MAX_ZOOM - 1e-6}
              className="grid size-6 place-items-center rounded-lg text-white/55 transition-colors hover:bg-white/[0.07] hover:text-white disabled:opacity-30"
            >
              <Plus size={12} />
            </button>
            <button
              type="button"
              aria-label="Fit Gantt to step"
              onClick={() => setView(1, 0)}
              className="grid size-6 place-items-center rounded-lg text-white/55 transition-colors hover:bg-white/[0.07] hover:text-white"
            >
              <Maximize2 size={11} />
            </button>
          </div>
        </div>
      </div>

      <div ref={hostRef} className="relative mt-3 h-[236px] w-full overflow-hidden rounded-xl border border-white/[0.055] bg-[#070a0d]/70">
        <canvas
          ref={canvasRef}
          data-testid="gantt-canvas"
          className="block cursor-crosshair touch-none select-none"
          role="img"
          aria-label={`Gantt timeline across ${rankList.length} ranks spanning ${stepMs.toFixed(2)} milliseconds`}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerCancel={handlePointerUp}
          onPointerLeave={handlePointerLeave}
        />
      </div>

      {/* Transport + synchronized playhead scrubber */}
      <div className="mt-2.5 flex flex-wrap items-center gap-2.5 rounded-xl border border-white/[0.06] bg-[#080b0e]/70 px-2.5 py-2">
        <button
          type="button"
          onClick={onTogglePlay}
          aria-label={playing ? 'Pause packet playback' : 'Play packet playback'}
          aria-pressed={playing}
          className="grid size-8 shrink-0 place-items-center rounded-xl border border-[#FF2E74]/35 bg-[#FF0F5B]/14 text-[#FF5C8D] transition-colors hover:bg-[#FF0F5B]/24 hover:text-white"
        >
          {playing ? <Pause size={13} /> : <Play size={13} className="translate-x-[1px]" />}
        </button>

        <span className="sc-mono w-[104px] shrink-0 text-[9.5px] tabular-nums text-white/58">
          <span className="text-white/88">{Math.min(playbackTimeMs, stepMs).toFixed(2)}</span> / {stepMs.toFixed(2)} ms
        </span>

        <div className="relative min-w-[150px] flex-1">
          <input
            type="range"
            data-testid="gantt-scrubber"
            aria-label="Gantt playhead scrubber synchronized with 3D packets"
            aria-valuetext={`${playbackTimeMs.toFixed(2)} of ${stepMs.toFixed(2)} milliseconds`}
            min={0}
            max={stepMs}
            step={Math.max(0.001, stepMs / 600)}
            value={Math.max(0, Math.min(stepMs, playbackTimeMs))}
            onChange={(event) => onScrub?.(Number(event.target.value))}
            className="h-1.5 w-full cursor-pointer appearance-none rounded-full bg-white/[0.09] accent-[#FF2E74]"
          />
        </div>

        <div className="flex shrink-0 items-center gap-0.5 rounded-lg border border-white/[0.07] bg-black/25 p-0.5" role="group" aria-label="Playback speed">
          {SPEED_OPTIONS.map((option) => (
            <button
              key={option}
              type="button"
              aria-pressed={speed === option}
              onClick={() => onSpeedChange?.(option)}
              className={[
                'sc-mono rounded-md px-1.5 py-0.5 text-[8.5px] transition-colors',
                speed === option ? 'bg-white/[0.11] text-white' : 'text-white/38 hover:text-white/75',
              ].join(' ')}
            >
              {option}x
            </button>
          ))}
        </div>

        <span className="sc-mono hidden shrink-0 items-center gap-1 text-[8px] text-white/28 xl:inline-flex">
          <span className="size-1.5 rounded-full bg-[#FF2E74] shadow-[0_0_8px_rgba(255,46,116,0.9)]" />
          playhead synced to {result.playback.paths.length} packet paths
        </span>
      </div>

      <div className="sc-mono mt-2 flex flex-wrap items-center gap-x-4 gap-y-1 border-t border-white/[0.06] pt-2 text-[8.5px] text-white/42">
        {STREAM_LEGEND.map((item) => (
          <span key={item.id} className="inline-flex items-center gap-1.5">
            <LegendMarker shape={item.shape} color={item.color} size={10} />
            {item.label}
          </span>
        ))}
        <span className="ml-auto hidden text-white/26 sm:inline">
          {hover ? `cursor ${hover.text} ms` : 'wheel zoom · drag pan · click scrub'}
        </span>
      </div>
    </section>
  );
}

export default GanttTimeline;

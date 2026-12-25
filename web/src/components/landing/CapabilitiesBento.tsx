import { useMemo, useState } from 'react';
import type { KeyboardEvent, PointerEvent } from 'react';
import { motion } from 'framer-motion';
import { Activity, Cpu, GitBranch, Radar, Route, SlidersHorizontal } from 'lucide-react';
import { simulateOffline } from '../../offline';

/* ------------------------------------------------------------------ */
/* 1 · Radar pulse ring                                                */
/* ------------------------------------------------------------------ */

interface FabricBlip {
  label: string;
  transport: string;
  x: number;
  y: number;
  color: string;
  bandwidth: string;
}

const FABRIC_BLIPS: FabricBlip[] = [
  { label: 'NVLink 5', transport: 'NVL72 rack', x: 204, y: 82, color: '#FF2E74', bandwidth: '1.8 TB/s per GPU' },
  { label: 'TPU ICI', transport: '3D torus', x: 102, y: 72, color: '#B4F558', bandwidth: '1.2 TB/s per TPU' },
  { label: 'InfiniBand', transport: 'XDR rail', x: 232, y: 162, color: '#38BDF8', bandwidth: '400 Gb/s per port' },
  { label: 'Optical', transport: 'Wrap links', x: 98, y: 172, color: '#A855F7', bandwidth: 'Low-radix torus' },
];

function RadarRingTile() {
  const [activeLabel, setActiveLabel] = useState<string>('NVLink 5');
  const [pinned, setPinned] = useState<string | null>(null);
  const active = FABRIC_BLIPS.find((b) => b.label === (pinned ?? activeLabel)) ?? FABRIC_BLIPS[0];

  return (
    <motion.article
      initial={{ opacity: 0, y: 22 }}
      whileInView={{ opacity: 1, y: 0 }}
      viewport={{ once: true, amount: 0.25 }}
      transition={{ duration: 0.6, ease: [0.16, 1, 0.3, 1] }}
      className="group relative flex flex-col overflow-hidden rounded-[1.75rem] border border-white/[0.075] bg-[linear-gradient(160deg,rgba(18,22,25,0.94),rgba(7,9,11,0.97))] p-5 shadow-[0_34px_80px_-48px_rgba(0,0,0,0.95)] sm:p-6"
      aria-labelledby="cap-radar-title"
    >
      <div className="flex items-start justify-between gap-3">
        <div>
          <span className="sc-mono-caps text-[9px] text-white/35">Fabric awareness</span>
          <h3 id="cap-radar-title" className="mt-1 text-[16px] font-semibold tracking-[-0.02em] text-white">
            Topology radar
          </h3>
        </div>
        <span className="grid size-9 place-items-center rounded-xl border border-[#FF0F5B]/30 bg-[#FF0F5B]/10 text-[#FF5C8D]">
          <Radar size={16} strokeWidth={1.9} />
        </span>
      </div>

      <div className="relative mx-auto mt-3 h-[228px] w-full max-w-[330px]">
        <div className="absolute inset-0 grid place-items-center">
          <div
            className="relative aspect-square h-[212px] w-[212px] overflow-hidden rounded-full border border-white/[0.06]"
            aria-hidden="true"
          >
            <div
              className="absolute inset-0 animate-[spin_7.5s_linear_infinite]"
              style={{
                background: 'conic-gradient(from 0deg, rgba(255,46,116,0.42), rgba(255,46,116,0.08) 42deg, transparent 78deg, transparent 360deg)',
                maskImage: 'radial-gradient(circle, transparent 0 7%, black 8% 99%, transparent 100%)',
                WebkitMaskImage: 'radial-gradient(circle, transparent 0 7%, black 8% 99%, transparent 100%)',
              }}
            />
          </div>
        </div>
        <svg viewBox="0 0 320 228" className="absolute inset-0 h-full w-full" fill="none" role="img" aria-label={`Radar showing ${active.label}: ${active.bandwidth}`}>
          <defs>
            <radialGradient id="radar-bg" cx="50%" cy="50%" r="50%">
              <stop offset="0" stopColor="#1b0a12" />
              <stop offset="1" stopColor="#050608" />
            </radialGradient>
            <filter id="radar-glow" x="-80%" y="-80%" width="260%" height="260%">
              <feGaussianBlur stdDeviation="4" result="b" />
              <feMerge>
                <feMergeNode in="b" />
                <feMergeNode in="SourceGraphic" />
              </feMerge>
            </filter>
          </defs>
          <circle cx="160" cy="114" r="106" fill="url(#radar-bg)" stroke="rgba(255,255,255,0.07)" />
          {[76, 48, 22].map((r) => (
            <circle key={r} cx="160" cy="114" r={r} stroke="rgba(255,255,255,0.075)" strokeDasharray={r === 48 ? '2 5' : undefined} />
          ))}
          <line x1="54" y1="114" x2="266" y2="114" stroke="rgba(255,255,255,0.055)" />
          <line x1="160" y1="8" x2="160" y2="220" stroke="rgba(255,255,255,0.055)" />
          <path d="M160 114 L160 8 A106 106 0 0 1 251 61 Z" fill="rgba(255,15,91,0.06)" />

          {FABRIC_BLIPS.map((blip) => {
            const isActive = blip.label === active.label;
            return (
              <g key={blip.label}>
                {isActive ? (
                  <>
                    <circle cx={blip.x} cy={blip.y} r="18" fill={blip.color} fillOpacity="0.1" className="animate-ping" style={{ transformOrigin: `${blip.x}px ${blip.y}px` }} />
                    <circle cx={blip.x} cy={blip.y} r="12" stroke={blip.color} strokeOpacity="0.45" />
                  </>
                ) : null}
                <circle
                  cx={blip.x}
                  cy={blip.y}
                  r={isActive ? 5 : 3.4}
                  fill={isActive ? blip.color : `${blip.color}99`}
                  filter={isActive ? 'url(#radar-glow)' : undefined}
                />
                <circle cx={blip.x} cy={blip.y} r="1.6" fill="#FFFFFF" fillOpacity="0.85" />
              </g>
            );
          })}

          <text x="160" y="111" textAnchor="middle" fill="rgba(255,255,255,0.42)" fontFamily="JetBrains Mono, monospace" fontSize="8" letterSpacing="1.4">
            ACTIVE FABRICS
          </text>
          <text x="160" y="130" textAnchor="middle" fill="#FFFFFF" fontFamily="Plus Jakarta Sans, sans-serif" fontWeight="800" fontSize="22">
            7
          </text>
        </svg>
      </div>

      <div className="rounded-2xl border border-white/[0.065] bg-black/30 px-3.5 py-3">
        <div className="flex items-center justify-between gap-2">
          <span className="text-[12.5px] font-semibold text-white">{active.label}</span>
          <span className="sc-mono text-[10px] text-white/45">{active.bandwidth}</span>
        </div>
        <div className="sc-mono-caps mt-1 text-[8.5px] text-white/32">{active.transport}</div>
      </div>

      <div className="mt-3 flex flex-wrap gap-1.5">
        {FABRIC_BLIPS.map((blip) => {
          const isActive = blip.label === active.label;
          return (
            <button
              key={blip.label}
              type="button"
              onMouseEnter={() => setActiveLabel(blip.label)}
              onMouseLeave={() => setActiveLabel(pinned ?? 'NVLink 5')}
              onFocus={() => setActiveLabel(blip.label)}
              onBlur={() => setActiveLabel(pinned ?? 'NVLink 5')}
              onClick={() => {
                const next = pinned === blip.label ? null : blip.label;
                setPinned(next);
                setActiveLabel(next ?? blip.label);
              }}
              aria-pressed={pinned === blip.label}
              className={[
                'sc-mono inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[9.5px] transition-colors duration-200 outline-none',
                isActive
                  ? 'border-white/20 bg-white/[0.08] text-white'
                  : 'border-white/[0.07] bg-white/[0.025] text-white/45 hover:text-white/75',
              ].join(' ')}
            >
              <span className="size-1.5 rounded-full" style={{ backgroundColor: blip.color }} />
              {blip.label}
            </button>
          );
        })}
      </div>
    </motion.article>
  );
}

/* ------------------------------------------------------------------ */
/* 2 · Flowing bandwidth spline                                        */
/* ------------------------------------------------------------------ */

interface SplinePoint {
  x: number;
  y: number;
  util: number;
  bw: number;
  timeMs: number;
}

function smoothPath(points: SplinePoint[]): string {
  if (points.length === 0) return '';
  if (points.length === 1) return `M ${points[0].x} ${points[0].y}`;
  let d = `M ${points[0].x.toFixed(2)} ${points[0].y.toFixed(2)}`;
  for (let i = 0; i < points.length - 1; i++) {
    const p0 = points[Math.max(0, i - 1)];
    const p1 = points[i];
    const p2 = points[i + 1];
    const p3 = points[Math.min(points.length - 1, i + 2)];
    const c1x = p1.x + (p2.x - p0.x) / 6;
    const c1y = p1.y + (p2.y - p0.y) / 6;
    const c2x = p2.x - (p3.x - p1.x) / 6;
    const c2y = p2.y - (p3.y - p1.y) / 6;
    d += ` C ${c1x.toFixed(2)} ${c1y.toFixed(2)}, ${c2x.toFixed(2)} ${c2y.toFixed(2)}, ${p2.x.toFixed(2)} ${p2.y.toFixed(2)}`;
  }
  return d;
}

function BandwidthSplineTile() {
  const result = useMemo(() => simulateOffline('llama-405b', { topology: 'nvl72', algorithm: 'pat' }), []);
  const series = useMemo(() => {
    const raw = result.utilizationSeries;
    const picked = raw.length > 14 ? Array.from({ length: 14 }, (_, i) => raw[Math.round((i / 13) * (raw.length - 1))]) : raw;
    if (picked.length > 0) return picked;
    return Array.from({ length: 14 }, (_, i) => ({
      timeMs: i * 0.06,
      utilization: 0.28 + 0.42 * Math.abs(Math.sin(i * 0.62)),
      exposedComm: 0.08,
      overlap: 0.6,
      bandwidthGBs: 520 + 280 * Math.abs(Math.sin(i * 0.62)),
      peakLinkUtilization: 0.5,
    }));
  }, [result.utilizationSeries]);

  const [hoverIndex, setHoverIndex] = useState(5);
  const width = 360;
  const height = 176;
  const pad = { left: 10, right: 10, top: 18, bottom: 26 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const points: SplinePoint[] = useMemo(
    () =>
      series.map((p, i) => ({
        x: pad.left + (i / Math.max(1, series.length - 1)) * plotW,
        y: pad.top + (1 - Math.max(0.04, Math.min(1, p.utilization))) * plotH,
        util: p.utilization,
        bw: p.bandwidthGBs,
        timeMs: p.timeMs,
      })),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [series],
  );

  const line = smoothPath(points);
  const area = `${line} L ${points[points.length - 1]?.x ?? pad.left} ${height - pad.bottom} L ${points[0]?.x ?? pad.left} ${height - pad.bottom} Z`;
  const selected = points[Math.max(0, Math.min(points.length - 1, hoverIndex))];

  const setFromClientX = (clientX: number, el: Element) => {
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0) return;
    const ratio = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
    setHoverIndex(Math.round(ratio * (points.length - 1)));
  };

  const onPointerMove = (event: PointerEvent<HTMLDivElement>) => {
    setFromClientX(event.clientX, event.currentTarget);
  };

  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    if (event.key === 'ArrowLeft') {
      event.preventDefault();
      setHoverIndex((i) => Math.max(0, i - 1));
    } else if (event.key === 'ArrowRight') {
      event.preventDefault();
      setHoverIndex((i) => Math.min(points.length - 1, i + 1));
    }
  };

  return (
    <motion.article
      initial={{ opacity: 0, y: 22 }}
      whileInView={{ opacity: 1, y: 0 }}
      viewport={{ once: true, amount: 0.25 }}
      transition={{ duration: 0.6, delay: 0.07, ease: [0.16, 1, 0.3, 1] }}
      className="group relative flex flex-col overflow-hidden rounded-[1.75rem] border border-white/[0.075] bg-[linear-gradient(160deg,rgba(18,22,25,0.94),rgba(7,9,11,0.97))] p-5 shadow-[0_34px_80px_-48px_rgba(0,0,0,0.95)] sm:p-6"
      aria-labelledby="cap-spline-title"
    >
      <div className="flex items-start justify-between gap-3">
        <div>
          <span className="sc-mono-caps text-[9px] text-white/35">Telemetry</span>
          <h3 id="cap-spline-title" className="mt-1 text-[16px] font-semibold tracking-[-0.02em] text-white">
            Bandwidth, alive
          </h3>
        </div>
        <span className="grid size-9 place-items-center rounded-xl border border-[#38BDF8]/25 bg-[#38BDF8]/10 text-[#38BDF8]">
          <Activity size={16} strokeWidth={1.9} />
        </span>
      </div>

      <div className="mt-5 flex items-end justify-between gap-3">
        <div>
          <div className="sc-mono text-[2rem] font-bold leading-none tracking-[-0.055em] text-[#B4F558]">
            {(selected.util * 100).toFixed(1)}
            <span className="ml-1 text-[13px] font-semibold text-[#B4F558]/65">%</span>
          </div>
          <div className="sc-mono-caps mt-1.5 text-[8.5px] text-white/35">Fabric utilization at sample</div>
        </div>
        <div className="text-right">
          <div className="sc-mono text-[13px] font-semibold text-white/80">{selected.bw.toFixed(0)} GB/s</div>
          <div className="sc-mono mt-1 text-[9.5px] text-white/35">t = {selected.timeMs.toFixed(2)} ms</div>
        </div>
      </div>

      <div
        className="relative mt-3 cursor-crosshair rounded-2xl border border-white/[0.06] bg-[#050608] px-1 pb-1 pt-2 outline-none focus-visible:ring-2 focus-visible:ring-[#38BDF8]/50"
        onPointerMove={onPointerMove}
        onPointerLeave={() => setHoverIndex(Math.min(5, points.length - 1))}
        onKeyDown={onKeyDown}
        tabIndex={0}
        role="slider"
        aria-label="Bandwidth utilization over step time. Use left and right arrow keys to inspect samples."
        aria-valuemin={0}
        aria-valuemax={points.length - 1}
        aria-valuenow={hoverIndex}
        aria-valuetext={`${(selected.util * 100).toFixed(1)} percent at ${selected.timeMs.toFixed(2)} milliseconds`}
      >
        <svg viewBox={`0 0 ${width} ${height}`} className="h-auto w-full" fill="none" aria-hidden="true">
          <defs>
            <linearGradient id="spline-area" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0" stopColor="#38BDF8" stopOpacity="0.34" />
              <stop offset="0.55" stopColor="#22C55E" stopOpacity="0.12" />
              <stop offset="1" stopColor="#22C55E" stopOpacity="0" />
            </linearGradient>
            <linearGradient id="spline-line" x1="0" y1="0" x2="1" y2="0">
              <stop offset="0" stopColor="#FF2E74" />
              <stop offset="0.45" stopColor="#38BDF8" />
              <stop offset="1" stopColor="#B4F558" />
            </linearGradient>
            <filter id="spline-glow" x="-30%" y="-30%" width="160%" height="160%">
              <feGaussianBlur stdDeviation="3.2" result="b" />
              <feMerge>
                <feMergeNode in="b" />
                <feMergeNode in="SourceGraphic" />
              </feMerge>
            </filter>
          </defs>

          {[0.25, 0.5, 0.75, 1].map((g) => {
            const y = pad.top + (1 - g) * plotH;
            return (
              <g key={g}>
                <line x1={pad.left} y1={y} x2={width - pad.right} y2={y} stroke="rgba(255,255,255,0.06)" strokeDasharray="3 5" />
                <text x={pad.left + 2} y={y - 4} fill="rgba(255,255,255,0.22)" fontSize="7.5" fontFamily="JetBrains Mono, monospace">
                  {Math.round(g * 100)}%
                </text>
              </g>
            );
          })}

          <path d={area} fill="url(#spline-area)" />
          <path d={line} stroke="url(#spline-line)" strokeWidth="2.2" strokeLinecap="round" filter="url(#spline-glow)" />
          <path d={line} stroke="rgba(255,255,255,0.75)" strokeWidth="0.7" strokeLinecap="round" strokeDasharray="2 7" className="sc-flow-dash" />

          {selected ? (
            <g>
              <line x1={selected.x} y1={pad.top} x2={selected.x} y2={height - pad.bottom} stroke="rgba(56,189,248,0.38)" strokeDasharray="3 3" />
              <circle cx={selected.x} cy={selected.y} r="8" fill="#38BDF8" fillOpacity="0.16" />
              <circle cx={selected.x} cy={selected.y} r="3.4" fill="#E0F7FF" stroke="#38BDF8" strokeWidth="1.6" />
            </g>
          ) : null}

          {points.map((p, i) => (
            <rect
              key={i}
              x={p.x - 2}
              y={pad.top}
              width="4"
              height={plotH}
              fill="transparent"
              onPointerEnter={() => setHoverIndex(i)}
            />
          ))}

          {[0, 0.25, 0.5, 0.75, 1].map((t) => {
            const idx = Math.round(t * (series.length - 1));
            const p = points[idx];
            return p ? (
              <text
                key={t}
                x={p.x}
                y={height - 8}
                textAnchor={t === 0 ? 'start' : t === 1 ? 'end' : 'middle'}
                fill="rgba(255,255,255,0.26)"
                fontSize="7.5"
                fontFamily="JetBrains Mono, monospace"
              >
                {p.timeMs.toFixed(1)}ms
              </text>
            ) : null;
          })}
        </svg>
      </div>

      <div className="mt-3 flex items-center justify-between gap-2 text-[10px] text-white/35">
        <span className="flex items-center gap-1.5">
          <span className="size-1.5 rounded-full bg-[#38BDF8]" /> Utilization spline
        </span>
        <span className="sc-mono-caps text-[8px] text-white/28">Hover or ← → to scrub</span>
      </div>
    </motion.article>
  );
}

/* ------------------------------------------------------------------ */
/* 3 · Chip-scale slider                                               */
/* ------------------------------------------------------------------ */

function fabricForChips(chips: number): { name: string; detail: string; bandwidth: number; color: string } {
  if (chips <= 16) return { name: 'NVLink domain', detail: 'Single node · 8 GPU base', bandwidth: 1.8, color: '#38BDF8' };
  if (chips <= 72) return { name: 'GB300 NVL72', detail: 'One rack · 72 GPU copper backplane', bandwidth: 1.8, color: '#FF2E74' };
  if (chips <= 128) return { name: '2D Torus / Dragonfly', detail: 'Dual-rack optical scale-out', bandwidth: 1.2, color: '#A855F7' };
  return { name: 'Ironwood 3D Torus', detail: '4 × 8 × 8 optical torus', bandwidth: 1.2, color: '#B4F558' };
}

function ChipSliderTile() {
  const [chips, setChips] = useState(72);
  const fabric = fabricForChips(chips);
  const aggregateTBs = (chips * fabric.bandwidth).toFixed(1);
  const activeCells = Math.max(2, Math.round((chips / 256) * 64));

  return (
    <motion.article
      initial={{ opacity: 0, y: 22 }}
      whileInView={{ opacity: 1, y: 0 }}
      viewport={{ once: true, amount: 0.25 }}
      transition={{ duration: 0.6, delay: 0.1, ease: [0.16, 1, 0.3, 1] }}
      className="group relative flex flex-col overflow-hidden rounded-[1.75rem] border border-white/[0.075] bg-[linear-gradient(160deg,rgba(18,22,25,0.94),rgba(7,9,11,0.97))] p-5 shadow-[0_34px_80px_-48px_rgba(0,0,0,0.95)] sm:p-6"
      aria-labelledby="cap-slider-title"
    >
      <div className="flex items-start justify-between gap-3">
        <div>
          <span className="sc-mono-caps text-[9px] text-white/35">Scale explorer</span>
          <h3 id="cap-slider-title" className="mt-1 text-[16px] font-semibold tracking-[-0.02em] text-white">
            Size the cluster
          </h3>
        </div>
        <span className="grid size-9 place-items-center rounded-xl border border-[#B4F558]/25 bg-[#B4F558]/10 text-[#B4F558]">
          <SlidersHorizontal size={16} strokeWidth={1.9} />
        </span>
      </div>

      <div className="mt-5 flex items-end justify-between gap-3">
        <div>
          <div className="sc-display text-[2.5rem] font-extrabold leading-none tracking-[-0.06em] text-white">
            {chips}
            <span className="ml-1.5 text-[13px] font-semibold tracking-[-0.01em] text-white/40">chips</span>
          </div>
          <div className="sc-mono-caps mt-1.5 text-[8.5px] text-white/35">Drag to resize the mesh</div>
        </div>
        <div className="text-right">
          <div className="sc-mono text-[13px] font-semibold" style={{ color: fabric.color }}>
            {aggregateTBs} TB/s
          </div>
          <div className="sc-mono-caps mt-1 text-[8px] text-white/32">aggregate bisection</div>
        </div>
      </div>

      <div className="relative mt-5 h-[128px] overflow-hidden rounded-2xl border border-white/[0.06] bg-[#050608] p-3">
        <div className="grid h-full grid-cols-16 gap-[3px]" style={{ gridTemplateColumns: 'repeat(16, minmax(0, 1fr))' }} aria-hidden="true">
          {Array.from({ length: 64 }, (_, i) => {
            const on = i < activeCells;
            const hot = on && i === activeCells - 1;
            return (
              <span
                key={i}
                className="rounded-[3px] transition-all duration-300"
                style={{
                  backgroundColor: on ? (hot ? '#FFFFFF' : fabric.color) : 'rgba(255,255,255,0.05)',
                  opacity: on ? (hot ? 1 : 0.34 + (i / 64) * 0.52) : 1,
                  boxShadow: hot ? `0 0 10px 1px ${fabric.color}` : undefined,
                }}
              />
            );
          })}
        </div>
        <div className="pointer-events-none absolute inset-0 bg-[radial-gradient(ellipse_at_center,transparent_40%,rgba(5,6,8,0.62)_100%)]" />
      </div>

      <div className="mt-4">
        <label htmlFor="chip-scale-slider" className="sr-only">
          Cluster chip count
        </label>
        <input
          id="chip-scale-slider"
          type="range"
          min={8}
          max={256}
          step={8}
          value={chips}
          onChange={(event) => setChips(Number(event.target.value))}
          className="sc-range w-full"
          style={{ accentColor: fabric.color }}
          aria-valuetext={`${chips} chips on ${fabric.name}`}
        />
        <div className="sc-mono mt-2 flex justify-between text-[8.5px] text-white/30">
          <span>8</span>
          <span>72 · NVL72</span>
          <span>128</span>
          <span>256</span>
        </div>
      </div>

      <div className="mt-auto flex items-start gap-2.5 rounded-2xl border border-white/[0.065] bg-black/30 px-3.5 py-3">
        <span className="mt-0.5 grid size-7 shrink-0 place-items-center rounded-lg" style={{ backgroundColor: `${fabric.color}1F`, color: fabric.color }}>
          <Cpu size={14} strokeWidth={1.9} />
        </span>
        <span>
          <span className="block text-[12.5px] font-semibold text-white">{fabric.name}</span>
          <span className="mt-0.5 block text-[10.5px] leading-snug text-white/40">{fabric.detail}</span>
        </span>
      </div>
    </motion.article>
  );
}

/* ------------------------------------------------------------------ */
/* 4 · Collective algorithm pill switcher                              */
/* ------------------------------------------------------------------ */

interface AlgoChoice {
  id: string;
  label: string;
  tagline: string;
  transport: string;
  cost: string;
  bestFor: string;
  barPct: number;
  color: string;
}

const ALGO_CHOICES: AlgoChoice[] = [
  {
    id: 'auto',
    label: 'Auto',
    tagline: 'Cost model picks the fastest legal collective per op.',
    transport: 'Adaptive · PAT / NVLS / Ring',
    cost: '0.28× – 1.0×',
    bestFor: 'Mixed graphs and unknown fabrics',
    barPct: 36,
    color: '#B4F558',
  },
  {
    id: 'ring',
    label: 'Ring',
    tagline: 'Bandwidth-optimal pipeline around the ring.',
    transport: 'NVLink / ICI / InfiniBand',
    cost: '2(N−1)/N',
    bestFor: 'Large messages on torus and ring',
    barPct: 78,
    color: '#FF2E74',
  },
  {
    id: 'nvls',
    label: 'NVLS',
    tagline: 'In-network reduction via NVLink Switch multicast.',
    transport: 'NVSwitch SHARP engines',
    cost: '0.35×',
    bestFor: 'NVL72 all-reduce and broadcast',
    barPct: 22,
    color: '#38BDF8',
  },
  {
    id: 'pat',
    label: 'PAT',
    tagline: 'Parallel Aggregated Transport across every rail.',
    transport: 'Multi-plane NVLink 5',
    cost: '0.28×',
    bestFor: 'Full-rack AllReduce at peak MFU',
    barPct: 14,
    color: '#A855F7',
  },
  {
    id: 'alltoall',
    label: 'AllToAll',
    tagline: 'Pairwise or hierarchical expert token dispatch.',
    transport: 'Rail-aware pairwise / hierarchical',
    cost: 'N−1 steps',
    bestFor: 'MoE expert routing and 3D-FFT',
    barPct: 62,
    color: '#F59E0B',
  },
];

function AlgorithmSwitcherTile() {
  const [selected, setSelected] = useState('auto');
  const active = ALGO_CHOICES.find((a) => a.id === selected) ?? ALGO_CHOICES[0];

  return (
    <motion.article
      initial={{ opacity: 0, y: 22 }}
      whileInView={{ opacity: 1, y: 0 }}
      viewport={{ once: true, amount: 0.25 }}
      transition={{ duration: 0.6, delay: 0.16, ease: [0.16, 1, 0.3, 1] }}
      className="group relative flex flex-col overflow-hidden rounded-[1.75rem] border border-white/[0.075] bg-[linear-gradient(160deg,rgba(18,22,25,0.94),rgba(7,9,11,0.97))] p-5 shadow-[0_34px_80px_-48px_rgba(0,0,0,0.95)] sm:p-6"
      aria-labelledby="cap-algo-title"
    >
      <div className="flex items-start justify-between gap-3">
        <div>
          <span className="sc-mono-caps text-[9px] text-white/35">Transport</span>
          <h3 id="cap-algo-title" className="mt-1 text-[16px] font-semibold tracking-[-0.02em] text-white">
            Collective router
          </h3>
        </div>
        <span className="grid size-9 place-items-center rounded-xl border border-[#A855F7]/25 bg-[#A855F7]/10 text-[#C084FC]">
          <Route size={16} strokeWidth={1.9} />
        </span>
      </div>

      <div className="mt-5 flex flex-wrap gap-1.5" role="tablist" aria-label="Collective algorithm">
        {ALGO_CHOICES.map((choice) => {
          const isActive = choice.id === selected;
          return (
            <button
              key={choice.id}
              type="button"
              role="tab"
              aria-selected={isActive}
              onClick={() => setSelected(choice.id)}
              className={[
                'sc-mono rounded-full border px-3 py-1.5 text-[10.5px] font-medium transition-all duration-300 outline-none',
                isActive
                  ? 'border-transparent text-[#050507] shadow-[0_8px_22px_-10px_rgba(255,255,255,0.4)]'
                  : 'border-white/[0.09] bg-white/[0.03] text-white/52 hover:border-white/20 hover:text-white',
              ].join(' ')}
              style={isActive ? { backgroundColor: choice.color } : undefined}
            >
              {choice.label}
            </button>
          );
        })}
      </div>

      <div className="mt-5 rounded-2xl border border-white/[0.065] bg-black/30 p-4">
        <div className="flex items-center gap-2.5">
          <span className="size-2.5 rounded-full" style={{ backgroundColor: active.color, boxShadow: `0 0 12px ${active.color}` }} />
          <span className="text-[13.5px] font-semibold text-white">{active.label}</span>
          <span className="sc-mono ml-auto text-[10px] text-white/42">{active.cost}</span>
        </div>
        <p className="mt-2 text-[12px] leading-relaxed text-white/50">{active.tagline}</p>

        <div className="mt-4 space-y-2">
          <div className="flex items-center justify-between gap-3 text-[10.5px]">
            <span className="text-white/35">Transport</span>
            <span className="sc-mono text-right text-white/65">{active.transport}</span>
          </div>
          <div className="flex items-center justify-between gap-3 text-[10.5px]">
            <span className="text-white/35">Best for</span>
            <span className="text-right text-white/65">{active.bestFor}</span>
          </div>
          <div className="pt-1">
            <div className="mb-1.5 flex items-center justify-between text-[9.5px] text-white/32">
              <span className="sc-mono-caps">Relative latency cost</span>
              <span className="sc-mono">{active.cost}</span>
            </div>
            <div className="h-1.5 overflow-hidden rounded-full bg-white/[0.06]">
              <div
                className="h-full rounded-full transition-all duration-500"
                style={{ width: `${active.barPct}%`, backgroundColor: active.color, boxShadow: `0 0 16px ${active.color}88` }}
              />
            </div>
          </div>
        </div>
      </div>

      <div className="mt-auto flex items-center gap-2 pt-4 text-[10.5px] text-white/35">
        <GitBranch size={13} className="shrink-0 text-white/30" />
        Legal algorithms are filtered per collective kind and fabric.
      </div>
    </motion.article>
  );
}

/**
 * 2×2 interactive technical capabilities bento: radar pulse ring, pointer-
 * scrubbable bandwidth spline, chip-scale slider (8–256 chips), and an
 * interactive collective algorithm pill switcher. Anchors the `#collectives`
 * navbar target.
 */
export function CapabilitiesBento() {
  return (
    <section
      id="collectives"
      className="relative isolate overflow-hidden border-b border-white/[0.06] bg-[#050507] py-24 sm:py-32"
      aria-labelledby="capabilities-title"
    >
      <div className="pointer-events-none absolute inset-0 -z-10" aria-hidden="true">
        <div className="absolute right-0 top-20 h-[420px] w-[520px] rounded-full bg-[#4C0519]/35 blur-[150px]" />
        <div className="absolute bottom-0 left-0 h-[380px] w-[480px] rounded-full bg-[#0F291E]/50 blur-[140px]" />
      </div>

      <div className="mx-auto max-w-[1320px] px-5 sm:px-8">
        <div className="flex flex-col gap-6 md:flex-row md:items-end md:justify-between">
          <div className="max-w-[680px]">
            <p className="sc-eyebrow text-[#FF5C8D]">Technical capabilities</p>
            <h2 id="capabilities-title" className="sc-display-lg mt-3 text-white">
              Built to be <span className="text-white/40">played with.</span>
            </h2>
          </div>
          <p className="sc-prose max-w-[420px] text-[13.5px] leading-relaxed text-white/42">
            Four live instruments, zero setup. Every control on this page runs the same
            deterministic engine that powers the full Studio.
          </p>
        </div>

        <div className="mt-12 grid gap-4 sm:gap-5 lg:grid-cols-2">
          <RadarRingTile />
          <BandwidthSplineTile />
          <ChipSliderTile />
          <AlgorithmSwitcherTile />
        </div>
      </div>
    </section>
  );
}

export default CapabilitiesBento;

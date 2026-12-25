import { useState } from 'react';
import { motion } from 'framer-motion';
import { Cpu, FileCode2, Gauge, GitBranch, Network, Route, Sparkles } from 'lucide-react';

type NodeId = 'stablehlo' | 'mesh' | 'fabric' | 'solver' | 'router' | 'trace';

interface FlowNode {
  id: NodeId;
  side: 'input' | 'output';
  eyebrow: string;
  title: string;
  detail: string;
  metric: string;
  icon: typeof FileCode2;
}

const INPUT_NODES: FlowNode[] = [
  {
    id: 'stablehlo',
    side: 'input',
    eyebrow: '01 · IR',
    title: 'StableHLO IR',
    detail: 'Portable ops, tensor shapes, dtypes',
    metric: '42 ops · 19 tensors',
    icon: FileCode2,
  },
  {
    id: 'mesh',
    side: 'input',
    eyebrow: '02 · Mesh',
    title: 'sdy.mesh',
    detail: 'data × tensor × pipeline device mesh',
    metric: '3D · 16 ranks',
    icon: Network,
  },
  {
    id: 'fabric',
    side: 'input',
    eyebrow: '03 · Fabric',
    title: 'NVL72 / Torus',
    detail: 'Topology graph, link bandwidth, cycles',
    metric: 'NVL72 · 1.8 TB/s',
    icon: Cpu,
  },
];

const OUTPUT_NODES: FlowNode[] = [
  {
    id: 'solver',
    side: 'output',
    eyebrow: 'A · Propagation',
    title: 'Shardy Solver',
    detail: 'Priority-round axis inference with conflict barriers',
    metric: '2 rounds · converged',
    icon: GitBranch,
  },
  {
    id: 'router',
    side: 'output',
    eyebrow: 'B · Transport',
    title: 'PAT / NVLS Router',
    detail: 'Collective synthesis, rail routing, cost model',
    metric: 'AllGather · AllReduce · A2A',
    icon: Route,
  },
  {
    id: 'trace',
    side: 'output',
    eyebrow: 'C · Schedule',
    title: 'Exact MFU & Trace',
    detail: 'Overlap schedule, bubbles, Perfetto export',
    metric: '68.2% MFU · 0.85 ms step',
    icon: Gauge,
  },
];

const BEAMS: { id: string; d: string; from: NodeId[]; to: NodeId[] }[] = [
  { id: 'in-1', d: 'M292 82 C 345 82, 358 192, 398 204', from: ['stablehlo'], to: ['solver', 'router', 'trace'] },
  { id: 'in-2', d: 'M292 240 C 338 240, 352 240, 394 240', from: ['mesh'], to: ['solver', 'router', 'trace'] },
  { id: 'in-3', d: 'M292 398 C 345 398, 358 288, 398 276', from: ['fabric'], to: ['solver', 'router', 'trace'] },
  { id: 'out-1', d: 'M606 198 C 648 186, 662 92, 704 86', from: ['stablehlo', 'mesh', 'fabric'], to: ['solver'] },
  { id: 'out-2', d: 'M606 240 C 648 240, 664 240, 704 240', from: ['stablehlo', 'mesh', 'fabric'], to: ['router'] },
  { id: 'out-3', d: 'M606 282 C 648 294, 662 388, 704 394', from: ['stablehlo', 'mesh', 'fabric'], to: ['trace'] },
];

const ALL_PATHS: Record<NodeId, string> = { stablehlo: 'in-1', mesh: 'in-2', fabric: 'in-3', solver: 'out-1', router: 'out-2', trace: 'out-3' };
const STAGE_COPY: Record<NodeId, { title: string; line: string }> = {
  stablehlo: { title: 'StableHLO IR in', line: 'Parsing ops and tensor contracts' },
  mesh: { title: 'sdy.mesh in', line: 'Fixing the physical device mesh' },
  fabric: { title: 'Fabric in', line: 'Weighting every link by topology' },
  solver: { title: 'Propagating', line: 'Resolving sharding axes round by round' },
  router: { title: 'Routing', line: 'Lowering collectives onto PAT / NVLS rails' },
  trace: { title: 'Scheduling', line: 'Overlapping compute and communication' },
};

/**
 * Interactive SHARDCRAFT Engine flow: three inputs feed a floating 3D
 * crimson-glass core cube, which branches into the solver, router, and exact
 * MFU/trace stage. Hovering or focusing any node lights its beams and updates
 * the cube's live stage readout.
 */
export function EngineFlow() {
  const [pinned, setPinned] = useState<NodeId | null>(null);
  const [hovered, setHovered] = useState<NodeId | null>(null);
  const active = hovered ?? pinned ?? 'solver';
  const activeBeam = ALL_PATHS[active];
  const activeIsInput = active === 'stablehlo' || active === 'mesh' || active === 'fabric';

  const isBeamActive = (beamId: string, from: NodeId[], to: NodeId[]) => {
    if (beamId === activeBeam) return true;
    if (activeIsInput && to.includes(active) === false && beamId.startsWith('out-')) return true;
    if (!activeIsInput && from.length === 3 && beamId.startsWith('in-')) return true;
    return false;
  };

  const renderNode = (node: FlowNode) => {
    const selected = active === node.id;
    return (
      <button
        key={node.id}
        type="button"
        onMouseEnter={() => setHovered(node.id)}
        onMouseLeave={() => setHovered(null)}
        onFocus={() => setHovered(node.id)}
        onBlur={() => setHovered(null)}
        onClick={() => setPinned((prev) => (prev === node.id ? null : node.id))}
        aria-pressed={pinned === node.id}
        data-active={selected}
        className={[
          'group relative flex w-full items-center gap-3 rounded-2xl border px-4 py-3.5 text-left backdrop-blur-xl transition-all duration-300 outline-none',
          node.side === 'input' ? 'lg:max-w-[300px]' : 'lg:max-w-[305px]',
          selected
            ? 'border-[#FF2E74]/55 bg-[#14070d]/85 shadow-[0_0_46px_-16px_rgba(255,15,91,0.9)]'
            : 'border-white/[0.08] bg-[#0a0c0f]/80 hover:border-white/[0.17] hover:bg-[#0e1114]/90',
        ].join(' ')}
      >
        <span
          className={[
            'grid size-9 shrink-0 place-items-center rounded-xl border transition-colors duration-300',
            selected
              ? 'border-[#FF0F5B]/45 bg-[#FF0F5B]/15 text-[#FF6B9C]'
              : 'border-white/[0.08] bg-white/[0.035] text-white/45 group-hover:text-white/75',
          ].join(' ')}
        >
          <node.icon size={16} strokeWidth={1.9} />
        </span>
        <span className="min-w-0 flex-1">
          <span className="sc-mono-caps block text-[9px] text-white/35">{node.eyebrow}</span>
          <span className="mt-0.5 block text-[13.5px] font-semibold tracking-[-0.015em] text-white">
            {node.title}
          </span>
          <span className="mt-0.5 block truncate text-[11px] text-white/40">{node.detail}</span>
        </span>
        <span className="sc-mono hidden shrink-0 text-right text-[9.5px] leading-tight text-white/36 xl:block">
          {node.metric}
        </span>
      </button>
    );
  };

  return (
    <section
      id="compiler"
      className="relative isolate overflow-hidden border-b border-white/[0.06] bg-[#050507] py-24 sm:py-32"
      aria-labelledby="engine-flow-title"
    >
      <div className="pointer-events-none absolute inset-0 -z-10" aria-hidden="true">
        <div className="absolute left-1/2 top-1/2 h-[520px] w-[820px] -translate-x-1/2 -translate-y-1/2 rounded-full bg-[#FF0F5B]/[0.085] blur-[140px]" />
        <div className="absolute inset-0 opacity-[0.05] [background-image:linear-gradient(to_right,white_1px,transparent_1px),linear-gradient(to_bottom,white_1px,transparent_1px)] [background-size:56px_56px] [mask-image:radial-gradient(ellipse_at_center,black,transparent_78%)]" />
      </div>

      <div className="mx-auto max-w-[1320px] px-5 sm:px-8">
        <div className="mx-auto max-w-3xl text-center">
          <p className="sc-eyebrow text-[#FF5C8D]">Inside the compiler</p>
          <h2 id="engine-flow-title" className="sc-display-lg mt-3 text-white">
            One core. <span className="text-white/42">Every sharding decision.</span>
          </h2>
          <p className="sc-prose sc-body-md mx-auto mt-4 max-w-2xl">
            StableHLO IR, the physical mesh, and the accelerator fabric collapse into a single
            propagation and routing engine — then fan out into exact cycle-level truth.
          </p>
        </div>

        <div className="relative mt-14 rounded-[2rem] border border-white/[0.065] bg-[#07090b]/60 p-4 backdrop-blur-sm sm:p-8">
          {/* Desktop beam canvas */}
          <svg
            viewBox="0 0 1000 480"
            preserveAspectRatio="none"
            className="pointer-events-none absolute inset-x-4 inset-y-8 hidden h-[calc(100%-4rem)] w-[calc(100%-2rem)] lg:block sm:inset-x-8 sm:inset-y-8"
            fill="none"
            aria-hidden="true"
          >
            <defs>
              <linearGradient id="engine-beam-dim" x1="0" x2="1" y1="0" y2="0">
                <stop offset="0" stopColor="#FF2E74" stopOpacity="0.15" />
                <stop offset="0.5" stopColor="#FF2E74" stopOpacity="0.42" />
                <stop offset="1" stopColor="#FF8FB3" stopOpacity="0.28" />
              </linearGradient>
              <linearGradient id="engine-beam-hot" x1="0" x2="1" y1="0" y2="0">
                <stop offset="0" stopColor="#FF5C8D" stopOpacity="0.4" />
                <stop offset="0.5" stopColor="#FF2E74" stopOpacity="1" />
                <stop offset="1" stopColor="#FFE3EC" stopOpacity="0.9" />
              </linearGradient>
              <filter id="engine-glow" x="-40%" y="-40%" width="180%" height="180%">
                <feGaussianBlur stdDeviation="4" result="b" />
                <feMerge>
                  <feMergeNode in="b" />
                  <feMergeNode in="SourceGraphic" />
                </feMerge>
              </filter>
            </defs>

            {BEAMS.map((beam) => {
              const hot = isBeamActive(beam.id, beam.from, beam.to);
              return (
                <g key={beam.id}>
                  <path
                    d={beam.d}
                    stroke={hot ? 'url(#engine-beam-hot)' : 'url(#engine-beam-dim)'}
                    strokeWidth={hot ? 2.1 : 1.15}
                    vectorEffect="non-scaling-stroke"
                    strokeLinecap="round"
                    filter={hot ? 'url(#engine-glow)' : undefined}
                  />
                  <path
                    d={beam.d}
                    stroke={hot ? '#FFE3EC' : '#FF8FB3'}
                    strokeOpacity={hot ? 0.9 : 0.3}
                    strokeWidth={hot ? 1.8 : 1}
                    strokeDasharray="3 15"
                    vectorEffect="non-scaling-stroke"
                    strokeLinecap="round"
                    className={hot ? 'sc-flow-dash-fast' : 'sc-flow-dash'}
                  />
                  {hot ? (
                    <circle r="3.4" fill="#FFE3EC" filter="url(#engine-glow)">
                      <animateMotion dur="1.8s" repeatCount="indefinite" path={beam.d} />
                    </circle>
                  ) : null}
                </g>
              );
            })}
          </svg>

          <div className="relative grid items-center gap-6 lg:grid-cols-[minmax(0,1fr)_220px_minmax(0,1fr)] lg:gap-0">
            {/* Inputs */}
            <div className="flex flex-col gap-3 lg:h-[440px] lg:justify-between">
              <div className="sc-mono-caps mb-1 flex items-center gap-2 text-white/35">
                <span className="h-px w-6 bg-white/20" /> Inputs
              </div>
              {INPUT_NODES.map(renderNode)}
            </div>

            {/* 3D Crimson Core Cube */}
            <div className="relative flex flex-col items-center justify-center py-5 lg:py-0">
              <div className="sc-engine-cube-scene relative grid size-[230px] place-items-center sm:size-[250px]">
                <span
                  aria-hidden="true"
                  className="absolute inset-4 rounded-full bg-[#FF0F5B]/25 blur-[52px]"
                />
                <span
                  aria-hidden="true"
                  className="absolute inset-0 rounded-full border border-[#FF2E74]/15 [mask-image:linear-gradient(to_bottom,black,transparent)]"
                />
                <motion.div
                  className="sc-engine-cube"
                  animate={{ y: [0, -7, 0] }}
                  transition={{ duration: 4.8, repeat: Infinity, ease: 'easeInOut' }}
                  aria-hidden="true"
                >
                  <div className="sc-cube-face sc-cube-front">
                    <span className="sc-mono-caps text-[9px] text-white/65">CORE</span>
                    <span className="sc-display text-[1.05rem] font-extrabold leading-none tracking-[-0.04em] text-white">
                      SHARD
                    </span>
                    <span className="sc-display text-[1.05rem] font-extrabold leading-none tracking-[-0.04em] text-[#FF2E74]">
                      CRAFT
                    </span>
                    <Sparkles size={13} className="mt-1 text-[#FF8FB3]" />
                  </div>
                  <div className="sc-cube-face sc-cube-back">
                    <span className="sc-mono text-[11px] font-semibold text-[#FF5C8D]">sdy.mesh</span>
                    <span className="sc-mono text-[9px] text-white/50">data × tensor × pp</span>
                  </div>
                  <div className="sc-cube-face sc-cube-right">
                    <span className="sc-mono text-[11px] font-semibold text-white/85">MFU</span>
                    <span className="sc-mono text-[8.5px] text-white/50">exact cycle</span>
                  </div>
                  <div className="sc-cube-face sc-cube-left">
                    <span className="sc-mono text-[11px] font-semibold text-white/85">SHD</span>
                    <span className="sc-mono text-[8.5px] text-white/50">propagate</span>
                  </div>
                  <div className="sc-cube-face sc-cube-top">
                    <span className="sc-mono-caps text-[8.5px] text-white/75">AUTO-SHARD</span>
                  </div>
                  <div className="sc-cube-face sc-cube-bottom">
                    <span className="sc-mono-caps text-[8.5px] text-[#FF8FB3]">GO + TS</span>
                  </div>
                </motion.div>
              </div>

              <div className="relative z-10 mt-4 text-center">
                <div className="sc-mono-caps inline-flex items-center gap-2 rounded-full border border-[#FF0F5B]/30 bg-[#1a0710]/80 px-3 py-1.5 backdrop-blur-xl">
                  <span className="size-1.5 animate-pulse rounded-full bg-[#FF2E74]" />
                  <span className="text-[#FF9ABB]">{STAGE_COPY[active].title}</span>
                </div>
                <p className="sc-mono mt-2 text-[10.5px] text-white/40">{STAGE_COPY[active].line}</p>
              </div>
            </div>

            {/* Outputs */}
            <div className="flex flex-col gap-3 lg:h-[440px] lg:items-end lg:justify-between">
              <div className="sc-mono-caps mb-1 flex items-center gap-2 text-white/35">
                Outputs <span className="h-px w-6 bg-white/20" />
              </div>
              {OUTPUT_NODES.map(renderNode)}
            </div>
          </div>

          {/* Mobile flow rail */}
          <div className="mt-5 flex items-center justify-center gap-2 text-[10px] text-white/30 lg:hidden">
            <span className="sc-mono-caps">Inputs</span>
            <span className="h-px w-8 bg-gradient-to-r from-transparent via-[#FF2E74]/70 to-transparent" />
            <span className="sc-mono-caps text-[#FF9ABB]">Core</span>
            <span className="h-px w-8 bg-gradient-to-r from-transparent via-[#FF2E74]/70 to-transparent" />
            <span className="sc-mono-caps">Outputs</span>
          </div>
        </div>

        <p className="sc-mono mt-4 text-center text-[10.5px] text-white/30">
          Tap any stage to pin its path — the core readout updates live.
        </p>
      </div>
    </section>
  );
}

export default EngineFlow;

import { useMemo } from 'react';
import { simulateOffline, PROTOCOL_COLORS, ALGORITHM_META } from '../../offline';
import type { CollectiveKind, SimulationResult } from '../../types';

const PREVIEW_PRESET = 'llama-405b';
const PREVIEW_TOPOLOGY = 'nvl72';
const PREVIEW_ALGORITHM = 'pat';

function usePreviewResult(): SimulationResult {
  return useMemo(
    () => simulateOffline(PREVIEW_PRESET, { topology: PREVIEW_TOPOLOGY, algorithm: PREVIEW_ALGORITHM }),
    [],
  );
}

/* ------------------------------------------------------------------ */
/* 01 · Live mini Shardy IR preview                                    */
/* ------------------------------------------------------------------ */

export function ShardyIRPreview() {
  const result = usePreviewResult();
  const lines = useMemo(() => {
    const raw = result.graph.source.split('\n').map((l) => l.trim()).filter(Boolean);
    const picked = raw.filter((line) => /sdy\.|sharding|mesh/.test(line)).slice(0, 5);
    return picked.length > 0 ? picked : raw.slice(0, 5);
  }, [result.graph.source]);

  const mesh = result.graph.mesh;
  const steps = result.shardy.steps.slice(0, 4);
  const converged = result.shardy.converged;

  return (
    <div className="overflow-hidden rounded-2xl border border-white/[0.08] bg-[#050608]" data-testid="preview-shardy-ir">
      <div className="flex items-center justify-between gap-2 border-b border-white/[0.06] px-3.5 py-2.5">
        <div className="flex items-center gap-2">
          <span className="flex gap-1" aria-hidden="true">
            <span className="size-2 rounded-full bg-[#FF0F5B]/80" />
            <span className="size-2 rounded-full bg-[#F59E0B]/70" />
            <span className="size-2 rounded-full bg-[#B4F558]/70" />
          </span>
          <span className="sc-mono text-[10.5px] text-white/50">llama_405b.sdy.mlir</span>
        </div>
        <span className="inline-flex items-center gap-1.5 rounded-full border border-[#B4F558]/25 bg-[#0F291E]/70 px-2 py-0.5">
          <span className="size-1.5 rounded-full bg-[#B4F558]" />
          <span className="sc-mono-caps text-[8.5px] text-[#B4F558]">{converged ? 'converged' : 'rounds'}</span>
        </span>
      </div>

      <div className="px-3.5 py-3">
        <pre className="sc-mono overflow-hidden text-[10.5px] leading-[1.75] text-white/62">
          {lines.map((line, i) => {
            const meshLine = line.includes('sdy.mesh');
            const shardLine = line.includes('sharding');
            return (
              <div key={`${i}-${line.slice(0, 16)}`} className="truncate">
                <span className="mr-3 inline-block w-3 select-none text-right text-white/20">{i + 1}</span>
                <span className={meshLine ? 'text-[#FF6B9C]' : shardLine ? 'text-[#B4F558]' : 'text-white/55'}>
                  {line}
                </span>
              </div>
            );
          })}
        </pre>

        <div className="mt-3 flex flex-wrap items-center gap-1.5 border-t border-white/[0.055] pt-3">
          <span className="sc-mono-caps text-[8.5px] text-white/30">mesh</span>
          {mesh.axes.map((axis) => (
            <span
              key={axis.name}
              className="sc-mono rounded-md border border-white/[0.08] bg-white/[0.035] px-1.5 py-0.5 text-[9.5px] text-white/60"
            >
              {axis.name}={axis.size}
            </span>
          ))}
          <span className="sc-mono ml-auto text-[9.5px] text-white/35">
            {result.shardy.totalChanges} changes · {result.shardy.iterations} rounds
          </span>
        </div>

        <div className="mt-2.5 space-y-1">
          {steps.map((step) => (
            <div key={step.id} className="flex items-center gap-2 text-[10px]">
              <span className="sc-mono w-[68px] shrink-0 truncate text-white/42">{step.tensor}</span>
              <span className="sc-mono flex min-w-0 flex-1 items-center gap-1 truncate text-white/35">
                <span className="text-white/35">[{step.from.join(',') || '∅'}]</span>
                <span className="text-[#FF5C8D]">→</span>
                <span className="text-[#B4F558]">[{step.to.join(',')}]</span>
              </span>
              <span className="sc-mono-caps hidden shrink-0 text-[8px] text-white/28 sm:block">
                {step.barrierBlocked ? 'barrier' : step.direction}
              </span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* 02 · Live collective flow preview                                   */
/* ------------------------------------------------------------------ */

const FLOW_COLORS: Record<CollectiveKind, string> = PROTOCOL_COLORS;

export function CollectiveFlowPreview() {
  const result = usePreviewResult();
  const rows = useMemo(
    () => [...result.collectives].sort((a, b) => b.durationMs - a.durationMs).slice(0, 3),
    [result.collectives],
  );
  const maxDuration = Math.max(1e-6, ...rows.map((r) => r.durationMs));

  return (
    <div className="overflow-hidden rounded-2xl border border-white/[0.08] bg-[#050608]" data-testid="preview-collective-flow">
      <div className="flex items-center justify-between border-b border-white/[0.06] px-3.5 py-2.5">
        <span className="sc-mono text-[10.5px] text-white/50">collective_plan.nvl72</span>
        <span className="sc-mono-caps text-[8.5px] text-[#B4F558]">
          {ALGORITHM_META[result.algorithm].short} · {result.summary.ranks} ranks
        </span>
      </div>

      <div className="space-y-2.5 px-3.5 py-3.5">
        {rows.map((coll, index) => {
          const color = FLOW_COLORS[coll.kind];
          const pct = Math.max(8, Math.round((coll.durationMs / maxDuration) * 100));
          return (
            <div key={coll.id} className="rounded-xl border border-white/[0.055] bg-white/[0.02] px-3 py-2.5">
              <div className="flex items-center justify-between gap-2">
                <div className="flex min-w-0 items-center gap-2">
                  <span className="size-2 shrink-0 rounded-full" style={{ backgroundColor: color, boxShadow: `0 0 10px ${color}` }} />
                  <span className="truncate text-[11.5px] font-medium text-white/82">{coll.name}</span>
                </div>
                <span className="sc-mono shrink-0 text-[10px] text-white/48">{coll.durationMs.toFixed(3)} ms</span>
              </div>

              {/* Rank fabric rail with racing packet */}
              <div className="relative mt-2.5 h-6">
                <div className="absolute inset-x-0 top-1/2 flex -translate-y-1/2 items-center justify-between">
                  {['R0', 'R4', 'R8', 'R12', 'R15'].map((r, i) => (
                    <span
                      key={r}
                      className={[
                        'sc-mono z-10 rounded-md border px-1 py-0.5 text-[8px] leading-none',
                        i === 0 || i === 4
                          ? 'border-white/15 bg-[#0d1114] text-white/70'
                          : 'border-white/[0.07] bg-[#0a0c0e] text-white/35',
                      ].join(' ')}
                    >
                      {r}
                    </span>
                  ))}
                </div>
                <span
                  aria-hidden="true"
                  className="absolute left-7 right-7 top-1/2 h-px -translate-y-1/2"
                  style={{ background: `linear-gradient(90deg, transparent, ${color}99, transparent)` }}
                />
                {index !== 1 ? (
                  <span
                    aria-hidden="true"
                    className="sc-preview-packet absolute top-1/2 size-1.5 -translate-y-1/2 rounded-full"
                    style={{ backgroundColor: color, boxShadow: `0 0 12px 2px ${color}`, animationDelay: `${index * 0.4}s` }}
                  />
                ) : (
                  <span
                    aria-hidden="true"
                    className="sc-preview-packet absolute top-1/2 size-1.5 -translate-y-1/2 rounded-full"
                    style={{ backgroundColor: color, boxShadow: `0 0 12px 2px ${color}`, animationDelay: '0.2s' }}
                  />
                )}
              </div>

              <div className="mt-1.5 flex items-center gap-2">
                <span className="sc-mono-caps text-[8px] text-white/30">{coll.kind}</span>
                <span className="sc-mono text-[9px] text-white/32">· {ALGORITHM_META[coll.algorithm].short}</span>
                <div className="ml-auto h-1 w-20 overflow-hidden rounded-full bg-white/[0.07]">
                  <div className="h-full rounded-full" style={{ width: `${pct}%`, backgroundColor: color }} />
                </div>
                <span className="sc-mono w-8 text-right text-[9px] text-white/42">
                  {Math.round(coll.overlapPct)}%
                </span>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* 03 · Live overlap Gantt preview                                     */
/* ------------------------------------------------------------------ */

const GANTT_COLORS: Record<string, string> = {
  compute: '#B4F558',
  collective: '#38BDF8',
  exposed: '#FF5C8D',
  bubble: '#FF0F5B',
};

export function GanttOverlapPreview() {
  const result = usePreviewResult();
  const stepMs = Math.max(1e-6, result.gantt.stepMs);
  const ranks = result.gantt.ranks.slice(0, 7);

  return (
    <div className="overflow-hidden rounded-2xl border border-white/[0.08] bg-[#050608]" data-testid="preview-gantt">
      <div className="flex items-center justify-between border-b border-white/[0.06] px-3.5 py-2.5">
        <span className="sc-mono text-[10.5px] text-white/50">overlap_gantt.step</span>
        <div className="flex items-center gap-2.5">
          <span className="flex items-center gap-1 text-[9px] text-white/40">
            <span className="size-1.5 rounded-sm bg-[#B4F558]" /> compute
          </span>
          <span className="flex items-center gap-1 text-[9px] text-white/40">
            <span className="size-1.5 rounded-sm bg-[#38BDF8]" /> collective
          </span>
          <span className="flex items-center gap-1 text-[9px] text-white/40">
            <span className="size-1.5 rounded-sm bg-[#FF0F5B]" /> bubble
          </span>
        </div>
      </div>

      <div className="px-3.5 py-3.5">
        <div className="space-y-1.5">
          {ranks.map((rank) => {
            const tasks = result.gantt.tasks.filter((t) => t.rank === rank);
            const bubbles = result.gantt.bubbles.filter((b) => b.rank === rank);
            return (
              <div key={rank} className="flex items-center gap-2">
                <span className="sc-mono w-5 shrink-0 text-[8.5px] text-white/32">R{rank}</span>
                <div className="relative h-3.5 flex-1 overflow-hidden rounded-[4px] border border-white/[0.045] bg-white/[0.025]">
                  {tasks.map((task) => {
                    const left = Math.max(0, Math.min(100, (task.startMs / stepMs) * 100));
                    const width = Math.max(1.2, Math.min(100 - left, (task.durationMs / stepMs) * 100));
                    if (width <= 0 || left >= 100) return null;
                    const color = GANTT_COLORS[task.stream] ?? '#38BDF8';
                    return (
                      <span
                        key={task.id}
                        title={`${task.label} · ${task.durationMs.toFixed(3)} ms`}
                        className="absolute bottom-[2px] top-[2px] rounded-[2px]"
                        style={{
                          left: `${left}%`,
                          width: `${width}%`,
                          backgroundColor: task.stream === 'compute' ? `${color}cc` : `${color}aa`,
                        }}
                      />
                    );
                  })}
                  {bubbles.map((bubble, i) => {
                    const left = Math.max(0, Math.min(100, (bubble.startMs / stepMs) * 100));
                    const width = Math.max(1.5, Math.min(100 - left, (bubble.durationMs / stepMs) * 100));
                    return (
                      <span
                        key={`${bubble.rank}-${i}`}
                        title={bubble.cause}
                        className="absolute bottom-0 top-0 bg-[#FF0F5B]/55"
                        style={{ left: `${left}%`, width: `${width}%` }}
                      />
                    );
                  })}
                </div>
              </div>
            );
          })}
        </div>

        <div className="sc-mono mt-3 flex items-center justify-between border-t border-white/[0.055] pt-2.5 text-[9.5px] text-white/38">
          <span>
            step <span className="text-white/70">{result.summary.stepMs.toFixed(3)} ms</span>
          </span>
          <span>
            exposed <span className="text-[#FF6B9C]">{(result.summary.exposedCommMs).toFixed(3)} ms</span>
          </span>
          <span>
            MFU <span className="text-[#B4F558]">{(result.summary.mfu * 100).toFixed(1)}%</span>
          </span>
        </div>
      </div>
    </div>
  );
}

export function CarouselPreview({ stepIndex }: { stepIndex: number }) {
  if (stepIndex === 0) return <ShardyIRPreview />;
  if (stepIndex === 1) return <CollectiveFlowPreview />;
  return <GanttOverlapPreview />;
}

export default CarouselPreview;

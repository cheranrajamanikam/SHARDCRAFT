import { useState } from 'react';
import { CheckCircle2, GitBranch, Layers } from 'lucide-react';
import type { ShardyResult } from '../types';

export interface ShardyRoundsProps {
  shardy: ShardyResult;
  className?: string;
}

const PRIORITY_META: { priority: number; label: string; accent: string }[] = [
  { priority: 0, label: 'Data', accent: '#FF2E74' },
  { priority: 1, label: 'Tensor', accent: '#B4F558' },
  { priority: 2, label: 'Expert', accent: '#A855F7' },
  { priority: 3, label: 'Pipeline', accent: '#38BDF8' },
];

/**
 * Priority-round stepper showing how Rounds 0-3 resolved tensor axes during
 * Shardy propagation. Clicking a round reveals its per-tensor resolutions,
 * rules and reasons; rounds with no assigned axes remain as idle slots.
 */
export function ShardyRounds({ shardy, className = '' }: ShardyRoundsProps) {
  const rounds = PRIORITY_META.map((meta) => ({
    meta,
    round: shardy.rounds.find((r) => r.priority === meta.priority) ?? null,
  }));
  const firstActive = rounds.find((r) => r.round !== null)?.meta.priority ?? 0;
  const [selected, setSelected] = useState<number>(firstActive);
  const [lastKey, setLastKey] = useState(`${shardy.rounds.length}:${shardy.totalChanges}`);
  const currentKey = `${shardy.rounds.length}:${shardy.totalChanges}`;
  if (currentKey !== lastKey) {
    setLastKey(currentKey);
    setSelected(firstActive);
  }

  const activeEntry = rounds.find((r) => r.meta.priority === selected) ?? rounds[0];
  const activeRound = activeEntry.round;
  const accent = activeEntry.meta.accent;

  return (
    <section
      aria-label="Shardy priority rounds"
      data-testid="shardy-rounds"
      className={['studio-panel rounded-[1.4rem] p-4', className].join(' ')}
    >
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <span className="grid size-7 place-items-center rounded-lg border border-white/[0.08] bg-white/[0.04] text-[#A855F7]">
            <GitBranch size={14} strokeWidth={2} />
          </span>
          <div>
            <p className="sc-mono-caps text-[8px] text-white/38">Propagation Schedule</p>
            <p className="text-[12.5px] font-semibold leading-tight text-white/86">Priority Rounds 0–3</p>
          </div>
        </div>
        <span
          className={[
            'sc-mono inline-flex items-center gap-1 rounded-full border px-2 py-1 text-[8px]',
            shardy.converged
              ? 'border-[#B4F558]/25 bg-[#0F291E]/55 text-[#B4F558]'
              : 'border-[#F59E0B]/25 bg-[#F59E0B]/10 text-[#FCD34D]',
          ].join(' ')}
        >
          <CheckCircle2 size={9} /> {shardy.iterations} iters
        </span>
      </div>

      {/* Stepper rail */}
      <ol className="mt-3.5 grid grid-cols-4 gap-1.5" aria-label="Priority rounds">
        {rounds.map(({ meta, round }) => {
          const isSelected = meta.priority === selected;
          const isIdle = !round || round.axes.length === 0;
          return (
            <li key={meta.priority} className="relative">
              <button
                type="button"
                onClick={() => setSelected(meta.priority)}
                aria-pressed={isSelected}
                aria-label={`Round ${meta.priority}: ${round?.name ?? meta.label}`}
                className={[
                  'flex w-full flex-col items-center gap-1 rounded-xl border px-1.5 py-2 transition-all duration-200',
                  isSelected ? 'bg-white/[0.055]' : 'border-white/[0.055] bg-white/[0.018] hover:bg-white/[0.04]',
                ].join(' ')}
                style={
                  isSelected
                    ? { borderColor: `${meta.accent}66`, boxShadow: `inset 0 0 22px ${meta.accent}14` }
                    : undefined
                }
              >
                <span
                  className="sc-mono grid size-6 place-items-center rounded-full text-[9px] font-bold"
                  style={{
                    backgroundColor: isIdle ? 'rgba(255,255,255,0.06)' : `${meta.accent}22`,
                    color: isIdle ? 'rgba(255,255,255,0.32)' : meta.accent,
                    boxShadow: isSelected ? `0 0 0 1.5px ${meta.accent}88` : undefined,
                  }}
                >
                  {meta.priority}
                </span>
                <span
                  className={[
                    'sc-mono-caps text-[7px]',
                    isIdle ? 'text-white/26' : isSelected ? 'text-white/82' : 'text-white/44',
                  ].join(' ')}
                >
                  {meta.label}
                </span>
                <span className="sc-mono text-[8px] text-white/32">
                  {round ? `${round.changes} chg` : 'idle'}
                </span>
              </button>
            </li>
          );
        })}
      </ol>

      {/* Selected round details */}
      <div className="mt-3 rounded-xl border border-white/[0.06] bg-black/20 p-2.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <p className="text-[11.5px] font-semibold text-white/86">
            <span className="sc-mono mr-1.5" style={{ color: accent }}>
              Round {activeEntry.meta.priority}
            </span>
            {activeRound?.name ?? `${activeEntry.meta.label} Parallelism`}
          </p>
          <div className="flex flex-wrap items-center gap-1">
            {(activeRound?.axes ?? []).length > 0 ? (
              activeRound!.axes.map((axis) => (
                <span
                  key={axis}
                  className="sc-mono rounded-md border border-white/[0.08] bg-white/[0.04] px-1.5 py-0.5 text-[8.5px]"
                  style={{ color: accent }}
                >
                  [{axis}]
                </span>
              ))
            ) : (
              <span className="sc-mono text-[8.5px] text-white/30">no mesh axes assigned</span>
            )}
          </div>
        </div>

        {activeRound && activeRound.resolutions.length > 0 ? (
          <ul className="mt-2 max-h-[132px] space-y-1.5 overflow-auto pr-1">
            {activeRound.resolutions.map((res, index) => (
              <li
                key={`${res.tensor}-${res.dim}-${index}`}
                className="rounded-lg border border-white/[0.05] bg-white/[0.022] px-2 py-1.5"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="sc-mono truncate text-[9.5px] text-white/82">
                    {res.tensor}
                    <span className="text-white/34"> · dim {res.dim}</span>
                  </span>
                  <span
                    className="sc-mono shrink-0 rounded-md px-1.5 py-0.5 text-[8px]"
                    style={{ backgroundColor: `${accent}1c`, color: accent }}
                  >
                    {res.axes.length > 0 ? res.axes.map((a) => `[${a}]`).join(' ') : 'replicated'}
                  </span>
                </div>
                <p className="sc-mono mt-0.5 truncate text-[8px] text-white/34" title={res.reason}>
                  {res.rule} — {res.reason}
                </p>
              </li>
            ))}
          </ul>
        ) : (
          <p className="sc-mono mt-2 flex items-center gap-1.5 text-[9px] text-white/32">
            <Layers size={11} /> No axes resolved in this priority round for the current mesh.
          </p>
        )}
      </div>

      <div className="sc-mono mt-2.5 flex flex-wrap items-center gap-x-3 gap-y-1 border-t border-white/[0.06] pt-2 text-[8px] text-white/36">
        <span>{shardy.totalChanges} total changes</span>
        <span>{shardy.steps.length} propagation steps</span>
        {shardy.barrierBlocked > 0 ? (
          <span className="text-[#FCD34D]">{shardy.barrierBlocked} barrier-blocked</span>
        ) : (
          <span className="text-[#B4F558]">0 barriers</span>
        )}
      </div>
    </section>
  );
}

export default ShardyRounds;

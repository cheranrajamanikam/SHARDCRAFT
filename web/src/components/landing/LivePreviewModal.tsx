import { useEffect, useMemo, useRef } from 'react';
import { createPortal } from 'react-dom';
import { Link } from 'react-router-dom';
import { AnimatePresence, motion } from 'framer-motion';
import { ArrowRight, Cpu, Gauge, Network, Timer, X } from 'lucide-react';
import { ALGORITHM_META, PROTOCOL_COLORS, getTopology, mapRankToDevice, simulateOffline } from '../../offline';
import { studioHref } from '../../lib/routes';

export interface LivePreviewModalProps {
  open: boolean;
  onClose: () => void;
  presetId?: string;
  topology?: string;
  algorithm?: string;
}

/**
 * Live preview modal launched from the manifesto banner. Runs the deterministic
 * browser engine on demand to preview the 72-GPU mesh, synthesized collectives,
 * and exact MFU before deep-linking into the full 3D Studio.
 */
export function LivePreviewModal({
  open,
  onClose,
  presetId = 'llama-405b',
  topology = 'nvl72',
  algorithm = 'pat',
}: LivePreviewModalProps) {
  const closeRef = useRef<HTMLButtonElement | null>(null);

  const result = useMemo(
    () => (open ? simulateOffline(presetId, { topology, algorithm }) : null),
    [open, presetId, topology, algorithm],
  );
  const topo = useMemo(() => getTopology(topology), [topology]);

  useEffect(() => {
    if (!open) return;
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') onClose();
    };
    document.addEventListener('keydown', onKey);
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    const focusTimer = window.setTimeout(() => closeRef.current?.focus(), 30);
    return () => {
      document.removeEventListener('keydown', onKey);
      document.body.style.overflow = previousOverflow;
      window.clearTimeout(focusTimer);
    };
  }, [open, onClose]);

  if (typeof document === 'undefined') return null;

  const activeDevices = new Set<number>();
  if (result) {
    for (let rank = 0; rank < result.summary.ranks; rank++) {
      activeDevices.add(mapRankToDevice(rank, result.summary.ranks, topo.chips));
    }
  }
  const topCollectives = result
    ? [...result.collectives].sort((a, b) => b.durationMs - a.durationMs).slice(0, 4)
    : [];

  return createPortal(
    <AnimatePresence>
      {open && result ? (
        <motion.div
          className="fixed inset-0 z-[120] flex items-center justify-center p-4 sm:p-6"
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          transition={{ duration: 0.22 }}
        >
          <button
            type="button"
            aria-label="Close live preview"
            className="absolute inset-0 cursor-default bg-black/75 backdrop-blur-md"
            onClick={onClose}
            tabIndex={-1}
          />

          <motion.div
            role="dialog"
            aria-modal="true"
            aria-labelledby="live-preview-title"
            initial={{ opacity: 0, y: 26, scale: 0.97 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: 16, scale: 0.98 }}
            transition={{ duration: 0.35, ease: [0.16, 1, 0.3, 1] }}
            className="sc-glass relative z-10 max-h-[90vh] w-full max-w-2xl overflow-y-auto rounded-[1.75rem] border-white/[0.12] p-5 shadow-[0_50px_140px_-40px_rgba(0,0,0,1)] sm:p-7"
          >
            <span
              aria-hidden="true"
              className="pointer-events-none absolute inset-x-14 top-0 h-px bg-gradient-to-r from-transparent via-[#FF0F5B] to-transparent"
            />
            <div className="flex items-start justify-between gap-4">
              <div>
                <div className="sc-mono-caps flex items-center gap-2 text-[#FF5C8D]">
                  <span className="relative flex size-1.5">
                    <span className="absolute inline-flex size-full animate-ping rounded-full bg-[#FF0F5B] opacity-70" />
                    <span className="relative inline-flex size-1.5 rounded-full bg-[#FF0F5B]" />
                  </span>
                  Live browser preview
                </div>
                <h3 id="live-preview-title" className="sc-display-md mt-2 text-white">
                  {result.graph.name}
                </h3>
                <p className="sc-mono mt-1.5 text-[11.5px] text-white/45">
                  {topo.name} · mesh {result.summary.mesh} · {result.summary.ranks} active ranks
                </p>
              </div>
              <button
                ref={closeRef}
                type="button"
                onClick={onClose}
                aria-label="Close live preview"
                className="grid size-9 shrink-0 place-items-center rounded-full border border-white/10 bg-white/[0.05] text-white/65 transition-colors hover:bg-white/[0.1] hover:text-white"
              >
                <X size={16} />
              </button>
            </div>

            <div className="mt-5 grid grid-cols-2 gap-2.5 sm:grid-cols-4">
              {[
                { icon: Gauge, label: 'Cluster MFU', value: `${(result.summary.mfu * 100).toFixed(1)}%`, tone: 'text-[#B4F558]' },
                { icon: Timer, label: 'Step time', value: `${result.summary.stepMs.toFixed(2)} ms`, tone: 'text-white' },
                { icon: Network, label: 'Collectives', value: `${result.summary.collectives}`, tone: 'text-white' },
                { icon: Cpu, label: 'Fabric links', value: `${result.links.length}`, tone: 'text-white' },
              ].map((tile) => (
                <div key={tile.label} className="rounded-2xl border border-white/[0.07] bg-black/30 px-3.5 py-3">
                  <div className="flex items-center gap-1.5 text-[10.5px] text-white/40">
                    <tile.icon size={12} />
                    {tile.label}
                  </div>
                  <div className={`sc-mono mt-1.5 text-[1.25rem] font-bold tracking-[-0.04em] ${tile.tone}`}>
                    {tile.value}
                  </div>
                </div>
              ))}
            </div>

            <div className="mt-5 grid gap-5 sm:grid-cols-[1.05fr_0.95fr]">
              {/* Mini 72-chip fabric map */}
              <div className="rounded-2xl border border-white/[0.07] bg-[#060709]/80 p-4">
                <div className="flex items-center justify-between">
                  <span className="sc-mono-caps text-[10px] text-white/45">Chip fabric · {topo.chips} devices</span>
                  <span className="sc-mono-caps text-[10px] text-[#B4F558]">{result.summary.ranks} active</span>
                </div>
                <div
                  className="mt-3.5 grid gap-[5px]"
                  style={{ gridTemplateColumns: `repeat(${topo.kind === 'nvl72' ? 12 : 8}, minmax(0, 1fr))` }}
                  aria-hidden="true"
                >
                  {Array.from({ length: topo.chips }, (_, chip) => {
                    const active = activeDevices.has(chip);
                    return (
                      <span
                        key={chip}
                        className={[
                          'aspect-square rounded-[3px] border transition-colors',
                          active
                            ? 'border-[#B4F558]/50 bg-[#B4F558]/70 shadow-[0_0_10px_-2px_rgba(180,245,88,0.8)]'
                            : 'border-white/[0.06] bg-white/[0.045]',
                        ].join(' ')}
                      />
                    );
                  })}
                </div>
                <div className="mt-4 flex items-center gap-4 text-[10.5px] text-white/40">
                  <span className="flex items-center gap-1.5">
                    <span className="size-2 rounded-[2px] bg-[#B4F558]/80" /> Active mesh ranks
                  </span>
                  <span className="flex items-center gap-1.5">
                    <span className="size-2 rounded-[2px] bg-white/15" /> Idle chips
                  </span>
                </div>
              </div>

              {/* Synthesized collectives */}
              <div className="rounded-2xl border border-white/[0.07] bg-[#060709]/80 p-4">
                <span className="sc-mono-caps text-[10px] text-white/45">Synthesized collectives</span>
                <div className="mt-3 space-y-2.5">
                  {topCollectives.map((coll) => {
                    const color = PROTOCOL_COLORS[coll.kind];
                    return (
                      <div key={coll.id} className="flex items-center justify-between gap-3">
                        <div className="min-w-0">
                          <div className="truncate text-[12.5px] font-medium text-white/85">{coll.name}</div>
                          <div className="sc-mono mt-0.5 text-[10.5px] text-white/40">
                            {coll.kind} · {ALGORITHM_META[coll.algorithm].short} · {coll.axes.join('+') || 'all'}
                          </div>
                        </div>
                        <div className="flex shrink-0 items-center gap-2">
                          <span className="sc-mono text-[11px] text-white/60">{coll.durationMs.toFixed(3)} ms</span>
                          <span className="size-2 rounded-full" style={{ backgroundColor: color }} />
                        </div>
                      </div>
                    );
                  })}
                </div>
                <div className="mt-4 rounded-xl border border-[#B4F558]/15 bg-[#0F291E]/50 px-3 py-2 text-[11px] leading-snug text-white/55">
                  Deterministic offline engine · {result.summary.ops} graph ops ·{' '}
                  {result.links.filter((l) => l.status === 'congested').length} congested links
                </div>
              </div>
            </div>

            <div className="mt-6 flex flex-col-reverse items-stretch gap-2.5 sm:flex-row sm:items-center sm:justify-end">
              <Link
                to={studioHref({ preset: presetId, topology, algorithm, view: 'shardy' })}
                onClick={onClose}
                className="inline-flex items-center justify-center rounded-full border border-white/12 bg-white/[0.04] px-4 py-2.5 text-[13px] font-semibold text-white/80 transition-colors hover:bg-white/[0.08] hover:text-white"
              >
                Inspect Shardy IR
              </Link>
              <Link
                to={studioHref({ preset: presetId, topology, algorithm })}
                onClick={onClose}
                className="group inline-flex items-center justify-center gap-2 rounded-full bg-[#FF0F5B] px-5 py-2.5 text-[13px] font-semibold text-white shadow-[0_0_40px_-12px_rgba(255,15,91,0.95)] transition-all hover:bg-[#FF2E74]"
              >
                Open Live 72-GPU Mesh
                <ArrowRight size={15} className="transition-transform group-hover:translate-x-0.5" />
              </Link>
            </div>
          </motion.div>
        </motion.div>
      ) : null}
    </AnimatePresence>,
    document.body,
  );
}

export default LivePreviewModal;

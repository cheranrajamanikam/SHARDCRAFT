import { useEffect, useMemo, useRef, useState } from 'react';
import {
  ChevronDown,
  Cpu,
  Download,
  FileText,
  Network,
  Route,
  Search,
  X,
} from 'lucide-react';
import {
  ALGORITHM_META,
  ALL_ALGORITHMS,
  PRESETS,
  TOPOLOGIES,
  getTopology,
} from '../offline';
import { usePerfettoDownload } from './PerfettoExport';
import type { StudioEngine } from './useStudioEngine';

export interface CommandBarProps {
  engine: StudioEngine;
  onOpenScorecard?: () => void;
}

/**
 * Top matte command bar (Reference 2). Houses a fuzzy preset search, the
 * workload preset / fabric topology / collective algorithm selectors, and
 * quick export actions. Sticky under the Studio header.
 */
export function CommandBar({ engine, onOpenScorecard }: CommandBarProps) {
  const {
    presetId,
    topologyId,
    algorithm,
    setPreset,
    setTopology,
    setAlgorithm,
    setView,
  } = engine;
  const [query, setQuery] = useState('');
  const [open, setOpen] = useState(false);
  const boxRef = useRef<HTMLDivElement | null>(null);

  const perfetto = usePerfettoDownload(engine.result);
  const preset = PRESETS.find((p) => p.id === presetId) ?? PRESETS[0];
  const topo = getTopology(topologyId);

  const matches = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return PRESETS.slice(0, 6);
    return PRESETS.filter((p) => {
      const hay = [p.name, p.shortName, p.category, p.tagline, p.topology, p.algorithm, ...p.tags]
        .join(' ')
        .toLowerCase();
      return hay.includes(q);
    }).slice(0, 7);
  }, [query]);

  useEffect(() => {
    if (!open) return;
    const onDoc = (event: MouseEvent) => {
      if (boxRef.current && !boxRef.current.contains(event.target as Node)) setOpen(false);
    };
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') setOpen(false);
    };
    document.addEventListener('mousedown', onDoc);
    document.addEventListener('keydown', onKey);
    return () => {
      document.removeEventListener('mousedown', onDoc);
      document.removeEventListener('keydown', onKey);
    };
  }, [open]);

  const selectClass =
    'sc-mono h-9 w-full appearance-none rounded-xl border border-white/[0.08] bg-[#0d1013]/90 pl-8 pr-7 text-[11px] text-white/78 outline-none transition-colors hover:border-white/[0.16] focus:border-[#FF2E74]/50';

  return (
    <section
      aria-label="Studio command bar"
      className="studio-panel z-30 flex flex-wrap items-center gap-2 rounded-2xl p-2.5"
    >
      {/* Preset search */}
      <div ref={boxRef} className="relative order-1 min-w-[200px] flex-1 basis-[240px] lg:max-w-[330px]">
        <Search size={14} className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 text-white/35" />
        <input
          type="search"
          value={query}
          onChange={(event) => {
            setQuery(event.target.value);
            setOpen(true);
          }}
          onFocus={() => setOpen(true)}
          placeholder="Search 12 presets, fabrics, algos..."
          aria-label="Search workload presets"
          aria-expanded={open}
          aria-controls="command-search-results"
          role="combobox"
          className="sc-mono h-9 w-full rounded-xl border border-white/[0.08] bg-[#0b0e11]/90 pl-9 pr-8 text-[11px] text-white/82 placeholder:text-white/28 outline-none transition-colors focus:border-[#FF2E74]/50"
        />
        {query ? (
          <button
            type="button"
            aria-label="Clear preset search"
            onClick={() => {
              setQuery('');
              setOpen(false);
            }}
            className="absolute right-2 top-1/2 grid size-6 -translate-y-1/2 place-items-center rounded-lg text-white/40 hover:bg-white/[0.06] hover:text-white"
          >
            <X size={12} />
          </button>
        ) : (
          <kbd className="sc-mono pointer-events-none absolute right-2.5 top-1/2 -translate-y-1/2 rounded-md border border-white/[0.08] bg-white/[0.04] px-1.5 py-0.5 text-[8px] text-white/30">
            /
          </kbd>
        )}

        {open ? (
          <div
            id="command-search-results"
            role="listbox"
            aria-label="Preset search results"
            className="absolute left-0 right-0 top-[calc(100%+8px)] z-50 overflow-hidden rounded-2xl border border-white/[0.1] bg-[#090c0f]/98 p-1.5 shadow-[0_34px_80px_-24px_rgba(0,0,0,1)] backdrop-blur-2xl"
          >
            {matches.length === 0 ? (
              <p className="px-3 py-4 text-center text-[11.5px] text-white/38">
                No preset matches “{query}”.
              </p>
            ) : (
              matches.map((item) => (
                <button
                  key={item.id}
                  type="button"
                  role="option"
                  aria-selected={item.id === presetId}
                  onClick={() => {
                    setPreset(item.id);
                    setQuery('');
                    setOpen(false);
                  }}
                  className="flex w-full items-center justify-between gap-3 rounded-xl px-3 py-2 text-left transition-colors hover:bg-white/[0.065] focus-visible:bg-white/[0.065]"
                >
                  <span className="min-w-0">
                    <span className="block truncate text-[12px] font-medium text-white/86">{item.shortName}</span>
                    <span className="sc-mono mt-0.5 block truncate text-[9px] text-white/35">
                      {item.category} · {getTopology(item.topology).shortName}
                    </span>
                  </span>
                  <span className="sc-mono shrink-0 rounded-md border border-[#B4F558]/20 bg-[#0F291E]/60 px-1.5 py-0.5 text-[8.5px] text-[#B4F558]">
                    {(item.optimizedMfu * 100).toFixed(1)}%
                  </span>
                </button>
              ))
            )}
          </div>
        ) : null}
      </div>

      {/* Preset selector */}
      <label className="relative order-2 min-w-[172px] flex-1 basis-[180px] sm:flex-none lg:w-[214px]">
        <span className="sr-only">Workload preset</span>
        <Cpu size={13} className="pointer-events-none absolute left-2.5 top-1/2 -translate-y-1/2 text-[#FF5C8D]" />
        <select
          aria-label="Workload preset"
          value={presetId}
          onChange={(event) => setPreset(event.target.value)}
          className={selectClass}
        >
          {PRESETS.map((p) => (
            <option key={p.id} value={p.id}>
              {p.shortName}
            </option>
          ))}
        </select>
        <ChevronDown size={12} className="pointer-events-none absolute right-2.5 top-1/2 -translate-y-1/2 text-white/35" />
      </label>

      {/* Topology selector */}
      <label className="relative order-3 min-w-[128px] flex-1 basis-[136px] sm:flex-none lg:w-[168px]">
        <span className="sr-only">Fabric topology</span>
        <Network size={13} className="pointer-events-none absolute left-2.5 top-1/2 -translate-y-1/2 text-[#38BDF8]" />
        <select
          aria-label="Fabric topology"
          value={topologyId}
          onChange={(event) => setTopology(event.target.value)}
          className={selectClass}
        >
          {TOPOLOGIES.map((t) => (
            <option key={t.id} value={t.id}>
              {t.shortName}
            </option>
          ))}
        </select>
        <ChevronDown size={12} className="pointer-events-none absolute right-2.5 top-1/2 -translate-y-1/2 text-white/35" />
      </label>

      {/* Algorithm selector */}
      <label className="relative order-4 min-w-[128px] flex-1 basis-[136px] sm:flex-none lg:w-[166px]">
        <span className="sr-only">Collective algorithm</span>
        <Route size={13} className="pointer-events-none absolute left-2.5 top-1/2 -translate-y-1/2 text-[#B4F558]" />
        <select
          aria-label="Collective algorithm"
          value={algorithm}
          onChange={(event) => setAlgorithm(event.target.value)}
          className={selectClass}
        >
          {ALL_ALGORITHMS.map((algo) => (
            <option key={algo} value={algo}>
              {ALGORITHM_META[algo].label}
            </option>
          ))}
        </select>
        <ChevronDown size={12} className="pointer-events-none absolute right-2.5 top-1/2 -translate-y-1/2 text-white/35" />
      </label>

      {/* Export controls */}
      <div className="order-5 ml-auto flex items-center gap-1.5">
        <button
          type="button"
          onClick={() => {
            setView('export');
            void perfetto.download();
          }}
          disabled={perfetto.status === 'working'}
          data-testid="command-perfetto"
          aria-label="Download Perfetto trace JSON"
          className="inline-flex h-9 items-center gap-1.5 rounded-xl border border-white/[0.08] bg-white/[0.035] px-2.5 text-[11px] font-medium text-white/62 transition-colors hover:border-[#FF2E74]/35 hover:bg-white/[0.07] hover:text-white disabled:cursor-wait disabled:opacity-50"
          title={perfetto.status === 'working' ? 'Building Perfetto trace...' : 'Download Perfetto trace'}
        >
          <Download size={13} />
          <span className="hidden xl:inline">{perfetto.status === 'working' ? 'Tracing...' : 'Perfetto'}</span>
        </button>
        <button
          type="button"
          onClick={() => {
            if (onOpenScorecard) onOpenScorecard();
            else setView('export');
          }}
          data-testid="command-scorecard"
          aria-label="Preview and copy scorecard Markdown"
          className="inline-flex h-9 items-center gap-1.5 rounded-xl border border-white/[0.08] bg-white/[0.035] px-2.5 text-[11px] font-medium text-white/62 transition-colors hover:border-[#B4F558]/35 hover:bg-white/[0.07] hover:text-white"
          title="Open scorecard exports"
        >
          <FileText size={13} />
          <span className="hidden xl:inline">Scorecard</span>
        </button>
        <span className="sc-mono ml-1 hidden rounded-lg border border-white/[0.06] bg-black/25 px-2 py-1.5 text-[9px] text-white/38 2xl:inline">
          {topo.shortName} · {preset.mesh.devices} active
        </span>
      </div>
    </section>
  );
}

export default CommandBar;

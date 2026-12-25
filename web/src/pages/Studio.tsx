import { Link } from 'react-router-dom';
import { ArrowLeft } from 'lucide-react';
import { DottedMatrixEmblem, ShardcraftMark } from '../components/brand/Logo';
import { CommandBar } from '../studio/CommandBar';
import { KpiStrip } from '../studio/KpiStrip';
import { StudioRail } from '../studio/StudioRail';
import { STUDIO_VIEW_LABELS } from '../studio/types';
import { useStudioEngine } from '../studio/useStudioEngine';

/**
 * SHARDCRAFT Studio shell. A matte obsidian cockpit with a subtle
 * emerald-smoke atmospheric backdrop; child modules dock into the main grid
 * across subsequent layers.
 */
export default function Studio() {
  const engine = useStudioEngine();
  const activeView = engine.view;

  return (
    <div className="studio-shell relative min-h-screen overflow-x-clip bg-[#050607] text-white">
      {/* Emerald-smoke atmospheric backdrop */}
      <div className="studio-atmosphere pointer-events-none fixed inset-0 z-0" aria-hidden="true">
        <div className="studio-smoke studio-smoke-a" />
        <div className="studio-smoke studio-smoke-b" />
        <div className="studio-smoke studio-smoke-c" />
        <div className="studio-grid" />
        <div className="studio-vignette" />
      </div>

      <a
        href="#studio-main"
        className="sr-only focus:not-sr-only focus:fixed focus:left-4 focus:top-4 focus:z-[100] focus:rounded-full focus:bg-[#FF0F5B] focus:px-4 focus:py-2 focus:text-sm focus:font-semibold focus:text-white"
      >
        Skip to cockpit
      </a>

      <header className="relative z-20 flex h-14 items-center justify-between border-b border-white/[0.06] bg-[#07090b]/78 px-4 backdrop-blur-2xl sm:px-6">
        <Link
          to="/"
          className="group inline-flex items-center gap-2.5 rounded-xl outline-none focus-visible:ring-2 focus-visible:ring-[#FF2E74]/60"
          aria-label="Back to SHARDCRAFT landing page"
        >
          <DottedMatrixEmblem size={26} glow />
          <ShardcraftMark size="sm" />
          <span className="sc-mono-caps ml-1 hidden rounded-full border border-[#FF2E74]/25 bg-[#FF0F5B]/10 px-2 py-0.5 text-[8px] text-[#FF8FB3] sm:inline">
            Studio
          </span>
        </Link>
        <Link
          to="/"
          className="inline-flex items-center gap-1.5 rounded-full border border-white/[0.08] bg-white/[0.03] px-3 py-1.5 text-[11.5px] font-medium text-white/55 transition-colors hover:border-white/20 hover:text-white"
        >
          <ArrowLeft size={12} />
          Landing
        </Link>
      </header>

      <StudioRail active={activeView} onChange={engine.setView} />

      <main id="studio-main" className="relative z-10 mx-auto max-w-[1680px] px-4 pb-24 pt-4 sm:px-6 md:pb-8 md:pl-[78px] md:pr-5">
        <CommandBar engine={engine} />

        <KpiStrip result={engine.result} />

        <div className="studio-panel mt-3 p-8">
          <p className="sc-eyebrow text-[#B4F558]">3D Cluster &amp; Compiler Cockpit</p>
          <h1 className="sc-display mt-3 text-[clamp(2rem,4vw,3.2rem)] font-extrabold leading-none tracking-[-0.05em] text-white">
            {STUDIO_VIEW_LABELS[activeView]} <span className="text-[#FF0F5B]">Cockpit</span>
          </h1>
          <p className="sc-prose mt-4 max-w-xl text-[14px] leading-relaxed text-white/48">
            {engine.result.summary.mesh} on {engine.result.summary.topology} · {engine.result.summary.ranks} active ranks ·{' '}
            {engine.result.collectives.length} collectives scheduled. The 3D fabric viewport, KPI strip, sharding ribbon,
            MFU cockpit, Gantt, Shardy IR, chaos lab and exports mount here next.
          </p>
        </div>
      </main>
    </div>
  );
}

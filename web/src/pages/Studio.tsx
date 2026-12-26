import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { ArrowLeft } from 'lucide-react';
import { DottedMatrixEmblem, ShardcraftMark } from '../components/brand/Logo';
import { AxisRibbon } from '../studio/AxisRibbon';
import { BandwidthChart } from '../studio/BandwidthChart';
import { ChaosDrawer } from '../studio/ChaosDrawer';
import { BeforeAfterBar } from '../studio/BeforeAfterBar';
import { ClusterViewport } from '../studio/ClusterViewport';
import { CommandBar } from '../studio/CommandBar';
import { GanttTimeline } from '../studio/GanttTimeline';
import { HbmBar } from '../studio/HbmBar';
import { KpiStrip } from '../studio/KpiStrip';
import { LiveStatusBadge, ModeIndicator } from '../studio/LiveStatusBadge';
import { MfuBreakdown } from '../studio/MfuBreakdown';
import { ShardyEditor } from '../studio/ShardyEditor';
import { ShardyRounds } from '../studio/ShardyRounds';
import { MfuGauge } from '../studio/MfuGauge';
import { ParetoSweep } from '../studio/ParetoSweep';
import { PerfettoExport } from '../studio/PerfettoExport';
import { ScorecardCard, ScorecardModal } from '../studio/ScorecardModal';
import { PerfTable } from '../studio/PerfTable';
import { StudioRail } from '../studio/StudioRail';
import { PRESETS } from '../offline';
import { STUDIO_VIEW_LABELS } from '../studio/types';
import type { StudioView } from '../studio/types';
import { useStudioEngine } from '../studio/useStudioEngine';
import { SHORTCUT_HINTS, useStudioShortcuts } from '../studio/useStudioShortcuts';

/**
 * SHARDCRAFT Studio shell. A matte obsidian cockpit with a subtle
 * emerald-smoke atmospheric backdrop; child modules dock into the main grid
 * across subsequent layers.
 */
export default function Studio() {
  const engine = useStudioEngine();
  const activeView = engine.view;
  const activePreset = PRESETS.find((p) => p.id === engine.presetId) ?? PRESETS[0];
  const [chaosOpen, setChaosOpen] = useState(false);
  const [scorecardOpen, setScorecardOpen] = useState(false);

  useEffect(() => {
    if (activeView === 'chaos') setChaosOpen(true);
  }, [activeView]);

  const selectView = (next: StudioView) => {
    engine.setView(next);
    setChaosOpen(next === 'chaos');
  };

  const toggleChaos = () => {
    if (chaosOpen) {
      setChaosOpen(false);
      if (engine.view === 'chaos') engine.setView('mesh');
    } else {
      setChaosOpen(true);
    }
  };

  useStudioShortcuts({
    disabled: scorecardOpen,
    onTogglePlay: engine.togglePlaying,
    onSelectView: selectView,
    onResetCamera: () => engine.setCameraPreset('reset'),
    onToggleChaos: toggleChaos,
  });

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
        <div className="flex items-center gap-2">
          <LiveStatusBadge engine={engine} />
          <Link
            to="/"
            className="inline-flex items-center gap-1.5 rounded-full border border-white/[0.08] bg-white/[0.03] px-3 py-1.5 text-[11.5px] font-medium text-white/55 transition-colors hover:border-white/20 hover:text-white"
          >
            <ArrowLeft size={12} />
            Landing
          </Link>
        </div>
      </header>

      <StudioRail active={activeView} onChange={selectView} />

      <main id="studio-main" className="relative z-10 mx-auto max-w-[1680px] px-4 pb-24 pt-4 sm:px-6 md:pb-8 md:pl-[78px] md:pr-5">
        <ModeIndicator engine={engine} />

        <CommandBar engine={engine} onOpenScorecard={() => setScorecardOpen(true)} />

        <KpiStrip result={engine.result} />

        <AxisRibbon
          axes={activePreset.mesh.axes}
          disabledAxes={engine.disabledAxes}
          onToggle={engine.toggleAxis}
          onReset={engine.resetAxes}
          result={engine.result}
          repropagating={engine.repropagating}
        />

        <div className="mt-3 grid gap-3 xl:grid-cols-[minmax(0,1fr)_318px]">
          <ClusterViewport
            className="mt-3"
            topologyLabel={`${engine.result.summary.topology} &middot; ${engine.result.summary.mesh}`}
            result={engine.result}
            selectedChip={engine.selectedChip}
            onSelectChip={engine.selectChip}
            selectedLinkId={engine.selectedLinkId}
            onSelectLink={engine.selectLink}
            playbackTimeMs={engine.playbackTimeMs}
            cameraPreset={engine.cameraPreset}
            onCameraPreset={engine.setCameraPreset}
          />

          <aside aria-label="MFU cockpit" className="flex flex-col gap-3">
            <MfuGauge result={engine.result} />
            <MfuBreakdown breakdown={engine.result.breakdown} />
            <BeforeAfterBar beforeAfter={engine.result.beforeAfter} />
          </aside>
        </div>

        <BandwidthChart result={engine.result} className="mt-3" />

        <GanttTimeline
          result={engine.result}
          playbackTimeMs={engine.playbackTimeMs}
          onScrub={engine.setPlaybackTime}
          playing={engine.playing}
          onTogglePlay={engine.togglePlaying}
          speed={engine.speed}
          onSpeedChange={engine.setSpeed}
          className="mt-3"
        />

        <div className="mt-3 grid gap-3 xl:grid-cols-[minmax(0,1.35fr)_minmax(0,1fr)]">
          <ShardyEditor result={engine.result} />
          <div className="flex flex-col gap-3">
            <ShardyRounds shardy={engine.result.shardy} />
            <HbmBar hbm={engine.result.hbm} />
          </div>
        </div>

        <PerfTable result={engine.result} className="mt-3" />

        <div className="mt-3 grid gap-3 xl:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
          <ParetoSweep
            runs={engine.paretoRuns}
            currentAlgorithm={engine.result.algorithm}
            source={engine.paretoSource}
            sweeping={engine.sweeping}
            onSweep={engine.sweepPareto}
            onApplyAlgorithm={engine.setAlgorithm}
          />
        </div>

        <div className="mt-3 grid gap-3 xl:grid-cols-[minmax(0,1.08fr)_minmax(0,0.92fr)]">
          <PerfettoExport result={engine.result} />
          <ScorecardCard result={engine.result} onOpen={() => setScorecardOpen(true)} />
        </div>

        <div className="studio-panel mt-3 flex flex-wrap items-center justify-between gap-3 px-5 py-3.5">
          <div>
            <p className="sc-eyebrow text-[#B4F558]">3D Cluster &amp; Compiler Cockpit</p>
            <p className="sc-prose mt-1 text-[12.5px] text-white/42">
              {engine.result.summary.mesh} on {engine.result.summary.topology} &middot; {engine.result.summary.ranks} active ranks &middot;{' '}
              {engine.result.collectives.length} collectives scheduled &mdash; {STUDIO_VIEW_LABELS[activeView]} layers mount here.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-1.5" aria-label="Keyboard shortcuts">
            {SHORTCUT_HINTS.map((hint) => (
              <span
                key={hint.label}
                className="inline-flex items-center gap-1.5 rounded-lg border border-white/[0.07] bg-white/[0.025] px-2 py-1.5"
              >
                <span className="flex items-center gap-0.5">
                  {hint.keys.map((key) => (
                    <kbd
                      key={key}
                      className="sc-mono rounded-md border border-white/[0.12] bg-white/[0.055] px-1.5 py-0.5 text-[8px] text-white/62"
                    >
                      {key}
                    </kbd>
                  ))}
                </span>
                <span className="sc-mono text-[8.5px] text-white/40">{hint.label}</span>
              </span>
            ))}
          </div>
        </div>
      </main>

      <ScorecardModal
        result={engine.result}
        open={scorecardOpen}
        onClose={() => setScorecardOpen(false)}
      />

      <ChaosDrawer
        engine={engine}
        open={chaosOpen}
        onOpenChange={(next) => {
          setChaosOpen(next);
          if (!next && activeView === 'chaos') engine.setView('mesh');
        }}
      />
    </div>
  );
}

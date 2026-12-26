import { Layers, RefreshCw, RotateCcw, Sparkles } from 'lucide-react';
import type { MeshAxis, SimulationResult } from '../types';
import { LegendMarker } from './LegendMarker';
import type { LegendShape } from './LegendMarker';

export interface AxisRibbonProps {
  axes: MeshAxis[];
  disabledAxes: string[];
  onToggle: (axis: string) => void;
  onReset: () => void;
  result: SimulationResult;
  repropagating?: boolean;
}

const AXIS_SHAPES: Record<string, LegendShape> = {
  data: 'square',
  tensor: 'circle',
  expert: 'diamond',
  pipeline: 'triangle',
  context: 'stripe',
  sequence: 'ring',
};

function shapeFor(name: string): LegendShape {
  return AXIS_SHAPES[name.toLowerCase()] ?? 'ring';
}

const AXIS_ACCENTS: Record<string, { color: string; soft: string }> = {
  data: { color: '#FF2E74', soft: 'rgba(255,46,116,0.14)' },
  tensor: { color: '#B4F558', soft: 'rgba(180,245,88,0.12)' },
  expert: { color: '#A855F7', soft: 'rgba(168,85,247,0.14)' },
  pipeline: { color: '#38BDF8', soft: 'rgba(56,189,248,0.14)' },
  context: { color: '#F59E0B', soft: 'rgba(245,158,11,0.14)' },
  sequence: { color: '#F59E0B', soft: 'rgba(245,158,11,0.14)' },
};

function accentFor(name: string, index: number) {
  const known = AXIS_ACCENTS[name.toLowerCase()];
  if (known) return known;
  const palette = ['#FF2E74', '#B4F558', '#A855F7', '#38BDF8', '#F59E0B'];
  const color = palette[index % palette.length];
  return { color, soft: `${color}22` };
}

/**
 * Interactive Sharding Axis Ribbon. Each mesh axis renders as a bracket pill
 * (`[data]`, `[tensor]`, `[expert]`, `[pipeline]`); toggling an axis off
 * replicates across it and instantly re-propagates the Shardy sharding +
 * collective schedule through the offline engine.
 */
export function AxisRibbon({ axes, disabledAxes, onToggle, onReset, result, repropagating = false }: AxisRibbonProps) {
  const enabledCount = axes.filter((a) => !disabledAxes.includes(a.name)).length;

  return (
    <section
      aria-label="Sharding axis ribbon"
      data-repropagating={repropagating ? 'true' : 'false'}
      className={[
        'studio-panel mt-3 flex flex-wrap items-center gap-2.5 rounded-2xl px-3.5 py-2.5 transition-shadow duration-300',
        repropagating ? 'shadow-[0_0_0_1px_rgba(180,245,88,0.35),0_0_42px_-10px_rgba(180,245,88,0.35)]' : '',
      ].join(' ')}
    >
      <div className="flex items-center gap-2">
        <span className="grid size-7 place-items-center rounded-lg border border-white/[0.08] bg-white/[0.04] text-[#B4F558]">
          <Layers size={13} strokeWidth={2} />
        </span>
        <div>
          <p className="sc-mono-caps text-[8px] text-white/38">Sharding Axes</p>
          <p className="sc-mono text-[9.5px] text-white/52">
            {enabledCount}/{axes.length} sharded · {result.summary.mesh}
          </p>
        </div>
      </div>

      <span className="hidden h-7 w-px bg-white/[0.07] sm:block" aria-hidden="true" />

      <div role="group" aria-label="Toggle sharding axes" className="flex flex-wrap items-center gap-1.5">
        {axes.map((axis, index) => {
          const disabled = disabledAxes.includes(axis.name);
          const accent = accentFor(axis.name, index);
          return (
            <button
              key={axis.name}
              type="button"
              onClick={() => onToggle(axis.name)}
              aria-pressed={!disabled}
              title={
                disabled
                  ? `Enable [${axis.name}] sharding (replicated across ${axis.size})`
                  : `Disable [${axis.name}] sharding (replicate across ${axis.size})`
              }
              className={[
                'sc-mono group inline-flex h-8 items-center gap-1.5 rounded-xl border px-2.5 text-[11px] font-medium transition-all duration-200',
                disabled
                  ? 'border-white/[0.07] bg-white/[0.02] text-white/30 line-through decoration-white/30'
                  : 'text-white/88 hover:brightness-110',
              ].join(' ')}
              style={
                disabled
                  ? undefined
                  : {
                      borderColor: `${accent.color}55`,
                      backgroundColor: accent.soft,
                      boxShadow: `inset 0 0 18px ${accent.color}12`,
                    }
              }
            >
              <LegendMarker
                shape={shapeFor(axis.name)}
                color={disabled ? 'rgba(255,255,255,0.2)' : accent.color}
                size={10}
              />
              <span style={disabled ? undefined : { color: accent.color }}>[{axis.name}]</span>
              <span className="text-[9px] text-white/38">×{axis.size}</span>
            </button>
          );
        })}
      </div>

      <div className="ml-auto flex items-center gap-2">
        {disabledAxes.length > 0 ? (
          <span className="sc-mono hidden items-center gap-1 rounded-full border border-[#F59E0B]/25 bg-[#F59E0B]/10 px-2 py-1 text-[8.5px] text-[#FCD34D] lg:inline-flex">
            <Sparkles size={9} /> replicated: {disabledAxes.join(', ')}
          </span>
        ) : null}
        {repropagating ? (
          <span
            role="status"
            aria-live="polite"
            className="sc-mono inline-flex items-center gap-1 rounded-full border border-[#B4F558]/30 bg-[#0F291E]/70 px-2 py-1 text-[8.5px] text-[#B4F558]"
          >
            <RefreshCw size={9} className="animate-spin" /> re-propagating
          </span>
        ) : null}
        <span className="sc-mono hidden rounded-full border border-white/[0.07] bg-black/25 px-2 py-1 text-[9px] text-white/48 sm:inline">
          {result.collectives.length} collectives · {(result.summary.mfu * 100).toFixed(1)}% MFU
        </span>
        <button
          type="button"
          onClick={onReset}
          disabled={disabledAxes.length === 0}
          className="inline-flex h-8 items-center gap-1.5 rounded-xl border border-white/[0.08] bg-white/[0.035] px-2.5 text-[10.5px] font-medium text-white/58 transition-colors hover:border-white/20 hover:text-white disabled:cursor-not-allowed disabled:opacity-35"
        >
          <RotateCcw size={11} />
          Reset
        </button>
      </div>
    </section>
  );
}

export default AxisRibbon;

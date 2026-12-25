import { useEffect, useMemo } from 'react';
import {
  Activity,
  AlertTriangle,
  Bug,
  Flame,
  Link2Off,
  RotateCcw,
  Thermometer,
  Unplug,
  X,
  Zap,
} from 'lucide-react';
import { CHAOS_PRESETS, isChaosActive } from '../offline';
import type { LinkTelemetry } from '../types';
import type { StudioEngine } from './useStudioEngine';

export interface ChaosDrawerProps {
  engine: StudioEngine;
  open: boolean;
  onOpenChange: (open: boolean) => void;
}

interface ToggleRowProps {
  id: string;
  label: string;
  description: string;
  icon: React.ReactNode;
  checked: boolean;
  accent: string;
  onChange: (checked: boolean) => void;
}

function ToggleRow({ id, label, description, icon, checked, accent, onChange }: ToggleRowProps) {
  return (
    <div
      className={[
        'flex items-start justify-between gap-3 rounded-xl border px-3 py-2.5 transition-colors',
        checked ? 'bg-white/[0.045]' : 'border-white/[0.055] bg-white/[0.016]',
      ].join(' ')}
      style={checked ? { borderColor: `${accent}55` } : undefined}
    >
      <div className="flex min-w-0 items-start gap-2.5">
        <span
          className="mt-0.5 grid size-7 shrink-0 place-items-center rounded-lg border"
          style={{
            color: accent,
            borderColor: checked ? `${accent}45` : 'rgba(255,255,255,0.07)',
            backgroundColor: checked ? `${accent}18` : 'rgba(255,255,255,0.025)',
          }}
        >
          {icon}
        </span>
        <div className="min-w-0">
          <label htmlFor={id} className="block cursor-pointer text-[11.5px] font-semibold text-white/86">
            {label}
          </label>
          <p className="sc-prose mt-0.5 text-[9.5px] leading-snug text-white/38">{description}</p>
        </div>
      </div>
      <button
        id={id}
        type="button"
        role="switch"
        aria-checked={checked}
        aria-label={`Toggle ${label}`}
        data-testid={`chaos-toggle-${id}`}
        onClick={() => onChange(!checked)}
        className={[
          'relative mt-0.5 h-5 w-9 shrink-0 rounded-full border transition-colors duration-200',
          checked ? 'border-transparent' : 'border-white/[0.1] bg-white/[0.07]',
        ].join(' ')}
        style={checked ? { backgroundColor: accent } : undefined}
      >
        <span
          className={[
            'absolute top-1/2 size-3.5 -translate-y-1/2 rounded-full bg-white shadow transition-all duration-200',
            checked ? 'left-[18px]' : 'left-[2px]',
          ].join(' ')}
        />
      </button>
    </div>
  );
}

interface SliderRowProps {
  id: string;
  label: string;
  value: number;
  display: string;
  min: number;
  max: number;
  step: number;
  accent?: string;
  testId?: string;
  onChange: (value: number) => void;
}

function SliderRow({ id, label, value, display, min, max, step, accent = '#FF2E74', testId, onChange }: SliderRowProps) {
  return (
    <div className="rounded-xl border border-white/[0.055] bg-black/20 px-3 py-2">
      <div className="flex items-center justify-between text-[10px]">
        <label htmlFor={id} className="font-medium text-white/58">
          {label}
        </label>
        <span className="sc-mono tabular-nums" style={{ color: accent }}>
          {display}
        </span>
      </div>
      <input
        id={id}
        type="range"
        data-testid={testId}
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(event) => onChange(Number(event.target.value))}
        className="mt-1.5 h-1.5 w-full cursor-pointer appearance-none rounded-full bg-white/[0.09]"
        style={{ accentColor: accent }}
      />
    </div>
  );
}

function formatMs(ns: number): string {
  return `${(ns / 1e6).toFixed(2)} ms`;
}

function linkLabel(link: LinkTelemetry): string {
  return `${link.id} · ${link.src} → ${link.dst}`;
}

/**
 * Interactive Straggler & Link-Failure Chaos Drawer. A right-hand slide-over
 * exposing one-click fault toggles, one-click chaos presets, per-fault sliders
 * and a live before/after MFU + barrier-bubble impact readout. Every change
 * re-simulates the cluster immediately.
 */
export function ChaosDrawer({ engine, open, onOpenChange }: ChaosDrawerProps) {
  const { chaosConfig, updateChaos, setChaosPreset, result, chaosPreset } = engine;

  // Close on Escape while open.
  useEffect(() => {
    if (!open) return;
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') onOpenChange(false);
    };
    document.addEventListener('keydown', onKey);
    return () => document.removeEventListener('keydown', onKey);
  }, [open, onOpenChange]);

  const linkOptions = useMemo(() => {
    const sorted = [...result.links].sort((a, b) => b.congestion - a.congestion);
    return sorted.slice(0, 48);
  }, [result.links]);

  const maxRank = Math.max(0, result.summary.ranks - 1);
  const active = isChaosActive(chaosConfig);
  const impact = result.chaos;
  const presetButtons = CHAOS_PRESETS;
  const stragglerRank = Math.min(chaosConfig.stragglerRank, maxRank);

  return (
    <>
      {/* Floating chaos trigger */}
      <button
        type="button"
        onClick={() => onOpenChange(!open)}
        aria-expanded={open}
        aria-controls="chaos-drawer"
        data-testid="chaos-drawer-trigger"
        className={[
          'fixed bottom-5 right-5 z-50 inline-flex h-11 items-center gap-2 rounded-2xl border px-4 text-[12px] font-semibold shadow-[0_24px_60px_-18px_rgba(0,0,0,0.95)] backdrop-blur-2xl transition-all duration-200',
          active
            ? 'border-[#FF2E74]/50 bg-[#2a0713]/92 text-[#FF8FB3] hover:bg-[#360a19]'
            : 'border-white/[0.11] bg-[#0b0e11]/92 text-white/72 hover:border-[#FF2E74]/40 hover:text-white',
        ].join(' ')}
      >
        <Bug size={15} />
        Chaos
        {active ? (
          <span className="sc-mono rounded-full bg-[#FF2E74] px-1.5 py-0.5 text-[8.5px] font-bold text-white">
            {impact.faults.length}
          </span>
        ) : (
          <kbd className="sc-mono rounded-md border border-white/[0.12] bg-white/[0.06] px-1.5 py-0.5 text-[8px] text-white/38">
            C
          </kbd>
        )}
      </button>

      {/* Dim backdrop */}
      <div
        aria-hidden="true"
        onClick={() => onOpenChange(false)}
        className={[
          'fixed inset-0 z-40 bg-black/55 backdrop-blur-[2px] transition-opacity duration-300',
          open ? 'pointer-events-auto opacity-100' : 'pointer-events-none opacity-0',
        ].join(' ')}
      />

      {/* Slide-over drawer */}
      <aside
        id="chaos-drawer"
        aria-label="Chaos injection drawer"
        aria-hidden={!open}
        data-testid="chaos-drawer"
        className={[
          'fixed inset-y-0 right-0 z-50 flex w-full max-w-[420px] flex-col border-l border-white/[0.09] bg-[#07090b]/97 shadow-[-40px_0_90px_-30px_rgba(0,0,0,1)] backdrop-blur-2xl transition-transform duration-300 ease-[cubic-bezier(0.22,1,0.36,1)]',
          open ? 'translate-x-0' : 'pointer-events-none translate-x-full',
        ].join(' ')}
      >
        {/* Header */}
        <div className="flex items-start justify-between gap-3 border-b border-white/[0.07] px-5 py-4">
          <div className="flex items-center gap-2.5">
            <span className="grid size-9 place-items-center rounded-xl border border-[#FF2E74]/30 bg-[#FF0F5B]/10 text-[#FF5C8D]">
              <Bug size={17} />
            </span>
            <div>
              <p className="sc-mono-caps text-[8px] text-white/38">Fault Injection</p>
              <h2 className="text-[14.5px] font-semibold leading-tight text-white/92">Chaos Lab Drawer</h2>
            </div>
          </div>
          <button
            type="button"
            onClick={() => onOpenChange(false)}
            aria-label="Close chaos drawer"
            className="grid size-8 place-items-center rounded-xl border border-white/[0.08] bg-white/[0.03] text-white/48 transition-colors hover:border-white/20 hover:text-white"
          >
            <X size={14} />
          </button>
        </div>

        <div className="min-h-0 flex-1 overflow-y-auto px-5 py-4">
          {/* One-click presets */}
          <div>
            <p className="sc-mono-caps text-[8px] text-white/34">One-click scenarios</p>
            <div className="mt-2 grid grid-cols-2 gap-1.5">
              {presetButtons.map((preset) => {
                const selected = chaosPreset === preset.id;
                return (
                  <button
                    key={preset.id}
                    type="button"
                    data-testid={`chaos-preset-${preset.id}`}
                    aria-pressed={selected}
                    onClick={() => setChaosPreset(preset.id)}
                    className={[
                      'rounded-xl border px-2.5 py-2 text-left transition-all duration-200',
                      selected ? 'bg-white/[0.055]' : 'border-white/[0.055] bg-white/[0.018] hover:bg-white/[0.04]',
                    ].join(' ')}
                    style={selected ? { borderColor: `${preset.accent}55` } : undefined}
                  >
                    <span className="flex items-center gap-1.5">
                      <span className="size-1.5 rounded-full" style={{ backgroundColor: preset.accent }} />
                      <span className="text-[10.5px] font-semibold text-white/84">{preset.name}</span>
                    </span>
                    <span className="sc-mono mt-0.5 block truncate text-[8px] text-white/34">{preset.id}</span>
                  </button>
                );
              })}
            </div>
          </div>

          {/* One-click fault toggles */}
          <div className="mt-4 space-y-2">
            <p className="sc-mono-caps text-[8px] text-white/34">Fault toggles</p>

            <ToggleRow
              id="straggler"
              label="Straggler rank"
              description="One GPU runs slower and drags every synchronous barrier."
              icon={<Activity size={14} />}
              checked={chaosConfig.straggler}
              accent="#FF2E74"
              onChange={(checked) => updateChaos({ straggler: checked })}
            />
            {chaosConfig.straggler ? (
              <div className="space-y-1.5 pl-2">
                <SliderRow
                  id="chaos-straggler-rank"
                  label="Straggler rank"
                  value={stragglerRank}
                  display={`R${stragglerRank}`}
                  min={0}
                  max={maxRank}
                  step={1}
                  onChange={(value) => updateChaos({ stragglerRank: value })}
                />
                <SliderRow
                  id="chaos-straggler-factor"
                  label="Slowdown factor"
                  value={chaosConfig.stragglerFactor}
                  display={`${chaosConfig.stragglerFactor.toFixed(2)}×`}
                  min={1}
                  max={8}
                  step={0.25}
                  onChange={(value) => updateChaos({ stragglerFactor: value })}
                />
              </div>
            ) : null}

            <ToggleRow
              id="thermal"
              label="Thermal throttle"
              description="A chip throttles to a fraction of peak throughput."
              icon={<Thermometer size={14} />}
              checked={chaosConfig.thermalThrottle}
              accent="#F59E0B"
              onChange={(checked) => updateChaos({ thermalThrottle: checked })}
            />
            {chaosConfig.thermalThrottle ? (
              <div className="pl-2">
                <SliderRow
                  id="chaos-thermal-factor"
                  label="Thermal throughput cap"
                  value={chaosConfig.thermalFactor}
                  display={`${(chaosConfig.thermalFactor * 100).toFixed(0)}%`}
                  min={0.1}
                  max={1}
                  step={0.05}
                  accent="#F59E0B"
                  onChange={(value) => updateChaos({ thermalFactor: value })}
                />
              </div>
            ) : null}

            {/* MoE hot-expert Zipf skew */}
            <div className="rounded-xl border border-[#F59E0B]/15 bg-[#F59E0B]/[0.035] p-3">
              <div className="flex items-center justify-between gap-2">
                <span className="flex items-center gap-2 text-[11px] font-semibold text-white/86">
                  <Flame size={13} className="text-[#F59E0B]" />
                  MoE Hot-Expert Zipf skew
                </span>
                <span
                  className={[
                    'sc-mono rounded-full border px-2 py-0.5 text-[8px]',
                    chaosConfig.moeSkew > 0
                      ? 'border-[#F59E0B]/30 bg-[#F59E0B]/10 text-[#FCD34D]'
                      : 'border-white/[0.07] bg-black/20 text-white/34',
                  ].join(' ')}
                >
                  {chaosConfig.moeSkew > 0 ? `alpha ${chaosConfig.moeSkew.toFixed(2)}` : 'off'}
                </span>
              </div>
              <p className="sc-prose mt-1 text-[9.5px] leading-snug text-white/38">
                Zipf token routing concentrates dispatch traffic onto the hottest expert rank and cascades
                bubbles across peer barriers.
              </p>
              <div className="mt-2">
                <SliderRow
                  id="chaos-moe-skew"
                  testId="moe-skew-slider"
                  label="Hot-expert skew (Zipf alpha)"
                  value={chaosConfig.moeSkew}
                  display={chaosConfig.moeSkew > 0 ? chaosConfig.moeSkew.toFixed(2) : 'no skew'}
                  min={0}
                  max={2.5}
                  step={0.05}
                  accent="#F59E0B"
                  onChange={(value) => updateChaos({ moeSkew: value < 0.05 ? 0 : value })}
                />
              </div>
              {chaosConfig.moeSkew > 0 ? (
                <div className="mt-2 rounded-lg border border-white/[0.055] bg-black/25 px-2.5 py-2" data-testid="moe-skew-readout">
                  <div className="flex items-center justify-between text-[9.5px]">
                    <span className="sc-mono-caps text-[7.5px] text-white/34">Hot expert traffic share</span>
                    <span className="sc-mono font-semibold tabular-nums text-[#FCD34D]">
                      {(impact.hotExpertPct ?? Math.min(82, (0.3 + (chaosConfig.moeSkew / 1.3) * 0.16) * 100)).toFixed(0)}%
                    </span>
                  </div>
                  <div className="mt-1.5 h-1.5 overflow-hidden rounded-full bg-white/[0.07]">
                    <div
                      className="h-full rounded-full bg-gradient-to-r from-[#F59E0B] to-[#FF2E74] transition-[width] duration-300"
                      style={{
                        width: `${Math.max(4, impact.hotExpertPct ?? Math.min(82, (0.3 + (chaosConfig.moeSkew / 1.3) * 0.16) * 100))}%`,
                      }}
                    />
                  </div>
                </div>
              ) : null}
            </div>

            <ToggleRow
              id="link-failure"
              label="Link failure"
              description="Kill an optical/NVLink rail; flows reconverge around the break."
              icon={<Unplug size={14} />}
              checked={chaosConfig.linkFailure}
              accent="#FF0F5B"
              onChange={(checked) => updateChaos({ linkFailure: checked })}
            />
            {chaosConfig.linkFailure ? (
              <label className="block rounded-xl border border-white/[0.055] bg-black/20 px-3 py-2 pl-3">
                <span className="sc-mono-caps block text-[7.5px] text-white/34">Failed link</span>
                <select
                  aria-label="Failed link"
                  data-testid="chaos-failed-link"
                  value={chaosConfig.failedLinkId}
                  onChange={(event) => updateChaos({ failedLinkId: event.target.value })}
                  className="sc-mono mt-1 h-8 w-full rounded-lg border border-white/[0.08] bg-[#0b0e11] px-2 text-[10px] text-white/78 outline-none focus:border-[#FF2E74]/50"
                >
                  <option value="">Auto — pick hottest rail link</option>
                  {linkOptions.map((link) => (
                    <option key={link.id} value={link.id}>
                      {linkLabel(link)}
                    </option>
                  ))}
                </select>
              </label>
            ) : null}

            <ToggleRow
              id="degraded-link"
              label="Degraded link"
              description="Throttle one link's effective bandwidth without killing it."
              icon={<Link2Off size={14} />}
              checked={chaosConfig.degradedLink}
              accent="#F97316"
              onChange={(checked) => updateChaos({ degradedLink: checked })}
            />
            {chaosConfig.degradedLink ? (
              <div className="space-y-1.5 pl-2">
                <label className="block rounded-xl border border-white/[0.055] bg-black/20 px-3 py-2">
                  <span className="sc-mono-caps block text-[7.5px] text-white/34">Degraded link</span>
                  <select
                    aria-label="Degraded link"
                    value={chaosConfig.degradedLinkId}
                    onChange={(event) => updateChaos({ degradedLinkId: event.target.value })}
                    className="sc-mono mt-1 h-8 w-full rounded-lg border border-white/[0.08] bg-[#0b0e11] px-2 text-[10px] text-white/78 outline-none focus:border-[#FF2E74]/50"
                  >
                    <option value="">Auto — pick hottest rail link</option>
                    {linkOptions.map((link) => (
                      <option key={link.id} value={link.id}>
                        {linkLabel(link)}
                      </option>
                    ))}
                  </select>
                </label>
                <SliderRow
                  id="chaos-link-throttle"
                  label="Effective bandwidth"
                  value={chaosConfig.linkThrottle}
                  display={`${(chaosConfig.linkThrottle * 100).toFixed(0)}%`}
                  min={0.1}
                  max={1}
                  step={0.05}
                  accent="#F97316"
                  onChange={(value) => updateChaos({ linkThrottle: value })}
                />
              </div>
            ) : null}

            <ToggleRow
              id="killed-rail"
              label="Kill entire rail"
              description="Drop every lane of the rail touching the failed link."
              icon={<Zap size={14} />}
              checked={chaosConfig.killedRail}
              accent="#EF4444"
              onChange={(checked) => updateChaos({ killedRail: checked })}
            />
          </div>

          {/* Live impact readout */}
          <div className="mt-4 rounded-2xl border border-white/[0.07] bg-black/25 p-3.5" data-testid="chaos-impact">
            <div className="flex items-center justify-between">
              <p className="sc-mono-caps text-[8px] text-white/34">Live impact</p>
              <span
                className={[
                  'sc-mono rounded-full border px-2 py-0.5 text-[8px]',
                  impact.active
                    ? 'border-[#FF2E74]/30 bg-[#FF0F5B]/10 text-[#FF8FB3]'
                    : 'border-[#B4F558]/25 bg-[#0F291E]/50 text-[#B4F558]',
                ].join(' ')}
              >
                {impact.active ? `${impact.faults.length} active fault${impact.faults.length === 1 ? '' : 's'}` : 'healthy baseline'}
              </span>
            </div>

            <div className="mt-3 grid grid-cols-2 gap-2">
              <div className="rounded-xl border border-white/[0.05] bg-white/[0.022] px-2.5 py-2">
                <p className="sc-mono-caps text-[7.5px] text-white/32">MFU before → after</p>
                <p className="sc-mono mt-1 text-[12px] font-semibold tabular-nums text-white/86">
                  {(impact.mfuBefore * 100).toFixed(1)}%
                  <span className="mx-1 text-white/28">→</span>
                  <span className={impact.mfuAfter < impact.mfuBefore ? 'text-[#FF8FB3]' : 'text-[#B4F558]'}>
                    {(impact.mfuAfter * 100).toFixed(1)}%
                  </span>
                </p>
              </div>
              <div className="rounded-xl border border-white/[0.05] bg-white/[0.022] px-2.5 py-2">
                <p className="sc-mono-caps text-[7.5px] text-white/32">Step time before → after</p>
                <p className="sc-mono mt-1 text-[12px] font-semibold tabular-nums text-white/86">
                  {impact.stepBeforeMs.toFixed(2)}
                  <span className="mx-1 text-white/28">→</span>
                  <span className={impact.stepAfterMs > impact.stepBeforeMs ? 'text-[#FF8FB3]' : 'text-[#B4F558]'}>
                    {impact.stepAfterMs.toFixed(2)} ms
                  </span>
                </p>
              </div>
            </div>

            <div className="mt-2 flex flex-wrap items-center gap-x-4 gap-y-1 border-t border-white/[0.055] pt-2 text-[9px]">
              <span className="sc-mono text-white/42">
                Barrier bubble <span className="text-[#FCD34D]">{formatMs(impact.barrierBubbleNs)}</span>
              </span>
              <span className="sc-mono text-white/42">
                Cascading ranks <span className="text-[#FF8FB3]">{impact.cascadingRanks.length}</span>
              </span>
            </div>

            {impact.bubbles.length > 0 ? (
              <div
                className="mt-3 rounded-xl border border-[#FF2E74]/15 bg-[#FF0F5B]/[0.04] p-2.5"
                data-testid="cascading-bubble-readout"
              >
                <div className="flex items-center justify-between gap-2">
                  <p className="sc-mono-caps text-[7.5px] text-[#FF8FB3]/75">Live cascading bubbles</p>
                  <span className="sc-mono text-[8px] text-white/36">
                    {impact.bubbles.length} bubble{impact.bubbles.length === 1 ? '' : 's'} ?{' '}
                    {impact.bubbles.filter((b) => b.cascaded).length} cascaded
                  </span>
                </div>
                <ul className="mt-2 space-y-1">
                  {impact.bubbles.slice(0, 6).map((bubble, index) => (
                    <li
                      key={`${bubble.rank}-${bubble.cause}-${index}`}
                      className="flex items-center gap-2 rounded-lg border border-white/[0.045] bg-black/20 px-2 py-1.5"
                    >
                      <span className="sc-mono shrink-0 rounded-md border border-[#FF2E74]/25 bg-[#FF0F5B]/10 px-1.5 py-0.5 text-[8px] font-semibold text-[#FF8FB3]">
                        R{bubble.rank}
                      </span>
                      <span className="sc-mono min-w-0 flex-1 truncate text-[8.5px] text-white/62" title={bubble.cause}>
                        {bubble.cause}
                      </span>
                      {bubble.cascaded ? (
                        <span className="sc-mono shrink-0 rounded-full border border-[#F59E0B]/25 bg-[#F59E0B]/10 px-1.5 py-0.5 text-[7px] uppercase tracking-[0.08em] text-[#FCD34D]">
                          cascaded
                        </span>
                      ) : null}
                      <span className="sc-mono hidden shrink-0 text-[8px] tabular-nums text-white/38 sm:inline">
                        {formatMs(bubble.stallNs)}
                      </span>
                    </li>
                  ))}
                </ul>
                {impact.bubbles.length > 6 ? (
                  <p className="sc-mono mt-1.5 text-[8px] text-white/30">
                    +{impact.bubbles.length - 6} more bubbles across the fabric
                  </p>
                ) : null}
              </div>
            ) : null}

            {impact.active && impact.faults.length > 0 ? (
              <ul className="mt-3 space-y-1.5">
                {impact.faults.map((fault) => (
                  <li
                    key={fault.id}
                    className="flex items-start gap-2 rounded-lg border border-white/[0.05] bg-white/[0.018] px-2 py-1.5"
                  >
                    <AlertTriangle size={11} className="mt-0.5 shrink-0 text-[#F59E0B]" />
                    <div className="min-w-0">
                      <p className="sc-mono truncate text-[9px] text-white/72">
                        {fault.kind} <span className="text-white/30">· {fault.target}</span>
                      </p>
                      <p className="sc-prose mt-0.5 text-[9px] leading-snug text-white/38">{fault.description}</p>
                    </div>
                  </li>
                ))}
              </ul>
            ) : (
              <p className="sc-prose mt-3 flex items-start gap-2 text-[9.5px] leading-snug text-white/36">
                <Flame size={12} className="mt-0.5 shrink-0 text-[#B4F558]" />
                Toggle a fault above to inject it into the live fabric simulation and watch MFU,
                step time and 3D congestion halos react instantly.
              </p>
            )}
          </div>
        </div>

        {/* Footer reset */}
        <div className="flex items-center justify-between gap-3 border-t border-white/[0.07] px-5 py-3.5">
          <span className="sc-mono text-[8.5px] text-white/32">
            preset: <span className="text-white/62">{chaosPreset}</span>
          </span>
          <button
            type="button"
            onClick={() => setChaosPreset('none')}
            disabled={!active}
            className="sc-mono inline-flex h-8 items-center gap-1.5 rounded-xl border border-white/[0.09] bg-white/[0.035] px-3 text-[9.5px] text-white/64 transition-colors hover:border-white/20 hover:text-white disabled:cursor-not-allowed disabled:opacity-35"
          >
            <RotateCcw size={11} /> Reset healthy
          </button>
        </div>
      </aside>
    </>
  );
}

export default ChaosDrawer;

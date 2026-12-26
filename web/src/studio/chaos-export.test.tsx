import { beforeEach, describe, expect, it, vi } from 'vitest';
import { useState } from 'react';
import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { CHAOS_PRESETS, simulateOffline } from '../offline';
import { ChaosDrawer } from './ChaosDrawer';
import { PerfettoExport } from './PerfettoExport';
import { ScorecardCard, ScorecardModal } from './ScorecardModal';
import { useStudioEngine } from './useStudioEngine';
import type { ChaosConfig, ChaosImpact, SimulationResult } from '../types';

vi.mock('../lib/api', async (importOriginal) => {
  const actual = await importOriginal<typeof import('../lib/api')>();
  return {
    ...actual,
    exportPerfetto: vi.fn(),
    exportScorecard: vi.fn(),
    downloadTextFile: vi.fn(),
  };
});

import { downloadTextFile, exportPerfetto, exportScorecard } from '../lib/api';
import type { ExportOutcome } from '../lib/api';

const exportPerfettoMock = vi.mocked(exportPerfetto);
const exportScorecardMock = vi.mocked(exportScorecard);
const downloadTextFileMock = vi.mocked(downloadTextFile);

beforeEach(() => {
  exportPerfettoMock.mockReset();
  exportScorecardMock.mockReset();
  downloadTextFileMock.mockReset();
});

/* ------------------------------------------------------------------ */
/* Chaos Drawer                                                        */
/* ------------------------------------------------------------------ */

interface ChaosProbe {
  preset: string;
  config: ChaosConfig;
  mfu: number;
  stepMs: number;
  ranks: number;
  impact: ChaosImpact;
}

function ChaosHarness({ startOpen }: { startOpen: boolean }) {
  const engine = useStudioEngine();
  const [open, setOpen] = useState(startOpen);
  const probe: ChaosProbe = {
    preset: engine.chaosPreset,
    config: engine.chaosConfig,
    mfu: engine.result.summary.mfu,
    stepMs: engine.result.summary.stepMs,
    ranks: engine.result.summary.ranks,
    impact: engine.result.chaos,
  };
  return (
    <>
      <ChaosDrawer engine={engine} open={open} onOpenChange={setOpen} />
      <output data-testid="chaos-probe">{JSON.stringify(probe)}</output>
    </>
  );
}

function readChaosProbe(): ChaosProbe {
  return JSON.parse(screen.getByTestId('chaos-probe').textContent ?? '{}') as ChaosProbe;
}

function renderChaos(startOpen = true) {
  return render(
    <MemoryRouter initialEntries={['/studio?preset=llama-405b&topology=nvl72&algorithm=pat']}>
      <ChaosHarness startOpen={startOpen} />
    </MemoryRouter>,
  );
}

const TOGGLE_SPECS = [
  { id: 'straggler', label: 'Straggler rank', description: 'One GPU runs slower' },
  { id: 'thermal', label: 'Thermal throttle', description: 'A chip throttles' },
  { id: 'link-failure', label: 'Link failure', description: 'Kill an optical/NVLink rail' },
  { id: 'degraded-link', label: 'Degraded link', description: "Throttle one link's effective bandwidth" },
  { id: 'killed-rail', label: 'Kill entire rail', description: 'Drop every lane of the rail' },
];

describe('Chaos injection drawer', () => {
  it('renders presets, fault toggles, healthy baseline impact, and preset metadata', () => {
    renderChaos(true);
    const drawer = screen.getByTestId('chaos-drawer');
    const trigger = screen.getByTestId('chaos-drawer-trigger');

    expect(drawer).toHaveAccessibleName('Chaos injection drawer');
    expect(drawer).toHaveAttribute('aria-hidden', 'false');
    expect(drawer.className).toContain('translate-x-0');
    expect(trigger).toHaveAttribute('aria-expanded', 'true');
    expect(trigger).toHaveAttribute('aria-controls', 'chaos-drawer');
    expect(trigger).toHaveTextContent('Chaos');
    expect(trigger).toHaveTextContent('C');

    expect(drawer).toHaveTextContent('Fault Injection');
    expect(drawer).toHaveTextContent('Chaos Lab Drawer');
    expect(within(drawer).getByRole('button', { name: 'Close chaos drawer' })).toBeEnabled();

    for (const preset of CHAOS_PRESETS) {
      const button = within(drawer).getByTestId(`chaos-preset-${preset.id}`);
      expect(button).toHaveTextContent(preset.name);
      expect(button).toHaveTextContent(preset.id);
      expect(button).toHaveAttribute('aria-pressed', String(preset.id === 'none'));
      const dot = button.querySelector<HTMLElement>('span > span');
      expect(dot?.style.backgroundColor).toBeDefined();
    }

    for (const spec of TOGGLE_SPECS) {
      const toggle = within(drawer).getByTestId(`chaos-toggle-${spec.id}`);
      expect(toggle).toHaveRole('switch');
      expect(toggle).toHaveAccessibleName(`Toggle ${spec.label}`);
      expect(toggle).toHaveAttribute('aria-checked', 'false');
      expect(drawer).toHaveTextContent(spec.label);
      expect(drawer.textContent?.replace(/\s+/g, ' ')).toContain(spec.description);
    }

    expect(within(drawer).queryByRole('slider', { name: 'Straggler rank' })).not.toBeInTheDocument();
    expect(within(drawer).queryByRole('slider', { name: 'Slowdown factor' })).not.toBeInTheDocument();
    expect(within(drawer).queryByRole('slider', { name: 'Thermal throughput cap' })).not.toBeInTheDocument();
    expect(within(drawer).queryByTestId('chaos-failed-link')).not.toBeInTheDocument();
    expect(within(drawer).queryByRole('slider', { name: 'Effective bandwidth' })).not.toBeInTheDocument();

    const skew = within(drawer).getByTestId('moe-skew-slider');
    expect(skew).toHaveAccessibleName('Hot-expert skew (Zipf alpha)');
    expect(skew).toHaveValue('0');
    expect(skew).toHaveAttribute('min', '0');
    expect(skew).toHaveAttribute('max', '2.5');
    expect(skew).toHaveAttribute('step', '0.05');
    expect(skew.parentElement).toHaveTextContent('no skew');
    const moeSection = skew.parentElement?.parentElement?.parentElement as HTMLElement;
    expect(within(moeSection).getByText('off')).toBeInTheDocument();
    expect(within(drawer).queryByTestId('moe-skew-readout')).not.toBeInTheDocument();

    const probe = readChaosProbe();
    expect(probe.preset).toBe('none');
    expect(probe.impact.active).toBe(false);
    expect(probe.impact.faults).toHaveLength(0);
    expect(probe.impact.cascadingRanks).toHaveLength(0);

    const impact = within(drawer).getByTestId('chaos-impact');
    expect(within(impact).getByText('healthy baseline')).toBeInTheDocument();
    expect(impact).toHaveTextContent(`${(probe.impact.mfuBefore * 100).toFixed(1)}%`);
    expect(impact).toHaveTextContent(`${(probe.impact.mfuAfter * 100).toFixed(1)}%`);
    expect(impact).toHaveTextContent(`${probe.impact.stepBeforeMs.toFixed(2)}`);
    expect(impact).toHaveTextContent(`${probe.impact.stepAfterMs.toFixed(2)} ms`);
    expect(impact).toHaveTextContent('Barrier bubble');
    expect(impact).toHaveTextContent('0.00 ms');
    expect(impact).toHaveTextContent('Cascading ranks');
    expect(impact.textContent?.replace(/\s+/g, ' ')).toContain(
      `Cascading ranks ${probe.impact.cascadingRanks.length}`,
    );
    expect(within(impact).queryByTestId('cascading-bubble-readout')).not.toBeInTheDocument();
    expect(within(impact).getByText(/Toggle a fault above/)).toBeInTheDocument();

    expect(within(drawer).getByText(/preset:/)).toHaveTextContent('preset: none');
    expect(within(drawer).getByRole('button', { name: /Reset healthy/ })).toBeDisabled();
  });

  it('opens from the floating trigger and closes via trigger, close button, Escape, and backdrop', () => {
    renderChaos(false);
    const drawer = screen.getByTestId('chaos-drawer');
    const trigger = screen.getByTestId('chaos-drawer-trigger');

    expect(drawer).toHaveAttribute('aria-hidden', 'true');
    expect(drawer.className).toContain('translate-x-full');
    expect(drawer.className).toContain('pointer-events-none');
    expect(trigger).toHaveAttribute('aria-expanded', 'false');
    expect(within(drawer).getByTestId('chaos-preset-none')).toHaveAttribute('aria-pressed', 'true');

    fireEvent.click(trigger);
    expect(trigger).toHaveAttribute('aria-expanded', 'true');
    expect(drawer).toHaveAttribute('aria-hidden', 'false');
    expect(drawer.className).toContain('translate-x-0');

    fireEvent.click(within(drawer).getByRole('button', { name: 'Close chaos drawer' }));
    expect(trigger).toHaveAttribute('aria-expanded', 'false');
    expect(drawer).toHaveAttribute('aria-hidden', 'true');

    fireEvent.click(trigger);
    fireEvent.keyDown(document, { key: 'Escape' });
    expect(trigger).toHaveAttribute('aria-expanded', 'false');
    expect(drawer).toHaveAttribute('aria-hidden', 'true');

    fireEvent.keyDown(document, { key: 'Enter' });
    expect(trigger).toHaveAttribute('aria-expanded', 'false');

    fireEvent.click(trigger);
    const backdrop = drawer.previousElementSibling as HTMLElement;
    expect(backdrop).toHaveAttribute('aria-hidden', 'true');
    fireEvent.click(backdrop);
    expect(trigger).toHaveAttribute('aria-expanded', 'false');
    expect(drawer).toHaveAttribute('aria-hidden', 'true');
  });

  it('injects straggler, thermal, link, degraded-link, and MoE skew faults through toggles and sliders', () => {
    renderChaos(true);
    const drawer = screen.getByTestId('chaos-drawer');
    const trigger = screen.getByTestId('chaos-drawer-trigger');
    const impact = within(drawer).getByTestId('chaos-impact');
    const p0 = readChaosProbe();
    expect(p0.impact.active).toBe(false);

    // Straggler toggle + rank/factor sliders.
    fireEvent.click(within(drawer).getByTestId('chaos-toggle-straggler'));
    const p1 = readChaosProbe();
    expect(p1.preset).toBe('straggler');
    expect(p1.config.straggler).toBe(true);
    expect(p1.impact.active).toBe(true);
    expect(p1.mfu).not.toBe(p0.mfu);
    expect(p1.stepMs).not.toBe(p0.stepMs);
    expect(p1.impact.faults.map((fault) => fault.kind)).toContain('straggler');
    expect(within(drawer).getByTestId('chaos-toggle-straggler')).toHaveAttribute('aria-checked', 'true');
    expect(trigger).toHaveTextContent(String(p1.impact.faults.length));
    expect(within(trigger).queryByText('C')).not.toBeInTheDocument();
    expect(within(drawer).getByTestId('chaos-preset-straggler')).toHaveAttribute('aria-pressed', 'true');
    expect(within(drawer).getByRole('button', { name: /Reset healthy/ })).toBeEnabled();
    expect(impact).toHaveTextContent('straggler');
    expect(within(impact).getByTestId('cascading-bubble-readout')).toBeInTheDocument();
    expect(impact).toHaveTextContent(`${p1.impact.bubbles.length} bubble`);

    const rankSlider = within(drawer).getByRole('slider', { name: 'Straggler rank' }) as HTMLInputElement;
    const maxRank = p1.ranks - 1;
    expect(rankSlider).toHaveAccessibleName('Straggler rank');
    expect(rankSlider).toHaveAttribute('min', '0');
    expect(rankSlider).toHaveAttribute('max', String(maxRank));
    expect(rankSlider).toHaveAttribute('step', '1');
    expect(rankSlider).toHaveValue(String(Math.min(p1.config.stragglerRank, maxRank)));
    expect(rankSlider.parentElement?.textContent).toContain(`R${Math.min(p1.config.stragglerRank, maxRank)}`);

    const factorSlider = within(drawer).getByRole('slider', { name: 'Slowdown factor' }) as HTMLInputElement;
    expect(factorSlider).toHaveAccessibleName('Slowdown factor');
    expect(factorSlider).toHaveValue('2.5');
    expect(factorSlider).toHaveAttribute('min', '1');
    expect(factorSlider).toHaveAttribute('max', '8');
    expect(factorSlider.parentElement?.textContent).toMatch(/2\.50/);

    fireEvent.change(factorSlider, { target: { value: '4' } });
    const p2 = readChaosProbe();
    expect(p2.config.stragglerFactor).toBe(4);
    expect(p2.preset).toBe('straggler');
    expect(p2.mfu).not.toBe(p1.mfu);
    expect(factorSlider.parentElement?.textContent).toMatch(/4\.00/);

    fireEvent.change(rankSlider, { target: { value: '3' } });
    const p3 = readChaosProbe();
    expect(p3.config.stragglerRank).toBe(3);
    expect(rankSlider.parentElement?.textContent).toContain('R3');
    expect(impact).toHaveTextContent('rank-3');

    fireEvent.click(within(drawer).getByTestId('chaos-toggle-straggler'));
    const p4 = readChaosProbe();
    expect(p4.preset).toBe('none');
    expect(p4.impact.active).toBe(false);
    expect(p4.mfu).toBe(p0.mfu);
    expect(p4.stepMs).toBe(p0.stepMs);
    expect(within(drawer).queryByRole('slider', { name: 'Straggler rank' })).not.toBeInTheDocument();
    expect(within(trigger).getByText('C')).toBeInTheDocument();
    expect(within(drawer).getByText('healthy baseline')).toBeInTheDocument();

    // Thermal throttle toggle + factor slider.
    fireEvent.click(within(drawer).getByTestId('chaos-toggle-thermal'));
    const p5 = readChaosProbe();
    expect(p5.preset).toBe('thermal-throttle');
    expect(p5.config.thermalThrottle).toBe(true);
    expect(p5.impact.faults.map((fault) => fault.kind)).toContain('thermal_throttle');
    expect(p5.mfu).not.toBe(p0.mfu);
    const thermalSlider = within(drawer).getByRole('slider', { name: 'Thermal throughput cap' }) as HTMLInputElement;
    expect(thermalSlider).toHaveAccessibleName('Thermal throughput cap');
    expect(thermalSlider).toHaveValue('0.6');
    expect(thermalSlider.parentElement?.textContent).toMatch(/60%/);
    expect(impact).toHaveTextContent('thermal_throttle');

    fireEvent.change(thermalSlider, { target: { value: '0.5' } });
    const p6 = readChaosProbe();
    expect(p6.config.thermalFactor).toBe(0.5);
    expect(p6.mfu).not.toBe(p5.mfu);
    expect(thermalSlider.parentElement?.textContent).toMatch(/50%/);

    fireEvent.click(within(drawer).getByTestId('chaos-toggle-thermal'));
    expect(readChaosProbe().preset).toBe('none');
    expect(within(drawer).queryByRole('slider', { name: 'Thermal throughput cap' })).not.toBeInTheDocument();

    // Link failure toggle + failed-link picker + killed rail.
    fireEvent.click(within(drawer).getByTestId('chaos-toggle-link-failure'));
    const p7 = readChaosProbe();
    expect(p7.preset).toBe('link-failure');
    expect(p7.config.linkFailure).toBe(true);
    expect(p7.impact.active).toBe(true);
    const failedSelect = within(drawer).getByTestId('chaos-failed-link');
    expect(failedSelect).toHaveAccessibleName('Failed link');
    expect(failedSelect).toHaveValue('');
    const linkOptions = within(failedSelect).getAllByRole('option') as HTMLOptionElement[];
    expect(linkOptions.length).toBeGreaterThan(1);
    expect(linkOptions[0].value).toBe('');
    expect(linkOptions[0].textContent).toContain('Auto');
    expect(linkOptions.length).toBeLessThanOrEqual(49);
    const chosenLink = linkOptions[1].value;
    fireEvent.change(failedSelect, { target: { value: chosenLink } });
    const p8 = readChaosProbe();
    expect(p8.config.failedLinkId).toBe(chosenLink);
    const downFault = p8.impact.faults.find((fault) => fault.id === 'fault-link-down');
    expect(downFault?.kind).toBe('link_failure');
    expect(downFault?.target).toContain(chosenLink);
    expect(impact).toHaveTextContent('link_failure');
    expect(impact).toHaveTextContent(chosenLink);

    fireEvent.click(within(drawer).getByTestId('chaos-toggle-killed-rail'));
    const p9 = readChaosProbe();
    expect(p9.config.killedRail).toBe(true);
    expect(p9.preset).toBe('link-failure');
    expect(p9.impact.faults.map((fault) => fault.id)).toEqual(
      expect.arrayContaining(['fault-link-down', 'fault-rail-kill']),
    );
    expect(impact).toHaveTextContent('rail@rank');
    fireEvent.click(within(drawer).getByTestId('chaos-toggle-killed-rail'));
    expect(readChaosProbe().config.killedRail).toBe(false);
    fireEvent.click(within(drawer).getByTestId('chaos-toggle-link-failure'));
    expect(readChaosProbe().preset).toBe('none');
    expect(within(drawer).queryByTestId('chaos-failed-link')).not.toBeInTheDocument();

    // Degraded link toggle + picker + bandwidth slider.
    fireEvent.click(within(drawer).getByTestId('chaos-toggle-degraded-link'));
    const p10 = readChaosProbe();
    expect(p10.config.degradedLink).toBe(true);
    expect(p10.preset).toBe('link-failure');
    const throttleSlider = within(drawer).getByRole('slider', { name: 'Effective bandwidth' }) as HTMLInputElement;
    expect(throttleSlider).toHaveAccessibleName('Effective bandwidth');
    expect(throttleSlider).toHaveValue('0.5');
    expect(throttleSlider.parentElement?.textContent).toMatch(/50%/);
    const degradedSelect = within(drawer).getByRole('combobox', { name: 'Degraded link' });
    const degradedOptions = within(degradedSelect).getAllByRole('option') as HTMLOptionElement[];
    expect(degradedOptions.length).toBeGreaterThan(1);
    expect(degradedOptions[0].textContent).toContain('Auto');
    const chosenDegraded = degradedOptions[1].value;
    fireEvent.change(degradedSelect, { target: { value: chosenDegraded } });
    fireEvent.change(throttleSlider, { target: { value: '0.25' } });
    const p11 = readChaosProbe();
    expect(p11.config.degradedLinkId).toBe(chosenDegraded);
    expect(p11.config.linkThrottle).toBe(0.25);
    expect(p11.impact.faults.map((fault) => fault.kind)).toContain('link_throttle');
    expect(impact).toHaveTextContent('link_throttle');
    expect(throttleSlider.parentElement?.textContent).toMatch(/25%/);
    fireEvent.click(within(drawer).getByTestId('chaos-toggle-degraded-link'));
    expect(readChaosProbe().preset).toBe('none');
    expect(within(drawer).queryByRole('slider', { name: 'Effective bandwidth' })).not.toBeInTheDocument();
    expect(within(drawer).queryByRole('combobox', { name: 'Degraded link' })).not.toBeInTheDocument();

    // MoE hot-expert skew slider, live readout, and off-threshold snapping.
    const skew = within(drawer).getByTestId('moe-skew-slider');
    fireEvent.change(skew, { target: { value: '1.3' } });
    const p12 = readChaosProbe();
    expect(p12.preset).toBe('moe-hot-expert');
    expect(p12.config.moeSkew).toBe(1.3);
    expect(p12.impact.active).toBe(true);
    expect(p12.impact.hotExpertPct).toBeDefined();
    expect(p12.mfu).not.toBe(p0.mfu);
    expect(p12.impact.faults.map((fault) => fault.kind)).toContain('moe_hot_expert');
    expect(skew.parentElement).toHaveTextContent(/1\.30/);
    const moeSection = skew.parentElement?.parentElement?.parentElement as HTMLElement;
    expect(within(moeSection).getByText('alpha 1.30')).toBeInTheDocument();
    const skewReadout = within(drawer).getByTestId('moe-skew-readout');
    expect(skewReadout).toHaveTextContent('Hot expert traffic share');
    expect(skewReadout).toHaveTextContent(`${(p12.impact.hotExpertPct ?? 0).toFixed(0)}%`);
    const shareBar = skewReadout.querySelector<HTMLElement>('div[style*="width"]');
    expect(shareBar?.style.width).toBe(
      `${Math.max(4, p12.impact.hotExpertPct ?? 0)}%`,
    );
    expect(within(trigger).queryByText('C')).not.toBeInTheDocument();
    expect(within(drawer).getByTestId('chaos-preset-moe-hot-expert')).toHaveAttribute(
      'aria-pressed',
      'true',
    );

    fireEvent.change(skew, { target: { value: '0.02' } });
    const p13 = readChaosProbe();
    expect(p13.config.moeSkew).toBe(0);
    expect(p13.preset).toBe('none');
    expect(p13.impact.active).toBe(false);
    expect(p13.mfu).toBe(p0.mfu);
    expect(within(drawer).queryByTestId('moe-skew-readout')).not.toBeInTheDocument();
    expect(skew.parentElement).toHaveTextContent('no skew');
    expect(within(trigger).getByText('C')).toBeInTheDocument();
    expect(within(drawer).getByText('healthy baseline')).toBeInTheDocument();
  });

  it('applies every one-click chaos preset and resets healthy from the drawer footer', () => {
    renderChaos(true);
    const drawer = screen.getByTestId('chaos-drawer');
    const trigger = screen.getByTestId('chaos-drawer-trigger');
    const impact = within(drawer).getByTestId('chaos-impact');
    const baseline = readChaosProbe();

    const presetChecks: Record<string, { kind: string; extra: (probe: ChaosProbe) => void }> = {
      straggler: {
        kind: 'straggler',
        extra: (probe) => {
          expect(probe.config.straggler).toBe(true);
          expect(probe.config.stragglerFactor).toBe(2.5);
          expect(within(drawer).getByRole('slider', { name: 'Slowdown factor' })).toBeInTheDocument();
        },
      },
      'thermal-throttle': {
        kind: 'thermal_throttle',
        extra: (probe) => {
          expect(probe.config.thermalThrottle).toBe(true);
          expect(probe.config.thermalFactor).toBe(0.6);
          expect(within(drawer).getByRole('slider', { name: 'Thermal throughput cap' })).toBeInTheDocument();
        },
      },
      'link-failure': {
        kind: 'link_failure',
        extra: (probe) => {
          expect(probe.config.linkFailure).toBe(true);
          expect(within(drawer).getByTestId('chaos-failed-link')).toBeInTheDocument();
        },
      },
      'moe-hot-expert': {
        kind: 'moe_hot_expert',
        extra: (probe) => {
          expect(probe.config.moeSkew).toBe(1.3);
          expect(within(drawer).getByTestId('moe-skew-readout')).toBeInTheDocument();
        },
      },
    };

    for (const preset of CHAOS_PRESETS.filter((entry) => entry.id !== 'none')) {
      fireEvent.click(within(drawer).getByTestId(`chaos-preset-${preset.id}`));
      const probe = readChaosProbe();
      expect(probe.preset).toBe(preset.id);
      expect(probe.impact.active).toBe(true);
      expect(probe.mfu).not.toBe(baseline.mfu);
      expect(probe.impact.faults.map((fault) => fault.kind)).toContain(presetChecks[preset.id].kind);
      expect(impact).not.toHaveTextContent('healthy baseline');
      expect(impact).toHaveTextContent(presetChecks[preset.id].kind);
      expect(trigger).toHaveTextContent(String(probe.impact.faults.length));
      expect(within(trigger).queryByText('C')).not.toBeInTheDocument();
      expect(within(drawer).getByRole('button', { name: /Reset healthy/ })).toBeEnabled();
      for (const other of CHAOS_PRESETS) {
        expect(within(drawer).getByTestId(`chaos-preset-${other.id}`)).toHaveAttribute(
          'aria-pressed',
          String(other.id === preset.id),
        );
      }
      expect(probe.config.straggler).toBe(preset.id === 'straggler');
      expect(probe.config.thermalThrottle).toBe(preset.id === 'thermal-throttle');
      expect(probe.config.linkFailure).toBe(preset.id === 'link-failure');
      expect(probe.config.degradedLink).toBe(false);
      expect(probe.config.killedRail).toBe(false);
      presetChecks[preset.id].extra(probe);
    }

    fireEvent.click(within(drawer).getByRole('button', { name: /Reset healthy/ }));
    const reset = readChaosProbe();
    expect(reset.preset).toBe('none');
    expect(reset.impact.active).toBe(false);
    expect(reset.impact.faults).toHaveLength(0);
    expect(reset.mfu).toBe(baseline.mfu);
    expect(reset.stepMs).toBe(baseline.stepMs);
    expect(reset.config).toMatchObject({
      straggler: false,
      thermalThrottle: false,
      linkFailure: false,
      degradedLink: false,
      killedRail: false,
      moeSkew: 0,
      stragglerFactor: 2.5,
      thermalFactor: 0.6,
      linkThrottle: 0.5,
    });
    expect(within(drawer).getByTestId('chaos-preset-none')).toHaveAttribute('aria-pressed', 'true');
    expect(within(drawer).getByRole('button', { name: /Reset healthy/ })).toBeDisabled();
    expect(within(trigger).getByText('C')).toBeInTheDocument();
    expect(within(drawer).getByText('healthy baseline')).toBeInTheDocument();
    expect(within(drawer).getByText(/preset:/)).toHaveTextContent('preset: none');
    expect(within(drawer).queryByTestId('moe-skew-readout')).not.toBeInTheDocument();
    expect(within(drawer).queryByTestId('chaos-failed-link')).not.toBeInTheDocument();
    expect(within(drawer).queryByRole('slider', { name: 'Thermal throughput cap' })).not.toBeInTheDocument();
  });
});

/* ------------------------------------------------------------------ */
/* Perfetto export                                                     */
/* ------------------------------------------------------------------ */

const llamaResult = simulateOffline('llama-405b', { topology: 'nvl72', algorithm: 'pat' });
const deepseekResult = simulateOffline('deepseek-moe', {
  topology: 'nvl72',
  algorithm: 'pairwise-alltoall',
});

function perfettoOutcome(
  data: Record<string, unknown>,
  filename = 'shardcraft-llama-405b-nvl72-pat.perfetto.json',
  source: 'offline' | 'live' = 'offline',
): ExportOutcome<Record<string, unknown>> {
  return { data, filename, mime: 'application/json', source };
}

describe('Perfetto trace exporter', () => {
  it('renders trace summary tiles, filename, status, and the launch guide', () => {
    render(<PerfettoExport result={llamaResult} className="perfetto-extra" />);
    const panel = screen.getByTestId('perfetto-exporter');
    expect(panel).toHaveAccessibleName('Perfetto trace exporter');
    expect(panel.className).toContain('perfetto-extra');
    expect(within(panel).getByText('Trace Export')).toBeInTheDocument();
    expect(within(panel).getByText('Perfetto Chrome Trace JSON')).toBeInTheDocument();
    expect(within(panel).getByText('Chrome Trace Event format')).toBeInTheDocument();

    const previewEvents = Array.isArray(llamaResult.perfetto?.traceEvents)
      ? (llamaResult.perfetto?.traceEvents as unknown[]).length
      : llamaResult.gantt.tasks.length;
    expect(within(panel).getByText('Trace events').parentElement).toHaveTextContent(
      String(previewEvents),
    );
    expect(within(panel).getByText('Track streams').parentElement).toHaveTextContent('4 per rank');
    expect(within(panel).getByText('Step window').parentElement).toHaveTextContent(
      `${llamaResult.summary.stepMs.toFixed(2)} ms`,
    );

    const filename = `shardcraft-${llamaResult.presetId}-${llamaResult.topologyId}-${llamaResult.algorithm}.perfetto.json`;
    expect(filename).toBe('shardcraft-llama-405b-nvl72-pat.perfetto.json');
    expect(within(panel).getByTitle(filename)).toHaveTextContent(filename);
    const download = within(panel).getByTestId('download-perfetto');
    expect(download).toBeEnabled();
    expect(download).toHaveTextContent('Download Perfetto JSON');

    const status = within(panel).getByTestId('perfetto-status');
    expect(status).toHaveRole('status');
    expect(status).toHaveAttribute('aria-live', 'polite');
    expect(status).toHaveTextContent(
      'JSON trace is generated deterministically in the browser or streamed from the Go API.',
    );

    const link = within(panel).getByRole('link', { name: /Open Perfetto UI/ });
    expect(link).toHaveAttribute('href', 'https://ui.perfetto.dev/');
    expect(link).toHaveAttribute('target', '_blank');
    expect(link).toHaveAttribute('rel', 'noopener noreferrer');
    expect(within(panel).getByText(/Launch guide/)).toBeInTheDocument();

    for (const title of [
      'Download the Chrome Trace JSON',
      'Open ui.perfetto.dev',
      'Load the .perfetto.json file',
    ]) {
      expect(within(panel).getByText(title)).toBeInTheDocument();
    }
    expect(within(panel).getByText(/Click Download Perfetto JSON to generate a deterministic trace/)).toBeInTheDocument();
    expect(within(panel).getByText(/Launch the Perfetto Web UI in any Chromium/)).toBeInTheDocument();
    expect(within(panel).getByText(/Choose "Open trace file" in the Perfetto sidebar/)).toBeInTheDocument();
    expect(panel).toHaveTextContent('compute');
    expect(panel).toHaveTextContent('collective');
    expect(panel).toHaveTextContent('exposed');
    expect(panel).toHaveTextContent('bubble');
    expect(panel).toHaveTextContent('link utilization counters at pid 999.');
  });

  it('shows a pending state, downloads the serialized trace, and reports bytes and events', async () => {
    let resolveDownload!: (outcome: ExportOutcome<Record<string, unknown>>) => void;
    exportPerfettoMock.mockImplementation(
      () =>
        new Promise<ExportOutcome<Record<string, unknown>>>((resolve) => {
          resolveDownload = resolve;
        }),
    );
    downloadTextFileMock.mockReturnValue(true);

    render(<PerfettoExport result={llamaResult} />);
    const panel = screen.getByTestId('perfetto-exporter');
    const button = within(panel).getByTestId('download-perfetto');
    const status = within(panel).getByTestId('perfetto-status');

    fireEvent.click(button);
    expect(exportPerfettoMock).toHaveBeenCalledWith(llamaResult);
    expect(button).toBeDisabled();
    expect(button).toHaveTextContent('Building trace...');
    expect(status).toHaveTextContent('Resolving trace source and serializing JSON...');

    const data = { traceEvents: ['a', 'b', 'c'], displayTimeUnit: 'ms' };
    const outcome = perfettoOutcome(data, 'custom-trace.perfetto.json', 'offline');
    await act(async () => {
      resolveDownload(outcome);
    });

    const content = JSON.stringify(data, null, 2);
    await waitFor(() => expect(button).toHaveTextContent('Downloaded'));
    expect(downloadTextFileMock).toHaveBeenCalledWith(
      'custom-trace.perfetto.json',
      content,
      'application/json',
    );
    expect(button).toBeEnabled();
    const statusText = status.textContent?.replace(/\s+/g, ' ') ?? '';
    expect(statusText).toContain('custom-trace.perfetto.json saved');
    expect(statusText).toContain('3 events');
    expect(statusText).toContain(`${content.length} B`);
    expect(statusText).toContain('offline source');
    expect(status.className).toContain('text-[#B4F558]');
  });

  it('supports live traces, KB formatting, missing traceEvents, and resets when the result changes', async () => {
    const traceEvents = Array.from({ length: 120 }, (_, index) => ({
      ph: 'X',
      name: `slice-${index}`,
      ts: index,
      dur: 1,
    }));
    const data = { traceEvents };
    const outcome = perfettoOutcome(
      data,
      'shardcraft-llama-405b-nvl72-pat.perfetto.json',
      'live',
    );
    exportPerfettoMock.mockResolvedValue(outcome);
    downloadTextFileMock.mockReturnValue(true);

    const { rerender } = render(<PerfettoExport result={llamaResult} />);
    const panel = screen.getByTestId('perfetto-exporter');
    const button = within(panel).getByTestId('download-perfetto');
    const status = within(panel).getByTestId('perfetto-status');

    fireEvent.click(button);
    await waitFor(() => expect(button).toHaveTextContent('Downloaded'));
    const content = JSON.stringify(data, null, 2);
    expect(content.length).toBeGreaterThan(1024);
    const statusText = status.textContent?.replace(/\s+/g, ' ') ?? '';
    expect(statusText).toContain('120 events');
    expect(statusText).toContain(`${(content.length / 1024).toFixed(1)} KB`);
    expect(statusText).toContain('live source');
    expect(downloadTextFileMock).toHaveBeenCalledWith(
      'shardcraft-llama-405b-nvl72-pat.perfetto.json',
      content,
      'application/json',
    );

    rerender(<PerfettoExport result={deepseekResult} />);
    expect(button).toHaveTextContent('Download Perfetto JSON');
    expect(status).toHaveTextContent(
      'JSON trace is generated deterministically in the browser or streamed from the Go API.',
    );
    expect(within(panel).getByTitle('shardcraft-deepseek-moe-nvl72-pairwise-alltoall.perfetto.json')).toBeInTheDocument();
    const nextPreview = Array.isArray(deepseekResult.perfetto?.traceEvents)
      ? (deepseekResult.perfetto?.traceEvents as unknown[]).length
      : deepseekResult.gantt.tasks.length;
    expect(within(panel).getByText('Trace events').parentElement).toHaveTextContent(
      String(nextPreview),
    );

    // Missing traceEvents falls back to the schedule task count.
    exportPerfettoMock.mockResolvedValue(
      perfettoOutcome({}, 'fallback.perfetto.json', 'offline'),
    );
    fireEvent.click(button);
    await waitFor(() => expect(downloadTextFileMock).toHaveBeenCalledTimes(2));
    const fallbackStatus = status.textContent?.replace(/\s+/g, ' ') ?? '';
    expect(fallbackStatus).toContain('fallback.perfetto.json saved');
    expect(fallbackStatus).toContain(`${deepseekResult.gantt.tasks.length} events`);
  });

  it('surfaces blocked-download and serialization errors without sticking in working state', async () => {
    exportPerfettoMock.mockResolvedValue(
      perfettoOutcome({ traceEvents: [1, 2] }, 'blocked.perfetto.json', 'offline'),
    );
    downloadTextFileMock.mockReturnValue(false);

    render(<PerfettoExport result={llamaResult} />);
    const panel = screen.getByTestId('perfetto-exporter');
    const button = within(panel).getByTestId('download-perfetto');
    const status = within(panel).getByTestId('perfetto-status');

    fireEvent.click(button);
    await waitFor(() =>
      expect(status).toHaveTextContent('The browser blocked the download.'),
    );
    expect(status).toHaveTextContent(
      'Open the JSON in a new tab and save it manually.',
    );
    expect(button).toBeEnabled();
    expect(button).toHaveTextContent('Download Perfetto JSON');
    expect(status.className).toContain('text-[#FF8FB3]');

    exportPerfettoMock.mockRejectedValueOnce(new Error('trace endpoint exploded'));
    fireEvent.click(button);
    await waitFor(() => expect(status).toHaveTextContent('trace endpoint exploded'));
    expect(button).toBeEnabled();
    expect(button).toHaveTextContent('Download Perfetto JSON');

    exportPerfettoMock.mockRejectedValueOnce('non-error rejection');
    fireEvent.click(button);
    await waitFor(() => expect(status).toHaveTextContent('Unable to build the Perfetto trace.'));
    expect(exportPerfettoMock).toHaveBeenCalledTimes(3);
  });
});

/* ------------------------------------------------------------------ */
/* Markdown scorecard preview and modal                                */
/* ------------------------------------------------------------------ */

function scorecardOutcome(
  data: string,
  source: 'offline' | 'live' = 'offline',
): ExportOutcome<string> {
  return {
    data,
    filename: 'shardcraft-llama-405b-nvl72-scorecard.md',
    mime: 'text/markdown',
    source,
  };
}

function scorecardFilename(result: SimulationResult): string {
  return `shardcraft-${result.presetId}-${result.topologyId}-scorecard.md`;
}

describe('Architecture & MFU scorecard card and modal', () => {
  it('renders the scorecard export card with metrics, excerpt, and open action', () => {
    const result: SimulationResult = {
      ...llamaResult,
      scorecard: '# Scorecard\n**Workload:** Demo Workload\nline three\nline four',
    };
    const onOpen = vi.fn();
    render(<ScorecardCard result={result} onOpen={onOpen} className="card-extra" />);

    const card = screen.getByTestId('scorecard-card');
    expect(card).toHaveAccessibleName('Architecture and MFU scorecard export');
    expect(card.className).toContain('card-extra');
    expect(within(card).getByText('Markdown Export')).toBeInTheDocument();
    expect(within(card).getByText('Architecture & MFU Scorecard')).toBeInTheDocument();
    expect(within(card).getByText('.md')).toBeInTheDocument();
    expect(within(card).getByText(/A complete Markdown briefing covering/)).toBeInTheDocument();

    expect(within(card).getByText('MFU').parentElement).toHaveTextContent(
      `${(result.summary.mfu * 100).toFixed(1)}%`,
    );
    expect(within(card).getByText('Lines').parentElement).toHaveTextContent('4');
    expect(within(card).getByText('Rounds').parentElement).toHaveTextContent(
      String(result.shardy.rounds.length),
    );
    expect(within(card).getByText('Scorecard excerpt').parentElement).toHaveTextContent(
      'Workload: Demo Workload',
    );
    expect(within(card).getByText('Scorecard excerpt').parentElement).not.toHaveTextContent('**');
    expect(within(card).getByText(/Rendered preview/)).toHaveTextContent(
      'Rendered preview · one-click clipboard copy · deterministic offline or live API source',
    );

    const button = within(card).getByRole('button', { name: 'Preview & Copy Scorecard' });
    expect(button).toHaveAttribute('data-testid', 'open-scorecard');
    fireEvent.click(button);
    expect(onOpen).toHaveBeenCalledTimes(1);
  });

  it('renders nothing while closed and loads, renders, copies, and downloads an offline scorecard', async () => {
    exportScorecardMock.mockResolvedValue(scorecardOutcome(llamaResult.scorecard, 'offline'));
    downloadTextFileMock.mockReturnValue(true);
    const writeText = vi.fn().mockResolvedValue(undefined);
    Object.defineProperty(navigator, 'clipboard', { configurable: true, value: { writeText } });
    const onClose = vi.fn();

    const { rerender } = render(
      <ScorecardModal result={llamaResult} open={false} onClose={onClose} />,
    );
    expect(screen.queryByTestId('scorecard-modal')).not.toBeInTheDocument();
    expect(exportScorecardMock).not.toHaveBeenCalled();

    rerender(<ScorecardModal result={llamaResult} open onClose={onClose} />);
    const dialog = screen.getByRole('dialog', { name: 'Architecture & MFU Scorecard' });
    expect(dialog).toHaveAttribute('aria-modal', 'true');
    expect(dialog).toHaveAttribute('data-testid', 'scorecard-modal');
    expect(dialog).toHaveAttribute('tabindex', '-1');
    expect(within(dialog).getByText('Architecture Export')).toBeInTheDocument();
    expect(dialog).toHaveTextContent(llamaResult.graph.name);
    expect(dialog).toHaveTextContent(llamaResult.summary.topology);
    expect(dialog).toHaveTextContent(`${(llamaResult.summary.mfu * 100).toFixed(1)}% MFU`);
    await waitFor(() => expect(exportScorecardMock).toHaveBeenCalledWith(llamaResult));
    expect(dialog).toHaveTextContent('offline deterministic scorecard');
    expect(dialog).toHaveTextContent(
      `${llamaResult.scorecard.split(/\r?\n/).length} lines`,
    );
    expect(dialog).toHaveTextContent(
      `${llamaResult.scorecard.length.toLocaleString()} chars`,
    );

    const tabs = within(dialog).getByRole('tablist', { name: 'Scorecard view' });
    const previewTab = within(tabs).getByRole('tab', { name: 'Preview' });
    const sourceTab = within(tabs).getByRole('tab', { name: 'Markdown' });
    expect(previewTab).toHaveAttribute('aria-selected', 'true');
    expect(sourceTab).toHaveAttribute('aria-selected', 'false');

    const previewPane = within(dialog).getByTestId('scorecard-preview');
    const rendered = within(previewPane).getByTestId('scorecard-rendered');
    expect(within(rendered).getByRole('heading', { level: 2, name: 'SHARDCRAFT Architecture & MFU Scorecard' })).toBeInTheDocument();
    expect(within(rendered).getByRole('heading', { level: 3, name: 'Executive Summary' })).toBeInTheDocument();
    expect(within(rendered).getAllByRole('table').length).toBeGreaterThan(0);
    expect(within(rendered).getAllByRole('columnheader').length).toBeGreaterThan(0);
    expect(within(rendered).getAllByRole('listitem').length).toBeGreaterThan(0);
    expect(rendered.querySelector('strong')).not.toBeNull();
    expect(within(rendered).getAllByText(`${llamaResult.presetId}`).length).toBeGreaterThan(0);
    expect(within(rendered).getByText(/Compute util/)).toBeInTheDocument();

    fireEvent.click(sourceTab);
    expect(sourceTab).toHaveAttribute('aria-selected', 'true');
    expect(previewTab).toHaveAttribute('aria-selected', 'false');
    expect(within(previewPane).queryByTestId('scorecard-rendered')).not.toBeInTheDocument();
    const pre = previewPane.querySelector('pre');
    expect(pre).not.toBeNull();
    expect(pre?.textContent).toBe(llamaResult.scorecard);

    fireEvent.click(within(dialog).getByTestId('copy-scorecard'));
    await waitFor(() => expect(writeText).toHaveBeenCalledWith(llamaResult.scorecard));
    const copyStatus = within(dialog).getByTestId('scorecard-copy-status');
    expect(copyStatus).toHaveAttribute('role', 'status');
    await waitFor(() =>
      expect(copyStatus).toHaveTextContent('Markdown scorecard copied to clipboard'),
    );
    expect(within(dialog).getByTestId('copy-scorecard')).toHaveTextContent('Copied!');

    fireEvent.click(within(dialog).getByTestId('download-scorecard'));
    expect(downloadTextFileMock).toHaveBeenCalledWith(
      scorecardFilename(llamaResult),
      llamaResult.scorecard,
      'text/markdown',
    );
    expect(within(dialog).getByTestId('download-scorecard')).toHaveTextContent('Saved .md');
    expect(within(dialog).getByText(scorecardFilename(llamaResult))).toBeInTheDocument();

    downloadTextFileMock.mockReturnValueOnce(false);
    fireEvent.click(within(dialog).getByTestId('download-scorecard'));
    expect(within(dialog).getByTestId('download-scorecard')).toHaveTextContent(/^\.md$/);
    expect(downloadTextFileMock).toHaveBeenCalledTimes(2);

    fireEvent.click(within(dialog).getByRole('button', { name: 'Close scorecard preview' }));
    expect(onClose).toHaveBeenCalledTimes(1);

    fireEvent.keyDown(document, { key: 'Escape' });
    expect(onClose).toHaveBeenCalledTimes(2);

    const overlay = dialog.parentElement as HTMLElement;
    fireEvent.mouseDown(dialog);
    expect(onClose).toHaveBeenCalledTimes(2);
    fireEvent.mouseDown(overlay, { target: overlay });
    expect(onClose).toHaveBeenCalledTimes(3);
  });

  it('prefers a live Markdown scorecard, renders inline Markdown and tables, and re-syncs on result change', async () => {
    const liveMarkdown = [
      '# Live Scorecard',
      '',
      '## Live Section',
      '',
      '- **Bold** with `inline_code` and _italic_',
      '',
      '| Name | Score |',
      '| --- | ---: |',
      '| alpha | 42 |',
      '| beta | 7 |',
      '',
      'A plain concluding paragraph.',
    ].join('\n');
    exportScorecardMock.mockResolvedValueOnce(scorecardOutcome(liveMarkdown, 'live'));
    downloadTextFileMock.mockReturnValue(true);
    const writeText = vi.fn().mockResolvedValue(undefined);
    Object.defineProperty(navigator, 'clipboard', { configurable: true, value: { writeText } });

    const { rerender } = render(
      <ScorecardModal result={llamaResult} open onClose={() => {}} />,
    );
    const dialog = screen.getByTestId('scorecard-modal');
    await waitFor(() => expect(dialog).toHaveTextContent('live API scorecard'));
    expect(dialog).toHaveTextContent(
      `${liveMarkdown.split(/\r?\n/).length} lines`,
    );
    expect(dialog).toHaveTextContent(`${liveMarkdown.length.toLocaleString()} chars`);

    const rendered = within(dialog).getByTestId('scorecard-rendered');
    expect(within(rendered).getByRole('heading', { level: 2, name: 'Live Scorecard' })).toBeInTheDocument();
    expect(within(rendered).getByRole('heading', { level: 3, name: 'Live Section' })).toBeInTheDocument();
    expect(rendered.querySelector('strong')).toHaveTextContent('Bold');
    expect(rendered.querySelector('code')).toHaveTextContent('inline_code');
    expect(rendered.querySelector('em')).toHaveTextContent('italic');
    expect(within(rendered).getByText('A plain concluding paragraph.')).toBeInTheDocument();

    const table = within(rendered).getByRole('table');
    const headers = within(table).getAllByRole('columnheader');
    expect(headers.map((header) => header.textContent)).toEqual(['Name', 'Score']);
    expect(headers[1].className).toContain('text-right');
    const bodyRows = within(table).getAllByRole('row').slice(1);
    expect(bodyRows).toHaveLength(2);
    expect(within(bodyRows[0]).getAllByRole('cell').map((cell) => cell.textContent)).toEqual([
      'alpha',
      '42',
    ]);
    expect(within(bodyRows[0]).getAllByRole('cell')[1].className).toContain('text-right');
    expect(within(bodyRows[1]).getAllByRole('cell').map((cell) => cell.textContent)).toEqual([
      'beta',
      '7',
    ]);

    fireEvent.click(within(dialog).getByTestId('copy-scorecard'));
    await waitFor(() => expect(writeText).toHaveBeenCalledWith(liveMarkdown));
    fireEvent.click(within(dialog).getByTestId('download-scorecard'));
    expect(downloadTextFileMock).toHaveBeenCalledWith(
      scorecardFilename(llamaResult),
      liveMarkdown,
      'text/markdown',
    );

    exportScorecardMock.mockResolvedValueOnce(
      scorecardOutcome('# DeepSeek Live\n\nUpdated body', 'live'),
    );
    rerender(<ScorecardModal result={deepseekResult} open onClose={() => {}} />);
    await waitFor(() =>
      expect(within(dialog).getByRole('heading', { level: 2, name: 'DeepSeek Live' })).toBeInTheDocument(),
    );
    expect(exportScorecardMock).toHaveBeenLastCalledWith(deepseekResult);
    expect(dialog).toHaveTextContent(deepseekResult.graph.name);
    expect(dialog).toHaveTextContent('live API scorecard');
    expect(within(dialog).getByText(scorecardFilename(deepseekResult))).toBeInTheDocument();
  });

  it('keeps the deterministic browser scorecard visible when the export request fails', async () => {
    exportScorecardMock.mockRejectedValue(new Error('scorecard endpoint offline'));
    render(<ScorecardModal result={llamaResult} open onClose={() => {}} />);
    const dialog = screen.getByTestId('scorecard-modal');
    await waitFor(() => expect(exportScorecardMock).toHaveBeenCalledWith(llamaResult));
    expect(dialog).toHaveTextContent('offline deterministic scorecard');
    const rendered = within(dialog).getByTestId('scorecard-rendered');
    expect(within(rendered).getByRole('heading', { level: 2, name: 'SHARDCRAFT Architecture & MFU Scorecard' })).toBeInTheDocument();
  });

  it('falls back to document.execCommand for copying and reports when clipboard access is blocked', async () => {
    exportScorecardMock.mockResolvedValue(scorecardOutcome(llamaResult.scorecard, 'offline'));
    Object.defineProperty(navigator, 'clipboard', { configurable: true, value: undefined });
    const execCommand = vi.fn(() => true);
    Object.defineProperty(document, 'execCommand', { configurable: true, value: execCommand });
    try {
      render(<ScorecardModal result={llamaResult} open onClose={() => {}} />);
      const dialog = screen.getByTestId('scorecard-modal');
      const copy = within(dialog).getByTestId('copy-scorecard');
      const status = within(dialog).getByTestId('scorecard-copy-status');

      fireEvent.click(copy);
      await waitFor(() => expect(execCommand).toHaveBeenCalledWith('copy'));
      await waitFor(() =>
        expect(status).toHaveTextContent('Markdown scorecard copied to clipboard'),
      );
      expect(copy).toHaveTextContent('Copied!');

      execCommand.mockReset();
      execCommand.mockReturnValue(false);
      fireEvent.click(copy);
      await waitFor(() =>
        expect(status).toHaveTextContent(
          'Clipboard access was blocked. Switch to Markdown view and copy manually.',
        ),
      );
      expect(copy).toHaveTextContent('Copy Markdown');
      expect(status.className).toContain('text-[#FF8FB3]');
    } finally {
      Reflect.deleteProperty(document, 'execCommand');
    }
  });

  it('locks body scroll, closes with Escape, restores focus, and dismisses on backdrop only', async () => {
    exportScorecardMock.mockResolvedValue(scorecardOutcome(llamaResult.scorecard, 'offline'));

    function ModalHarness() {
      const [open, setOpen] = useState(false);
      return (
        <>
          <button type="button" onClick={() => setOpen(true)}>
            Open scorecard
          </button>
          <ScorecardModal result={llamaResult} open={open} onClose={() => setOpen(false)} />
        </>
      );
    }

    render(<ModalHarness />);
    const opener = screen.getByRole('button', { name: 'Open scorecard' });
    opener.focus();
    fireEvent.click(opener);
    const dialog = screen.getByTestId('scorecard-modal');
    await waitFor(() => expect(dialog).toHaveFocus());
    expect(document.body.style.overflow).toBe('hidden');

    fireEvent.keyDown(document, { key: 'Escape' });
    await waitFor(() => expect(screen.queryByTestId('scorecard-modal')).not.toBeInTheDocument());
    await waitFor(() => expect(opener).toHaveFocus());
    expect(document.body.style.overflow).toBe('');

    fireEvent.click(opener);
    const reopened = screen.getByTestId('scorecard-modal');
    fireEvent.mouseDown(reopened);
    expect(screen.getByTestId('scorecard-modal')).toBeInTheDocument();
    fireEvent.mouseDown(reopened.parentElement as HTMLElement);
    await waitFor(() => expect(screen.queryByTestId('scorecard-modal')).not.toBeInTheDocument());
    await waitFor(() => expect(opener).toHaveFocus());
  });
});

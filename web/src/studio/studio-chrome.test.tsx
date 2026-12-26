import { describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { CommandBar } from './CommandBar';
import { StudioRail, RAIL_VIEW_ORDER } from './StudioRail';
import { KpiStrip } from './KpiStrip';
import { STUDIO_VIEW_LABELS, STUDIO_VIEW_ORDER } from './types';
import { useStudioEngine } from './useStudioEngine';
import { ALL_ALGORITHMS, ALGORITHM_META, PRESETS, TOPOLOGIES, simulateOffline } from '../offline';

function StudioChromeHarness({ onOpenScorecard }: { onOpenScorecard?: () => void }) {
  const engine = useStudioEngine();
  return (
    <>
      <StudioRail active={engine.view} onChange={engine.setView} />
      <CommandBar engine={engine} onOpenScorecard={onOpenScorecard} />
      <KpiStrip result={engine.result} />
      <output data-testid="probe-preset">{engine.presetId}</output>
      <output data-testid="probe-topology">{engine.topologyId}</output>
      <output data-testid="probe-algorithm">{engine.algorithm}</output>
      <output data-testid="probe-view">{engine.view}</output>
    </>
  );
}

function renderStudio(
  entry = '/studio?preset=llama-405b&topology=nvl72&algorithm=pat',
  onOpenScorecard?: () => void,
) {
  return render(
    <MemoryRouter initialEntries={[entry]}>
      <StudioChromeHarness onOpenScorecard={onOpenScorecard} />
    </MemoryRouter>,
  );
}

describe('Studio rail', () => {
  it('renders desktop and mobile navigation with active state and shortcut tooltips', () => {
    const onChange = vi.fn();
    render(<StudioRail active="gantt" onChange={onChange} />);

    const navs = screen.getAllByRole('navigation', { name: 'Studio views' });
    expect(navs).toHaveLength(2);
    expect(within(navs[0]).getAllByRole('button')).toHaveLength(6);
    expect(within(navs[1]).getAllByRole('button')).toHaveLength(5);

    expect(RAIL_VIEW_ORDER).toEqual(STUDIO_VIEW_ORDER);
    expect(screen.getAllByRole('tooltip')).toHaveLength(6);

    const ganttButtons = screen.getAllByRole('button', { name: /^Overlap Gantt/ });
    expect(ganttButtons).toHaveLength(2);
    expect(ganttButtons[0]).toHaveAttribute('aria-label', 'Overlap Gantt (2)');
    expect(ganttButtons[1]).toHaveAttribute('aria-label', 'Overlap Gantt');
    expect(ganttButtons[0]).toHaveAttribute('aria-pressed', 'true');
    expect(ganttButtons[1]).toHaveAttribute('aria-pressed', 'true');

    const meshButtons = screen.getAllByRole('button', { name: /^3D Cluster/ });
    expect(meshButtons[0]).toHaveAttribute('aria-pressed', 'false');

    for (const view of STUDIO_VIEW_ORDER) {
      expect(screen.getAllByText(STUDIO_VIEW_LABELS[view]).length).toBeGreaterThan(0);
    }

    fireEvent.click(screen.getByRole('button', { name: 'Shardy IR (3)' }));
    fireEvent.click(meshButtons[1]);
    expect(onChange).toHaveBeenNthCalledWith(1, 'shardy');
    expect(onChange).toHaveBeenNthCalledWith(2, 'mesh');
  });

  it('switches the live engine view and keeps the URL deep link in sync', () => {
    renderStudio();
    expect(screen.getByTestId('probe-view')).toHaveTextContent('mesh');

    fireEvent.click(screen.getByRole('button', { name: 'Chaos Lab (5)' }));
    expect(screen.getByTestId('probe-view')).toHaveTextContent('chaos');
    expect(screen.getAllByRole('button', { name: /^Chaos Lab/ })[0]).toHaveAttribute(
      'aria-pressed',
      'true',
    );
  });
});

describe('Studio command bar', () => {
  it('opens fuzzy search, filters presets, and applies a selection', () => {
    renderStudio();
    const search = screen.getByRole('combobox', { name: 'Search workload presets' });
    expect(search).toHaveAttribute('aria-expanded', 'false');
    expect(screen.queryByRole('listbox', { name: 'Preset search results' })).not.toBeInTheDocument();

    fireEvent.focus(search);
    expect(search).toHaveAttribute('aria-expanded', 'true');
    expect(within(screen.getByRole('listbox')).getAllByRole('option')).toHaveLength(6);

    fireEvent.change(search, { target: { value: 'deepseek' } });
    const options = within(screen.getByRole('listbox')).getAllByRole('option');
    expect(options).toHaveLength(1);
    expect(options[0]).toHaveTextContent('DeepSeek-V3 MoE');
    expect(options[0]).toHaveAttribute('aria-selected', 'false');
    expect(options[0]).toHaveTextContent('%');

    fireEvent.click(options[0]);
    expect(screen.getByTestId('probe-preset')).toHaveTextContent('deepseek-moe');
    expect(screen.getByTestId('probe-topology')).toHaveTextContent('nvl72');
    expect(screen.getByTestId('probe-algorithm')).toHaveTextContent('pairwise-alltoall');
    expect(search).toHaveValue('');
    expect(search).toHaveAttribute('aria-expanded', 'false');
    expect(screen.queryByRole('listbox')).not.toBeInTheDocument();
  });

  it('handles empty results, clears the query, and closes on Escape or outside click', () => {
    renderStudio();
    const search = screen.getByRole('combobox', { name: 'Search workload presets' });

    fireEvent.change(search, { target: { value: 'zzzz-no-such-preset' } });
    expect(screen.queryByRole('listbox')).toBeInTheDocument();
    expect(within(screen.getByRole('listbox')).queryAllByRole('option')).toHaveLength(0);
    expect(screen.getByText(/No preset matches/)).toHaveTextContent('zzzz-no-such-preset');

    fireEvent.click(screen.getByRole('button', { name: 'Clear preset search' }));
    expect(search).toHaveValue('');
    expect(screen.queryByRole('listbox')).not.toBeInTheDocument();

    fireEvent.focus(search);
    expect(screen.getByRole('listbox')).toBeInTheDocument();
    fireEvent.keyDown(document, { key: 'Escape' });
    expect(screen.queryByRole('listbox')).not.toBeInTheDocument();

    fireEvent.focus(search);
    expect(screen.getByRole('listbox')).toBeInTheDocument();
    fireEvent.mouseDown(document.body);
    expect(screen.queryByRole('listbox')).not.toBeInTheDocument();
  });

  it('exposes every catalog selector and updates preset, topology, and algorithm', () => {
    renderStudio();
    const presetSelect = screen.getByRole('combobox', { name: 'Workload preset' });
    const topologySelect = screen.getByRole('combobox', { name: 'Fabric topology' });
    const algorithmSelect = screen.getByRole('combobox', { name: 'Collective algorithm' });

    expect(within(presetSelect).getAllByRole('option')).toHaveLength(PRESETS.length);
    expect(within(topologySelect).getAllByRole('option')).toHaveLength(TOPOLOGIES.length);
    expect(within(algorithmSelect).getAllByRole('option')).toHaveLength(ALL_ALGORITHMS.length);
    expect(presetSelect).toHaveValue('llama-405b');
    expect(topologySelect).toHaveValue('nvl72');
    expect(algorithmSelect).toHaveValue('pat');

    for (const algo of ALL_ALGORITHMS) {
      expect(within(algorithmSelect).getByRole('option', { name: ALGORITHM_META[algo].label })).toBeInTheDocument();
    }

    fireEvent.change(presetSelect, { target: { value: 'deepseek-moe' } });
    expect(screen.getByTestId('probe-preset')).toHaveTextContent('deepseek-moe');
    expect(screen.getByTestId('probe-topology')).toHaveTextContent('nvl72');
    expect(screen.getByTestId('probe-algorithm')).toHaveTextContent('pairwise-alltoall');

    fireEvent.change(topologySelect, { target: { value: 'ironwood-256' } });
    expect(screen.getByTestId('probe-topology')).toHaveTextContent('ironwood-256');

    fireEvent.change(algorithmSelect, { target: { value: 'ring' } });
    expect(screen.getByTestId('probe-algorithm')).toHaveTextContent('ring');

    const deepseek = PRESETS.find((preset) => preset.id === 'deepseek-moe')!;
    expect(
      screen.getByText((_content, element) => element?.tagName === 'SPAN' && element.textContent === `Ironwood-256 · ${deepseek.mesh.devices} active`),
    ).toBeInTheDocument();
  });

  it('routes scorecard actions to the modal callback and falls back to the export view', () => {
    const onOpenScorecard = vi.fn();
    const { unmount } = renderStudio(undefined, onOpenScorecard);
    fireEvent.click(screen.getByTestId('command-scorecard'));
    expect(onOpenScorecard).toHaveBeenCalledTimes(1);
    expect(screen.getByTestId('probe-view')).toHaveTextContent('mesh');
    unmount();

    renderStudio();
    fireEvent.click(screen.getByTestId('command-scorecard'));
    expect(screen.getByTestId('probe-view')).toHaveTextContent('export');
  });

  it('downloads a Perfetto trace and switches to the export view', async () => {
    const createObjectURL = vi.fn(() => 'blob:shardcraft-trace');
    const revokeObjectURL = vi.fn();
    Object.defineProperty(URL, 'createObjectURL', {
      configurable: true,
      writable: true,
      value: createObjectURL,
    });
    Object.defineProperty(URL, 'revokeObjectURL', {
      configurable: true,
      writable: true,
      value: revokeObjectURL,
    });
    const clickSpy = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {});

    renderStudio();
    const button = screen.getByTestId('command-perfetto');
    fireEvent.click(button);

    expect(screen.getByTestId('probe-view')).toHaveTextContent('export');
    await waitFor(() => expect(clickSpy).toHaveBeenCalledTimes(1));
    expect(createObjectURL).toHaveBeenCalledTimes(1);
    expect(clickSpy.mock.instances[0]).toBeInstanceOf(HTMLAnchorElement);
    const anchor = clickSpy.mock.instances[0] as unknown as HTMLAnchorElement;
    expect(anchor.download).toBe('shardcraft-llama-405b-nvl72-pat.perfetto.json');
    expect(anchor.href).toBe('blob:shardcraft-trace');
    expect(document.querySelector('a[download]')).toBeNull();
    expect(button).toBeEnabled();
  });
});

describe('Cluster KPI strip', () => {
  it('renders four KPI cards derived from the deterministic offline result', () => {
    const result = simulateOffline('llama-405b', { topology: 'nvl72', algorithm: 'pat' });
    render(<KpiStrip result={result} />);

    const strip = screen.getByRole('region', { name: 'Cluster KPI strip' });
    const cards = within(strip).getAllByRole('article');
    expect(cards).toHaveLength(4);
    expect(cards.map((card) => card.dataset.kpi)).toEqual([
      'step-time',
      'exposed-comm',
      'aggregate-bw',
      'peak-hbm',
    ]);

    for (const label of ['Step Time', 'Exposed Comm', 'Aggregate BW', 'Peak HBM']) {
      expect(within(strip).getByText(label)).toBeInTheDocument();
    }

    const activeLinks = result.links.filter((link) => link.status !== 'down');
    const aggBandwidthGBs =
      activeLinks.reduce((acc, link) => acc + link.bandwidthGBs, 0) / 2;
    const exposedPct = (result.summary.exposedCommMs / result.summary.stepMs) * 100;
    const naiveExposedPct =
      (result.beforeAfter.naiveExposedCommMs / result.beforeAfter.naiveStepMs) * 100;
    const hbmPct = Math.min(
      120,
      (result.hbm.peakGB / Math.max(0.001, result.hbm.capacityGB)) * 100,
    );

    const stepCard = cards[0];
    expect(within(stepCard).getByText(result.summary.stepMs.toFixed(2))).toBeInTheDocument();
    expect(
      within(stepCard).getByText(
        `${(result.summary.peakTflops * result.summary.mfu / 1000).toFixed(1)} PF effective · ${result.summary.ranks} ranks`,
      ),
    ).toBeInTheDocument();

    const commCard = cards[1];
    expect(within(commCard).getByText(exposedPct.toFixed(1))).toBeInTheDocument();
    expect(
      within(commCard).getByText(
        `${result.summary.exposedCommMs.toFixed(2)} ms exposed · ${result.summary.overlapMs.toFixed(2)} ms overlapped`,
      ),
    ).toBeInTheDocument();
    expect(
      within(commCard).getByText(
        `${naiveExposedPct > 0 ? (exposedPct - naiveExposedPct).toFixed(1) : '0.0'} pts vs naive`,
      ),
    ).toBeInTheDocument();

    const bwCard = cards[2];
    expect(within(bwCard).getByText((aggBandwidthGBs / 1000).toFixed(2))).toBeInTheDocument();
    expect(within(bwCard).getByText('TB/s')).toBeInTheDocument();
    expect(
      within(bwCard).getByText(
        `${activeLinks.length} active links · ${result.graph.mesh.axes.map((a) => `${a.name}=${a.size}`).join(' × ')}`,
      ),
    ).toBeInTheDocument();
    expect(
      within(bwCard).getByText(`${(result.summary.mfu * 100).toFixed(1)}% MFU · ${result.activeAxes.length} axes`),
    ).toBeInTheDocument();

    const hbmCard = cards[3];
    expect(within(hbmCard).getByText(result.hbm.peakGB.toFixed(1))).toBeInTheDocument();
    expect(
      within(hbmCard).getByText(
        `${hbmPct.toFixed(0)}% of ${result.hbm.capacityGB.toFixed(0)} GB capacity per rank`,
      ),
    ).toBeInTheDocument();
    expect(within(hbmCard).getByText('Within safe headroom')).toBeInTheDocument();
    expect(screen.getAllByText(result.algorithm.replace(/-/g, ' '))).toHaveLength(4);

    expect(strip).toHaveTextContent(
      `Topology ${result.topologyId}, mesh ${result.summary.mesh}, ${result.summary.collectives} collectives, ${result.summary.ops} ops.`,
    );
  });

  it('surfaces the OOM warning when peak HBM exceeds capacity', () => {
    const base = simulateOffline('deepseek-moe', { topology: 'nvl72', algorithm: 'pat' });
    const oomResult = {
      ...base,
      hbm: {
        ...base.hbm,
        peakGB: base.hbm.capacityGB * 1.05,
        oom: true,
      },
    };
    render(<KpiStrip result={oomResult} />);

    const cards = screen.getAllByRole('article');
    const hbmCard = cards[3];
    expect(within(hbmCard).getByText('OOM threshold exceeded')).toBeInTheDocument();
    expect(within(hbmCard).queryByText('Within safe headroom')).not.toBeInTheDocument();
    expect(within(hbmCard).getByText(`${oomResult.hbm.peakGB.toFixed(1)}`)).toBeInTheDocument();
  });
});

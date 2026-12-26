import { describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { MemoryRouter, useLocation } from 'react-router-dom';
import { AxisRibbon } from './AxisRibbon';
import { useStudioEngine } from './useStudioEngine';
import { PRESETS, simulateOffline } from '../offline';

const defaultRoute = '/studio?preset=llama-405b&topology=nvl72&algorithm=pat';

function AxisEngineHarness() {
  const engine = useStudioEngine();
  const location = useLocation();
  const preset = PRESETS.find((p) => p.id === engine.presetId) ?? PRESETS[0];
  return (
    <>
      <AxisRibbon
        axes={preset.mesh.axes}
        disabledAxes={engine.disabledAxes}
        onToggle={engine.toggleAxis}
        onReset={engine.resetAxes}
        result={engine.result}
        repropagating={engine.repropagating}
      />
      <output data-testid="probe-disabled">{engine.disabledAxes.join(',')}</output>
      <output data-testid="probe-active">{engine.result.activeAxes.join(',')}</output>
      <output data-testid="probe-ranks">{engine.result.summary.ranks}</output>
      <output data-testid="probe-mfu">{engine.result.summary.mfu}</output>
      <output data-testid="probe-mesh">{engine.result.summary.mesh}</output>
      <output data-testid="probe-search">{location.search}</output>
    </>
  );
}

function renderAxisEngine(entry = defaultRoute) {
  return render(
    <MemoryRouter initialEntries={[entry]}>
      <AxisEngineHarness />
    </MemoryRouter>,
  );
}

describe('Interactive axis ribbon', () => {
  const result = simulateOffline('llama-405b', { topology: 'nvl72', algorithm: 'pat' });
  const preset = PRESETS.find((p) => p.id === 'llama-405b')!;

  it('renders a bracket pill per mesh axis with shape markers, colors, and tooltips', () => {
    render(
      <AxisRibbon
        axes={preset.mesh.axes}
        disabledAxes={[]}
        onToggle={() => {}}
        onReset={() => {}}
        result={result}
      />,
    );
    const ribbon = screen.getByRole('region', { name: 'Sharding axis ribbon' });
    expect(ribbon).toHaveAttribute('data-repropagating', 'false');
    expect(within(ribbon).getByText('Sharding Axes')).toBeInTheDocument();
    expect(within(ribbon).getByText(`3/3 sharded · ${result.summary.mesh}`)).toBeInTheDocument();

    const group = screen.getByRole('group', { name: 'Toggle sharding axes' });
    const buttons = within(group).getAllByRole('button');
    expect(buttons).toHaveLength(3);

    const expectations = [
      { name: 'data', size: 2, title: 'Disable [data] sharding (replicate across 2)', shape: 'square', color: '#FF2E74' },
      { name: 'tensor', size: 4, title: 'Disable [tensor] sharding (replicate across 4)', shape: 'circle', color: '#B4F558' },
      { name: 'pipeline', size: 2, title: 'Disable [pipeline] sharding (replicate across 2)', shape: 'triangle', color: '#38BDF8' },
    ];
    for (const [index, meta] of expectations.entries()) {
      const button = buttons[index];
      expect(button).toHaveAttribute('aria-pressed', 'true');
      expect(button).toHaveAttribute('title', meta.title);
      expect(button).toHaveTextContent(`[${meta.name}]`);
      expect(button).toHaveTextContent(`×${meta.size}`);
      expect(button.querySelector('[data-legend-shape]')).toHaveAttribute('data-legend-shape', meta.shape);
      expect(button.querySelector('span[style]')).toHaveStyle({ color: meta.color });
      expect(button.getAttribute('style')).toContain(meta.color);
    }

    expect(within(ribbon).queryByText(/replicated:/)).not.toBeInTheDocument();
    expect(within(ribbon).getByText(`${result.collectives.length} collectives · ${(result.summary.mfu * 100).toFixed(1)}% MFU`)).toBeInTheDocument();
    expect(within(ribbon).getByRole('button', { name: 'Reset' })).toBeDisabled();
  });

  it('reflects disabled axes, their replicated pill, and fires toggle and reset callbacks', () => {
    const onToggle = vi.fn();
    const onReset = vi.fn();
    render(
      <AxisRibbon
        axes={preset.mesh.axes}
        disabledAxes={['data', 'tensor']}
        onToggle={onToggle}
        onReset={onReset}
        result={result}
      />,
    );
    const ribbon = screen.getByRole('region', { name: 'Sharding axis ribbon' });
    expect(within(ribbon).getByText(`1/3 sharded · ${result.summary.mesh}`)).toBeInTheDocument();
    expect(within(ribbon).getByText('replicated: data, tensor')).toBeInTheDocument();

    const dataButton = within(ribbon).getByRole('button', { name: /\[data\]/ });
    expect(dataButton).toHaveAttribute('aria-pressed', 'false');
    expect(dataButton).toHaveAttribute('title', 'Enable [data] sharding (replicated across 2)');
    expect(dataButton.className).toContain('line-through');
    expect(dataButton.querySelector('[data-legend-shape]')).toHaveAttribute('data-legend-shape', 'square');
    expect(dataButton.querySelector('[data-legend-shape] circle, [data-legend-shape] rect')).toBeTruthy();

    const pipelineButton = within(ribbon).getByRole('button', { name: /\[pipeline\]/ });
    expect(pipelineButton).toHaveAttribute('aria-pressed', 'true');

    fireEvent.click(dataButton);
    expect(onToggle).toHaveBeenCalledWith('data');
    fireEvent.click(pipelineButton);
    expect(onToggle).toHaveBeenCalledWith('pipeline');

    const reset = within(ribbon).getByRole('button', { name: 'Reset' });
    expect(reset).toBeEnabled();
    fireEvent.click(reset);
    expect(onReset).toHaveBeenCalledTimes(1);
  });

  it('shows the live re-propagating status while a schedule refresh is in flight', () => {
    const { rerender } = render(
      <AxisRibbon
        axes={preset.mesh.axes}
        disabledAxes={[]}
        onToggle={() => {}}
        onReset={() => {}}
        result={result}
        repropagating
      />,
    );
    const ribbon = screen.getByRole('region', { name: 'Sharding axis ribbon' });
    expect(ribbon).toHaveAttribute('data-repropagating', 'true');
    expect(ribbon.className).toContain('rgba(180,245,88,0.35)');
    const status = within(ribbon).getByRole('status');
    expect(status).toHaveTextContent('re-propagating');
    expect(status).toHaveAttribute('aria-live', 'polite');

    rerender(
      <AxisRibbon
        axes={preset.mesh.axes}
        disabledAxes={[]}
        onToggle={() => {}}
        onReset={() => {}}
        result={result}
        repropagating={false}
      />,
    );
    expect(ribbon).toHaveAttribute('data-repropagating', 'false');
    expect(within(ribbon).queryByRole('status')).not.toBeInTheDocument();
  });

  it('re-propagates the offline simulation when an axis is toggled and resets cleanly', async () => {
    renderAxisEngine();
    const initialRanks = Number(screen.getByTestId('probe-ranks').textContent);
    expect(initialRanks).toBe(16);
    expect(screen.getByTestId('probe-mesh')).toHaveTextContent('data=2 x tensor=4 x pipeline=2');
    expect(screen.getByTestId('probe-active')).toHaveTextContent('data,tensor,pipeline');
    expect(screen.getByTestId('probe-disabled')).toHaveTextContent('');
    expect(screen.getByRole('region', { name: 'Sharding axis ribbon' })).toHaveAttribute(
      'data-repropagating',
      'true',
    );

    fireEvent.click(screen.getByRole('button', { name: /\[data\]/ }));
    expect(screen.getByTestId('probe-disabled')).toHaveTextContent('data');
    expect(screen.getByTestId('probe-active')).toHaveTextContent('tensor,pipeline');
    expect(Number(screen.getByTestId('probe-ranks').textContent)).toBe(8);
    expect(screen.getByText('replicated: data')).toBeInTheDocument();
    expect(screen.getByTestId('probe-search').textContent).toContain('axis=data');
    expect(screen.getByTestId('probe-mesh')).toHaveTextContent('data=1 x tensor=4 x pipeline=2');
    expect(screen.getByTestId('probe-mfu')).toHaveTextContent('0.682');
    expect(screen.getByRole('region', { name: 'Sharding axis ribbon' })).toHaveAttribute(
      'data-repropagating',
      'true',
    );

    await waitFor(
      () =>
        expect(screen.getByRole('region', { name: 'Sharding axis ribbon' })).toHaveAttribute(
          'data-repropagating',
          'false',
        ),
      { timeout: 2000 },
    );

    fireEvent.click(screen.getByRole('button', { name: /\[tensor\]/ }));
    expect(screen.getByTestId('probe-disabled')).toHaveTextContent('data,tensor');
    expect(screen.getByTestId('probe-active')).toHaveTextContent('pipeline');
    expect(Number(screen.getByTestId('probe-ranks').textContent)).toBe(2);
    expect(screen.getAllByText('replicated: data, tensor').length).toBeGreaterThan(0);

    fireEvent.click(screen.getByRole('button', { name: 'Reset' }));
    expect(screen.getByTestId('probe-disabled')).toHaveTextContent('');
    expect(screen.getByTestId('probe-active')).toHaveTextContent('data,tensor,pipeline');
    expect(Number(screen.getByTestId('probe-ranks').textContent)).toBe(16);
    expect(screen.getByTestId('probe-mesh')).toHaveTextContent('data=2 x tensor=4 x pipeline=2');
    expect(screen.getByTestId('probe-mfu')).toHaveTextContent('0.682');
    expect(screen.getByTestId('probe-search').textContent).not.toContain('axis=');
    expect(screen.getByRole('button', { name: 'Reset' })).toBeDisabled();
  });

  it('hydrates disabled axes from the deep link and clamps unknown axes safely', () => {
    renderAxisEngine(`${defaultRoute}&axis=tensor`);
    expect(screen.getByTestId('probe-disabled')).toHaveTextContent('tensor');
    expect(screen.getByTestId('probe-active')).toHaveTextContent('data,pipeline');
    expect(Number(screen.getByTestId('probe-ranks').textContent)).toBe(4);
    expect(screen.getByRole('button', { name: /\[tensor\]/ })).toHaveAttribute('aria-pressed', 'false');
  });
});

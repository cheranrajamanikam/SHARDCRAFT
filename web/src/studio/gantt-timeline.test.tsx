import { describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen, within } from '@testing-library/react';
import { GanttTimeline } from './GanttTimeline';
import { simulateOffline } from '../offline';
import type { SimulationResult } from '../types';

const result = simulateOffline('llama-405b', { topology: 'nvl72', algorithm: 'pat' });
const stepMs = Math.max(0.001, result.gantt.stepMs || result.summary.stepMs);
const LABEL_W = 46;
const PLOT_W = 800 - LABEL_W - 14;

function pointerEvent(type: string, clientX: number, clientY = 100, pointerId = 1): MouseEvent {
  const event = new MouseEvent(type, { bubbles: true, cancelable: true, clientX, clientY });
  Object.defineProperty(event, 'pointerId', { value: pointerId });
  return event;
}

function mockCanvasGeometry() {
  vi.spyOn(HTMLCanvasElement.prototype, 'getBoundingClientRect').mockReturnValue({
    left: 0,
    top: 0,
    right: 800,
    bottom: 236,
    width: 800,
    height: 236,
    x: 0,
    y: 0,
    toJSON: () => ({}),
  } as DOMRect);
  const capture = vi.fn();
  const release = vi.fn();
  Object.defineProperty(HTMLCanvasElement.prototype, 'setPointerCapture', {
    configurable: true,
    writable: true,
    value: capture,
  });
  Object.defineProperty(HTMLCanvasElement.prototype, 'releasePointerCapture', {
    configurable: true,
    writable: true,
    value: release,
  });
  return { capture, release };
}

describe('Gantt overlap timeline', () => {
  it('renders the timeline chrome, canvas, legend, and playback transport', () => {
    mockCanvasGeometry();
    const onTogglePlay = vi.fn();
    const onScrub = vi.fn();
    const onSpeedChange = vi.fn();
    const { rerender } = render(
      <GanttTimeline
        result={result}
        playbackTimeMs={0}
        playing={false}
        speed={1}
        onScrub={onScrub}
        onTogglePlay={onTogglePlay}
        onSpeedChange={onSpeedChange}
      />,
    );

    const timeline = screen.getByTestId('gantt-timeline');
    expect(timeline).toHaveAccessibleName('Multi-rank overlap Gantt timeline');
    expect(within(timeline).getByText('Overlap Timeline')).toBeInTheDocument();
    expect(
      within(timeline).getByText(`Compute vs Collective Gantt · ${result.gantt.ranks.length} ranks`),
    ).toBeInTheDocument();
    expect(
      within(timeline).getByText(
        `${result.gantt.exposedWindows.length} gaps · ${result.gantt.bubbles.length} bubbles`,
      ),
    ).toBeInTheDocument();
    expect(within(timeline).getByText('1.0× · 0.0–' + stepMs.toFixed(1) + ' ms')).toBeInTheDocument();

    const canvas = screen.getByTestId('gantt-canvas');
    expect(canvas).toHaveAccessibleName(
      `Gantt timeline across ${result.gantt.ranks.length} ranks spanning ${stepMs.toFixed(2)} milliseconds`,
    );
    expect(canvas).toHaveAttribute('role', 'img');

    const zoomOut = within(timeline).getByRole('button', { name: 'Zoom out Gantt' });
    const zoomIn = within(timeline).getByRole('button', { name: 'Zoom in Gantt' });
    const fit = within(timeline).getByRole('button', { name: 'Fit Gantt to step' });
    expect(zoomOut).toBeDisabled();
    expect(zoomIn).toBeEnabled();
    expect(fit).toBeEnabled();

    const play = within(timeline).getByRole('button', { name: 'Play packet playback' });
    expect(play).toHaveAttribute('aria-pressed', 'false');
    fireEvent.click(play);
    expect(onTogglePlay).toHaveBeenCalledTimes(1);

    const speedGroup = within(timeline).getByRole('group', { name: 'Playback speed' });
    const speedButtons = within(speedGroup).getAllByRole('button');
    expect(speedButtons.map((button) => button.textContent)).toEqual(['0.5x', '1x', '2x', '4x']);
    expect(speedButtons[1]).toHaveAttribute('aria-pressed', 'true');
    fireEvent.click(speedButtons[2]);
    expect(onSpeedChange).toHaveBeenCalledWith(2);

    const scrubber = within(timeline).getByTestId('gantt-scrubber');
    expect(scrubber).toHaveAttribute(
      'aria-label',
      'Gantt playhead scrubber synchronized with 3D packets',
    );
    expect(scrubber).toHaveAttribute('aria-valuetext', `0.00 of ${stepMs.toFixed(2)} milliseconds`);
    fireEvent.change(scrubber, { target: { value: String(stepMs / 2) } });
    expect(onScrub).toHaveBeenCalledWith(stepMs / 2);

    for (const label of ['Compute', 'Collective', 'Exposed comm', 'Bubble / stall']) {
      expect(within(timeline).getByText(label)).toBeInTheDocument();
    }
    expect(within(timeline).getByText(/playhead synced to \d+ packet paths/)).toBeInTheDocument();
    expect(within(timeline).getByText('wheel zoom · drag pan · click scrub')).toBeInTheDocument();

    rerender(
      <GanttTimeline
        result={result}
        playbackTimeMs={stepMs * 0.25}
        playing
        speed={2}
        onScrub={onScrub}
        onTogglePlay={onTogglePlay}
        onSpeedChange={onSpeedChange}
      />,
    );
    expect(
      within(timeline).getByRole('button', { name: 'Pause packet playback' }),
    ).toHaveAttribute('aria-pressed', 'true');
    expect(within(timeline).getByText((stepMs * 0.25).toFixed(2))).toBeInTheDocument();
    expect(within(timeline).getByRole('button', { name: '2x' })).toHaveAttribute(
      'aria-pressed',
      'true',
    );
    expect(within(timeline).getByTestId('gantt-scrubber')).toHaveAttribute(
      'aria-valuetext',
      `${(stepMs * 0.25).toFixed(2)} of ${stepMs.toFixed(2)} milliseconds`,
    );
  });

  it('zooms in and out with buttons, clamps to the max zoom, and fits back to the step', () => {
    mockCanvasGeometry();
    render(<GanttTimeline result={result} />);
    const timeline = screen.getByTestId('gantt-timeline');
    const zoomIn = screen.getByRole('button', { name: 'Zoom in Gantt' });
    const zoomOut = screen.getByRole('button', { name: 'Zoom out Gantt' });

    fireEvent.click(zoomIn);
    expect(screen.getByText(/^1\.4× · /)).toBeInTheDocument();
    expect(screen.getByText('4%')).toBeInTheDocument();
    expect(zoomOut).toBeEnabled();

    fireEvent.click(zoomOut);
    expect(screen.getByText(/^1\.0× · 0\.0–/)).toBeInTheDocument();
    expect(screen.getByText('0%')).toBeInTheDocument();
    expect(zoomOut).toBeDisabled();

    for (let i = 0; i < 8; i++) fireEvent.click(zoomIn);
    expect(screen.getByText(/^12\.0× · /)).toBeInTheDocument();
    expect(screen.getByText('100%')).toBeInTheDocument();
    expect(zoomIn).toBeDisabled();
    expect(within(timeline).getByText(/^12\.0× · /).textContent).toMatch(/ms$/);

    fireEvent.click(screen.getByRole('button', { name: 'Fit Gantt to step' }));
    expect(screen.getByText(/^1\.0× · 0\.0–/)).toBeInTheDocument();
    expect(screen.getByText('0%')).toBeInTheDocument();
    expect(zoomIn).toBeEnabled();
    expect(zoomOut).toBeDisabled();
  });

  it('supports click-to-scrub, hover readout, label-area exclusion, and drag-to-pan zoom', () => {
    const { release } = mockCanvasGeometry();
    const onScrub = vi.fn();
    render(<GanttTimeline result={result} onScrub={onScrub} />);
    const canvas = screen.getByTestId('gantt-canvas');

    fireEvent(canvas, pointerEvent('pointerdown', 12));
    fireEvent(canvas, pointerEvent('pointerup', 12));
    expect(onScrub).not.toHaveBeenCalled();

    const midX = LABEL_W + PLOT_W / 2;
    fireEvent(canvas, pointerEvent('pointermove', midX));
    expect(screen.getByText(`cursor ${(stepMs / 2).toFixed(2)} ms`)).toBeInTheDocument();
    fireEvent.pointerLeave(canvas);
    expect(screen.getByText('wheel zoom · drag pan · click scrub')).toBeInTheDocument();

    fireEvent(canvas, pointerEvent('pointerdown', midX, 100, 2));
    fireEvent(canvas, pointerEvent('pointerup', midX, 100, 2));
    expect(onScrub).toHaveBeenCalledTimes(1);
    expect(onScrub.mock.calls[0][0]).toBeCloseTo(stepMs / 2, 5);
    expect(release).toHaveBeenCalled();

    // At 1x, drags do not pan.
    fireEvent(canvas, pointerEvent('pointerdown', 400, 100, 3));
    fireEvent(canvas, pointerEvent('pointermove', 250, 100, 3));
    fireEvent(canvas, pointerEvent('pointerup', 250, 100, 3));
    expect(onScrub).toHaveBeenCalledTimes(1);
    expect(screen.getByText(/^1\.0× · 0\.0–/)).toBeInTheDocument();

    // Zoom in via wheel, then drag to pan the zoomed viewport.
    fireEvent.wheel(canvas, { deltaY: -100, clientX: midX });
    expect(screen.getByText(/^1\.2× · /)).toBeInTheDocument();
    const beforeDrag = screen.getByText(/^1\.2× · /).textContent;
    fireEvent(canvas, pointerEvent('pointerdown', 420, 100, 4));
    fireEvent(canvas, pointerEvent('pointermove', 300, 100, 4));
    fireEvent(canvas, pointerEvent('pointerup', 300, 100, 4));
    expect(onScrub).toHaveBeenCalledTimes(1);
    const viewReadout = screen.getByText(/^1\.2× · /).textContent ?? '';
    expect(viewReadout).not.toBe(beforeDrag);
    expect(viewReadout).not.toContain('0.0–');
  });

  it('paints lanes, ticks, exposed windows, bubbles, and the playhead through a 2D context', () => {
    mockCanvasGeometry();
    const gradient = { addColorStop: vi.fn() };
    const ctx = {
      setTransform: vi.fn(),
      clearRect: vi.fn(),
      fillRect: vi.fn(),
      strokeRect: vi.fn(),
      beginPath: vi.fn(),
      moveTo: vi.fn(),
      lineTo: vi.fn(),
      closePath: vi.fn(),
      stroke: vi.fn(),
      fill: vi.fn(),
      fillText: vi.fn(),
      save: vi.fn(),
      restore: vi.fn(),
      rect: vi.fn(),
      clip: vi.fn(),
      setLineDash: vi.fn(),
      roundRect: vi.fn(),
      ellipse: vi.fn(),
      measureText: vi.fn(() => ({ width: 42 })),
      createLinearGradient: vi.fn(() => gradient),
    };
    const getContextSpy = vi
      .spyOn(HTMLCanvasElement.prototype, 'getContext')
      .mockReturnValue(ctx as unknown as CanvasRenderingContext2D);

    render(<GanttTimeline result={result} playbackTimeMs={stepMs / 2} />);
    expect(getContextSpy).toHaveBeenCalledWith('2d');
    expect(ctx.clearRect).toHaveBeenCalled();
    expect(ctx.strokeRect).toHaveBeenCalled();
    expect(ctx.setTransform).toHaveBeenCalled();
    expect(ctx.clip).toHaveBeenCalled();
    expect(ctx.roundRect).toHaveBeenCalled();

    const texts = ctx.fillText.mock.calls.map((call) => String(call[0]));
    expect(texts).toContain('R0');
    expect(texts.some((text) => /^\d+(\.\d+)?ms$/.test(text))).toBe(true);
    if (result.gantt.exposedWindows.length > 0) {
      expect(ctx.createLinearGradient).toHaveBeenCalled();
    }
    expect(ctx.save.mock.calls.length).toBeGreaterThanOrEqual(result.gantt.bubbles.length);
    expect(ctx.restore.mock.calls.length).toBeGreaterThanOrEqual(result.gantt.bubbles.length);
    // The playhead triangle sits at the middle of the plot.
    const playheadX = LABEL_W + PLOT_W / 2;
    const playheadLine = ctx.moveTo.mock.calls.find(
      (call) => Math.abs(Number(call[0]) - playheadX) < 0.01 && Number(call[1]) === 22,
    );
    expect(playheadLine).toBeTruthy();
  });

  it('renders the failure-safe empty state with a single synthetic rank', () => {
    const empty: SimulationResult = {
      ...result,
      summary: { ...result.summary, ranks: 0, stepMs: 0 },
      gantt: {
        ranks: [],
        tasks: [],
        stepMs: 0,
        bubbles: [],
        exposedWindows: [],
      },
    };
    mockCanvasGeometry();
    render(<GanttTimeline result={empty} />);
    expect(screen.getByText('Compute vs Collective Gantt · 1 ranks')).toBeInTheDocument();
    expect(screen.getByText('0 gaps · 0 bubbles')).toBeInTheDocument();
    expect(screen.getByTestId('gantt-canvas')).toHaveAccessibleName(
      'Gantt timeline across 1 ranks spanning 0.00 milliseconds',
    );
  });
});

import { describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { ClusterViewport } from './ClusterViewport';
import { FallbackCanvas } from './three/FallbackCanvas';
import {
  CAMERA_PRESETS,
  MAX_DPR,
  SceneManager,
  isWebGLSupported,
} from './three/SceneManager';
import { getTopology, simulateOffline, topologyDevicePositions } from '../offline';

const result = simulateOffline('llama-405b', { topology: 'nvl72', algorithm: 'pat' });
const topology = getTopology('nvl72');

type GetContext = typeof HTMLCanvasElement.prototype.getContext;

function spyGetContext(implementation: (contextId: string) => unknown) {
  return vi
    .spyOn(HTMLCanvasElement.prototype, 'getContext')
    .mockImplementation(
      ((contextId: string) => implementation(contextId)) as unknown as GetContext,
    );
}

describe('WebGL capability detection', () => {
  it('prefers webgl2, falls back to webgl, and treats null contexts or thrown probes as unsupported', () => {
    const probe = spyGetContext(() => null);
    expect(isWebGLSupported()).toBe(false);
    expect(probe).toHaveBeenCalledWith('webgl2');
    expect(probe).toHaveBeenCalledWith('webgl');

    probe.mockReset();
    probe.mockImplementation(
      ((contextId: string) => (contextId === 'webgl' ? {} : null)) as unknown as GetContext,
    );
    expect(isWebGLSupported()).toBe(true);
    expect(probe).toHaveBeenNthCalledWith(1, 'webgl2');
    expect(probe).toHaveBeenNthCalledWith(2, 'webgl');

    probe.mockReset();
    probe.mockImplementation(
      ((contextId: string) => (contextId === 'webgl2' ? {} : null)) as unknown as GetContext,
    );
    expect(isWebGLSupported()).toBe(true);
    expect(probe).toHaveBeenCalledTimes(1);
    expect(probe).toHaveBeenCalledWith('webgl2');

    probe.mockReset();
    probe.mockImplementation((() => {
      throw new Error('GPU process unavailable');
    }) as unknown as GetContext);
    expect(isWebGLSupported()).toBe(false);
  });

  it('exposes capped DPR and deterministic camera preset coordinates', () => {
    expect(MAX_DPR).toBe(2);
    expect(Object.keys(CAMERA_PRESETS)).toEqual(['isometric', 'top', 'rack']);
    expect(CAMERA_PRESETS.isometric.position).toHaveLength(3);
    expect(CAMERA_PRESETS.top.position[1]).toBeGreaterThan(CAMERA_PRESETS.isometric.position[1]);
    expect(CAMERA_PRESETS.rack.target[1]).toBeGreaterThan(0);
  });
});

describe('SceneManager and ClusterViewport without a GPU', () => {
  it('fails WebGLRenderer construction cleanly without leaking a canvas', () => {
    const consoleError = vi.spyOn(console, 'error').mockImplementation(() => {});
    spyGetContext(() => null);
    const host = document.createElement('div');
    document.body.appendChild(host);

    expect(() => new SceneManager(host)).toThrow(/WebGL context/i);
    expect(host.querySelector('canvas')).toBeNull();
    host.remove();
    expect(consoleError).toHaveBeenCalled();
  });

  it('activates the 2D fallback canvas, keeps camera controls live, and inspects chips and links', async () => {
    const probe = spyGetContext(() => null);
    const onCameraPreset = vi.fn();
    const onSelectChip = vi.fn();

    const { rerender } = render(
      <ClusterViewport
        result={result}
        topologyLabel="Llama-405B Fabric"
        selectedChip={0}
        onSelectChip={onSelectChip}
        cameraPreset="isometric"
        onCameraPreset={onCameraPreset}
      />,
    );
    const region = screen.getByRole('region', { name: '3D cluster fabric viewport' });
    expect(within(region).getByTestId('scene-host')).toBeInTheDocument();
    expect(
      within(region).getByRole('group', { name: 'Camera focus presets' }),
    ).toBeInTheDocument();
    expect(within(region).getByText('3D Cluster Fabric')).toBeInTheDocument();
    expect(within(region).getByText('Llama-405B Fabric')).toBeInTheDocument();

    await waitFor(() =>
      expect(within(region).getByTestId('fallback-canvas')).toBeInTheDocument(),
    );
    expect(probe).toHaveBeenCalledWith('webgl2');
    expect(probe).toHaveBeenCalledWith('webgl');
    const fallback = within(region).getByTestId('fallback-canvas');
    expect(fallback).toHaveAccessibleName(`2D fallback view of ${topology.name}`);
    expect(fallback).toHaveAttribute('role', 'img');
    expect(within(region).queryByText('2D Canvas fallback active')).not.toBeInTheDocument();
    expect(region).not.toHaveTextContent('WebGLRenderer');

    fireEvent.click(fallback, { clientX: 50, clientY: 50 });
    expect(onSelectChip).toHaveBeenCalledWith(null);

    const cameraGroup = within(region).getByRole('group', { name: 'Camera focus presets' });
    const cameraButtons = within(cameraGroup).getAllByRole('button');
    expect(cameraButtons.map((button) => button.getAttribute('aria-label'))).toEqual([
      'Isometric view',
      'Top-down Torus view',
      'Rack front view',
      'Reset camera',
      'Auto-orbit',
    ]);
    const isometric = within(cameraGroup).getByRole('button', { name: 'Isometric view' });
    const rack = within(cameraGroup).getByRole('button', { name: 'Rack front view' });
    const reset = within(cameraGroup).getByRole('button', { name: 'Reset camera' });
    const orbit = within(cameraGroup).getByRole('button', { name: 'Auto-orbit' });
    expect(isometric).toHaveAttribute('aria-pressed', 'true');
    expect(orbit).toHaveAttribute('aria-pressed', 'false');

    fireEvent.click(rack);
    expect(onCameraPreset).toHaveBeenLastCalledWith('rack');
    fireEvent.click(orbit);
    expect(onCameraPreset).toHaveBeenLastCalledWith('orbit');
    expect(orbit).toHaveAttribute('aria-pressed', 'true');
    expect(isometric).toHaveAttribute('aria-pressed', 'false');
    fireEvent.click(orbit);
    expect(onCameraPreset).toHaveBeenLastCalledWith('orbit');
    expect(orbit).toHaveAttribute('aria-pressed', 'false');
    fireEvent.click(reset);
    expect(onCameraPreset).toHaveBeenLastCalledWith('reset');

    // Chip inspector reflects selected chip 0 without any WebGL scene.
    const incident = result.links.filter(
      (link) => link.srcIndex === 0 || link.dstIndex === 0,
    );
    const maxUtil = incident.reduce((max, link) => Math.max(max, link.utilization), 0);
    const maxCongestion = incident.reduce((max, link) => Math.max(max, link.congestion), 0);
    expect(within(region).getByText('Chip Inspector')).toBeInTheDocument();
    expect(region).toHaveTextContent('Chip #0');
    expect(region).toHaveTextContent(
      `device 0 of ${topology.chips} on ${topology.shortName}`,
    );
    const linksTerm = within(region).getByText('LINKS');
    expect(linksTerm.parentElement).toHaveTextContent(String(incident.length));
    expect(within(region).getByText('MAX UTIL').parentElement).toHaveTextContent(
      `${(maxUtil * 100).toFixed(0)}%`,
    );
    expect(within(region).getByText('CONGEST').parentElement).toHaveTextContent(
      `${(maxCongestion * 100).toFixed(0)}%`,
    );

    // Link inspector reflects a selected fabric link.
    const selectedLink = result.links[0];
    rerender(
      <ClusterViewport
        result={result}
        selectedChip={null}
        selectedLinkId={selectedLink.id}
        onSelectChip={onSelectChip}
        cameraPreset="isometric"
        onCameraPreset={onCameraPreset}
      />,
    );
    expect(within(region).getByText('Link Inspector')).toBeInTheDocument();
    expect(region).toHaveTextContent(selectedLink.src);
    expect(region).toHaveTextContent(selectedLink.dst);
    expect(region).toHaveTextContent(selectedLink.id);
    expect(region).toHaveTextContent(selectedLink.status);
    expect(region).toHaveTextContent(`${selectedLink.bandwidthGBs.toFixed(0)} GB/s`);
    expect(region).toHaveTextContent(`${selectedLink.latencyNs.toFixed(0)} ns`);
    expect(region).toHaveTextContent(`${(selectedLink.utilization * 100).toFixed(0)}%`);
    expect(region).toHaveTextContent(`${(selectedLink.congestion * 100).toFixed(0)}%`);

    // Empty selection returns to the idle inspector hint.
    rerender(
      <ClusterViewport
        result={result}
        selectedChip={null}
        selectedLinkId={null}
        onSelectChip={onSelectChip}
        cameraPreset="isometric"
        onCameraPreset={onCameraPreset}
      />,
    );
    expect(within(region).getByText(/Hover or click a chip/)).toBeInTheDocument();
    expect(within(region).queryByText('Chip Inspector')).not.toBeInTheDocument();
    expect(within(region).queryByText('Link Inspector')).not.toBeInTheDocument();
  });

  it('renders the generic fallback placeholder when no result or topology is supplied', async () => {
    spyGetContext(() => null);
    render(<ClusterViewport />);
    const region = screen.getByRole('region', { name: '3D cluster fabric viewport' });
    expect(within(region).getByText('Fabric viewport')).toBeInTheDocument();

    await waitFor(() =>
      expect(within(region).getByText('2D Canvas fallback active')).toBeInTheDocument(),
    );
    expect(
      within(region).getByText('The fallback renderer takes over without interrupting the cockpit.'),
    ).toBeInTheDocument();
    expect(within(region).queryByTestId('fallback-canvas')).not.toBeInTheDocument();
    expect(within(region).queryByText('Chip Inspector')).not.toBeInTheDocument();

    const orbit = within(region).getByRole('button', { name: 'Auto-orbit' });
    fireEvent.click(orbit);
    expect(orbit).toHaveAttribute('aria-pressed', 'true');
    expect(within(region).getByRole('button', { name: 'Isometric view' })).toHaveAttribute(
      'aria-pressed',
      'false',
    );
  });

  it('catches a SceneManager construction failure even when capability probes report WebGL', async () => {
    const consoleError = vi.spyOn(console, 'error').mockImplementation(() => {});
    spyGetContext((contextId) => (contextId === 'webgl2' ? {} : null));

    render(<ClusterViewport result={result} />);
    await waitFor(() =>
      expect(screen.getByTestId('fallback-canvas')).toBeInTheDocument(),
    );
    expect(screen.queryByText(/WebGLRenderer/)).not.toBeInTheDocument();
    expect(screen.queryByTestId('scene-host')?.querySelector('canvas')).toBeNull();
    consoleError.mockRestore();
  });
});

describe('FallbackCanvas direct rendering', () => {
  it('handles a missing 2D context without throwing and renders accessible chrome', () => {
    spyGetContext(() => null);
    render(
      <FallbackCanvas
        topology={topology}
        links={result.links}
        activeRanks={result.summary.ranks}
      />,
    );
    const canvas = screen.getByTestId('fallback-canvas') as HTMLCanvasElement;
    expect(canvas).toHaveAccessibleName(`2D fallback view of ${topology.name}`);
    expect(canvas).toHaveAttribute('role', 'img');
    expect(canvas.width).toBe(300);
    expect(canvas.height).toBe(150);
    expect(() => fireEvent.click(canvas, { clientX: 10, clientY: 10 })).not.toThrow();
  });

  it('paints the isometric topology with a 2D context, resolves chip clicks, and cancels animation on unmount', () => {
    const gradient = { addColorStop: vi.fn() };
    const ctx = {
      setTransform: vi.fn(),
      clearRect: vi.fn(),
      createRadialGradient: vi.fn(() => gradient),
      fillRect: vi.fn(),
      beginPath: vi.fn(),
      moveTo: vi.fn(),
      lineTo: vi.fn(),
      stroke: vi.fn(),
      setLineDash: vi.fn(),
      arc: vi.fn(),
      fill: vi.fn(),
      roundRect: vi.fn(),
      fillText: vi.fn(),
      fillStyle: '',
      strokeStyle: '',
      lineWidth: 1,
      font: '',
      textAlign: 'left',
      globalAlpha: 1,
    };
    const probe = spyGetContext((contextId) => (contextId === '2d' ? ctx : null));
    const rect = {
      left: 0,
      top: 0,
      width: 640,
      height: 430,
      right: 640,
      bottom: 430,
      x: 0,
      y: 0,
      toJSON: () => ({}),
    } as DOMRect;
    vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockReturnValue(rect);
    const raf = vi.spyOn(window, 'requestAnimationFrame').mockReturnValue(101);
    const cancelRaf = vi
      .spyOn(window, 'cancelAnimationFrame')
      .mockImplementation(() => {});
    const onSelectChip = vi.fn();

    const { unmount } = render(
      <FallbackCanvas
        topology={topology}
        links={result.links}
        activeRanks={result.summary.ranks}
        timeMs={0}
        selectedChip={0}
        onSelectChip={onSelectChip}
      />,
    );
    const canvas = screen.getByTestId('fallback-canvas') as HTMLCanvasElement;
    expect(probe).toHaveBeenCalledWith('2d');
    expect(canvas.width).toBe(640);
    expect(canvas.height).toBe(430);
    expect(ctx.setTransform).toHaveBeenCalledWith(1, 0, 0, 1, 0, 0);
    expect(ctx.clearRect).toHaveBeenCalledWith(0, 0, 640, 430);

    const chipCount = topologyDevicePositions(topology).length;
    expect(chipCount).toBeGreaterThan(0);
    expect(ctx.roundRect).toHaveBeenCalledTimes(chipCount);
    expect(ctx.createRadialGradient).toHaveBeenCalled();
    expect(gradient.addColorStop).toHaveBeenCalled();
    expect(ctx.arc).toHaveBeenCalled();

    const texts = ctx.fillText.mock.calls.map((call) => String(call[0]));
    expect(texts).toContain('0');
    expect(texts.some((text) => text.includes('2D FALLBACK'))).toBe(true);
    expect(texts.some((text) => text.includes('CANVAS 2D'))).toBe(true);
    expect(raf).toHaveBeenCalled();

    // The selected chip's label is drawn 11.5px above its center; clicking its center selects chip 0.
    const labelCall = ctx.fillText.mock.calls.find((call) => call[0] === '0');
    expect(labelCall).toBeDefined();
    fireEvent.click(canvas, {
      clientX: Number(labelCall?.[1]),
      clientY: Number(labelCall?.[2]) + 8.5 + 3,
    });
    expect(onSelectChip).toHaveBeenCalledWith(0);

    fireEvent.click(canvas, { clientX: 639, clientY: 1 });
    expect(onSelectChip).toHaveBeenLastCalledWith(null);

    unmount();
    expect(cancelRaf).toHaveBeenCalledWith(101);
  });
});

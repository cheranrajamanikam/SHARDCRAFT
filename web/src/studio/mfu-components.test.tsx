import { describe, expect, it } from 'vitest';
import { render, screen, within } from '@testing-library/react';
import { MfuGauge } from './MfuGauge';
import { MfuBreakdown } from './MfuBreakdown';
import { BeforeAfterBar } from './BeforeAfterBar';
import { PRESETS, simulateOffline } from '../offline';
import type { BeforeAfterMetrics, EfficiencyBreakdown, SimulationResult } from '../types';

function withOverrides(
  base: SimulationResult,
  patch: { mfu?: number; hfu?: number; naiveMfu?: number },
): SimulationResult {
  return {
    ...base,
    summary: {
      ...base.summary,
      mfu: patch.mfu ?? base.summary.mfu,
      hfu: patch.hfu ?? base.summary.hfu,
    },
    beforeAfter: {
      ...base.beforeAfter,
      naiveMfu: patch.naiveMfu ?? base.beforeAfter.naiveMfu,
    },
  };
}

describe('Semi-circular MFU gauge', () => {
  const result = simulateOffline('llama-405b', { topology: 'nvl72', algorithm: 'pat' });
  const preset = PRESETS.find((p) => p.id === result.presetId)!;

  it('renders the radial gauge, percentage readout, HFU, target range, and delta', () => {
    render(<MfuGauge result={result} />);
    const gauge = screen.getByTestId('mfu-gauge');
    expect(gauge).toHaveAccessibleName('MFU efficiency gauge');
    expect(within(gauge).getByText('MFU Efficiency')).toBeInTheDocument();
    expect(within(gauge).getByText('Model FLOP Utilization')).toBeInTheDocument();

    const [targetLo, targetHi] = preset.targetMfuRange;
    const mfu = result.summary.mfu;
    const hfu = result.summary.hfu;
    const svgLabel = `MFU ${(mfu * 100).toFixed(1)} percent, HFU ${(hfu * 100).toFixed(1)} percent, target range ${(targetLo * 100).toFixed(0)} to ${(targetHi * 100).toFixed(0)} percent`;
    expect(within(gauge).getByRole('img', { name: svgLabel })).toBeInTheDocument();
    expect(within(gauge).getByTestId('mfu-value')).toHaveTextContent((mfu * 100).toFixed(1));
    expect(within(gauge).getByText(`${(hfu * 100).toFixed(1)}%`)).toBeInTheDocument();
    expect(within(gauge).getByText(`${(targetLo * 100).toFixed(0)}–${(targetHi * 100).toFixed(0)}%`)).toBeInTheDocument();

    const deltaPts = (mfu - result.beforeAfter.naiveMfu) * 100;
    expect(
      within(gauge).getByText(`${deltaPts >= 0 ? '+' : ''}${deltaPts.toFixed(1)} pts`),
    ).toBeInTheDocument();

    const arcLength = Math.PI * 96;
    const arc = within(gauge).getByTestId('mfu-arc');
    expect(arc).toHaveAttribute('stroke-dasharray', String(arcLength));
    expect(Number(arc.getAttribute('stroke-dashoffset'))).toBeCloseTo(arcLength * (1 - mfu), 4);
    expect(arc.getAttribute('stroke')).toMatch(/^url\(#/);

    const needle = gauge.querySelector('svg g');
    expect(needle?.getAttribute('style')).toContain(`rotate(${180 - mfu * 180}deg)`);

    const withinTarget = mfu >= targetLo && mfu <= targetHi;
    const bracket = gauge.querySelector<SVGPathElement>('path[stroke="#B4F558"]');
    expect(Number(bracket?.getAttribute('stroke-opacity'))).toBe(withinTarget ? 0.75 : 0.32);
    expect(gauge.querySelectorAll('svg line').length).toBeGreaterThanOrEqual(21);
  });

  it('maps MFU bands to Excellent, Balanced, and Comm-bound tones', () => {
    const { rerender } = render(<MfuGauge result={withOverrides(result, { mfu: 0.62 })} />);
    expect(screen.getByTestId('mfu-value')).toHaveTextContent('62.0');
    expect(screen.getByTestId('mfu-value')).toHaveStyle({ color: '#B4F558' });
    expect(screen.getByText('Excellent')).toBeInTheDocument();

    rerender(<MfuGauge result={withOverrides(result, { mfu: 0.5 })} />);
    expect(screen.getByTestId('mfu-value')).toHaveTextContent('50.0');
    expect(screen.getByTestId('mfu-value')).toHaveStyle({ color: '#F59E0B' });
    expect(screen.getByText('Balanced')).toBeInTheDocument();

    rerender(<MfuGauge result={withOverrides(result, { mfu: 0.3 })} />);
    expect(screen.getByTestId('mfu-value')).toHaveTextContent('30.0');
    expect(screen.getByTestId('mfu-value')).toHaveStyle({ color: '#FF2E74' });
    expect(screen.getByText('Comm-bound')).toBeInTheDocument();
  });

  it('clamps out-of-range MFU and HFU inputs when drawing', () => {
    const { rerender } = render(<MfuGauge result={withOverrides(result, { mfu: 1.4, hfu: 1.2 })} />);
    expect(screen.getByTestId('mfu-value')).toHaveTextContent('100.0');
    expect(screen.getByText('100.0%')).toBeInTheDocument();
    expect(Number(screen.getByTestId('mfu-arc').getAttribute('stroke-dashoffset'))).toBeCloseTo(0, 5);

    rerender(<MfuGauge result={withOverrides(result, { mfu: -0.2, hfu: -0.1 })} />);
    expect(screen.getByTestId('mfu-value')).toHaveTextContent('0.0');
    expect(screen.getByText('0.0%')).toBeInTheDocument();
    expect(Number(screen.getByTestId('mfu-arc').getAttribute('stroke-dashoffset'))).toBeCloseTo(
      Math.PI * 96,
      4,
    );
  });
});

describe('MFU breakdown rows', () => {
  it('renders compute, overlap, and headroom rows with donut rings and progress bars', () => {
    const result = simulateOffline('deepseek-moe', { topology: 'nvl72', algorithm: 'pat' });
    const breakdown = result.breakdown;
    render(<MfuBreakdown breakdown={breakdown} />);

    const panel = screen.getByTestId('mfu-breakdown');
    expect(panel).toHaveAccessibleName('Efficiency breakdown');
    expect(within(panel).getByText('Compute · Overlap · Headroom')).toBeInTheDocument();

    const computeRow = within(panel).getByTestId('breakdown-row-compute');
    expect(within(computeRow).getByText('Compute')).toBeInTheDocument();
    expect(within(computeRow).getByText(`${(breakdown.computeUtil * 100).toFixed(1)}%`)).toBeInTheDocument();
    expect(
      within(computeRow).getByText(`${(breakdown.computeUtil * 100).toFixed(1)}% of peak FLOPs sustained`),
    ).toBeInTheDocument();
    expect(
      within(computeRow).getByRole('img', {
        name: `Compute ${(breakdown.computeUtil * 100).toFixed(1)} percent`,
      }),
    ).toBeInTheDocument();
    const computeRing = computeRow.querySelectorAll('circle');
    expect(computeRing[1]).toHaveAttribute('stroke', '#B4F558');
    const computeCircumference = 2 * Math.PI * 15;
    expect(Number(computeRing[1].getAttribute('stroke-dashoffset'))).toBeCloseTo(
      computeCircumference * (1 - breakdown.computeUtil),
      4,
    );
    const computeFill = computeRow.querySelector<HTMLElement>('li .mt-1\\.5 span, li div.overflow-hidden span');
    expect(computeFill?.style.width).toBe(`${breakdown.computeUtil * 100}%`);

    const overlapRow = within(panel).getByTestId('breakdown-row-overlap');
    expect(within(overlapRow).getByText('Overlap')).toBeInTheDocument();
    expect(
      within(overlapRow).getByText(`${(breakdown.commOverlap * 100).toFixed(1)}% of collectives hidden behind compute`),
    ).toBeInTheDocument();
    const overlapRing = overlapRow.querySelectorAll('circle');
    expect(overlapRing[1]).toHaveAttribute('stroke', '#38BDF8');

    const headroomRow = within(panel).getByTestId('breakdown-row-headroom');
    const linkHeadroom = Math.max(0, Math.min(1, breakdown.linkHeadroom));
    const memHeadroom = Math.max(0, Math.min(1, breakdown.memoryHeadroom));
    const headroom = Math.min(linkHeadroom, memHeadroom);
    expect(within(headroomRow).getByText(`${(headroom * 100).toFixed(1)}%`)).toBeInTheDocument();
    expect(
      within(headroomRow).getByText(
        `link ${(linkHeadroom * 100).toFixed(0)}% · HBM ${(memHeadroom * 100).toFixed(0)}% spare`,
      ),
    ).toBeInTheDocument();
    const headroomRing = headroomRow.querySelectorAll('circle');
    expect(headroomRing[1]).toHaveAttribute('stroke', headroom < 0.15 ? '#FF2E74' : '#F59E0B');
  });

  it('uses the minimum of link and memory headroom and clamps extreme values', () => {
    const breakdown: EfficiencyBreakdown = {
      computeUtil: 1.35,
      commOverlap: -0.25,
      linkHeadroom: 0.82,
      memoryHeadroom: 0.42,
    };
    const { rerender } = render(<MfuBreakdown breakdown={breakdown} />);
    expect(screen.getByText('135.0% of peak FLOPs sustained')).toBeInTheDocument();
    expect(screen.getByText('-25.0% of collectives hidden behind compute')).toBeInTheDocument();
    expect(screen.getByText('42.0%')).toBeInTheDocument();
    expect(screen.getByText('link 82% · HBM 42% spare')).toBeInTheDocument();
    expect(screen.getByRole('img', { name: 'Headroom 42.0 percent' })).toBeInTheDocument();
    expect(screen.getByTestId('breakdown-row-headroom').querySelectorAll('circle')[1]).toHaveAttribute(
      'stroke',
      '#F59E0B',
    );
    expect(screen.getByRole('img', { name: 'Compute 100.0 percent' })).toBeInTheDocument();
    expect(screen.getByRole('img', { name: 'Overlap 0.0 percent' })).toBeInTheDocument();

    rerender(
      <MfuBreakdown
        breakdown={{ computeUtil: 0.5, commOverlap: 0.25, linkHeadroom: 0.05, memoryHeadroom: 0.3 }}
      />,
    );
    expect(screen.getByText('5.0%')).toBeInTheDocument();
    expect(screen.getByTestId('breakdown-row-headroom').querySelectorAll('circle')[1]).toHaveAttribute(
      'stroke',
      '#FF2E74',
    );
  });
});

describe('Before versus after comparison bar', () => {
  const result = simulateOffline('llama-405b', { topology: 'nvl72', algorithm: 'pat' });
  const metrics = result.beforeAfter;

  it('renders proportional step-time and MFU pill bars with deltas', () => {
    render(<BeforeAfterBar beforeAfter={metrics} />);
    const panel = screen.getByTestId('before-after');
    expect(panel).toHaveAccessibleName('Before versus after comparison');

    const stepDeltaPct =
      ((metrics.optimizedStepMs - metrics.naiveStepMs) / metrics.naiveStepMs) * 100;
    const mfuDeltaPts = (metrics.optimizedMfu - metrics.naiveMfu) * 100;
    expect(within(panel).getByText(`${stepDeltaPct >= 0 ? '+' : '−'}${Math.abs(stepDeltaPct).toFixed(1)}% step`)).toBeInTheDocument();
    expect(within(panel).getByText(`${mfuDeltaPts >= 0 ? '+' : ''}${mfuDeltaPts.toFixed(1)} pts`)).toBeInTheDocument();

    expect(
      within(panel).getByRole('img', {
        name: `Step time improved from ${metrics.naiveStepMs.toFixed(2)} to ${metrics.optimizedStepMs.toFixed(2)} milliseconds`,
      }),
    ).toBeInTheDocument();
    expect(
      within(panel).getByRole('img', {
        name: `MFU improved from ${(metrics.naiveMfu * 100).toFixed(1)} to ${(metrics.optimizedMfu * 100).toFixed(1)} percent`,
      }),
    ).toBeInTheDocument();

    expect(panel).toHaveTextContent(`${metrics.naiveStepMs.toFixed(2)} ms`);
    expect(panel).toHaveTextContent(`${metrics.optimizedStepMs.toFixed(2)} ms`);
    expect(panel).toHaveTextContent(`${(metrics.naiveMfu * 100).toFixed(1)}%`);
    expect(panel).toHaveTextContent(`${(metrics.optimizedMfu * 100).toFixed(1)}%`);
    expect(panel).toHaveTextContent(
      `Exposed comm: ${metrics.naiveExposedCommMs.toFixed(2)} → ${metrics.optimizedExposedCommMs.toFixed(2)} ms`,
    );
    expect(panel).toHaveTextContent(
      `Congested: ${metrics.naiveCongestedLinks} → ${metrics.optimizedCongestedLinks}`,
    );

    const clamp = (value: number) => Math.max(4, Math.min(100, value));
    const stepScale = Math.max(metrics.naiveStepMs, metrics.optimizedStepMs, 0.001);
    const mfuScale = Math.max(metrics.naiveMfu, metrics.optimizedMfu, 0.001);
    const widths = Array.from(panel.querySelectorAll<HTMLElement>('[role="img"] > div > div')).map(
      (el) => el.style.width,
    );
    expect(widths).toEqual([
      `${clamp((metrics.naiveStepMs / stepScale) * 100)}%`,
      `${clamp((metrics.optimizedStepMs / stepScale) * 100)}%`,
      `${clamp((metrics.naiveMfu / mfuScale) * 100)}%`,
      `${clamp((metrics.optimizedMfu / mfuScale) * 100)}%`,
    ]);
  });

  it('flags regressions when the optimized schedule is slower', () => {
    const regression: BeforeAfterMetrics = {
      ...metrics,
      naiveStepMs: 10,
      optimizedStepMs: 12.5,
      naiveMfu: 0.5,
      optimizedMfu: 0.4,
      optimizedCongestedLinks: metrics.naiveCongestedLinks + 2,
    };
    render(<BeforeAfterBar beforeAfter={regression} />);
    const panel = screen.getByTestId('before-after');
    const badge = within(panel).getByText('+25.0% step');
    expect(badge).toBeInTheDocument();
    expect(badge.className).toContain('#FF2E74');
    expect(within(panel).getByText('-10.0 pts')).toBeInTheDocument();
  });

  it('guards against zeroed baselines and clamps widths to a visible minimum', () => {
    const zeros: BeforeAfterMetrics = {
      naiveMfu: 0,
      optimizedMfu: 0,
      naiveStepMs: 0,
      optimizedStepMs: 0,
      naiveExposedCommMs: 0,
      optimizedExposedCommMs: 0,
      naiveCongestedLinks: 0,
      optimizedCongestedLinks: 0,
    };
    render(<BeforeAfterBar beforeAfter={zeros} />);
    const panel = screen.getByTestId('before-after');
    expect(within(panel).getByText('+0.0% step')).toBeInTheDocument();
    expect(within(panel).getByText('+0.0 pts')).toBeInTheDocument();
    const widths = Array.from(panel.querySelectorAll<HTMLElement>('[role="img"] > div > div')).map(
      (el) => el.style.width,
    );
    expect(widths).toEqual(['4%', '4%', '4%', '4%']);
  });
});

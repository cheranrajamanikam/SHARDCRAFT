import { useId, useMemo } from 'react';
import { Area, AreaChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { Activity } from 'lucide-react';
import type { SimulationResult } from '../types';
import { LegendMarker } from './LegendMarker';

export interface BandwidthChartProps {
  result: SimulationResult;
  className?: string;
}

interface ChartPoint {
  t: number;
  bandwidth: number;
  util: number;
  exposed: number;
  overlap: number;
}

interface TooltipPayloadItem {
  value?: number | string;
  dataKey?: string | number;
  payload?: ChartPoint;
}

interface ChartTooltipProps {
  active?: boolean;
  payload?: TooltipPayloadItem[];
  label?: number | string;
}

function formatMs(value: number): string {
  return `${value.toFixed(1)} ms`;
}

function formatBandwidthTick(value: number): string {
  if (value >= 1000) return `${(value / 1000).toFixed(1)}T`;
  return `${Math.round(value)}`;
}

function ChartTooltip({ active, payload }: ChartTooltipProps) {
  if (!active || !payload || payload.length === 0) return null;
  const point = payload[0]?.payload;
  if (!point) return null;
  return (
    <div className="sc-mono rounded-xl border border-white/[0.1] bg-[#080b0e]/96 px-3 py-2 text-[9.5px] shadow-[0_20px_50px_-18px_rgba(0,0,0,1)] backdrop-blur-xl">
      <p className="text-white/44">{formatMs(point.t)}</p>
      <p className="mt-1 flex items-center justify-between gap-4 text-[#B4F558]">
        <span>Bandwidth</span>
        <span className="font-semibold">{point.bandwidth.toFixed(0)} GB/s</span>
      </p>
      <p className="mt-0.5 flex items-center justify-between gap-4 text-[#38BDF8]">
        <span>Peak link util</span>
        <span className="font-semibold">{point.util.toFixed(1)}%</span>
      </p>
      <p className="mt-0.5 flex items-center justify-between gap-4 text-[#FF8FB3]">
        <span>Exposed comm</span>
        <span className="font-semibold">{point.exposed.toFixed(2)} ms</span>
      </p>
    </div>
  );
}

/**
 * Smooth lime-gradient Bandwidth & Link Utilization area spline chart (Ref 2).
 * Plots aggregate fabric bandwidth (GB/s, left axis) against peak link
 * utilization (%, right axis) across the simulated step window with exposed
 * communication shading.
 */
export function BandwidthChart({ result, className = '' }: BandwidthChartProps) {
  const gradId = useId();
  const data = useMemo<ChartPoint[]>(
    () =>
      result.utilizationSeries.map((p) => ({
        t: p.timeMs,
        bandwidth: p.bandwidthGBs,
        util: Math.max(0, Math.min(100, p.peakLinkUtilization * 100)),
        exposed: p.exposedComm,
        overlap: p.overlap,
      })),
    [result.utilizationSeries],
  );

  const peakBandwidth = data.reduce((m, p) => Math.max(m, p.bandwidth), 0);
  const avgBandwidth = data.length > 0 ? data.reduce((s, p) => s + p.bandwidth, 0) / data.length : 0;
  const peakUtil = data.reduce((m, p) => Math.max(m, p.util), 0);

  return (
    <section
      aria-label="Bandwidth and link utilization chart"
      data-testid="bandwidth-chart"
      className={['studio-panel overflow-hidden rounded-[1.4rem] p-4', className].join(' ')}
    >
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="flex items-center gap-2">
          <span className="grid size-7 place-items-center rounded-lg border border-white/[0.08] bg-white/[0.04] text-[#B4F558]">
            <Activity size={14} strokeWidth={2} />
          </span>
          <div>
            <p className="sc-mono-caps text-[8px] text-white/38">Fabric Telemetry</p>
            <p className="text-[12.5px] font-semibold leading-tight text-white/86">Bandwidth &amp; Link Utilization</p>
          </div>
        </div>
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="sc-mono rounded-full border border-[#B4F558]/22 bg-[#0F291E]/55 px-2 py-1 text-[8.5px] text-[#B4F558]">
            avg {avgBandwidth.toFixed(0)} GB/s
          </span>
          <span className="sc-mono rounded-full border border-white/[0.08] bg-black/25 px-2 py-1 text-[8.5px] text-white/48">
            peak {peakBandwidth.toFixed(0)} GB/s
          </span>
          <span className="sc-mono rounded-full border border-[#38BDF8]/22 bg-[#38BDF8]/10 px-2 py-1 text-[8.5px] text-[#7DD3FC]">
            link util {peakUtil.toFixed(0)}%
          </span>
        </div>
      </div>

      <div className="mt-3 h-[218px] w-full">
        <ResponsiveContainer width="100%" height="100%">
          <AreaChart data={data} margin={{ top: 8, right: 6, left: -10, bottom: 0 }}>
            <defs>
              <linearGradient id={`${gradId}-bw`} x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor="#B4F558" stopOpacity={0.5} />
                <stop offset="55%" stopColor="#B4F558" stopOpacity={0.14} />
                <stop offset="100%" stopColor="#B4F558" stopOpacity={0} />
              </linearGradient>
              <linearGradient id={`${gradId}-util`} x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor="#38BDF8" stopOpacity={0.26} />
                <stop offset="100%" stopColor="#38BDF8" stopOpacity={0} />
              </linearGradient>
            </defs>
            <CartesianGrid stroke="rgba(255,255,255,0.055)" strokeDasharray="3 5" vertical={false} />
            <XAxis
              dataKey="t"
              type="number"
              domain={['dataMin', 'dataMax']}
              tickFormatter={(v: number) => `${v.toFixed(0)}ms`}
              tick={{ fill: 'rgba(255,255,255,0.34)', fontSize: 9, fontFamily: 'JetBrains Mono, monospace' }}
              tickLine={false}
              axisLine={{ stroke: 'rgba(255,255,255,0.08)' }}
              minTickGap={28}
            />
            <YAxis
              yAxisId="bw"
              tickFormatter={formatBandwidthTick}
              tick={{ fill: 'rgba(255,255,255,0.34)', fontSize: 9, fontFamily: 'JetBrains Mono, monospace' }}
              tickLine={false}
              axisLine={false}
              width={44}
            />
            <YAxis
              yAxisId="util"
              orientation="right"
              domain={[0, 100]}
              tickFormatter={(v: number) => `${v}%`}
              tick={{ fill: 'rgba(56,189,248,0.55)', fontSize: 9, fontFamily: 'JetBrains Mono, monospace' }}
              tickLine={false}
              axisLine={false}
              width={36}
            />
            <Tooltip content={<ChartTooltip />} cursor={{ stroke: 'rgba(255,255,255,0.18)', strokeDasharray: '3 3' }} />
            <Area
              yAxisId="bw"
              type="monotone"
              dataKey="bandwidth"
              name="Bandwidth"
              stroke="#B4F558"
              strokeWidth={2.2}
              fill={`url(#${gradId}-bw)`}
              activeDot={{ r: 3.5, fill: '#B4F558', stroke: '#050607', strokeWidth: 1.5 }}
              isAnimationActive={false}
            />
            <Area
              yAxisId="util"
              type="monotone"
              dataKey="util"
              name="Peak Link Utilization"
              stroke="#38BDF8"
              strokeWidth={1.6}
              strokeDasharray="5 4"
              fill={`url(#${gradId}-util)`}
              activeDot={{ r: 3, fill: '#38BDF8', stroke: '#050607', strokeWidth: 1.5 }}
              isAnimationActive={false}
            />
          </AreaChart>
        </ResponsiveContainer>
      </div>

      <div className="sc-mono mt-2 flex flex-wrap items-center gap-x-4 gap-y-1 border-t border-white/[0.06] pt-2 text-[8.5px] text-white/42">
        <span className="inline-flex items-center gap-1.5">
          <LegendMarker shape="circle" color="#B4F558" size={10} /> Aggregate bandwidth (GB/s)
        </span>
        <span className="inline-flex items-center gap-1.5">
          <LegendMarker shape="diamond" color="#38BDF8" size={10} /> Peak link utilization (%)
        </span>
        <span className="ml-auto text-white/26">{data.length} samples · step {result.summary.stepMs.toFixed(2)} ms</span>
      </div>
    </section>
  );
}

export default BandwidthChart;

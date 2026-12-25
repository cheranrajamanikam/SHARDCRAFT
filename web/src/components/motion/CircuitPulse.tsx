import { useId } from 'react';

export interface CircuitPulseProps {
  className?: string;
  /** Accent color for pulses and lit pads. */
  color?: 'crimson' | 'lime' | 'cyan' | 'amber';
  /** Base duration for a pulse traversing its trace, in seconds. */
  speed?: number;
  /** Draw the faint static trace network behind the pulses. */
  showTraces?: boolean;
  /** Number of traces to render (1-6). */
  traces?: number;
  animated?: boolean;
  title?: string;
}

const COLORS: Record<NonNullable<CircuitPulseProps['color']>, string> = {
  crimson: '#FF2E74',
  lime: '#B4F558',
  cyan: '#38BDF8',
  amber: '#F59E0B',
};

interface TraceDef {
  d: string;
  pads: [number, number][];
  duration: number;
  delay: number;
}

// Orthogonal PCB-style traces on a 420x160 viewBox. Paths are deterministic so
// SMIL animateMotion stays in lockstep across renders.
const TRACES: TraceDef[] = [
  {
    d: 'M0 36 H96 L124 64 H252 L278 38 H420',
    pads: [
      [96, 36],
      [124, 64],
      [252, 64],
      [278, 38],
    ],
    duration: 3.4,
    delay: 0,
  },
  {
    d: 'M0 80 H150 L176 106 H308 L332 80 H420',
    pads: [
      [150, 80],
      [176, 106],
      [308, 106],
      [332, 80],
    ],
    duration: 4.2,
    delay: 0.6,
  },
  {
    d: 'M0 124 H68 L96 96 H212 L242 126 H420',
    pads: [
      [68, 124],
      [96, 96],
      [212, 96],
      [242, 126],
    ],
    duration: 3.8,
    delay: 1.1,
  },
  {
    d: 'M48 0 V24 L76 52 V96 L102 122 V160',
    pads: [
      [76, 52],
      [102, 122],
    ],
    duration: 4.6,
    delay: 0.3,
  },
  {
    d: 'M336 0 V42 L362 68 V116 L390 144 V160',
    pads: [
      [362, 68],
      [390, 144],
    ],
    duration: 5.0,
    delay: 0.9,
  },
  {
    d: 'M0 58 H28 L52 34 H96',
    pads: [
      [28, 58],
      [52, 34],
    ],
    duration: 2.8,
    delay: 1.6,
  },
];

/**
 * Animated SVG circuit pulse: a faint orthogonal trace network with glowing
 * packets riding each trace via SMIL animateMotion. Static (no motion) when
 * reduced motion is requested.
 */
export function CircuitPulse({
  className = '',
  color = 'crimson',
  speed = 1,
  showTraces = true,
  traces = 4,
  animated = true,
  title = 'Collective traffic pulses',
}: CircuitPulseProps) {
  const rawId = useId();
  const uid = rawId.replace(/[^a-zA-Z0-9_-]/g, '');
  const stroke = COLORS[color];
  const active = TRACES.slice(0, Math.max(1, Math.min(TRACES.length, traces)));

  return (
    <svg
      viewBox="0 0 420 160"
      className={className}
      role="img"
      aria-label={title}
      fill="none"
      preserveAspectRatio="xMidYMid meet"
    >
      <defs>
        <linearGradient id={`cp-fade-${uid}`} x1="0" x2="1" y1="0" y2="0">
          <stop offset="0" stopColor={stroke} stopOpacity="0" />
          <stop offset="0.18" stopColor={stroke} stopOpacity="0.65" />
          <stop offset="0.82" stopColor={stroke} stopOpacity="0.65" />
          <stop offset="1" stopColor={stroke} stopOpacity="0" />
        </linearGradient>
        <filter id={`cp-glow-${uid}`} x="-200%" y="-200%" width="500%" height="500%">
          <feGaussianBlur stdDeviation="2.6" result="blur" />
          <feMerge>
            <feMergeNode in="blur" />
            <feMergeNode in="SourceGraphic" />
          </feMerge>
        </filter>
      </defs>

      {showTraces ? (
        <g stroke={`url(#cp-fade-${uid})`} strokeWidth="1.1" opacity="0.4">
          {active.map((t, i) => (
            <path key={`base-${i}`} d={t.d} strokeLinejoin="round" strokeLinecap="round" />
          ))}
        </g>
      ) : null}

      {active.map((t, i) => (
        <g key={`pads-${i}`}>
          {t.pads.map(([x, y], j) => (
            <rect
              key={`pad-${i}-${j}`}
              x={x - 2.4}
              y={y - 2.4}
              width="4.8"
              height="4.8"
              rx="1"
              stroke={stroke}
              strokeOpacity="0.55"
              fill="#050507"
            />
          ))}
        </g>
      ))}

      {animated
        ? active.map((t, i) => {
            const dur = (t.duration / Math.max(0.25, speed)).toFixed(2);
            return (
              <g key={`pulse-${i}`} filter={`url(#cp-glow-${uid})`}>
                <circle r="2.6" fill={stroke}>
                  <animateMotion
                    dur={`${dur}s`}
                    begin={`${t.delay}s`}
                    repeatCount="indefinite"
                    path={t.d}
                    rotate="auto"
                    keyPoints="0;1"
                    keyTimes="0;1"
                    calcMode="linear"
                  />
                  <animate attributeName="opacity" values="0;1;1;0" dur={`${dur}s`} begin={`${t.delay}s`} repeatCount="indefinite" />
                </circle>
                <circle r="5.5" fill={stroke} fillOpacity="0.22">
                  <animateMotion
                    dur={`${dur}s`}
                    begin={`${t.delay}s`}
                    repeatCount="indefinite"
                    path={t.d}
                    keyPoints="0;1"
                    keyTimes="0;1"
                    calcMode="linear"
                  />
                </circle>
              </g>
            );
          })
        : active.slice(0, 2).map((t, i) => {
            const match = t.pads[Math.min(1, t.pads.length - 1)];
            return <circle key={`static-${i}`} cx={match[0]} cy={match[1]} r="3" fill={stroke} filter={`url(#cp-glow-${uid})`} />;
          })}
    </svg>
  );
}

export default CircuitPulse;

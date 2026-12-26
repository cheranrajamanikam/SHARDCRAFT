export type LegendShape = 'circle' | 'square' | 'diamond' | 'triangle' | 'ring' | 'stripe';

export interface LegendMarkerProps {
  shape: LegendShape;
  color: string;
  size?: number;
  className?: string;
}

/**
 * Color-blind safe legend marker. Pairs with text labels so chart, table and
 * topology legends never rely on hue alone: each series also carries a unique
 * geometric shape or hatch pattern.
 */
export function LegendMarker({ shape, color, size = 10, className = '' }: LegendMarkerProps) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 12 12"
      className={['shrink-0', className].join(' ')}
      aria-hidden="true"
      focusable="false"
      data-legend-shape={shape}
    >
      {shape === 'circle' ? <circle cx="6" cy="6" r="4.2" fill={color} /> : null}
      {shape === 'ring' ? (
        <circle cx="6" cy="6" r="3.9" fill="none" stroke={color} strokeWidth="1.8" />
      ) : null}
      {shape === 'square' ? <rect x="2" y="2" width="8" height="8" rx="1.4" fill={color} /> : null}
      {shape === 'diamond' ? <path d="M6 1.1 10.9 6 6 10.9 1.1 6Z" fill={color} /> : null}
      {shape === 'triangle' ? <path d="M6 1.3 11 10.4H1Z" fill={color} /> : null}
      {shape === 'stripe' ? (
        <g>
          <rect x="1.6" y="1.6" width="8.8" height="8.8" rx="1.6" fill="none" stroke={color} strokeWidth="1.3" />
          <path d="M2.4 8.6 8.6 2.4M5.2 10 10 5.2" stroke={color} strokeWidth="1.25" strokeLinecap="round" />
        </g>
      ) : null}
    </svg>
  );
}

export default LegendMarker;

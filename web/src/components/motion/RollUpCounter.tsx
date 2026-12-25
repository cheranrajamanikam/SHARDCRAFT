import type { ReactNode } from 'react';
import { useCountUp, formatCount } from '../../hooks/useCountUp';
import { useInView, usePrefersReducedMotion } from '../../hooks/useReducedMotion';

export interface RollUpCounterProps {
  value: number;
  duration?: number;
  decimals?: number;
  prefix?: string;
  suffix?: string;
  separator?: boolean;
  className?: string;
  /** Wait until the counter scrolls into view before rolling up. */
  startOnView?: boolean;
  ariaLabel?: string;
  children?: ReactNode;
}

/**
 * Scroll-triggered roll-up counter using tabular numerals. Falls back to the
 * final value immediately when reduced motion is preferred or when
 * IntersectionObserver is unavailable.
 */
export function RollUpCounter({
  value,
  duration = 1600,
  decimals = 0,
  prefix = '',
  suffix = '',
  separator = true,
  className = '',
  startOnView = true,
  ariaLabel,
  children,
}: RollUpCounterProps) {
  const reduced = usePrefersReducedMotion();
  const [ref, inView] = useInView<HTMLSpanElement>({ threshold: 0.35, once: true });
  const start = !startOnView || reduced || inView;
  const display = useCountUp(value, {
    duration,
    start,
    decimals,
    prefix,
    suffix,
    separator,
  });
  const finalText = `${prefix}${formatCount(value, decimals, separator)}${suffix}`;

  return (
    <span
      ref={ref}
      className={['sc-data inline-block', className].join(' ')}
      aria-label={ariaLabel ?? finalText}
    >
      <span aria-hidden="true">{display}</span>
      {children}
    </span>
  );
}

export default RollUpCounter;

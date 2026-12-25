import { useEffect, useRef, useState } from 'react';
import { usePrefersReducedMotion } from './useReducedMotion';

export interface CountUpOptions {
  /** Animation duration in milliseconds. */
  duration?: number;
  /** Start animating when true (typically wired to in-view). */
  start?: boolean;
  decimals?: number;
  prefix?: string;
  suffix?: string;
  /** Insert thousands separators. Defaults to true. */
  separator?: boolean;
}

export function formatCount(value: number, decimals = 0, separator = true): string {
  const fixed = Number.isFinite(value) ? value.toFixed(Math.max(0, Math.min(6, decimals))) : '0';
  if (!separator) return fixed;
  const [whole, fraction] = fixed.split('.');
  const sign = whole.startsWith('-') ? '-' : '';
  const digits = sign ? whole.slice(1) : whole;
  const grouped = digits.replace(/\B(?=(\d{3})+(?!\d))/g, ',');
  return fraction ? `${sign}${grouped}.${fraction}` : `${sign}${grouped}`;
}

const easeOutQuart = (t: number) => 1 - Math.pow(1 - t, 4);

/**
 * Roll-up numeric counter driven by requestAnimationFrame. Respects
 * prefers-reduced-motion by jumping straight to the final formatted value.
 */
export function useCountUp(target: number, options: CountUpOptions = {}): string {
  const {
    duration = 1500,
    start = true,
    decimals = 0,
    prefix = '',
    suffix = '',
    separator = true,
  } = options;
  const reduced = usePrefersReducedMotion();
  const [value, setValue] = useState(0);
  const frameRef = useRef<number | null>(null);

  useEffect(() => {
    if (reduced) {
      setValue(target);
      return;
    }
    if (!start) {
      setValue(0);
      return;
    }

    let begin: number | null = null;
    const tick = (now: number) => {
      if (begin === null) begin = now;
      const elapsed = now - begin;
      const progress = Math.max(0, Math.min(1, elapsed / Math.max(1, duration)));
      const eased = easeOutQuart(progress);
      setValue(target * eased);
      if (progress < 1) {
        frameRef.current = window.requestAnimationFrame(tick);
      } else {
        setValue(target);
        frameRef.current = null;
      }
    };
    frameRef.current = window.requestAnimationFrame(tick);
    return () => {
      if (frameRef.current !== null) {
        window.cancelAnimationFrame(frameRef.current);
        frameRef.current = null;
      }
    };
  }, [target, duration, start, reduced, prefix, suffix, decimals, separator]);

  return `${prefix}${formatCount(reduced ? target : value, decimals, separator)}${suffix}`;
}

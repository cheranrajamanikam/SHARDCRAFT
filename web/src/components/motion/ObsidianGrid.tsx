import { useEffect, useRef } from 'react';
import type { CSSProperties, ReactNode } from 'react';
import { useReducedMotion } from 'framer-motion';

export interface ObsidianGridProps {
  children?: ReactNode;
  /** Grid cell size in pixels. */
  cellSize?: number;
  /** When true the grid is a fixed page backdrop instead of section-scoped. */
  fixed?: boolean;
  /** Radius of the pointer-lit spotlight in pixels. */
  spotlightRadius?: number;
  /** Accent tint for the hover-lit lines. */
  accent?: 'crimson' | 'lime';
  className?: string;
  /** Optional content rendered above the grid layers. */
  contentClassName?: string;
}

const ACCENTS = {
  crimson: { line: 'rgba(255, 46, 116, 0.55)', glow: 'rgba(255, 15, 91, 0.11)', edge: 'rgba(255, 15, 91, 0.26)' },
  lime: { line: 'rgba(180, 245, 88, 0.45)', glow: 'rgba(180, 245, 88, 0.09)', edge: 'rgba(180, 245, 88, 0.22)' },
} as const;

/**
 * Hover-lit architectural obsidian grid (Reference 2 craft).
 * A base hairline grid sits under a pointer-tracked, mask-lit accent grid and
 * ambient glow. Pointer updates are rAF-throttled and written to CSS custom
 * properties so the effect stays on the compositor at 60fps.
 */
export function ObsidianGrid({
  children,
  cellSize = 64,
  fixed = false,
  spotlightRadius = 320,
  accent = 'crimson',
  className = '',
  contentClassName = '',
}: ObsidianGridProps) {
  const rootRef = useRef<HTMLDivElement | null>(null);
  const frameRef = useRef<number | null>(null);
  const targetRef = useRef<{ x: number; y: number } | null>(null);
  const reduced = useReducedMotion();
  const tone = ACCENTS[accent];

  useEffect(() => {
    const root = rootRef.current;
    if (!root || typeof window === 'undefined') return;

    const apply = () => {
      frameRef.current = null;
      const target = targetRef.current;
      if (!target) return;
      root.style.setProperty('--sc-grid-x', `${target.x}px`);
      root.style.setProperty('--sc-grid-y', `${target.y}px`);
    };

    const onMove = (event: PointerEvent) => {
      const rect = root.getBoundingClientRect();
      const x = event.clientX - rect.left;
      const y = event.clientY - rect.top;
      targetRef.current = { x, y };
      if (reduced) {
        apply();
        return;
      }
      if (frameRef.current === null) {
        frameRef.current = window.requestAnimationFrame(apply);
      }
    };

    const onLeave = () => {
      root.style.setProperty('--sc-grid-lit', '0');
    };
    const onEnter = () => {
      root.style.setProperty('--sc-grid-lit', '1');
    };

    window.addEventListener('pointermove', onMove, { passive: true });
    document.addEventListener('pointerleave', onLeave);
    window.addEventListener('pointerenter', onEnter);
    window.addEventListener('blur', onLeave);

    return () => {
      window.removeEventListener('pointermove', onMove);
      document.removeEventListener('pointerleave', onLeave);
      window.removeEventListener('pointerenter', onEnter);
      window.removeEventListener('blur', onLeave);
      if (frameRef.current !== null) window.cancelAnimationFrame(frameRef.current);
    };
  }, [reduced]);

  const style = {
    '--sc-grid-cell': `${cellSize}px`,
    '--sc-grid-sub': `${Math.max(8, Math.round(cellSize / 4))}px`,
    '--sc-grid-radius': `${spotlightRadius}px`,
    '--sc-grid-line': tone.line,
    '--sc-grid-glow': tone.glow,
    '--sc-grid-edge': tone.edge,
    '--sc-grid-x': '50%',
    '--sc-grid-y': '50%',
    '--sc-grid-lit': '1',
  } as CSSProperties;

  return (
    <div
      ref={rootRef}
      style={style}
      className={[
        'sc-obsidian-grid-root pointer-events-none isolate overflow-hidden',
        fixed ? 'fixed inset-0 z-0' : 'absolute inset-0',
        className,
      ].join(' ')}
      aria-hidden={children ? undefined : true}
    >
      <div className="sc-obsidian-grid-base absolute inset-0" />
      <div className="sc-obsidian-grid-sub absolute inset-0" />
      <div className="sc-obsidian-grid-lit absolute inset-0" />
      <div className="sc-obsidian-grid-glow absolute inset-0" />
      <div className="sc-obsidian-grid-vignette absolute inset-0" />
      {children ? (
        <div className={['pointer-events-auto relative z-10 h-full w-full', contentClassName].join(' ')}>
          {children}
        </div>
      ) : null}
    </div>
  );
}

export default ObsidianGrid;

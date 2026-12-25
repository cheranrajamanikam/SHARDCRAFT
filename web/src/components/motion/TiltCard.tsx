import { useRef } from 'react';
import type { CSSProperties, PointerEvent as ReactPointerEvent, ReactNode } from 'react';
import { motion, useMotionValue, useReducedMotion, useSpring } from 'framer-motion';

export interface TiltCardProps {
  children: ReactNode;
  className?: string;
  /** Inner card class overrides. */
  cardClassName?: string;
  /** Max rotation in degrees. */
  intensity?: number;
  /** Perspective distance in pixels. */
  perspective?: number;
  /** Rim sheen tint. */
  rim?: 'crimson' | 'lime' | 'neutral';
  /** Optional elevation lift in pixels on hover. */
  lift?: number;
  style?: CSSProperties;
  ariaLabel?: string;
}

/**
 * Pointer-tracked 3D tilt glass card with a specular crimson rim sheen
 * (Reference 1 craft). Rotation is spring-damped and written to motion values;
 * the rim and glare follow the pointer through CSS custom properties so no
 * React re-renders occur during movement.
 */
export function TiltCard({
  children,
  className = '',
  cardClassName = '',
  intensity = 10,
  perspective = 1200,
  rim = 'crimson',
  lift = 6,
  style,
  ariaLabel,
}: TiltCardProps) {
  const ref = useRef<HTMLDivElement | null>(null);
  const reduced = useReducedMotion();
  const rotateX = useMotionValue(0);
  const rotateY = useMotionValue(0);
  const springConfig = { stiffness: 260, damping: 24, mass: 0.6 };
  const smoothX = useSpring(rotateX, springConfig);
  const smoothY = useSpring(rotateY, springConfig);
  const frameRef = useRef<number | null>(null);

  const applyPointer = (clientX: number, clientY: number) => {
    const el = ref.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    if (rect.width === 0 || rect.height === 0) return;
    const px = (clientX - rect.left) / rect.width;
    const py = (clientY - rect.top) / rect.height;
    const nx = Math.max(0, Math.min(1, px));
    const ny = Math.max(0, Math.min(1, py));
    el.style.setProperty('--tilt-x', `${(nx * 100).toFixed(2)}%`);
    el.style.setProperty('--tilt-y', `${(ny * 100).toFixed(2)}%`);
    el.style.setProperty('--tilt-sheen', '1');
    if (reduced) return;
    rotateY.set((nx - 0.5) * 2 * intensity);
    rotateX.set(-(ny - 0.5) * 2 * intensity);
  };

  const onPointerMove = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (event.pointerType === 'touch') return;
    if (frameRef.current !== null) return;
    const { clientX, clientY } = event;
    frameRef.current = window.requestAnimationFrame(() => {
      frameRef.current = null;
      applyPointer(clientX, clientY);
    });
  };

  const reset = () => {
    const el = ref.current;
    if (frameRef.current !== null) {
      window.cancelAnimationFrame(frameRef.current);
      frameRef.current = null;
    }
    if (el) el.style.setProperty('--tilt-sheen', '0');
    rotateX.set(0);
    rotateY.set(0);
  };

  const rimClass =
    rim === 'crimson' ? 'sc-tilt-rim-crimson' : rim === 'lime' ? 'sc-tilt-rim-lime' : 'sc-tilt-rim-neutral';

  return (
    <div
      className={['sc-tilt-scene', className].join(' ')}
      style={{ perspective: `${perspective}px`, ...style }}
      aria-label={ariaLabel}
    >
      <motion.div
        ref={ref}
        className={['sc-tilt-card sc-glass', rimClass, cardClassName].join(' ')}
        style={{
          rotateX: smoothX,
          rotateY: smoothY,
          transformStyle: 'preserve-3d',
        }}
        whileHover={reduced ? undefined : { y: -lift }}
        transition={{ type: 'spring', stiffness: 260, damping: 26 }}
        onPointerMove={onPointerMove}
        onPointerEnter={onPointerMove}
        onPointerLeave={reset}
        onPointerCancel={reset}
      >
        <span className="sc-tilt-rim" aria-hidden="true" />
        <span className="sc-tilt-glare" aria-hidden="true" />
        <div className="sc-tilt-content">{children}</div>
      </motion.div>
    </div>
  );
}

export default TiltCard;

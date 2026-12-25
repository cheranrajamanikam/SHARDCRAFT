import type { ReactNode } from 'react';
import { motion, useReducedMotion, useScroll, useSpring } from 'framer-motion';

/**
 * GPU-cheap scroll progress indicator pinned to the very top of the landing
 * page. Uses a single scaleX transform with will-change so scrolling stays at
 * 60fps and never triggers layout.
 */
export function ScrollProgress() {
  const reduced = useReducedMotion();
  const { scrollYProgress } = useScroll();
  const scaleX = useSpring(scrollYProgress, {
    stiffness: 140,
    damping: 28,
    mass: 0.35,
    restDelta: 0.001,
  });

  if (reduced) return null;

  return (
    <motion.div
      aria-hidden="true"
      style={{ scaleX, transformOrigin: '0% 50%', willChange: 'transform' }}
      className="fixed inset-x-0 top-0 z-[70] h-[2px] bg-[linear-gradient(90deg,#FF0F5B,#FF5C8D_55%,#B4F558)]"
    />
  );
}

export interface SectionRevealProps {
  children: ReactNode;
  className?: string;
  /** Stagger delay in seconds. */
  delay?: number;
}

/**
 * Lightweight scroll reveal wrapper. Animates only opacity and transform
 * (compositor-only properties) and respects reduced-motion preferences.
 */
export function SectionReveal({ children, className, delay = 0 }: SectionRevealProps) {
  const reduced = useReducedMotion();

  if (reduced) {
    return <div className={className}>{children}</div>;
  }

  return (
    <motion.div
      initial={{ opacity: 0, y: 22 }}
      whileInView={{ opacity: 1, y: 0 }}
      viewport={{ once: true, amount: 0.06 }}
      transition={{ duration: 0.65, delay, ease: [0.16, 1, 0.3, 1] }}
      className={className}
      style={{ willChange: 'opacity, transform' }}
    >
      {children}
    </motion.div>
  );
}

export default SectionReveal;

import type { ReactNode } from 'react';
import { MotionConfig } from 'framer-motion';

/**
 * Global Framer Motion configuration. `reducedMotion="user"` disables
 * transform/layout animations automatically whenever the OS requests reduced
 * motion, complementing the CSS media query in index.css.
 */
export function MotionProvider({ children }: { children: ReactNode }) {
  return (
    <MotionConfig reducedMotion="user" transition={{ ease: [0.16, 1, 0.3, 1] }}>
      {children}
    </MotionConfig>
  );
}

export default MotionProvider;

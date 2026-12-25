export interface DottedMatrixEmblemProps {
  size?: number;
  className?: string;
  /** Adds a soft crimson halo behind the emblem. */
  glow?: boolean;
}

const GRID = [7.5, 13.5, 19.5, 25.5];

/**
 * Dotted-matrix geometric mesh emblem (Reference 2): a 4x4 lattice of
 * interconnected nodes with a crimson diagonal shard axis.
 */
export function DottedMatrixEmblem({ size = 32, className = '', glow = false }: DottedMatrixEmblemProps) {
  const dots: { x: number; y: number; hot: boolean; big: boolean }[] = [];
  for (let row = 0; row < GRID.length; row++) {
    for (let col = 0; col < GRID.length; col++) {
      const x = GRID[col];
      const y = GRID[row];
      const hot = (row === 1 && col === 2) || (row === 2 && col === 1);
      const big = (row === 0 && col === 0) || (row === 3 && col === 3) || (row === 1 && col === 1);
      dots.push({ x, y, hot, big });
    }
  }
  const id = `emblem-${glow ? 'glow' : 'flat'}`;

  return (
    <span
      className={['relative inline-grid place-items-center', className].join(' ')}
      style={{ width: size, height: size }}
      aria-hidden="true"
    >
      {glow ? (
        <span
          className="pointer-events-none absolute inset-0 rounded-xl"
          style={{ background: 'radial-gradient(circle at 50% 50%, rgba(255,15,91,0.35), transparent 72%)' }}
        />
      ) : null}
      <svg viewBox="0 0 33 33" width={size} height={size} fill="none" className="relative">
        <defs>
          <linearGradient id={`${id}-tile`} x1="0" y1="0" x2="1" y2="1">
            <stop offset="0" stopColor="#15191c" />
            <stop offset="1" stopColor="#07090b" />
          </linearGradient>
          <linearGradient id={`${id}-shard`} x1="0" y1="0" x2="1" y2="1">
            <stop offset="0" stopColor="#FF2E74" />
            <stop offset="1" stopColor="#FF0F5B" />
          </linearGradient>
        </defs>
        <rect x="0.5" y="0.5" width="32" height="32" rx="9" fill={`url(#${id}-tile)`} stroke="rgba(255,255,255,0.14)" />
        {/* Lattice edges */}
        <g stroke="rgba(255,255,255,0.16)" strokeWidth="0.7">
          {GRID.map((v) => (
            <line key={`h-${v}`} x1={GRID[0]} y1={v} x2={GRID[GRID.length - 1]} y2={v} />
          ))}
          {GRID.map((v) => (
            <line key={`v-${v}`} x1={v} y1={GRID[0]} x2={v} y2={GRID[GRID.length - 1]} />
          ))}
        </g>
        {/* Crimson shard diagonal */}
        <path d="M7.5 25.5 L25.5 7.5" stroke={`url(#${id}-shard)`} strokeWidth="1.3" strokeLinecap="round" />
        <path d="M7.5 19.5 L13.5 25.5" stroke="#FF2E74" strokeOpacity="0.6" strokeWidth="0.9" strokeLinecap="round" />
        {/* Nodes */}
        {dots.map((d, i) => (
          <circle
            key={i}
            cx={d.x}
            cy={d.y}
            r={d.hot ? 2.15 : d.big ? 1.55 : 1.1}
            fill={d.hot ? '#FF2E74' : d.big ? 'rgba(255,255,255,0.88)' : 'rgba(255,255,255,0.48)'}
          />
        ))}
        <circle cx="19.5" cy="13.5" r="4.6" stroke="#FF2E74" strokeOpacity="0.32" strokeWidth="0.7" />
      </svg>
    </span>
  );
}

export interface ShardcraftMarkProps {
  className?: string;
  craftClassName?: string;
  size?: 'sm' | 'md' | 'lg';
}

const MARK_SIZES = {
  sm: 'text-[0.95rem]',
  md: 'text-[1.08rem]',
  lg: 'text-2xl',
} as const;

/** SHARD (white) + CRAFT (crimson) wordmark. */
export function ShardcraftMark({ className = '', craftClassName = 'text-[#FF0F5B]', size = 'md' }: ShardcraftMarkProps) {
  return (
    <span
      className={[
        'sc-display inline-flex items-baseline font-extrabold leading-none tracking-[-0.045em] text-white select-none',
        MARK_SIZES[size],
        className,
      ].join(' ')}
    >
      SHARD<span className={craftClassName}>CRAFT</span>
    </span>
  );
}

export interface IsoChipBadgeProps {
  label: string;
  sublabel?: string;
  accent?: 'crimson' | 'lime' | 'cyan' | 'neutral';
  className?: string;
  /** Rendered pixel width of the badge artwork. */
  size?: number;
}

const ACCENT_COLORS = {
  crimson: { stroke: '#FF2E74', soft: 'rgba(255,46,116,0.42)', glow: 'rgba(255,15,91,0.22)' },
  lime: { stroke: '#B4F558', soft: 'rgba(180,245,88,0.4)', glow: 'rgba(180,245,88,0.16)' },
  cyan: { stroke: '#38BDF8', soft: 'rgba(56,189,248,0.4)', glow: 'rgba(56,189,248,0.16)' },
  neutral: { stroke: '#FFFFFF', soft: 'rgba(255,255,255,0.28)', glow: 'rgba(255,255,255,0.08)' },
} as const;

/**
 * Corner-crosshair isometric wireframe chip badge. Four precision L-brackets
 * and tick marks frame an isometric chip package (substrate, die, bond pins,
 * and luminous circuit traces). Pure SVG — crisp at any DPR.
 */
export function IsoChipBadge({
  label,
  sublabel,
  accent = 'crimson',
  className = '',
  size = 104,
}: IsoChipBadgeProps) {
  const tone = ACCENT_COLORS[accent];
  const uid = `${accent}-${label.replace(/[^a-zA-Z0-9]/g, '')}`;

  return (
    <div className={['pointer-events-none flex flex-col items-center', className].join(' ')} aria-hidden="true">
      <div className="relative" style={{ width: size, height: size }}>
        <span
          className="absolute inset-3 rounded-full blur-2xl"
          style={{ background: `radial-gradient(circle, ${tone.glow}, transparent 70%)` }}
        />
        <svg viewBox="0 0 140 140" width={size} height={size} fill="none" className="relative">
          <defs>
            <linearGradient id={`chip-top-${uid}`} x1="30" y1="34" x2="108" y2="86" gradientUnits="userSpaceOnUse">
              <stop offset="0" stopColor="#1a1f24" />
              <stop offset="1" stopColor="#06080a" />
            </linearGradient>
            <linearGradient id={`chip-die-${uid}`} x1="48" y1="44" x2="92" y2="72" gradientUnits="userSpaceOnUse">
              <stop offset="0" stopColor={tone.stroke} stopOpacity="0.42" />
              <stop offset="0.55" stopColor="#161a1e" />
              <stop offset="1" stopColor="#0a0c0e" />
            </linearGradient>
          </defs>

          {/* Corner brackets + crosshair ticks */}
          <g stroke="rgba(255,255,255,0.56)" strokeWidth="1" strokeLinecap="square">
            <path d="M8 25 V8 H25" />
            <path d="M132 25 V8 H115" />
            <path d="M8 115 V132 H25" />
            <path d="M132 115 V132 H115" />
          </g>
          <g stroke="rgba(255,255,255,0.28)" strokeWidth="0.8">
            <path d="M13 13 L20 20 M20 13 L13 20" />
            <path d="M127 13 L120 20 M120 13 L127 20" />
            <path d="M13 127 L20 120 M20 127 L13 120" />
            <path d="M127 127 L120 120 M120 127 L127 120" />
            <path d="M70 4 V14 M70 126 V136 M4 70 H14 M126 70 H136" />
          </g>
          <circle cx="70" cy="9" r="1.3" fill={tone.stroke} />
          <circle cx="131" cy="70" r="1.3" fill={tone.stroke} />
          <circle cx="70" cy="131" r="1.3" fill={tone.stroke} />
          <circle cx="9" cy="70" r="1.3" fill={tone.stroke} />

          {/* Isometric substrate thickness */}
          <path d="M28 58 L70 82 L112 58 L112 66 L70 90 L28 66 Z" fill="#0b0e11" stroke={tone.soft} strokeWidth="0.85" strokeLinejoin="round" />
          <path d="M28 58 L28 66 L70 90 L70 82" fill="#101418" stroke="rgba(255,255,255,0.18)" strokeWidth="0.7" strokeLinejoin="round" />
          <path d="M112 58 L112 66 L70 90 L70 82" fill="#06080a" stroke={tone.soft} strokeWidth="0.7" strokeLinejoin="round" />

          {/* Substrate top plane */}
          <path d="M70 26 L112 50 L70 74 L28 50 Z" fill={`url(#chip-top-${uid})`} stroke={tone.soft} strokeWidth="0.95" strokeLinejoin="round" />

          {/* Bond pins along the two front edges */}
          <g stroke={tone.stroke} strokeWidth="0.95" strokeLinecap="round" opacity="0.82">
            {[0.15, 0.28, 0.41, 0.54, 0.67, 0.8].map((t) => {
              const x = 28 + (70 - 28) * t;
              const y = 50 + (74 - 50) * t;
              return <line key={`pin-l-${t}`} x1={x} y1={y} x2={x} y2={y + 6} />;
            })}
            {[0.15, 0.28, 0.41, 0.54, 0.67, 0.8].map((t) => {
              const x = 70 + (112 - 70) * t;
              const y = 74 - (74 - 50) * t;
              return <line key={`pin-r-${t}`} x1={x} y1={y} x2={x} y2={y + 6} />;
            })}
          </g>

          {/* Die package */}
          <path d="M70 38 L91 50 L70 62 L49 50 Z" fill="#050607" stroke={tone.stroke} strokeWidth="0.9" strokeLinejoin="round" />
          <path d="M70 41 L87 50.5 L70 60 L53 50.5 Z" fill={`url(#chip-die-${uid})`} stroke="rgba(255,255,255,0.22)" strokeWidth="0.6" />
          <path d="M70 46 L79 51.5 L70 57 L61 51.5 Z" fill={tone.stroke} fillOpacity="0.65" />
          <path d="M70 46 V57 M61 51.5 H79" stroke="rgba(255,255,255,0.38)" strokeWidth="0.5" />

          {/* Die side walls */}
          <path d="M49 50 L70 62 L70 67 L49 55 Z" fill="#0d1013" stroke={tone.soft} strokeWidth="0.65" strokeLinejoin="round" />
          <path d="M91 50 L70 62 L70 67 L91 55 Z" fill="#07090b" stroke={tone.soft} strokeWidth="0.65" strokeLinejoin="round" />

          {/* Circuit traces */}
          <g stroke={tone.stroke} strokeWidth="0.7" strokeLinecap="round" opacity="0.78">
            <path d="M70 38 V32 M91 50 L101 44.5 L106 47.5" />
            <path d="M49 50 L39 44.5 L34 47.5" />
            <path d="M70 62 V68" />
            <path d="M57 56 L47 61.5 L42 58.8" />
            <path d="M83 56 L93 61.5 L98 58.8" />
          </g>
          <g fill={tone.stroke}>
            <circle cx="106" cy="47.5" r="1.5" />
            <circle cx="34" cy="47.5" r="1.5" />
            <circle cx="42" cy="58.8" r="1.4" />
            <circle cx="98" cy="58.8" r="1.4" />
            <circle cx="70" cy="32" r="1.3" />
          </g>

          {/* Luminous pulse along die edge */}
          <circle r="1.6" fill="#FFFFFF">
            <animateMotion dur="3.2s" repeatCount="indefinite" path="M49 50 L70 62 L91 50" />
            <animate attributeName="opacity" values="0.25;1;0.25" dur="3.2s" repeatCount="indefinite" />
          </circle>
        </svg>
      </div>
      <div className="-mt-1 flex flex-col items-center gap-0.5 rounded-full border border-white/[0.09] bg-[#07090b]/90 px-2.5 py-1 backdrop-blur-xl">
        <span className="sc-mono-caps whitespace-nowrap text-[8.5px] text-white/72">{label}</span>
        {sublabel ? <span className="sc-mono whitespace-nowrap text-[8px] text-white/35">{sublabel}</span> : null}
      </div>
    </div>
  );
}

export default IsoChipBadge;

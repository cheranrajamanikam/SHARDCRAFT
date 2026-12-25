export interface EcosystemItem {
  name: string;
  detail: string;
  kind: 'compiler' | 'network' | 'runtime' | 'tooling';
}

export const ECOSYSTEM_ITEMS: EcosystemItem[] = [
  { name: 'OpenXLA', detail: 'Compiler stack', kind: 'compiler' },
  { name: 'Shardy', detail: 'SPMD propagation', kind: 'compiler' },
  { name: 'StableHLO', detail: 'Portable IR', kind: 'compiler' },
  { name: 'NCCL PAT/NVLS', detail: 'Collective transport', kind: 'network' },
  { name: 'NVLink 5', detail: '1.8 TB/s per GPU', kind: 'network' },
  { name: 'TPU ICI', detail: '3D torus links', kind: 'network' },
  { name: 'InfiniBand XDR', detail: '400 Gb/s rail', kind: 'network' },
  { name: 'Three.js', detail: 'WebGL cockpit', kind: 'runtime' },
  { name: 'Perfetto', detail: 'Trace export', kind: 'tooling' },
  { name: 'Go', detail: 'Simulation core', kind: 'runtime' },
];

const KIND_GLYPHS: Record<EcosystemItem['kind'], string> = {
  compiler: 'M2 8h4l2-4 2 8 2-4h4',
  network: 'M2 8h3m2 0h2m2 0h5M5 3v10m6-10v10',
  runtime: 'M8 2l5 3v6l-5 3-5-3V5z',
  tooling: 'M3 11l3-6 3 4 2-2 2 4z',
};

function Glyph({ kind }: { kind: EcosystemItem['kind'] }) {
  return (
    <svg viewBox="0 0 16 16" className="size-4 shrink-0" fill="none" aria-hidden="true">
      <path
        d={KIND_GLYPHS[kind]}
        stroke="currentColor"
        strokeWidth="1.25"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

/**
 * Monochrome frontier infrastructure strip. Ten open-stack and accelerator
 * fabric marks rendered as a crisp hairline matrix that warms to crimson on
 * hover. Labels stay at AAA contrast against obsidian.
 */
export function EcosystemStrip() {
  return (
    <section id="ecosystem" className="relative border-b border-white/[0.06] bg-[#060709]" aria-label="Frontier accelerator ecosystem">
      <div className="mx-auto max-w-[1320px] px-5 sm:px-8">
        <div className="flex flex-col gap-4 border-b border-white/[0.055] py-6 sm:flex-row sm:items-center sm:justify-between">
          <p className="sc-mono-caps text-white/38">Built on the open frontier stack</p>
          <p className="sc-mono text-[10.5px] tracking-[0.04em] text-white/28">
            StableHLO → Shardy → collective lowering → exact cycle trace
          </p>
        </div>

        <ul className="grid grid-cols-2 divide-x divide-y divide-white/[0.055] border-white/[0.055] sm:grid-cols-3 lg:grid-cols-5">
          {ECOSYSTEM_ITEMS.map((item, index) => (
            <li
              key={item.name}
              className={[
                'group relative flex items-center gap-3 px-3 py-5 transition-colors duration-300 hover:bg-white/[0.025] sm:px-5',
                index < 2 ? 'border-t border-white/[0.055]' : '',
                index % 2 === 0 ? 'border-l border-white/[0.055]' : '',
                'sm:border-l sm:border-white/[0.055]',
                index === 0 ? 'sm:border-l-0' : '',
              ].join(' ')}
            >
              <span className="text-white/34 transition-colors duration-300 group-hover:text-[#FF5C8D]">
                <Glyph kind={item.kind} />
              </span>
              <span className="min-w-0">
                <span className="sc-display block truncate text-[13.5px] font-bold tracking-[-0.025em] text-white/78 transition-colors duration-300 group-hover:text-white">
                  {item.name}
                </span>
                <span className="mt-0.5 block truncate text-[10.5px] text-white/32">{item.detail}</span>
              </span>
              <span
                aria-hidden="true"
                className="ml-auto hidden h-6 w-px bg-gradient-to-b from-transparent via-white/12 to-transparent opacity-0 transition-opacity group-hover:opacity-100 xl:block"
              />
            </li>
          ))}
        </ul>
      </div>
    </section>
  );
}

export default EcosystemStrip;

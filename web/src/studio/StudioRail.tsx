import {
  Activity,
  Code2,
  Download,
  FlaskConical,
  GanttChartSquare,
  LayoutGrid,
} from 'lucide-react';
import type { LucideIcon } from 'lucide-react';
import { STUDIO_VIEW_LABELS, STUDIO_VIEW_ORDER } from './types';
import type { StudioView } from './types';

interface RailItem {
  id: StudioView;
  icon: LucideIcon;
  shortcut?: string;
  accent: string;
}

const RAIL_ITEMS: RailItem[] = [
  { id: 'mesh', icon: LayoutGrid, shortcut: '1', accent: '#FF2E74' },
  { id: 'gantt', icon: GanttChartSquare, shortcut: '2', accent: '#38BDF8' },
  { id: 'shardy', icon: Code2, shortcut: '3', accent: '#B4F558' },
  { id: 'collectives', icon: Activity, shortcut: '4', accent: '#A855F7' },
  { id: 'chaos', icon: FlaskConical, shortcut: '5', accent: '#F59E0B' },
  { id: 'export', icon: Download, shortcut: 'E', accent: '#E5E7EB' },
];

export interface StudioRailProps {
  active: StudioView;
  onChange: (view: StudioView) => void;
}

/**
 * Floating slim left icon rail (Reference 2). Active items get a glowing
 * crimson pill and an edge indicator; hover/focus reveals a mono tooltip with
 * keyboard shortcut. Mobile gets a bottom dock with the same controls.
 */
export function StudioRail({ active, onChange }: StudioRailProps) {
  return (
    <>
      <nav
        aria-label="Studio views"
        className="fixed left-2.5 top-1/2 z-40 hidden -translate-y-1/2 flex-col items-center gap-1.5 rounded-[1.6rem] border border-white/[0.08] bg-[#080a0d]/88 p-1.5 shadow-[0_34px_80px_-34px_rgba(0,0,0,1),inset_0_1px_0_rgba(255,255,255,0.07)] backdrop-blur-2xl md:flex"
      >
        <span className="mb-1 grid size-9 place-items-center rounded-xl border border-[#FF2E74]/25 bg-[#FF0F5B]/10" aria-hidden="true">
          <span className="size-2.5 rotate-45 rounded-[2px] bg-gradient-to-br from-[#FF5C8D] to-[#FF0F5B] shadow-[0_0_14px_rgba(255,15,91,0.9)]" />
        </span>

        {RAIL_ITEMS.map((item) => {
          const isActive = item.id === active;
          const label = STUDIO_VIEW_LABELS[item.id];
          const Icon = item.icon;
          return (
            <div key={item.id} className="group relative">
              <button
                type="button"
                onClick={() => onChange(item.id)}
                aria-label={`${label}${item.shortcut ? ` (${item.shortcut})` : ''}`}
                aria-pressed={isActive}
                className={[
                  'relative grid size-10 place-items-center rounded-2xl transition-all duration-300 outline-none',
                  isActive
                    ? 'bg-[#15191d] text-white shadow-[inset_0_1px_0_rgba(255,255,255,0.09)]'
                    : 'text-white/38 hover:bg-white/[0.055] hover:text-white/80',
                ].join(' ')}
              >
                {isActive ? (
                  <span
                    aria-hidden="true"
                    className="absolute -left-[7px] h-5 w-[3px] rounded-full bg-[#FF2E74] shadow-[0_0_12px_rgba(255,46,116,0.95)]"
                  />
                ) : null}
                <Icon
                  size={17}
                  strokeWidth={isActive ? 2.2 : 1.8}
                  style={isActive ? { color: item.accent } : undefined}
                />
                {isActive ? (
                  <span
                    aria-hidden="true"
                    className="absolute inset-0 rounded-2xl border"
                    style={{ borderColor: `${item.accent}38`, boxShadow: `inset 0 0 16px ${item.accent}14` }}
                  />
                ) : null}
              </button>

              {/* Hover / focus tooltip */}
              <span
                role="tooltip"
                className="pointer-events-none absolute left-[calc(100%+14px)] top-1/2 z-50 flex -translate-y-1/2 translate-x-[-6px] items-center gap-2 whitespace-nowrap rounded-xl border border-white/[0.09] bg-[#0b0e11]/96 px-3 py-1.5 text-[11.5px] font-medium text-white/86 opacity-0 shadow-[0_16px_44px_-16px_rgba(0,0,0,0.95)] backdrop-blur-xl transition-all duration-200 group-hover:translate-x-0 group-hover:opacity-100 group-focus-within:translate-x-0 group-focus-within:opacity-100"
              >
                {label}
                {item.shortcut ? (
                  <kbd className="sc-mono rounded-md border border-white/10 bg-white/[0.06] px-1.5 py-0.5 text-[8.5px] text-white/45">
                    {item.shortcut}
                  </kbd>
                ) : null}
              </span>
            </div>
          );
        })}

        <span className="my-1 h-px w-6 bg-white/[0.08]" aria-hidden="true" />
        <span className="sc-mono-caps pb-1 text-[7px] tracking-[0.18em] text-white/22">v1</span>
      </nav>

      {/* Mobile bottom dock */}
      <nav
        aria-label="Studio views"
        className="fixed inset-x-3 bottom-3 z-40 flex items-center justify-around rounded-2xl border border-white/[0.09] bg-[#080a0d]/92 px-1.5 py-1.5 shadow-[0_24px_60px_-20px_rgba(0,0,0,1)] backdrop-blur-2xl md:hidden"
      >
        {RAIL_ITEMS.slice(0, 5).map((item) => {
          const isActive = item.id === active;
          const Icon = item.icon;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => onChange(item.id)}
              aria-label={STUDIO_VIEW_LABELS[item.id]}
              aria-pressed={isActive}
              className={[
                'grid size-10 place-items-center rounded-xl transition-colors outline-none',
                isActive ? 'bg-[#171b20] text-white' : 'text-white/40 hover:text-white/75',
              ].join(' ')}
            >
              <Icon size={17} strokeWidth={isActive ? 2.2 : 1.8} style={isActive ? { color: item.accent } : undefined} />
            </button>
          );
        })}
      </nav>
    </>
  );
}

export const RAIL_VIEW_ORDER = STUDIO_VIEW_ORDER;
export default StudioRail;

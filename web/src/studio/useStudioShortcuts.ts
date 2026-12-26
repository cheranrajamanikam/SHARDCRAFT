import { useEffect, useRef } from 'react';
import type { StudioView } from './types';

/** Digit keys 1-5 map to the first five cockpit views in rail order. */
export const SHORTCUT_VIEW_KEYS: Record<string, StudioView> = {
  '1': 'mesh',
  '2': 'gantt',
  '3': 'shardy',
  '4': 'collectives',
  '5': 'chaos',
};

export interface ShortcutHint {
  keys: string[];
  label: string;
}

export const SHORTCUT_HINTS: ShortcutHint[] = [
  { keys: ['Space'], label: 'Play / pause' },
  { keys: ['1-5'], label: 'Switch view' },
  { keys: ['R'], label: 'Reset camera' },
  { keys: ['C'], label: 'Chaos drawer' },
];

export interface StudioShortcutHandlers {
  onTogglePlay: () => void;
  onSelectView: (view: StudioView) => void;
  onResetCamera: () => void;
  onToggleChaos: () => void;
  /** Disable global shortcuts while a modal owns focus (e.g. scorecard). */
  disabled?: boolean;
}

/** True when a keyboard event originates inside an editable control. */
export function isEditableTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  const tag = target.tagName;
  if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return true;
  if (target.isContentEditable) return true;
  const role = target.getAttribute('role');
  return role === 'textbox' || role === 'combobox' || role === 'searchbox' || role === 'slider';
}

/** True for buttons/links that natively handle Space/Enter activation. */
function isActivatableTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  return Boolean(target.closest('button, a[href], [role="button"], [role="switch"], [role="tab"]'));
}

/**
 * Global Studio keyboard shortcuts:
 *   Space  -> toggle packet playback (play / pause)
 *   1-5    -> switch cockpit views (3D Cluster, Gantt, Shardy IR, Collectives, Chaos)
 *   R      -> reset camera preset
 *   C      -> toggle the Chaos injection drawer
 *
 * Shortcuts are ignored while typing into inputs/selects/sliders, while a
 * modifier key is held, or when a modal disables them. Handlers are read via
 * ref so re-rendering the cockpit never re-registers the window listener.
 */
export function useStudioShortcuts(handlers: StudioShortcutHandlers): void {
  const ref = useRef(handlers);
  ref.current = handlers;

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (ref.current.disabled) return;
      if (event.defaultPrevented || event.repeat) return;
      if (event.metaKey || event.ctrlKey || event.altKey) return;
      if (isEditableTarget(event.target)) return;

      const isSpace = event.code === 'Space' || event.key === ' ' || event.key === 'Spacebar';
      if (isSpace) {
        if (isActivatableTarget(event.target)) return;
        event.preventDefault();
        ref.current.onTogglePlay();
        return;
      }

      const view = SHORTCUT_VIEW_KEYS[event.key];
      if (view) {
        event.preventDefault();
        ref.current.onSelectView(view);
        return;
      }

      const key = event.key.toLowerCase();
      if (key === 'r') {
        event.preventDefault();
        ref.current.onResetCamera();
        return;
      }
      if (key === 'c') {
        event.preventDefault();
        ref.current.onToggleChaos();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);
}

export default useStudioShortcuts;

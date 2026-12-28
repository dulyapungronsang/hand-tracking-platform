import { useEffect } from 'react';

export interface HotkeyDefinition {
  key: string;
  label: string;
  group: 'SAFETY' | 'NAVIGATION' | 'VIEWPORT' | 'PLAYBACK';
  danger?: boolean;
}

/**
 * Shared hotkey registry — rendered directly by HotkeyCheatsheetModal so
 * displayed bindings can never drift from actual event handlers.
 */
export const WORKSTATION_HOTKEYS: ReadonlyArray<HotkeyDefinition> = [
  {
    key: 'ESC',
    label: 'Hardware E-STOP (when ARMED) / Close Modal',
    group: 'SAFETY',
    danger: true,
  },
  { key: 'Ctrl+K / ⌘K', label: 'Toggle Command Palette', group: 'NAVIGATION' },
  { key: '1 / 2 / 3', label: 'SANDBOX / ROBOT TWIN / SIDE-BY-SIDE', group: 'NAVIGATION' },
  { key: 'Tab', label: 'Clean Viewport (toggle Inspector + Dock)', group: 'NAVIGATION' },
  { key: 'B', label: 'Toggle Bottom Telemetry Dock', group: 'VIEWPORT' },
  { key: 'G', label: 'Toggle Target Ghost', group: 'VIEWPORT' },
  { key: 'X', label: 'Toggle X-Ray Chassis / Zero-G', group: 'VIEWPORT' },
  { key: 'R', label: 'Reset Active Scene / Table Objects', group: 'VIEWPORT' },
  { key: 'Space', label: 'Play / Pause Benchmark Replay', group: 'PLAYBACK' },
  { key: '?', label: 'Toggle Hotkey Cheatsheet', group: 'NAVIGATION' },
];

export interface UseWorkstationHotkeysOptions {
  hardwareArmed: boolean;
  paletteOpen: boolean;
  onTriggerEStop: () => void;
  onCloseTopModal: () => void;
  onTogglePalette: () => void;
  onToggleCheatsheet: () => void;
  onSetViewMode: (mode: 'SANDBOX' | 'ROBOT_TWIN' | 'SIDE_BY_SIDE') => void;
  onToggleCleanViewport: () => void;
  onToggleBottomDock: () => void;
  onToggleGhost: () => void;
  onToggleXRayOrZeroG: () => void;
  onResetScene: () => void;
  onToggleReplay?: () => void;
}

function isEditableTarget(el: EventTarget | null): boolean {
  if (!(el instanceof HTMLElement)) return false;
  const tag = el.tagName;
  return (
    tag === 'INPUT' ||
    tag === 'TEXTAREA' ||
    tag === 'SELECT' ||
    el.isContentEditable
  );
}

/**
 * Unified Workstation Hotkey Manager with absolute capture-phase
 * `Escape -> E-STOP` priority even when typing inside inputs or CommandPalette.
 */
export function useWorkstationHotkeys(opts: UseWorkstationHotkeysOptions): void {
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      // PRIORITY 1: Absolute Escape -> Hardware E-STOP in capture phase
      if (e.key === 'Escape') {
        if (opts.hardwareArmed) {
          e.preventDefault();
          e.stopPropagation();
          opts.onTriggerEStop();
          return;
        }
        e.preventDefault();
        opts.onCloseTopModal();
        return;
      }

      // Ctrl+K / Cmd+K always toggles Command Palette
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        opts.onTogglePalette();
        return;
      }

      // Ignore all other shortcuts while typing or while CommandPalette is capturing input
      if (opts.paletteOpen || isEditableTarget(e.target)) return;
      if (e.ctrlKey || e.metaKey || e.altKey) return;

      const k = e.key.toLowerCase();
      if (k === '1') {
        opts.onSetViewMode('SANDBOX');
      } else if (k === '2') {
        opts.onSetViewMode('ROBOT_TWIN');
      } else if (k === '3') {
        opts.onSetViewMode('SIDE_BY_SIDE');
      } else if (e.key === 'Tab') {
        e.preventDefault();
        opts.onToggleCleanViewport();
      } else if (k === 'b') {
        opts.onToggleBottomDock();
      } else if (k === 'g') {
        opts.onToggleGhost();
      } else if (k === 'x') {
        opts.onToggleXRayOrZeroG();
      } else if (k === 'r') {
        opts.onResetScene();
      } else if (e.key === ' ' && opts.onToggleReplay) {
        e.preventDefault();
        opts.onToggleReplay();
      } else if (e.key === '?') {
        e.preventDefault();
        opts.onToggleCheatsheet();
      }
    };

    window.addEventListener('keydown', onKeyDown, { capture: true });
    return () => window.removeEventListener('keydown', onKeyDown, { capture: true });
  }, [opts]);
}

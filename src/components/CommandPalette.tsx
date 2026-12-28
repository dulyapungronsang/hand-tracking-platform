import { useEffect, useMemo, useRef, useState } from 'react';
import { WORKSTATION_HOTKEYS } from '../hooks/useWorkstationHotkeys';

export interface CommandPaletteItem {
  id: string;
  group:
    | 'PRESETS'
    | 'WORKSPACES'
    | 'CALIBRATION & SETUP'
    | 'ROBOT & SAFETY'
    | 'SANDBOX & TOOLS';
  label: string;
  stateBadge?: string;
  shortcut?: string;
  danger?: boolean;
  onExecute: () => void;
}

export interface CommandPaletteProps {
  open: boolean;
  onClose: () => void;
  items: CommandPaletteItem[];
}

function fuzzyMatch(query: string, text: string): boolean {
  const q = query.trim().toLowerCase();
  if (!q) return true;
  const hay = text.toLowerCase();
  const tokens = q.split(/\s+/);
  return tokens.every((tok) => hay.includes(tok));
}

export default function CommandPalette({
  open,
  onClose,
  items,
}: CommandPaletteProps) {
  const [query, setQuery] = useState('');
  const [activeIdx, setActiveIdx] = useState(0);
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (!open) return;
    setQuery('');
    setActiveIdx(0);
    window.setTimeout(() => inputRef.current?.focus(), 10);
  }, [open]);

  const filtered = useMemo(
    () =>
      items.filter((it) => fuzzyMatch(query, `${it.group} ${it.label}`)),
    [items, query]
  );

  useEffect(() => {
    if (activeIdx >= filtered.length) {
      setActiveIdx(0);
    }
  }, [filtered.length, activeIdx]);

  if (!open) return null;

  const handleKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if (e.key === 'ArrowDown') {
      e.preventDefault();
      if (filtered.length > 0) setActiveIdx((i) => (i + 1) % filtered.length);
    } else if (e.key === 'ArrowUp') {
      e.preventDefault();
      if (filtered.length > 0)
        setActiveIdx((i) => (i - 1 + filtered.length) % filtered.length);
    } else if (e.key === 'Enter') {
      e.preventDefault();
      const target = filtered[activeIdx];
      if (target) {
        target.onExecute();
        onClose();
      }
    }
  };

  // Group filtered items preserving order
  const groups: Array<{ name: string; entries: Array<{ item: CommandPaletteItem; flatIdx: number }> }> = [];
  filtered.forEach((item, flatIdx) => {
    let grp = groups.find((g) => g.name === item.group);
    if (!grp) {
      grp = { name: item.group, entries: [] };
      groups.push(grp);
    }
    grp.entries.push({ item, flatIdx });
  });

  return (
    <div
      className="fixed inset-0 z-50 flex items-start justify-center bg-black/70 px-4 pt-20 font-mono"
      onClick={onClose}
    >
      <div
        className="hud-panel flex w-full max-w-[540px] flex-col overflow-hidden shadow-2xl"
        style={{ backgroundColor: 'var(--bg-chassis)' }}
        onClick={(e) => e.stopPropagation()}
      >
        <div
          className="flex items-center gap-2 px-3 py-2"
          style={{ borderBottom: '1px solid var(--line-default)' }}
        >
          <span className="text-[11px]" style={{ color: 'var(--sig-cyan)' }}>
            ⌘K
          </span>
          <input
            ref={inputRef}
            type="text"
            value={query}
            onChange={(e) => {
              setQuery(e.target.value);
              setActiveIdx(0);
            }}
            onKeyDown={handleKeyDown}
            placeholder="Search presets, workspaces, calibration, robot actions..."
            className="w-full bg-transparent text-xs text-[var(--ink-primary)] placeholder:text-[var(--ink-muted)] focus:outline-none"
          />
          <button
            type="button"
            onClick={onClose}
            className="rounded border border-[var(--line-default)] px-1.5 py-0.5 text-[9px] text-[var(--ink-muted)] hover:text-[var(--ink-primary)]"
          >
            ESC
          </button>
        </div>

        <div className="hud-scroll max-h-[360px] overflow-y-auto p-1.5">
          {filtered.length === 0 ? (
            <div className="px-3 py-6 text-center text-[10px] text-[var(--ink-muted)]">
              No matching commands.
            </div>
          ) : (
            groups.map((grp) => (
              <div key={grp.name} className="mb-1.5">
                <div className="hud-label px-2 py-1">{grp.name}</div>
                {grp.entries.map(({ item, flatIdx }) => {
                  const selected = flatIdx === activeIdx;
                  return (
                    <button
                      key={item.id}
                      type="button"
                      onMouseEnter={() => setActiveIdx(flatIdx)}
                      onClick={() => {
                        item.onExecute();
                        onClose();
                      }}
                      className="flex w-full items-center justify-between gap-2 rounded px-2.5 py-1.5 text-left text-[11px] transition-colors duration-75"
                      style={{
                        backgroundColor: selected
                          ? item.danger
                            ? 'rgba(239, 68, 68, 0.16)'
                            : 'rgba(34, 211, 238, 0.12)'
                          : 'transparent',
                        color: item.danger
                          ? '#f87171'
                          : selected
                            ? 'var(--ink-primary)'
                            : 'var(--ink-secondary)',
                      }}
                    >
                      <span className="truncate">{item.label}</span>
                      <span className="flex shrink-0 items-center gap-1.5">
                        {item.stateBadge && (
                          <span className="rounded border border-[var(--line-default)] bg-[var(--bg-panel)] px-1.5 py-0.5 text-[8px] font-semibold text-[var(--sig-cyan)]">
                            {item.stateBadge}
                          </span>
                        )}
                        {item.shortcut && (
                          <kbd className="rounded border border-[var(--line-default)] bg-[var(--bg-control)] px-1.5 py-0.5 text-[9px] text-[var(--ink-muted)]">
                            {item.shortcut}
                          </kbd>
                        )}
                      </span>
                    </button>
                  );
                })}
              </div>
            ))
          )}
        </div>
      </div>
    </div>
  );
}

export function HotkeyCheatsheetModal({
  open,
  onClose,
}: {
  open: boolean;
  onClose: () => void;
}) {
  if (!open) return null;
  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 font-mono"
      onClick={onClose}
    >
      <div
        className="hud-panel w-full max-w-[460px] overflow-hidden shadow-2xl"
        style={{ backgroundColor: 'var(--bg-chassis)' }}
        onClick={(e) => e.stopPropagation()}
      >
        <div
          className="flex items-center justify-between px-4 py-2.5"
          style={{ borderBottom: '1px solid var(--line-default)' }}
        >
          <span className="text-xs font-semibold tracking-wider text-[var(--ink-primary)]">
            Keyboard Shortcuts
          </span>
          <button type="button" onClick={onClose} className="hud-btn px-2 py-0.5 text-[10px]">
            ✕
          </button>
        </div>

        <div className="space-y-3 p-4">
          <div className="rounded border border-rose-500/50 bg-rose-950/40 px-3 py-2 text-[10px] text-rose-200">
            <strong>ESCAPE PRIORITY:</strong> Whenever Hardware HIL is{' '}
            <strong>ARMED</strong> or <strong>SOFT_START</strong>, pressing{' '}
            <kbd className="rounded bg-rose-900 px-1">ESC</kbd> immediately triggers
            Hard E-STOP — even while typing inside the Command Palette.
          </div>

          <div className="grid grid-cols-1 gap-1.5 sm:grid-cols-2">
            {WORKSTATION_HOTKEYS.map((hk) => (
              <div
                key={hk.key}
                className="flex items-center justify-between gap-2 rounded border border-[var(--line-subtle)] bg-[var(--bg-panel)] px-2.5 py-1.5 text-[10px]"
              >
                <span
                  className={
                    hk.danger ? 'text-rose-300' : 'text-[var(--ink-secondary)]'
                  }
                >
                  {hk.label}
                </span>
                <kbd className="hud-value shrink-0 rounded border border-[var(--line-default)] bg-[var(--bg-control)] px-1.5 py-0.5 text-[9px] text-[var(--ink-primary)]">
                  {hk.key}
                </kbd>
              </div>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}

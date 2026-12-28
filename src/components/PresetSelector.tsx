import { useEffect, useRef, useState } from 'react';
import {
  WORKSTATION_PRESETS,
  type PresetId,
} from '../config/workstationPresets';
import { useI18n } from '../i18n/I18nContext';
import type { TranslationKey } from '../i18n/translations';

export interface PresetSelectorProps {
  activePresetId: PresetId;
  isCustom: boolean;
  diffCount: number;
  onSelectPreset: (presetId: PresetId) => void;
}

/**
 * Compact dark matte Zone A preset switcher with manual `CUSTOM (+N)` diff badge
 * and 1-click Reset to Preset. Never auto-arms hardware or locks manual controls.
 */
export default function PresetSelector({
  activePresetId,
  isCustom,
  diffCount,
  onSelectPreset,
}: PresetSelectorProps) {
  const { t } = useI18n();
  const [open, setOpen] = useState(false);
  const rootRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!open) return;
    const onDocClick = (e: MouseEvent) => {
      if (rootRef.current && !rootRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    window.addEventListener('mousedown', onDocClick);
    return () => window.removeEventListener('mousedown', onDocClick);
  }, [open]);

  const labelKey = `presets.${activePresetId}.label` as TranslationKey;

  return (
    <div ref={rootRef} className="relative">
      <button
        type="button"
        onClick={() => setOpen((p) => !p)}
        className="hud-btn h-7 gap-1.5 px-2.5 text-[11px]"
        title={t('presets.safetyNote')}
      >
        <span style={{ color: 'var(--sig-cyan)' }}>{t(labelKey)}</span>
        {isCustom && (
          <span
            className="rounded px-1 py-0.5 text-[8px] font-bold"
            style={{
              backgroundColor: 'rgba(245, 158, 11, 0.16)',
              color: 'var(--sig-caution)',
              border: '1px solid rgba(245, 158, 11, 0.45)',
            }}
          >
            {t('presets.custom', { count: diffCount })}
          </span>
        )}
        <span className="text-[var(--ink-muted)]">{open ? '▲' : '▼'}</span>
      </button>

      {open && (
        <div
          className="hud-panel absolute right-0 top-9 z-40 w-72 overflow-hidden p-1.5 shadow-2xl"
          style={{ backgroundColor: 'var(--bg-chassis)' }}
        >
          <div className="mb-1 flex items-center justify-between px-1.5 py-1">
            <span className="hud-label">{t('presets.title')}</span>
            {isCustom && (
              <button
                type="button"
                onClick={() => {
                  onSelectPreset(activePresetId);
                  setOpen(false);
                }}
                className="hud-btn py-0.5 text-[9px]"
                style={{ color: 'var(--sig-caution)' }}
              >
                {t('presets.reset')}
              </button>
            )}
          </div>

          <div className="flex flex-col gap-1">
            {WORKSTATION_PRESETS.map((preset) => {
              const selected = preset.id === activePresetId;
              return (
                <button
                  key={preset.id}
                  type="button"
                  onClick={() => {
                    onSelectPreset(preset.id);
                    setOpen(false);
                  }}
                  className="flex flex-col gap-0.5 rounded px-2 py-1.5 text-left transition-colors duration-75"
                  style={{
                    backgroundColor: selected
                      ? 'rgba(34, 211, 238, 0.1)'
                      : 'var(--bg-panel)',
                    border: selected
                      ? '1px solid rgba(34, 211, 238, 0.5)'
                      : '1px solid var(--line-subtle)',
                  }}
                >
                  <div className="flex items-center justify-between gap-2 text-[11px]">
                    <span className="font-semibold text-[var(--ink-primary)]">
                      {t(`presets.${preset.id}.label` as TranslationKey)}
                    </span>
                    <span className="flex items-center gap-1 text-[9px]">
                      <span
                        className="rounded px-1 py-0.5"
                        style={{
                          backgroundColor: 'var(--bg-control)',
                          color: selected
                            ? 'var(--sig-cyan)'
                            : 'var(--ink-secondary)',
                        }}
                      >
                        {t(`presets.${preset.id}.badge` as TranslationKey)}
                      </span>
                      {selected && !isCustom && (
                        <span style={{ color: 'var(--sig-nominal)' }}>●</span>
                      )}
                    </span>
                  </div>
                  <div className="text-[10px] leading-snug text-[var(--ink-secondary)]">
                    {t(`presets.${preset.id}.summary` as TranslationKey)}
                  </div>
                </button>
              );
            })}
          </div>
          <div className="mt-1.5 border-t border-[var(--line-subtle)] px-1.5 pt-1 text-[9px] text-[var(--ink-muted)]">
            {t('presets.safetyNote')}
          </div>
        </div>
      )}
    </div>
  );
}

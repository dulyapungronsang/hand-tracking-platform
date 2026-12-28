import { useEffect, useRef, useState } from 'react';
import type {
  HealthCategory,
  HealthFixActionId,
  HealthReport,
} from '../utils/systemHealthDoctor';
import { useI18n } from '../i18n/I18nContext';

export interface HealthDoctorPopoverProps {
  report: HealthReport;
  onExecuteFix: (actionId: HealthFixActionId) => void;
}

const CATEGORIES: ReadonlyArray<{ id: HealthCategory; label: string }> = [
  { id: 'NETWORK', label: 'Network' },
  { id: 'CALIBRATION', label: 'Calibration' },
  { id: 'TRACKING', label: 'Tracking' },
  { id: 'COMPUTE', label: 'Compute' },
  { id: 'ROBOT', label: 'Robot Safety' },
];

export default function HealthDoctorPopover({
  report,
  onExecuteFix,
}: HealthDoctorPopoverProps) {
  const { t } = useI18n();
  const [open, setOpen] = useState(false);
  const rootRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!open) return;
    const onOutside = (e: MouseEvent) => {
      if (rootRef.current && !rootRef.current.contains(e.target as Node)) {
        setOpen(false);
      }
    };
    window.addEventListener('mousedown', onOutside);
    return () => window.removeEventListener('mousedown', onOutside);
  }, [open]);

  const badgeCls =
    report.overallStatus === 'ERROR'
      ? 'hud-badge-critical'
      : report.overallStatus === 'WARN'
        ? 'hud-badge-caution'
        : 'hud-badge-nominal';

  const dotColor =
    report.overallStatus === 'ERROR'
      ? 'var(--sig-critical)'
      : report.overallStatus === 'WARN'
        ? 'var(--sig-caution)'
        : 'var(--sig-nominal)';

  const pillLabel =
    report.errorCount > 0
      ? `${report.errorCount} ERR`
      : report.warnCount > 0
        ? `${report.warnCount} WARN`
        : t('common.nominal');

  return (
    <div ref={rootRef} className="relative">
      <button
        type="button"
        onClick={() => setOpen((p) => !p)}
        className={`${badgeCls} h-7 cursor-pointer px-2 text-[9px] uppercase tracking-wider`}
        title="System Health Doctor — click for plain-language diagnostics & 1-click fixes"
      >
        <span
          className="inline-block h-1.5 w-1.5 rounded-full"
          style={{ backgroundColor: dotColor }}
        />
        <span>{pillLabel}</span>
      </button>

      {open && (
        <div
          className="hud-panel absolute right-0 top-8 z-50 w-[360px] max-w-[92vw] overflow-hidden p-3 font-mono shadow-2xl"
          style={{ backgroundColor: 'var(--bg-chassis)' }}
        >
          <div className="mb-2 flex items-center justify-between border-b border-[var(--line-subtle)] pb-1.5">
            <span className="hud-label" style={{ color: 'var(--sig-cyan)' }}>
              {t('health.title')}
            </span>
            <button
              type="button"
              onClick={() => setOpen(false)}
              className="text-[10px] text-[var(--ink-muted)] hover:text-[var(--ink-primary)]"
            >
              ✕
            </button>
          </div>

          {report.diagnostics.length === 0 ? (
            <div className="space-y-1.5">
              <div className="text-[11px] text-emerald-300">
                {t('health.allOk')}
              </div>
              <div className="grid grid-cols-2 gap-1.5 pt-1">
                {CATEGORIES.map((c) => (
                  <div
                    key={c.id}
                    className="flex items-center justify-between rounded border border-[var(--line-subtle)] bg-[var(--bg-panel)] px-2 py-1 text-[9px]"
                  >
                    <span className="text-[var(--ink-secondary)]">{c.label}</span>
                    <span style={{ color: 'var(--sig-nominal)' }}>● OK</span>
                  </div>
                ))}
              </div>
            </div>
          ) : (
            <div className="hud-scroll max-h-72 space-y-2 overflow-y-auto">
              {report.diagnostics.map((d) => {
                const barColor =
                  d.severity === 'ERROR'
                    ? 'var(--sig-critical)'
                    : 'var(--sig-caution)';
                return (
                  <div
                    key={d.id}
                    className="flex gap-2 rounded border border-[var(--line-default)] bg-[var(--bg-panel)] p-2"
                  >
                    <div
                      className="w-1 shrink-0 rounded"
                      style={{ backgroundColor: barColor }}
                    />
                    <div className="min-w-0 flex-1 space-y-1">
                      <div className="flex items-center justify-between gap-2 text-[10px]">
                        <strong className="truncate text-[var(--ink-primary)]">
                          {d.title}
                        </strong>
                        <span
                          className="shrink-0 text-[8px] font-semibold"
                          style={{ color: barColor }}
                        >
                          {d.category}
                        </span>
                      </div>
                      <div className="text-[9px] leading-snug text-[var(--ink-secondary)]">
                        {d.cause}
                      </div>
                      {d.fixActionId && d.fixLabel && (
                        <button
                          type="button"
                          onClick={() => {
                            onExecuteFix(d.fixActionId!);
                            setOpen(false);
                          }}
                          className="hud-btn hud-btn-active mt-1 px-2 py-1 text-[9px]"
                        >
                          Fix: {d.fixLabel}
                        </button>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

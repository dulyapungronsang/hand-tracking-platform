import { useEffect, useRef, useState } from 'react';
import {
  applyWorkspaceBackup,
  downloadWorkspaceBackup,
  parseAndValidateWorkspaceBackup,
  resetAllWorkspaceData,
  type WorkspaceBackupV1,
} from '../utils/workspaceBackup';
import { useI18n } from '../i18n/I18nContext';

export interface WorkspaceBackupPopoverProps {
  onRestored: (data: WorkspaceBackupV1) => void;
  onResetAll: () => void;
}

export default function WorkspaceBackupPopover({
  onRestored,
  onResetAll,
}: WorkspaceBackupPopoverProps) {
  const { t } = useI18n();
  const [open, setOpen] = useState(false);
  const [status, setStatus] = useState<{ kind: 'ok' | 'err'; text: string } | null>(null);
  const [confirmResetArmed, setConfirmResetArmed] = useState(false);
  const rootRef = useRef<HTMLDivElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const confirmTimerRef = useRef<number | null>(null);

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

  useEffect(() => {
    return () => {
      if (confirmTimerRef.current !== null) {
        window.clearTimeout(confirmTimerRef.current);
      }
    };
  }, []);

  const handleImportFile = (file: File | undefined) => {
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      const text = typeof reader.result === 'string' ? reader.result : '';
      const res = parseAndValidateWorkspaceBackup(text);
      if (!res.ok) {
        setStatus({ kind: 'err', text: res.error });
        return;
      }
      applyWorkspaceBackup(res.data);
      onRestored(res.data);
      setStatus({ kind: 'ok', text: res.summary });
    };
    reader.readAsText(file);
  };

  const handleResetClick = () => {
    if (!confirmResetArmed) {
      setConfirmResetArmed(true);
      if (confirmTimerRef.current !== null) {
        window.clearTimeout(confirmTimerRef.current);
      }
      confirmTimerRef.current = window.setTimeout(() => {
        setConfirmResetArmed(false);
      }, 4000);
      return;
    }
    setConfirmResetArmed(false);
    resetAllWorkspaceData();
    onResetAll();
    setStatus({ kind: 'ok', text: 'All saved workspace profiles cleared.' });
  };

  return (
    <div ref={rootRef} className="relative">
      <button
        type="button"
        onClick={() => setOpen((p) => !p)}
        className={`hud-btn h-7 w-7 px-0 ${open ? 'hud-btn-active' : ''}`}
        title="Workspace Profile Backup / Restore (.json)"
      >
        <svg
          className="h-3.5 w-3.5"
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          strokeWidth="1.8"
        >
          <ellipse cx="12" cy="5" rx="9" ry="3" />
          <path d="M21 12c0 1.66-4 3-9 3s-9-1.34-9-3" />
          <path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5" />
        </svg>
      </button>

      {open && (
        <div
          className="hud-panel absolute right-0 top-8 z-50 w-72 space-y-2 p-3 font-mono shadow-2xl"
          style={{ backgroundColor: 'var(--bg-chassis)' }}
        >
          <div className="flex items-center justify-between border-b border-[var(--line-subtle)] pb-1.5">
            <span className="hud-label" style={{ color: 'var(--sig-cyan)' }}>
              {t('backup.title')}
            </span>
            <button
              type="button"
              onClick={() => setOpen(false)}
              className="text-[10px] text-[var(--ink-muted)] hover:text-[var(--ink-primary)]"
            >
              ✕
            </button>
          </div>

          <button
            type="button"
            onClick={() => {
              downloadWorkspaceBackup();
              setStatus({ kind: 'ok', text: 'Downloaded profile backup JSON.' });
            }}
            className="hud-btn hud-btn-active w-full py-1.5 text-[11px]"
          >
            {t('backup.export')}
          </button>

          <input
            ref={fileInputRef}
            type="file"
            accept=".json,application/json"
            className="hidden"
            onChange={(e) => {
              handleImportFile(e.target.files?.[0]);
              e.target.value = '';
            }}
          />
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            className="hud-btn w-full py-1.5 text-[11px]"
          >
            {t('backup.import')}
          </button>

          {status && (
            <div
              className="rounded border px-2 py-1.5 text-[9px]"
              style={{
                borderColor:
                  status.kind === 'ok'
                    ? 'rgba(16, 185, 129, 0.5)'
                    : 'rgba(239, 68, 68, 0.5)',
                backgroundColor:
                  status.kind === 'ok'
                    ? 'rgba(16, 185, 129, 0.1)'
                    : 'rgba(239, 68, 68, 0.1)',
                color: status.kind === 'ok' ? '#6ee7b7' : '#fca5a5',
              }}
            >
              {status.text}
            </div>
          )}

          <div className="border-t border-[var(--line-subtle)] pt-2">
            <button
              type="button"
              onClick={handleResetClick}
              className="hud-btn w-full py-1.5 text-[9px]"
              style={{
                borderColor: confirmResetArmed
                  ? 'var(--sig-critical)'
                  : 'var(--line-default)',
                color: confirmResetArmed ? '#fca5a5' : 'var(--ink-secondary)',
                backgroundColor: confirmResetArmed
                  ? 'rgba(239, 68, 68, 0.18)'
                  : 'var(--bg-control)',
              }}
            >
              {confirmResetArmed
                ? t('backup.confirmReset')
                : t('backup.resetAll')}
            </button>
          </div>
          <div className="text-[9px] text-[var(--ink-muted)]">
            {t('backup.safetyNote')}
          </div>
        </div>
      )}
    </div>
  );
}

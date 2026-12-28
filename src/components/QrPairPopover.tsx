import { useEffect, useMemo, useRef, useState } from 'react';
import { buildDetectorJoinUrl, generateQrSvg } from '../utils/qrSvg';

export interface QrPairPopoverProps {
  groupCode: string;
  groupPassword?: string;
}

/**
 * Display-side Quick Pair QR Popover (Zone A Top Command Bar).
 * Keeps password OUT of the QR by default for screen-sharing safety.
 */
export default function QrPairPopover({
  groupCode,
  groupPassword,
}: QrPairPopoverProps) {
  const [open, setOpen] = useState(false);
  const [includePassword, setIncludePassword] = useState(false);
  const [copied, setCopied] = useState(false);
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

  const joinUrl = useMemo(
    () =>
      buildDetectorJoinUrl({
        groupCode,
        password: includePassword && groupPassword ? groupPassword : undefined,
      }),
    [groupCode, groupPassword, includePassword]
  );

  const qrSvg = useMemo(() => generateQrSvg(joinUrl, 212), [joinUrl]);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(joinUrl);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1500);
    } catch {
      // Clipboard blocked
    }
  };

  return (
    <div ref={rootRef} className="relative">
      <button
        type="button"
        onClick={() => setOpen((p) => !p)}
        className={`hud-btn h-7 gap-1 px-2 text-[9px] uppercase tracking-wider ${
          open ? 'hud-btn-active' : ''
        }`}
        title="Pair Phone Camera via QR Code"
      >
        <svg
          className="h-3.5 w-3.5"
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          strokeWidth="1.8"
        >
          <rect x="3" y="3" width="7" height="7" />
          <rect x="14" y="3" width="7" height="7" />
          <rect x="3" y="14" width="7" height="7" />
          <path d="M14 14h3v3h-3zM20 14v3M14 20h7" />
        </svg>
        <span className="hidden sm:inline">Pair Cam</span>
      </button>

      {open && (
        <div
          className="hud-panel absolute left-0 top-8 z-50 w-[280px] p-3 font-mono shadow-2xl"
          style={{ backgroundColor: 'var(--bg-chassis)' }}
        >
          <div className="mb-2 flex items-center justify-between">
            <span className="hud-label" style={{ color: 'var(--sig-cyan)' }}>
              QR Instant Pair
            </span>
            <button
              type="button"
              onClick={() => setOpen(false)}
              className="text-[10px] text-[var(--ink-muted)] hover:text-[var(--ink-primary)]"
            >
              ✕
            </button>
          </div>

          {/* Solid white quiet-zone container for reliable 1m mobile scanning */}
          <div className="mx-auto mb-2.5 flex w-fit items-center justify-center rounded bg-white p-2">
            <div dangerouslySetInnerHTML={{ __html: qrSvg }} />
          </div>

          <div className="mb-2 flex items-center justify-between rounded border border-[var(--line-default)] bg-[var(--bg-panel)] px-2.5 py-1.5 text-[10px]">
            <span className="text-[var(--ink-muted)]">GROUP CODE</span>
            <strong className="hud-value tracking-widest text-[var(--ink-primary)]">
              {groupCode}
            </strong>
          </div>

          <label className="mb-2 flex cursor-pointer items-center justify-between gap-2 text-[9px] text-[var(--ink-secondary)]">
            <span>Include Password in QR</span>
            <input
              type="checkbox"
              checked={includePassword}
              disabled={!groupPassword}
              onChange={(e) => setIncludePassword(e.target.checked)}
              className="accent-cyan-400 disabled:opacity-40"
            />
          </label>

          <button
            type="button"
            onClick={() => void handleCopy()}
            className="hud-btn hud-btn-active w-full py-1.5 text-[10px]"
          >
            {copied ? 'COPIED!' : 'Copy Join Link'}
          </button>

          <div className="mt-2 text-[8px] leading-snug text-[var(--ink-muted)]">
            Scan with phone camera over <strong className="text-[var(--ink-secondary)]">HTTPS</strong>.
            Credentials travel inside the client-side <code className="text-[var(--ink-secondary)]">#join=</code> hash only.
          </div>
        </div>
      )}
    </div>
  );
}

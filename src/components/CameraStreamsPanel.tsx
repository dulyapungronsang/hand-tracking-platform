import type {
  CameraStreamEntry,
  SourceSelection,
} from '../types/stream';
import { useI18n } from '../i18n/I18nContext';

export interface CameraStreamsPanelProps {
  streams: CameraStreamEntry[];
  activeSourceCameraId: string | null;
  contributingCameras?: string[];
  sourceSelection: SourceSelection;
  onSelectSource: (selection: SourceSelection) => void;
  localDetectorEnabled: boolean;
  onToggleLocalDetector: () => void;
  embedded?: boolean;
}

export default function CameraStreamsPanel({
  streams,
  activeSourceCameraId,
  contributingCameras = [],
  sourceSelection,
  onSelectSource,
  localDetectorEnabled,
  onToggleLocalDetector,
  embedded = false,
}: CameraStreamsPanelProps) {
  const { t } = useI18n();
  const isFused = sourceSelection.mode === 'FUSED';
  const isAuto = sourceSelection.mode === 'AUTO';
  const contributingSet = new Set(contributingCameras);

  return (
    <section
      className={
        embedded
          ? 'border-b border-zinc-800/80 pb-2.5'
          : 'rounded border border-zinc-800 bg-zinc-900/50 p-3.5'
      }
    >
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2 border-b border-zinc-800 pb-2.5">
        <div className="flex items-center gap-2">
          <h2 className="text-[11px] font-semibold text-zinc-300">
            {t('cameras.title', { count: streams.length })}
          </h2>
        </div>

        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => onSelectSource({ mode: 'FUSED' })}
            aria-pressed={isFused}
            className={`rounded border px-2 py-0.5 font-mono text-[10px] font-semibold transition-colors ${
              isFused
                ? 'border-emerald-500/50 bg-emerald-500/15 text-emerald-300'
                : 'border-zinc-700 bg-zinc-950 text-zinc-400 hover:border-zinc-500 hover:text-zinc-200'
            }`}
          >
            FUSED
          </button>

          <button
            type="button"
            onClick={() => onSelectSource({ mode: 'AUTO' })}
            aria-pressed={isAuto}
            className={`rounded border px-2 py-0.5 font-mono text-[10px] font-semibold transition-colors ${
              isAuto
                ? 'border-cyan-500/50 bg-cyan-500/15 text-cyan-300'
                : 'border-zinc-700 bg-zinc-950 text-zinc-400 hover:border-zinc-500 hover:text-zinc-200'
            }`}
          >
            AUTO
          </button>

          <button
            type="button"
            onClick={onToggleLocalDetector}
            aria-pressed={localDetectorEnabled}
            className={`rounded border px-2 py-0.5 font-mono text-[10px] transition-colors ${
              localDetectorEnabled
                ? 'border-cyan-500/50 bg-cyan-500/15 text-cyan-300'
                : 'border-zinc-700 bg-zinc-950 text-zinc-400 hover:border-zinc-500 hover:text-zinc-200'
            }`}
          >
            LOCAL CAM: {localDetectorEnabled ? 'ON' : 'OFF'}
          </button>
        </div>
      </div>

      {streams.length === 0 ? (
        <div className="rounded border border-dashed border-zinc-800 bg-zinc-950/60 px-3 py-4 text-center font-mono text-[11px] text-zinc-500">
          No active camera streams. Enable{' '}
          <span className="text-zinc-300">LOCAL CAM</span> or start streaming
          from a <span className="text-cyan-400">DETECTOR</span> device.
        </div>
      ) : (
        <div className="space-y-2">
          {streams.map((stream) => {
            const isContributing =
              isFused && contributingSet.has(stream.cameraId);
            const isSelected = isFused
              ? isContributing
              : activeSourceCameraId === stream.cameraId;
            const isManualLocked =
              sourceSelection.mode === 'MANUAL' &&
              sourceSelection.cameraId === stream.cameraId;
            const isOnline = stream.status === 'ONLINE';

            return (
              <button
                key={stream.cameraId}
                type="button"
                onClick={() =>
                  onSelectSource(
                    isManualLocked
                      ? { mode: 'AUTO' }
                      : { mode: 'MANUAL', cameraId: stream.cameraId }
                  )
                }
                className={`w-full rounded border p-2.5 text-left font-mono transition-colors ${
                  isSelected
                    ? 'border-emerald-500/60 bg-emerald-950/20'
                    : 'border-zinc-800 bg-zinc-950 hover:border-zinc-700'
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <div className="flex min-w-0 items-center gap-2">
                    <span
                      className={`inline-block h-2 w-2 shrink-0 rounded-full ${
                        isOnline ? 'bg-emerald-400' : 'bg-amber-400'
                      }`}
                    />
                    <span className="truncate text-xs font-semibold text-zinc-100">
                      {stream.label}
                    </span>
                    <span
                      className={`shrink-0 rounded border px-1.5 py-0.2 text-[9px] font-semibold ${
                        stream.transport === 'LOCAL'
                          ? 'border-cyan-500/40 bg-cyan-500/10 text-cyan-300'
                          : stream.transport === 'P2P'
                            ? 'border-emerald-500/40 bg-emerald-500/15 text-emerald-300'
                            : 'border-amber-500/40 bg-amber-500/15 text-amber-300'
                      }`}
                    >
                      {stream.transport}
                    </span>
                  </div>

                  <span
                    className={`shrink-0 rounded px-1.5 py-0.5 text-[9px] font-semibold ${
                      isManualLocked
                        ? 'bg-amber-500/20 text-amber-300'
                        : isSelected
                          ? 'bg-emerald-500/20 text-emerald-300'
                          : 'text-zinc-500'
                    }`}
                  >
                    {isManualLocked
                      ? 'LOCKED'
                      : isContributing
                        ? 'FUSED'
                        : isSelected
                          ? 'ACTIVE (AUTO)'
                          : stream.status}
                  </span>
                </div>

                <div className="mt-2 grid grid-cols-4 gap-1.5 text-[10px]">
                  <div className="rounded bg-zinc-900/90 px-1.5 py-1">
                    <div className="text-zinc-500">STATUS</div>
                    <div
                      className={
                        isOnline ? 'text-emerald-400' : 'text-amber-400'
                      }
                    >
                      {stream.status}
                    </div>
                  </div>

                  <div className="rounded bg-zinc-900/90 px-1.5 py-1">
                    <div className="text-zinc-500">FPS</div>
                    <div className="text-zinc-200">{stream.fps}</div>
                  </div>

                  <div className="rounded bg-zinc-900/90 px-1.5 py-1">
                    <div className="text-zinc-500">
                      RTT ({stream.transport})
                    </div>
                    <div className="text-zinc-200">
                      {stream.isLocal
                        ? '0 ms'
                        : `${stream.latencyMs.toFixed(1)} ms`}
                    </div>
                    {!stream.isLocal &&
                      typeof stream.clockOffsetMs === 'number' && (
                        <div className="text-[9px] text-cyan-400">
                          Δt: {stream.clockOffsetMs >= 0 ? '+' : ''}
                          {stream.clockOffsetMs}ms
                        </div>
                      )}
                  </div>

                  <div className="rounded bg-zinc-900/90 px-1.5 py-1">
                    <div className="text-zinc-500">HANDS</div>
                    <div className="text-zinc-200">
                      {stream.handCount}
                      {stream.handCount > 0
                        ? ` (${Math.round(stream.avgConfidence * 100)}%)`
                        : ''}
                    </div>
                  </div>
                </div>
              </button>
            );
          })}
        </div>
      )}
    </section>
  );
}

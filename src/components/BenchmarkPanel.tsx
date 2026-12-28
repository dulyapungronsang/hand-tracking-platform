import { useEffect, useRef, useState } from 'react';
import type {
  AccuracyBenchmarkSuite,
  BenchmarkMetricsSnapshot,
  BenchmarkSparklines,
} from '../vision/benchmarkSuite';
import type { CameraCalibration } from '../vision/calibration';
import { useI18n } from '../i18n/I18nContext';

export interface BenchmarkPanelProps {
  suiteRef: React.MutableRefObject<AccuracyBenchmarkSuite>;
  calibrationsRef: React.MutableRefObject<Map<string, CameraCalibration>>;
  embedded?: boolean;
}

function Sparkline({
  values,
  color,
  label,
  unit,
}: {
  values: number[];
  color: string;
  label: string;
  unit: string;
}) {
  const w = 120;
  const h = 30;
  const max = Math.max(1e-3, ...values, 1);
  const pts =
    values.length > 1
      ? values
          .map((v, i) => {
            const x = (i / (values.length - 1)) * w;
            const y = h - 2 - (Math.min(max, Math.max(0, v)) / max) * (h - 4);
            return `${x.toFixed(1)},${y.toFixed(1)}`;
          })
          .join(' ')
      : `0,${h - 2} ${w},${h - 2}`;
  const latest = values.length > 0 ? values[values.length - 1] : 0;

  return (
    <div className="rounded border border-zinc-800/80 bg-zinc-950 p-1.5">
      <div className="mb-1 flex justify-between text-[9px] text-zinc-400">
        <span>{label}</span>
        <strong style={{ color }}>
          {latest.toFixed(1)} {unit}
        </strong>
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} className="h-7 w-full overflow-visible">
        <polyline
          fill="none"
          stroke={color}
          strokeWidth="1.5"
          strokeLinejoin="round"
          points={pts}
        />
      </svg>
    </div>
  );
}

function formatDelta(base: number, curr: number): { text: string; cls: string } {
  if (base <= 1e-4) return { text: '—', cls: 'text-zinc-500' };
  const pct = ((curr - base) / base) * 100;
  const sign = pct > 0 ? '+' : '';
  return {
    text: `${sign}${pct.toFixed(0)}%`,
    cls: pct <= 0 ? 'text-emerald-300' : 'text-rose-300',
  };
}

export default function BenchmarkPanel({
  suiteRef,
  calibrationsRef,
  embedded = false,
}: BenchmarkPanelProps) {
  const { t } = useI18n();
  const [open, setOpen] = useState(embedded);
  const [metrics, setMetrics] = useState<BenchmarkMetricsSnapshot>({
    reprojectionErrorPx: 0,
    triangulationErrorMm: 0,
    boneLengthStdMm: 0,
    jitterRmsMm: 0,
    syncSpreadMs: 0,
    inferenceLatencyMs: 0,
    sampleCount: 0,
  });
  const [baseline, setBaseline] = useState<BenchmarkMetricsSnapshot | null>(null);
  const [sparklines, setSparklines] = useState<BenchmarkSparklines>({
    jitterRmsMm: [],
    boneDriftMm: [],
    errorPx: [],
  });
  const [isRecording, setIsRecording] = useState(false);
  const [isReplaying, setIsReplaying] = useState(false);
  const [replayPaused, setReplayPaused] = useState(false);
  const [hasRecording, setHasRecording] = useState(false);
  const [progress, setProgress] = useState(0);
  const fileInputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (!open) return;
    const timer = window.setInterval(() => {
      const suite = suiteRef.current;
      setMetrics(suite.getMetrics());
      setBaseline(suite.getBaseline());
      setSparklines(suite.getSparklines());
      setIsRecording(suite.isRecording());
      setIsReplaying(suite.isReplaying());
      setReplayPaused(suite.isReplayPaused());
      setHasRecording(Boolean(suite.getRecording()));
      setProgress(suite.getReplayProgress());
    }, 200);
    return () => window.clearInterval(timer);
  }, [open, suiteRef]);

  const handleExport = () => {
    const json = suiteRef.current.exportJson();
    if (!json) return;
    const blob = new Blob([json], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `ht-replay-${Date.now()}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleImport = (file: File | undefined) => {
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === 'string') {
        const ok = suiteRef.current.importJson(reader.result);
        setHasRecording(ok);
      }
    };
    reader.readAsText(file);
  };

  return (
    <div
      className={
        embedded
          ? 'w-full overflow-hidden font-mono'
          : 'pointer-events-auto w-80 overflow-hidden rounded border border-zinc-700/90 bg-zinc-950/90 font-mono shadow-xl backdrop-blur'
      }
    >
      <button
        type="button"
        onClick={() => setOpen((p) => !p)}
        className="flex w-full items-center justify-between px-3 py-1.5 text-[10px] font-semibold uppercase tracking-wider text-zinc-200 hover:bg-zinc-900"
      >
        <span>{open ? '▼' : '▶'} {t('benchmark.title')}</span>
        <span className="text-[9px] text-cyan-300">
          {isReplaying ? 'REPLAY' : isRecording ? 'REC' : 'LIVE'}
        </span>
      </button>

      {open && (
        <div className="space-y-2 border-t border-zinc-800 p-2.5 text-[10px]">
          {/* 3 Inline SVG Sparklines */}
          <div className="grid grid-cols-1 gap-1.5">
            <Sparkline
              values={sparklines.jitterRmsMm}
              color="#34d399"
              label="JITTER RMS"
              unit="mm"
            />
            <Sparkline
              values={sparklines.boneDriftMm}
              color="#a78bfa"
              label="PALM BONE LEN"
              unit="mm"
            />
            <Sparkline
              values={sparklines.errorPx}
              color="#38bdf8"
              label="EPIPOLAR ERR"
              unit="px"
            />
          </div>

          {/* Baseline Before -> After Table */}
          <div className="rounded border border-zinc-800 bg-zinc-900/60 p-2">
            <div className="mb-1.5 flex items-center justify-between">
              <span className="text-[9px] font-semibold text-zinc-400">
                BASELINE COMPARE
              </span>
              <div className="flex gap-1">
                <button
                  type="button"
                  onClick={() => setBaseline(suiteRef.current.captureBaseline())}
                  className="rounded border border-cyan-500/40 bg-cyan-500/15 px-1.5 py-0.5 text-[9px] text-cyan-300"
                >
                  CAPTURE
                </button>
                {baseline && (
                  <button
                    type="button"
                    onClick={() => {
                      suiteRef.current.clearBaseline();
                      setBaseline(null);
                    }}
                    className="rounded border border-zinc-700 px-1.5 py-0.5 text-[9px] text-zinc-400"
                  >
                    CLEAR
                  </button>
                )}
              </div>
            </div>

            <div className="space-y-1 text-[9px]">
              {[
                ['JITTER RMS', baseline?.jitterRmsMm, metrics.jitterRmsMm, 'mm'],
                ['BONE STD', baseline?.boneLengthStdMm, metrics.boneLengthStdMm, 'mm'],
                ['EPI ERR', baseline?.reprojectionErrorPx, metrics.reprojectionErrorPx, 'px'],
                ['TRI ERR', baseline?.triangulationErrorMm, metrics.triangulationErrorMm, 'mm'],
              ].map(([label, base, curr, unit]) => {
                const d =
                  typeof base === 'number'
                    ? formatDelta(base, Number(curr))
                    : { text: '—', cls: 'text-zinc-500' };
                return (
                  <div key={String(label)} className="flex justify-between">
                    <span className="text-zinc-400">{label}</span>
                    <span className="text-zinc-200">
                      {typeof base === 'number' ? `${base.toFixed(1)} → ` : ''}
                      <strong>{Number(curr).toFixed(1)}</strong>
                      {unit}{' '}
                      <span className={d.cls}>{d.text}</span>
                    </span>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Recorder & Deterministic Replay Controls */}
          <div className="space-y-1.5 border-t border-zinc-800 pt-2">
            <div className="grid grid-cols-2 gap-1.5">
              <button
                type="button"
                onClick={() => {
                  const suite = suiteRef.current;
                  if (suite.isRecording()) {
                    suite.stopRecording(performance.now());
                    setIsRecording(false);
                    setHasRecording(Boolean(suite.getRecording()));
                  } else {
                    suite.startRecording(calibrationsRef.current, performance.now());
                    setIsRecording(true);
                  }
                }}
                className={`rounded border px-2 py-1 text-[9px] font-semibold ${
                  isRecording
                    ? 'border-rose-500/60 bg-rose-500/20 text-rose-200'
                    : 'border-zinc-700 bg-zinc-900 text-zinc-200 hover:bg-zinc-800'
                }`}
              >
                {isRecording ? 'STOP REC' : 'RECORD 15S'}
              </button>

              <button
                type="button"
                disabled={!hasRecording && !isReplaying}
                onClick={() => {
                  const suite = suiteRef.current;
                  if (isReplaying) {
                    suite.stopReplay();
                    setIsReplaying(false);
                  } else if (suite.startReplay(performance.now())) {
                    setIsReplaying(true);
                    setReplayPaused(false);
                  }
                }}
                className="rounded border border-emerald-500/40 bg-emerald-500/15 px-2 py-1 text-[9px] font-semibold text-emerald-300 disabled:opacity-40"
              >
                {isReplaying ? 'STOP REPLAY' : 'REPLAY LOOP'}
              </button>
            </div>

            {isReplaying && (
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => {
                    suiteRef.current.toggleReplayPause();
                    setReplayPaused(suiteRef.current.isReplayPaused());
                  }}
                  className="rounded border border-zinc-700 bg-zinc-900 px-2 py-0.5 text-[9px] text-zinc-200"
                >
                  {replayPaused ? 'PLAY' : 'PAUSE'}
                </button>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.01}
                  value={progress}
                  onChange={(e) =>
                    suiteRef.current.seekReplayRatio(Number(e.target.value))
                  }
                  className="flex-1 accent-emerald-400"
                />
              </div>
            )}

            <div className="grid grid-cols-2 gap-1.5">
              <button
                type="button"
                disabled={!hasRecording}
                onClick={handleExport}
                className="rounded border border-zinc-700 bg-zinc-900 px-2 py-1 text-[9px] text-zinc-300 disabled:opacity-40"
              >
                EXPORT JSON
              </button>
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="rounded border border-zinc-700 bg-zinc-900 px-2 py-1 text-[9px] text-zinc-300"
              >
                IMPORT JSON
              </button>
              <input
                ref={fileInputRef}
                type="file"
                accept=".json"
                className="hidden"
                onChange={(e) => handleImport(e.target.files?.[0])}
              />
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

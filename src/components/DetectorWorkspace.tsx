import { useEffect, useRef, useState } from 'react';
import { useAdaptiveFps } from '../hooks/useAdaptiveFps';
import { useCamera } from '../hooks/useCamera';
import type {
  DetectorTransmitMetrics,
  StreamRateHz,
  TransportCodec,
} from '../types/stream';
import {
  RESOLUTION_PRESETS,
  type HandFramePacket,
  type HudMetrics,
  type ModelStatus,
  type ResolutionPresetId,
  type TrackingMode,
} from '../types/tracking';
import { clearOverlay, drawHandOverlay } from '../vision/drawOverlay';
import { HandTracker } from '../vision/handTracker';
import { PoseTracker } from '../vision/poseTracker';

const HUD_THROTTLE_MS = 125;
const JSON_SAMPLE_MS = 200;

export interface DetectorWorkspaceProps {
  socketConnected: boolean;
  hasDisplayInGroup: boolean;
  streamRateHz: StreamRateHz;
  onChangeStreamRateHz: (hz: StreamRateHz) => void;
  transportCodec: TransportCodec;
  onChangeTransportCodec: (codec: TransportCodec) => void;
  txMetrics: DetectorTransmitMetrics;
  onDetectorFrame: (
    packet: HandFramePacket,
    isMirrored: boolean,
    dynamicRateCapHz?: number
  ) => void;
}

function formatModelStatus(status: ModelStatus): {
  label: string;
  badgeClass: string;
} {
  switch (status) {
    case 'loading':
      return {
        label: 'LOADING WASM/MODEL',
        badgeClass: 'border-amber-500/40 bg-amber-500/10 text-amber-300',
      };
    case 'ready-gpu':
      return {
        label: 'READY · GPU',
        badgeClass: 'border-emerald-500/40 bg-emerald-500/10 text-emerald-300',
      };
    case 'ready-cpu':
      return {
        label: 'READY · CPU FALLBACK',
        badgeClass: 'border-cyan-500/40 bg-cyan-500/10 text-cyan-300',
      };
    case 'error':
      return {
        label: 'MODEL ERROR',
        badgeClass: 'border-rose-500/40 bg-rose-500/10 text-rose-300',
      };
  }
}

/**
 * Lightweight Detector-only workspace (mounts zero Three.js or cannon-es resources).
 * Runs local MediaPipe HandLandmarker and streams volatile frames to the group Display.
 */
export default function DetectorWorkspace({
  socketConnected,
  hasDisplayInGroup,
  streamRateHz,
  onChangeStreamRateHz,
  transportCodec,
  onChangeTransportCodec,
  txMetrics,
  onDetectorFrame,
}: DetectorWorkspaceProps) {
  const {
    videoRef,
    devices,
    selectedDeviceId,
    activeCameraId,
    resolution,
    activeDimensions,
    isRunning,
    isStarting,
    isMirrored,
    error: cameraError,
    toggleCamera,
    selectDevice,
    selectResolution,
    toggleMirror,
  } = useCamera();

  const canvasRef = useRef<HTMLCanvasElement>(null);
  const trackerRef = useRef<HandTracker | null>(null);
  const poseTrackerRef = useRef<PoseTracker | null>(null);
  const latestPacketRef = useRef<HandFramePacket | null>(null);

  const [trackingMode, setTrackingMode] = useState<TrackingMode>('HANDS_ONLY');
  const trackingModeRef = useRef<TrackingMode>(trackingMode);
  trackingModeRef.current = trackingMode;
  const [poseStatus, setPoseStatus] = useState<ModelStatus | 'idle'>('idle');

  const {
    effectiveHz,
    effectiveHzRef,
    isAutoThrottled,
    wakeLockActive,
    shouldRunInference,
    recordInferenceLatency,
  } = useAdaptiveFps(streamRateHz, isRunning);

  const isMirroredRef = useRef(isMirrored);
  const activeCameraIdRef = useRef(activeCameraId);
  const modelStatusRef = useRef<ModelStatus>('loading');
  const modelErrorRef = useRef<string | null>(null);
  const onDetectorFrameRef = useRef(onDetectorFrame);

  isMirroredRef.current = isMirrored;
  activeCameraIdRef.current = activeCameraId;
  onDetectorFrameRef.current = onDetectorFrame;

  const [hidePreview, setHidePreview] = useState(false);
  const hidePreviewRef = useRef(hidePreview);
  hidePreviewRef.current = hidePreview;

  const [hud, setHud] = useState<HudMetrics>({
    fps: 0,
    latencyMs: 0,
    handCount: 0,
    modelStatus: 'loading',
    modelError: null,
  });

  const [inspectorOpen, setInspectorOpen] = useState(false);
  const [inspectorPaused, setInspectorPaused] = useState(false);
  const [sampledJson, setSampledJson] = useState<string>('null');

  // Initialize HandLandmarker once
  useEffect(() => {
    const tracker = new HandTracker();
    trackerRef.current = tracker;

    void tracker.init((status, err) => {
      modelStatusRef.current = status;
      modelErrorRef.current = err;
      setHud((prev) => ({
        ...prev,
        modelStatus: status,
        modelError: err,
      }));
    });

    return () => {
      tracker.close();
      trackerRef.current = null;
      poseTrackerRef.current?.close();
      poseTrackerRef.current = null;
    };
  }, []);

  // Lazily load PoseLandmarker lite model only when HANDS_AND_POSE is enabled
  useEffect(() => {
    if (trackingMode !== 'HANDS_AND_POSE') {
      poseTrackerRef.current?.clearCache();
      return;
    }

    if (!poseTrackerRef.current) {
      poseTrackerRef.current = new PoseTracker();
    }
    void poseTrackerRef.current.init((status) => {
      setPoseStatus(status);
    });
  }, [trackingMode]);

  // Keep 2D overlay aligned on resize when preview is visible
  useEffect(() => {
    const videoEl = videoRef.current;
    const canvasEl = canvasRef.current;
    if (!videoEl || !canvasEl) return;

    const redraw = () => {
      if (!isRunning || hidePreviewRef.current) {
        clearOverlay(canvasEl);
        return;
      }
      drawHandOverlay(
        canvasEl,
        videoEl,
        latestPacketRef.current,
        isMirroredRef.current
      );
    };

    redraw();
    const observer = new ResizeObserver(redraw);
    observer.observe(videoEl);
    return () => observer.disconnect();
  }, [hidePreview, isMirrored, isRunning, videoRef]);

  // Ref-driven rAF detection + Socket.IO transmit loop
  useEffect(() => {
    const canvasEl = canvasRef.current;

    if (!isRunning) {
      // Emit one final empty packet if camera stops while hands were visible
      if (latestPacketRef.current && latestPacketRef.current.hands.length > 0) {
        onDetectorFrameRef.current(
          {
            timestamp: performance.now(),
            cameraId: activeCameraIdRef.current,
            hands: [],
          },
          isMirroredRef.current
        );
      }
      latestPacketRef.current = null;
      clearOverlay(canvasEl);
      setHud((prev) => ({
        ...prev,
        fps: 0,
        latencyMs: 0,
        handCount: 0,
      }));
      return;
    }

    let rafId = 0;
    let lastVideoTime = -1;
    let frameCounter = 0;
    let fpsWindowStart = performance.now();
    let lastHudCommit = 0;
    let smoothedFps = 0;
    let latestLatency = 0;
    let latestHands = 0;

    const loop = () => {
      const videoEl = videoRef.current;
      const overlayEl = canvasRef.current;
      const tracker = trackerRef.current;
      const now = performance.now();

      if (
        videoEl &&
        overlayEl &&
        tracker?.isReady() &&
        !videoEl.paused &&
        videoEl.currentTime !== lastVideoTime &&
        shouldRunInference(now)
      ) {
        lastVideoTime = videoEl.currentTime;
        const output = tracker.detect(videoEl, now, activeCameraIdRef.current);

        if (output) {
          const { packet, latencyMs: handLatencyMs } = output;
          let totalLatencyMs = handLatencyMs;

          if (
            trackingModeRef.current === 'HANDS_AND_POSE' &&
            poseTrackerRef.current?.isReady()
          ) {
            const poseOut = poseTrackerRef.current.detectHalfCadence(
              videoEl,
              now
            );
            if (poseOut.pose) {
              packet.pose = poseOut.pose;
            }
            totalLatencyMs += poseOut.latencyMs;
          }

          latestPacketRef.current = packet;
          recordInferenceLatency(totalLatencyMs, now);

          // 1. Transmit throttled volatile frame (Binary or JSON) to Display over Socket.IO
          onDetectorFrameRef.current(
            packet,
            isMirroredRef.current,
            effectiveHzRef.current
          );

          // 2. Skip 2D canvas draw when Power-Saver "Hide Video Preview" is enabled
          if (!hidePreviewRef.current) {
            drawHandOverlay(overlayEl, videoEl, packet, isMirroredRef.current);
          }

          frameCounter += 1;
          latestLatency = totalLatencyMs;
          latestHands = packet.hands.length;

          const elapsed = now - fpsWindowStart;
          if (elapsed >= 250) {
            const instantFps = (frameCounter * 1000) / elapsed;
            smoothedFps =
              smoothedFps === 0
                ? instantFps
                : smoothedFps * 0.65 + instantFps * 0.35;
            frameCounter = 0;
            fpsWindowStart = now;
          }
        }
      }

      if (now - lastHudCommit >= HUD_THROTTLE_MS) {
        lastHudCommit = now;
        setHud({
          fps: Math.round(smoothedFps),
          latencyMs: Number(latestLatency.toFixed(1)),
          handCount: latestHands,
          modelStatus: modelStatusRef.current,
          modelError: modelErrorRef.current,
        });
      }

      rafId = requestAnimationFrame(loop);
    };

    rafId = requestAnimationFrame(loop);
    return () => {
      cancelAnimationFrame(rafId);
      clearOverlay(canvasRef.current);
    };
  }, [
    effectiveHzRef,
    isRunning,
    recordInferenceLatency,
    shouldRunInference,
    videoRef,
  ]);

  useEffect(() => {
    if (!inspectorOpen || inspectorPaused) return;
    const sample = () => {
      const latest = latestPacketRef.current;
      setSampledJson(latest ? JSON.stringify(latest, null, 2) : 'null');
    };
    sample();
    const timer = window.setInterval(sample, JSON_SAMPLE_MS);
    return () => window.clearInterval(timer);
  }, [inspectorOpen, inspectorPaused]);

  const statusMeta = formatModelStatus(hud.modelStatus);
  const linkStatus = !socketConnected
    ? { label: 'SOCKET OFFLINE', cls: 'text-rose-400' }
    : !hasDisplayInGroup
      ? { label: 'STANDBY (NO DISPLAY)', cls: 'text-amber-300' }
      : !isRunning
        ? { label: 'READY (CAMERA OFF)', cls: 'text-zinc-400' }
        : { label: 'STREAMING TO DISPLAY', cls: 'text-emerald-400' };

  return (
    <div className="flex-1 flex flex-col">
      {/* Detector Control Strip */}
      <header className="border-b border-zinc-800 bg-zinc-900/70 px-4 py-3">
        <div className="mx-auto max-w-7xl flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <div className="flex items-center gap-2 font-mono text-xs font-semibold tracking-wider text-cyan-300">
              <span
                className={`inline-block h-2 w-2 rounded-full ${
                  isRunning ? 'bg-emerald-400' : 'bg-zinc-600'
                }`}
              />
              <span>DETECTOR_NODE // 2D_UPLINK</span>
            </div>
            <span
              className={`rounded border px-2 py-0.5 font-mono text-[11px] font-medium ${statusMeta.badgeClass}`}
            >
              {statusMeta.label}
              {trackingMode === 'HANDS_AND_POSE' && poseStatus === 'loading'
                ? ' + POSE...'
                : ''}
            </span>
            {isAutoThrottled && isRunning && (
              <span className="rounded border border-amber-500/50 bg-amber-500/15 px-2 py-0.5 font-mono text-[11px] font-semibold text-amber-300">
                AUTO-THROTTLED ({effectiveHz} Hz)
              </span>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <label className="sr-only" htmlFor="det-camera-select">
              Camera Device
            </label>
            <select
              id="det-camera-select"
              value={selectedDeviceId}
              onChange={(e) => selectDevice(e.target.value)}
              disabled={isStarting}
              className="h-8 max-w-[190px] truncate rounded border border-zinc-700 bg-zinc-950 px-2.5 font-mono text-xs text-zinc-200 focus:border-cyan-500 focus:outline-none disabled:opacity-50"
            >
              {devices.length === 0 ? (
                <option value="">Default Video Input</option>
              ) : (
                devices.map((device) => (
                  <option key={device.deviceId} value={device.deviceId}>
                    {device.label}
                  </option>
                ))
              )}
            </select>

            <label className="sr-only" htmlFor="det-resolution-select">
              Resolution
            </label>
            <select
              id="det-resolution-select"
              value={resolution}
              onChange={(e) =>
                selectResolution(e.target.value as ResolutionPresetId)
              }
              disabled={isStarting}
              className="h-8 rounded border border-zinc-700 bg-zinc-950 px-2.5 font-mono text-xs text-zinc-200 focus:border-cyan-500 focus:outline-none disabled:opacity-50"
            >
              {Object.values(RESOLUTION_PRESETS).map((preset) => (
                <option key={preset.id} value={preset.id}>
                  {preset.label}
                </option>
              ))}
            </select>

            {/* Tracking Mode Selector (HANDS_ONLY vs HANDS_AND_POSE) */}
            <div className="flex items-center rounded border border-zinc-700 bg-zinc-950 p-0.5 font-mono text-xs">
              <button
                type="button"
                onClick={() => setTrackingMode('HANDS_ONLY')}
                className={`rounded px-2 py-1 text-[11px] font-semibold transition-colors ${
                  trackingMode === 'HANDS_ONLY'
                    ? 'bg-emerald-500/20 text-emerald-300'
                    : 'text-zinc-400 hover:text-zinc-200'
                }`}
              >
                HANDS
              </button>
              <button
                type="button"
                onClick={() => setTrackingMode('HANDS_AND_POSE')}
                className={`rounded px-2 py-1 text-[11px] font-semibold transition-colors ${
                  trackingMode === 'HANDS_AND_POSE'
                    ? 'bg-violet-500/25 text-violet-300'
                    : 'text-zinc-400 hover:text-zinc-200'
                }`}
              >
                + POSE
              </button>
            </div>

            {/* Stream Rate Cap Selector (15 / 30 Hz) */}
            <div className="flex items-center rounded border border-zinc-700 bg-zinc-950 p-0.5 font-mono text-xs">
              {([15, 30] as const).map((hz) => (
                <button
                  key={hz}
                  type="button"
                  onClick={() => onChangeStreamRateHz(hz)}
                  className={`rounded px-2 py-1 text-[11px] font-semibold transition-colors ${
                    streamRateHz === hz
                      ? 'bg-cyan-500/20 text-cyan-300'
                      : 'text-zinc-400 hover:text-zinc-200'
                  }`}
                >
                  {hz} Hz
                </button>
              ))}
            </div>

            {/* Wire Codec Toggle (BINARY default vs JSON fallback) */}
            <button
              type="button"
              onClick={() =>
                onChangeTransportCodec(
                  transportCodec === 'BINARY' ? 'JSON' : 'BINARY'
                )
              }
              className={`h-8 rounded border px-2.5 font-mono text-xs transition-colors ${
                transportCodec === 'BINARY'
                  ? 'border-emerald-500/40 bg-emerald-500/15 text-emerald-300'
                  : 'border-zinc-700 bg-zinc-950 text-zinc-400 hover:text-zinc-200'
              }`}
            >
              CODEC: {transportCodec}
            </button>

            <button
              type="button"
              onClick={toggleMirror}
              aria-pressed={isMirrored}
              className={`h-8 rounded border px-2.5 font-mono text-xs transition-colors ${
                isMirrored
                  ? 'border-zinc-600 bg-zinc-800 text-zinc-100'
                  : 'border-zinc-800 bg-zinc-950 text-zinc-400 hover:text-zinc-200'
              }`}
            >
              MIRROR: {isMirrored ? 'ON' : 'OFF'}
            </button>

            <button
              type="button"
              onClick={() => setHidePreview((prev) => !prev)}
              aria-pressed={hidePreview}
              className={`h-8 rounded border px-2.5 font-mono text-xs transition-colors ${
                hidePreview
                  ? 'border-amber-500/50 bg-amber-500/15 text-amber-300'
                  : 'border-zinc-700 bg-zinc-950 text-zinc-300 hover:border-zinc-500'
              }`}
            >
              {hidePreview ? 'SHOW PREVIEW' : 'HIDE PREVIEW (SAVE POWER)'}
            </button>

            <button
              type="button"
              onClick={toggleCamera}
              disabled={isStarting}
              className={`h-8 rounded border px-3.5 font-mono text-xs font-semibold transition-colors disabled:opacity-50 ${
                isRunning
                  ? 'border-rose-500/50 bg-rose-500/15 text-rose-300 hover:bg-rose-500/25'
                  : 'border-emerald-500/50 bg-emerald-500/15 text-emerald-300 hover:bg-emerald-500/25'
              }`}
            >
              {isStarting
                ? 'STARTING...'
                : isRunning
                  ? 'STOP CAMERA'
                  : 'START CAMERA'}
            </button>
          </div>
        </div>
      </header>

      {/* Detector Workspace Main Body */}
      <main className="mx-auto w-full max-w-7xl flex-1 p-4 grid grid-cols-1 lg:grid-cols-[1fr_340px] gap-4">
        <section className="relative flex min-h-[380px] lg:min-h-[540px] items-center justify-center overflow-hidden rounded border border-zinc-800 bg-black">
          {/* Keep <video> mounted even in power-saver mode so MediaPipe inference stays active */}
          <video
            ref={videoRef}
            autoPlay
            playsInline
            muted
            className={
              hidePreview
                ? 'pointer-events-none absolute h-px w-px opacity-0'
                : `h-full w-full object-contain ${
                    isMirrored ? '-scale-x-100' : ''
                  } ${isRunning ? 'opacity-100' : 'opacity-0'}`
            }
          />
          <canvas
            ref={canvasRef}
            className={
              hidePreview
                ? 'hidden'
                : 'pointer-events-none absolute inset-0 h-full w-full'
            }
          />

          {isRunning && hidePreview && (
            <div className="flex flex-col items-center gap-2 rounded border border-amber-500/30 bg-zinc-950/90 px-6 py-5 text-center font-mono">
              <span className="text-xs font-semibold text-amber-300">
                POWER-SAVER MODE ACTIVE
              </span>
              <span className="max-w-sm text-[11px] text-zinc-400">
                2D video compositing & canvas rendering are paused while hand
                landmark extraction and Socket.IO streaming continue at{' '}
                {streamRateHz} Hz.
              </span>
            </div>
          )}

          {!isRunning && (
            <div className="absolute inset-0 flex flex-col items-center justify-center gap-3 p-6 text-center">
              {cameraError ? (
                <div className="max-w-md rounded border border-rose-500/40 bg-rose-950/30 px-4 py-3 font-mono text-xs text-rose-300">
                  <div className="mb-1 font-semibold text-rose-200">
                    CAMERA_ERROR
                  </div>
                  <div>{cameraError}</div>
                </div>
              ) : (
                <div className="font-mono text-xs text-zinc-500">
                  {isStarting
                    ? 'INITIALIZING CAMERA...'
                    : 'DETECTOR IDLE — CLICK "START CAMERA" TO STREAM LANDMARKS TO DISPLAY'}
                </div>
              )}
            </div>
          )}
        </section>

        {/* Right: Uplink Telemetry & Packet Inspector */}
        <aside className="flex flex-col gap-4">
          <section className="rounded border border-zinc-800 bg-zinc-900/50 p-3.5 font-mono">
            <h2 className="mb-3 border-b border-zinc-800 pb-2 text-[11px] font-semibold uppercase tracking-wider text-zinc-400">
              Detector Uplink Telemetry
            </h2>

            <div className="grid grid-cols-2 gap-2.5">
              <div className="rounded border border-zinc-800/90 bg-zinc-950 p-2.5">
                <div className="text-[10px] text-zinc-500">TRANSMIT FPS</div>
                <div className="mt-0.5 text-lg font-semibold text-cyan-300">
                  {isRunning && hasDisplayInGroup ? `${txMetrics.txFps} Hz` : '0 Hz'}
                </div>
              </div>

              <div className="rounded border border-zinc-800/90 bg-zinc-950 p-2.5">
                <div className="text-[10px] text-zinc-500">RTT / 2 LATENCY</div>
                <div className="mt-0.5 text-lg font-semibold text-zinc-100">
                  {socketConnected ? `${txMetrics.latencyMs.toFixed(1)} ms` : '—'}
                </div>
              </div>

              <div className="rounded border border-zinc-800/90 bg-zinc-950 p-2.5">
                <div className="text-[10px] text-zinc-500">CAPTURE / INFER</div>
                <div className="mt-0.5 text-sm font-semibold text-zinc-200">
                  {isRunning
                    ? `${hud.fps} fps · ${hud.latencyMs.toFixed(1)}ms`
                    : '—'}
                </div>
              </div>

              <div className="rounded border border-zinc-800/90 bg-zinc-950 p-2.5">
                <div className="text-[10px] text-zinc-500">DETECTED HANDS</div>
                <div className="mt-0.5 text-lg font-semibold text-emerald-400">
                  {isRunning ? `${hud.handCount} / 2` : '0 / 2'}
                </div>
              </div>
            </div>

            <dl className="mt-3 space-y-1.5 border-t border-zinc-800 pt-2.5 text-[11px]">
              <div className="flex justify-between gap-2">
                <dt className="text-zinc-500">UPLINK STATE</dt>
                <dd className={`font-semibold ${linkStatus.cls}`}>
                  {linkStatus.label}
                </dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt className="text-zinc-500">TX MODE</dt>
                <dd className="text-zinc-300">
                  {isRunning && txMetrics.isIdleHeartbeat
                    ? '1 Hz IDLE HEARTBEAT'
                    : `${effectiveHz} Hz ${transportCodec}`}
                </dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt className="text-zinc-500">WIRE PAYLOAD</dt>
                <dd className="text-emerald-300">
                  {isRunning && hasDisplayInGroup
                    ? `${txMetrics.bytesPerFrame} B/f · ${txMetrics.bandwidthKBps.toFixed(1)} KB/s`
                    : '0 B/f · 0.0 KB/s'}
                </dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt className="text-zinc-500">WAKE LOCK</dt>
                <dd className={wakeLockActive ? 'text-emerald-400' : 'text-zinc-400'}>
                  {wakeLockActive ? 'SCREEN LOCKED ON' : isRunning ? 'UNAVAILABLE' : 'IDLE'}
                </dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt className="text-zinc-500">STREAM RES</dt>
                <dd className="text-zinc-300">
                  {activeDimensions
                    ? `${activeDimensions.width}×${activeDimensions.height}`
                    : 'INACTIVE'}
                </dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt className="text-zinc-500">3D ENGINE</dt>
                <dd className="text-zinc-400">UNMOUNTED (BATTERY SAVE)</dd>
              </div>
            </dl>
          </section>

          {/* Collapsible Outgoing Packet JSON Inspector */}
          <section className="flex flex-1 flex-col rounded border border-zinc-800 bg-zinc-900/50">
            <div className="flex items-center justify-between border-b border-zinc-800 px-3.5 py-2.5">
              <button
                type="button"
                onClick={() => setInspectorOpen((prev) => !prev)}
                aria-expanded={inspectorOpen}
                className="flex items-center gap-2 font-mono text-[11px] font-semibold uppercase tracking-wider text-zinc-300 hover:text-zinc-100"
              >
                <span className="text-zinc-500">
                  {inspectorOpen ? '▼' : '▶'}
                </span>
                <span>Outgoing Packet JSON</span>
              </button>

              {inspectorOpen && (
                <button
                  type="button"
                  onClick={() => setInspectorPaused((p) => !p)}
                  className={`rounded border px-2 py-0.5 font-mono text-[10px] ${
                    inspectorPaused
                      ? 'border-amber-500/40 bg-amber-500/15 text-amber-300'
                      : 'border-zinc-700 bg-zinc-950 text-zinc-300'
                  }`}
                >
                  {inspectorPaused ? 'RESUME' : 'PAUSE'}
                </button>
              )}
            </div>

            {inspectorOpen ? (
              <pre className="max-h-[300px] flex-1 overflow-auto bg-zinc-950 p-3 font-mono text-[11px] leading-relaxed text-zinc-300">
                {sampledJson}
              </pre>
            ) : (
              <div className="px-3.5 py-3 font-mono text-[11px] text-zinc-500">
                Collapsed (5 Hz sampled readout paused).
              </div>
            )}
          </section>
        </aside>
      </main>
    </div>
  );
}

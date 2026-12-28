import type { CameraStreamEntry, RelayedHandFramePacket } from '../types/stream';
import type { CameraCalibration } from './calibration';
import type { FusedHandFrame } from './multiCameraFusion';

export const BENCHMARK_WINDOW_SIZE = 120;
export const MAX_RECORDING_DURATION_MS = 15_000;
export const MAX_RECORDING_PACKETS = 1000;

export interface BenchmarkMetricsSnapshot {
  reprojectionErrorPx: number;
  triangulationErrorMm: number;
  boneLengthStdMm: number;
  jitterRmsMm: number;
  syncSpreadMs: number;
  inferenceLatencyMs: number;
  sampleCount: number;
}

export interface BenchmarkSparklines {
  jitterRmsMm: number[];
  boneDriftMm: number[];
  errorPx: number[];
}

export interface RecordedPacketSample {
  tMs: number; // relative to recording start
  cameraId: string;
  packet: RelayedHandFramePacket;
}

export interface BenchmarkRecording {
  version: 1;
  createdAt: number;
  durationMs: number;
  calibrations: CameraCalibration[];
  samples: RecordedPacketSample[];
}

function stdDev(arr: Float32Array, count: number): number {
  if (count < 2) return 0;
  let sum = 0;
  for (let i = 0; i < count; i++) sum += arr[i];
  const mean = sum / count;
  let sq = 0;
  for (let i = 0; i < count; i++) {
    const d = arr[i] - mean;
    sq += d * d;
  }
  return Math.sqrt(sq / count);
}

function meanOf(arr: Float32Array, count: number): number {
  if (count === 0) return 0;
  let s = 0;
  for (let i = 0; i < count; i++) s += arr[i];
  return s / count;
}

function toOrderedArray(arr: Float32Array, head: number, count: number): number[] {
  const out = new Array<number>(count);
  const start = count < BENCHMARK_WINDOW_SIZE ? 0 : head;
  for (let i = 0; i < count; i++) {
    out[i] = arr[(start + i) % BENCHMARK_WINDOW_SIZE];
  }
  return out;
}

/**
 * Zero-GC Rolling Accuracy Benchmark & Multi-Camera Deterministic Replay Suite.
 */
export class AccuracyBenchmarkSuite {
  private readonly jitterRing = new Float32Array(BENCHMARK_WINDOW_SIZE);
  private readonly boneLenRing = new Float32Array(BENCHMARK_WINDOW_SIZE);
  private readonly errPxRing = new Float32Array(BENCHMARK_WINDOW_SIZE);
  private readonly triMmRing = new Float32Array(BENCHMARK_WINDOW_SIZE);
  private readonly syncMsRing = new Float32Array(BENCHMARK_WINDOW_SIZE);
  private readonly latMsRing = new Float32Array(BENCHMARK_WINDOW_SIZE);
  private head = 0;
  private count = 0;

  // Finite-difference state for 2nd-order jitter acceleration on active index tip / wrist
  private prevX = 0;
  private prevY = 0;
  private prevZ = 0;
  private prev2X = 0;
  private prev2Y = 0;
  private prev2Z = 0;
  private histCount = 0;

  private baseline: BenchmarkMetricsSnapshot | null = null;

  // Recording / Replay state
  private recording = false;
  private recordStartMs = 0;
  private recordedSamples: RecordedPacketSample[] = [];
  private recordedCals: CameraCalibration[] = [];
  private lastRecPerCam = new Map<string, number>();

  private activeRecording: BenchmarkRecording | null = null;
  private replaying = false;
  private replayPaused = false;
  private replayCursorMs = 0;
  private replayLastTickMs = 0;

  public pushFrame(frame: FusedHandFrame, inferenceLatencyMs = 0): void {
    const errPx = frame.syncTelemetry?.meanEpipolarErrorPx ?? 0;
    const triMm = (frame.meanTriangulationErrorMeters ?? 0) * 1000;
    const syncMs = frame.syncTelemetry?.syncSpreadMs ?? 0;

    let jitterMm = 0;
    let palmBoneLenMm = 0;
    const hand = frame.hands[0];
    if (hand && hand.landmarks3D.length >= 21) {
      const tip = hand.landmarks3D[8];
      const w = hand.landmarks3D[0];
      const m = hand.landmarks3D[9];
      palmBoneLenMm = Math.hypot(m.x - w.x, m.y - w.y, m.z - w.z) * 1000;

      if (this.histCount >= 2) {
        const ax = tip.x - 2 * this.prevX + this.prev2X;
        const ay = tip.y - 2 * this.prevY + this.prev2Y;
        const az = tip.z - 2 * this.prevZ + this.prev2Z;
        jitterMm = Math.min(200, Math.hypot(ax, ay, az) * 1000);
      }
      this.prev2X = this.prevX;
      this.prev2Y = this.prevY;
      this.prev2Z = this.prevZ;
      this.prevX = tip.x;
      this.prevY = tip.y;
      this.prevZ = tip.z;
      this.histCount = Math.min(3, this.histCount + 1);
    } else {
      this.histCount = 0;
    }

    this.jitterRing[this.head] = jitterMm;
    this.boneLenRing[this.head] = palmBoneLenMm;
    this.errPxRing[this.head] = errPx;
    this.triMmRing[this.head] = triMm;
    this.syncMsRing[this.head] = syncMs;
    this.latMsRing[this.head] = inferenceLatencyMs;

    this.head = (this.head + 1) % BENCHMARK_WINDOW_SIZE;
    if (this.count < BENCHMARK_WINDOW_SIZE) this.count += 1;
  }

  public getMetrics(): BenchmarkMetricsSnapshot {
    return {
      reprojectionErrorPx: Number(meanOf(this.errPxRing, this.count).toFixed(2)),
      triangulationErrorMm: Number(meanOf(this.triMmRing, this.count).toFixed(2)),
      boneLengthStdMm: Number(stdDev(this.boneLenRing, this.count).toFixed(2)),
      jitterRmsMm: Number(meanOf(this.jitterRing, this.count).toFixed(2)),
      syncSpreadMs: Number(meanOf(this.syncMsRing, this.count).toFixed(1)),
      inferenceLatencyMs: Number(meanOf(this.latMsRing, this.count).toFixed(1)),
      sampleCount: this.count,
    };
  }

  public getSparklines(): BenchmarkSparklines {
    return {
      jitterRmsMm: toOrderedArray(this.jitterRing, this.head, this.count),
      boneDriftMm: toOrderedArray(this.boneLenRing, this.head, this.count),
      errorPx: toOrderedArray(this.errPxRing, this.head, this.count),
    };
  }

  public captureBaseline(): BenchmarkMetricsSnapshot {
    this.baseline = this.getMetrics();
    return this.baseline;
  }

  public clearBaseline(): void {
    this.baseline = null;
  }

  public getBaseline(): BenchmarkMetricsSnapshot | null {
    return this.baseline;
  }

  // --- Multi-Camera Raw Stream Recorder & Deterministic Replay ---

  public startRecording(
    calibrations: ReadonlyMap<string, CameraCalibration>,
    nowMs: number
  ): void {
    this.recording = true;
    this.recordStartMs = nowMs;
    this.recordedSamples = [];
    this.lastRecPerCam.clear();
    this.recordedCals = Array.from(calibrations.values()).map((c) => ({
      ...c,
      matrixElements: [...c.matrixElements],
      trim: { ...c.trim },
    }));
  }

  public stopRecording(nowMs: number): BenchmarkRecording | null {
    if (!this.recording) return this.activeRecording;
    this.recording = false;
    const dur = Math.max(100, nowMs - this.recordStartMs);
    if (this.recordedSamples.length > 0) {
      this.activeRecording = {
        version: 1,
        createdAt: Date.now(),
        durationMs: dur,
        calibrations: this.recordedCals,
        samples: this.recordedSamples,
      };
    }
    return this.activeRecording;
  }

  public captureLiveStreamsIfRecording(
    streams: ReadonlyMap<string, CameraStreamEntry>,
    nowMs: number
  ): void {
    if (!this.recording) return;
    const elapsed = nowMs - this.recordStartMs;
    if (
      elapsed >= MAX_RECORDING_DURATION_MS ||
      this.recordedSamples.length >= MAX_RECORDING_PACKETS
    ) {
      this.stopRecording(nowMs);
      return;
    }

    streams.forEach((entry, camId) => {
      if (entry.status !== 'ONLINE' || !entry.lastPacket) return;
      const lastTs = this.lastRecPerCam.get(camId) ?? -1;
      if (entry.lastReceivedAt === lastTs) return;
      this.lastRecPerCam.set(camId, entry.lastReceivedAt);
      this.recordedSamples.push({
        tMs: elapsed,
        cameraId: camId,
        packet: JSON.parse(JSON.stringify(entry.lastPacket)) as RelayedHandFramePacket,
      });
    });
  }

  public isRecording(): boolean {
    return this.recording;
  }

  public isReplaying(): boolean {
    return this.replaying;
  }

  public isReplayPaused(): boolean {
    return this.replayPaused;
  }

  public getRecording(): BenchmarkRecording | null {
    return this.activeRecording;
  }

  public startReplay(nowMs: number): boolean {
    if (!this.activeRecording || this.activeRecording.samples.length === 0) {
      return false;
    }
    this.recording = false;
    this.replaying = true;
    this.replayPaused = false;
    this.replayCursorMs = 0;
    this.replayLastTickMs = nowMs;
    return true;
  }

  public stopReplay(): void {
    this.replaying = false;
    this.replayPaused = false;
  }

  public toggleReplayPause(): void {
    this.replayPaused = !this.replayPaused;
  }

  public seekReplayRatio(ratio: number): void {
    if (!this.activeRecording) return;
    const r = Math.max(0, Math.min(1, ratio));
    this.replayCursorMs = r * this.activeRecording.durationMs;
  }

  public getReplayProgress(): number {
    if (!this.activeRecording || this.activeRecording.durationMs <= 0) return 0;
    return Math.min(1, Math.max(0, this.replayCursorMs / this.activeRecording.durationMs));
  }

  /**
   * Builds a deterministic synthetic `Map<string, CameraStreamEntry>` at the current
   * replay cursor so all Phase 12–14 filters can be A/B tested on identical recorded motion.
   */
  public buildReplayStreams(nowMs: number): Map<string, CameraStreamEntry> | null {
    if (!this.replaying || !this.activeRecording) return null;
    if (!this.replayPaused) {
      const dt = Math.min(100, Math.max(0, nowMs - this.replayLastTickMs));
      this.replayCursorMs =
        (this.replayCursorMs + dt) % Math.max(100, this.activeRecording.durationMs);
    }
    this.replayLastTickMs = nowMs;

    const out = new Map<string, CameraStreamEntry>();
    const samples = this.activeRecording.samples;
    for (let i = 0; i < samples.length; i++) {
      const s = samples[i];
      if (s.tMs > this.replayCursorMs) break;
      const handCount = s.packet.hands.length;
      const avgConf =
        handCount > 0
          ? s.packet.hands.reduce((acc, h) => acc + h.score, 0) / handCount
          : 0;
      out.set(s.cameraId, {
        cameraId: s.cameraId,
        label: `Replay · ${s.cameraId}`,
        isLocal: false,
        transport: 'LOCAL',
        status: 'ONLINE',
        fps: 30,
        latencyMs: 0,
        handCount,
        avgConfidence: avgConf,
        lastReceivedAt: nowMs,
        lastPacket: s.packet,
      });
    }
    return out;
  }

  public exportJson(): string | null {
    if (!this.activeRecording) return null;
    return JSON.stringify(this.activeRecording);
  }

  public importJson(raw: string): boolean {
    try {
      const parsed = JSON.parse(raw) as BenchmarkRecording;
      if (
        parsed?.version === 1 &&
        Array.isArray(parsed.samples) &&
        parsed.samples.length > 0
      ) {
        this.activeRecording = parsed;
        this.replayCursorMs = 0;
        return true;
      }
    } catch {
      // Invalid file
    }
    return false;
  }
}

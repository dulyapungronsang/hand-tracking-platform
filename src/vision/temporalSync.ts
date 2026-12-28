import type { RelayedHandFramePacket } from '../types/stream';
import type {
  FaceTrackingData,
  Handedness,
  Point3D,
  TrackedHand,
  TrackedPose,
} from '../types/tracking';

export const RING_BUFFER_CAPACITY = 8;
export const CLOCK_PROBE_WINDOW = 10;
export const MAX_INTERP_GAP_MS = 110;
export const MAX_EXTRAP_LEAD_MS = 35;
export const EXTRAP_DECAY = 0.5;
export const EXTRAP_WEIGHT_FACTOR = 0.82;
export const MAX_PALM_JUMP_FOR_LERP = 0.25;
export const STALE_STREAM_MS = 180;

const PALM_ANCHORS = [0, 5, 9, 13, 17] as const;

export interface ClockProbeSample {
  rttMs: number;
  offsetMs: number;
  recordedAtMs: number;
}

/**
 * Display-initiated NTP-lite clock offset estimator using a rolling 10-sample
 * window biased strongly toward the minimum-RTT probe (rejects asymmetric jitter).
 */
export class ClockOffsetEstimator {
  private readonly windows = new Map<string, ClockProbeSample[]>();
  private readonly offsets = new Map<string, number>();
  private readonly halfRtts = new Map<string, number>();

  /**
   * Records a probe: `offsetSample = (t1Disp + rtt / 2) - t2Det`
   * such that `alignedTimeMs = detectorTimestamp + clockOffsetMs`.
   */
  public recordSample(
    cameraId: string,
    t1DispMs: number,
    t2DetMs: number,
    t3DispMs: number
  ): number | null {
    if (cameraId === 'local-display') {
      this.offsets.set(cameraId, 0);
      this.halfRtts.set(cameraId, 0);
      return 0;
    }

    const rttMs = t3DispMs - t1DispMs;
    if (!Number.isFinite(rttMs) || rttMs < 0 || rttMs > 5_000) {
      return null;
    }

    const offsetMs = t1DispMs + rttMs * 0.5 - t2DetMs;
    if (!Number.isFinite(offsetMs) || Math.abs(offsetMs) > 86_400_000) {
      return null;
    }

    let win = this.windows.get(cameraId);
    if (!win) {
      win = [];
      this.windows.set(cameraId, win);
    }

    win.push({ rttMs, offsetMs, recordedAtMs: t3DispMs });
    if (win.length > CLOCK_PROBE_WINDOW) {
      win.shift();
    }

    // Find minimum-RTT sample in window
    let minRtt = Infinity;
    for (let i = 0; i < win.length; i++) {
      if (win[i].rttMs < minRtt) minRtt = win[i].rttMs;
    }

    // Weighted average strongly biased toward minimum RTT
    let wSum = 0;
    let offSum = 0;
    for (let i = 0; i < win.length; i++) {
      const s = win[i];
      const excess = Math.max(0, s.rttMs - minRtt);
      const w = 1 / (1 + (excess * excess) / 4);
      wSum += w;
      offSum += w * s.offsetMs;
    }

    const estOffset = wSum > 0 ? offSum / wSum : offsetMs;
    const prevOffset = this.offsets.get(cameraId);
    const smoothedOffset =
      prevOffset === undefined || Math.abs(estOffset - prevOffset) > 250
        ? estOffset
        : prevOffset * 0.65 + estOffset * 0.35;

    this.offsets.set(cameraId, smoothedOffset);
    this.halfRtts.set(cameraId, minRtt * 0.5);
    return smoothedOffset;
  }

  public getOffsetMs(cameraId: string): number {
    if (cameraId === 'local-display') return 0;
    return this.offsets.get(cameraId) ?? 0;
  }

  public getHalfRttMs(cameraId: string): number {
    if (cameraId === 'local-display') return 0;
    return this.halfRtts.get(cameraId) ?? 0;
  }

  public removeCamera(cameraId: string): void {
    this.windows.delete(cameraId);
    this.offsets.delete(cameraId);
    this.halfRtts.delete(cameraId);
  }

  public clear(): void {
    this.windows.clear();
    this.offsets.clear();
    this.halfRtts.clear();
  }
}

export interface BufferedCameraFrame {
  alignedTimeMs: number;
  receivedAtMs: number;
  packet: RelayedHandFramePacket;
}

export interface SyncedCameraSample {
  cameraId: string;
  alignedTimeMs: number;
  /** True if extrapolated beyond the newest frame */
  extrapolated: boolean;
  /** Confidence multiplier (1.0 normal, reduced when extrapolating) */
  weightMultiplier: number;
  packet: RelayedHandFramePacket;
}

export interface SynchronizedFramesResult {
  samples: Map<string, SyncedCameraSample>;
  /** Max timestamp skew across included cameras after alignment (ms) */
  syncSpreadMs: number;
  tTargetMs: number;
}

export function computeAdaptiveSyncDelayMs(maxOnlineHalfRttMs: number): number {
  const raw = maxOnlineHalfRttMs + 12;
  return raw < 15 ? 15 : raw > 65 ? 65 : raw;
}

function palmCenterNorm(hand: TrackedHand): { x: number; y: number } {
  let sx = 0;
  let sy = 0;
  for (let i = 0; i < PALM_ANCHORS.length; i++) {
    const lm = hand.landmarks[PALM_ANCHORS[i]];
    sx += lm.x;
    sy += lm.y;
  }
  const inv = 1 / PALM_ANCHORS.length;
  return { x: sx * inv, y: sy * inv };
}

function lerpPoints3D<T extends Point3D>(
  a: readonly T[],
  b: readonly T[],
  alpha: number
): Point3D[] {
  const n = Math.min(a.length, b.length);
  const out = new Array<Point3D>(n);
  for (let i = 0; i < n; i++) {
    const pa = a[i];
    const pb = b[i];
    out[i] = {
      x: pa.x + (pb.x - pa.x) * alpha,
      y: pa.y + (pb.y - pa.y) * alpha,
      z: pa.z + (pb.z - pa.z) * alpha,
    };
  }
  return out;
}

function lerpNormPoints(
  a: readonly (Point3D & { visibility?: number })[],
  b: readonly (Point3D & { visibility?: number })[],
  alpha: number
): Array<Point3D & { visibility?: number }> {
  const n = Math.min(a.length, b.length);
  const out = new Array<Point3D & { visibility?: number }>(n);
  for (let i = 0; i < n; i++) {
    const pa = a[i];
    const pb = b[i];
    const va = pa.visibility;
    const vb = pb.visibility;
    out[i] = {
      x: pa.x + (pb.x - pa.x) * alpha,
      y: pa.y + (pb.y - pa.y) * alpha,
      z: pa.z + (pb.z - pa.z) * alpha,
      ...(va !== undefined || vb !== undefined
        ? { visibility: (va ?? 1) + ((vb ?? 1) - (va ?? 1)) * alpha }
        : {}),
    };
  }
  return out;
}

function interpolateHand(
  handA: TrackedHand,
  handB: TrackedHand,
  alpha: number,
  allowJumpSnap = true
): TrackedHand {
  const ca = palmCenterNorm(handA);
  const cb = palmCenterNorm(handB);
  const jump = Math.hypot(cb.x - ca.x, cb.y - ca.y);

  if (allowJumpSnap && jump > MAX_PALM_JUMP_FOR_LERP) {
    return alpha >= 0.5 ? handB : handA;
  }

  return {
    handedness: handA.handedness,
    score: handA.score + (handB.score - handA.score) * Math.max(0, Math.min(1, alpha)),
    landmarks: lerpNormPoints(handA.landmarks, handB.landmarks, alpha),
    worldLandmarks: lerpPoints3D(handA.worldLandmarks, handB.worldLandmarks, alpha),
  };
}

function interpolatePose(
  poseA: TrackedPose | undefined,
  poseB: TrackedPose | undefined,
  alpha: number
): TrackedPose | undefined {
  if (!poseA && !poseB) return undefined;
  if (!poseA) return poseB;
  if (!poseB) return poseA;
  const clamped = Math.max(0, Math.min(1, alpha));
  return {
    score: poseA.score + (poseB.score - poseA.score) * clamped,
    landmarks: lerpNormPoints(poseA.landmarks, poseB.landmarks, alpha).map((p) => ({
      x: p.x,
      y: p.y,
      z: p.z,
      visibility: p.visibility ?? 1,
    })),
    worldLandmarks: lerpPoints3D(poseA.worldLandmarks, poseB.worldLandmarks, alpha),
  };
}

function interpolateFace(
  faceA: FaceTrackingData | undefined,
  faceB: FaceTrackingData | undefined,
  alpha: number
): FaceTrackingData | undefined {
  if (!faceA && !faceB) return undefined;
  if (!faceA) return faceB;
  if (!faceB) return faceA;
  const clamped = Math.max(0, Math.min(1, alpha));
  const len = Math.min(faceA.blendshapes.length, faceB.blendshapes.length);
  const blendshapes = new Array<number>(len);
  for (let i = 0; i < len; i++) {
    const v = faceA.blendshapes[i] + (faceB.blendshapes[i] - faceA.blendshapes[i]) * alpha;
    blendshapes[i] = v < 0 ? 0 : v > 1 ? 1 : v;
  }

  const posA = faceA.headPose.position;
  const posB = faceB.headPose.position;
  const qa = faceA.headPose.quaternion;
  const qb = faceB.headPose.quaternion;
  const dot = qa[0] * qb[0] + qa[1] * qb[1] + qa[2] * qb[2] + qa[3] * qb[3];
  const sign = dot < 0 ? -1 : 1;
  const qx = qa[0] + (qb[0] * sign - qa[0]) * clamped;
  const qy = qa[1] + (qb[1] * sign - qa[1]) * clamped;
  const qz = qa[2] + (qb[2] * sign - qa[2]) * clamped;
  const qw = qa[3] + (qb[3] * sign - qa[3]) * clamped;
  const qLen = Math.hypot(qx, qy, qz, qw) || 1;

  return {
    score: faceA.score + (faceB.score - faceA.score) * clamped,
    headPose: {
      position: [
        posA[0] + (posB[0] - posA[0]) * clamped,
        posA[1] + (posB[1] - posA[1]) * clamped,
        posA[2] + (posB[2] - posA[2]) * clamped,
      ],
      quaternion: [qx / qLen, qy / qLen, qz / qLen, qw / qLen],
    },
    blendshapes,
    landmarks: clamped >= 0.5 ? faceB.landmarks ?? faceA.landmarks : faceA.landmarks ?? faceB.landmarks,
  };
}

function interpolatePackets(
  a: RelayedHandFramePacket,
  b: RelayedHandFramePacket,
  alpha: number,
  targetTimeMs: number,
  isExtrapolation: boolean
): RelayedHandFramePacket {
  const byHandA = new Map<Handedness, TrackedHand>();
  const byHandB = new Map<Handedness, TrackedHand>();
  for (const h of a.hands) byHandA.set(h.handedness, h);
  for (const h of b.hands) byHandB.set(h.handedness, h);

  const hands: TrackedHand[] = [];
  for (const side of ['Left', 'Right'] as const) {
    const ha = byHandA.get(side);
    const hb = byHandB.get(side);
    if (ha && hb) {
      hands.push(interpolateHand(ha, hb, alpha, !isExtrapolation));
    } else if (!isExtrapolation) {
      if (hb && alpha >= 0.5) hands.push(hb);
      else if (ha && alpha < 0.5) hands.push(ha);
    } else if (hb) {
      hands.push(hb);
    }
  }

  return {
    ...(alpha >= 0.5 ? b : a),
    timestamp: targetTimeMs,
    hands,
    pose: interpolatePose(a.pose, b.pose, alpha),
    face: interpolateFace(a.face, b.face, alpha),
  };
}

/**
 * Per-camera sorted ring buffer (capacity 8) performing sub-frame linear
 * interpolation (<= 110ms gap) and damped linear extrapolation (<= 35ms lead).
 */
export class TemporalSyncBuffer {
  public readonly clockEstimator = new ClockOffsetEstimator();
  private readonly buffers = new Map<string, BufferedCameraFrame[]>();

  public pushFrame(
    cameraId: string,
    packet: RelayedHandFramePacket,
    receivedAtMs = Date.now(),
    overrideAlignedTimeMs?: number
  ): number {
    const offsetMs = this.clockEstimator.getOffsetMs(cameraId);
    const alignedTimeMs =
      overrideAlignedTimeMs !== undefined
        ? overrideAlignedTimeMs
        : Number.isFinite(packet.timestamp) && packet.timestamp > 1_000_000_000_000
          ? packet.timestamp + offsetMs
          : receivedAtMs;

    let buf = this.buffers.get(cameraId);
    if (!buf) {
      buf = [];
      this.buffers.set(cameraId, buf);
    }

    // Deduplicate identical packet timestamp
    if (buf.length > 0 && buf[buf.length - 1].alignedTimeMs === alignedTimeMs) {
      buf[buf.length - 1] = { alignedTimeMs, receivedAtMs, packet };
      return alignedTimeMs;
    }

    buf.push({ alignedTimeMs, receivedAtMs, packet });
    // Maintain sorted order by alignedTimeMs (tiny array length <= 8)
    for (let i = buf.length - 1; i > 0; i--) {
      if (buf[i].alignedTimeMs < buf[i - 1].alignedTimeMs) {
        const tmp = buf[i];
        buf[i] = buf[i - 1];
        buf[i - 1] = tmp;
      } else {
        break;
      }
    }

    if (buf.length > RING_BUFFER_CAPACITY) {
      buf.shift();
    }
    return alignedTimeMs;
  }

  public removeCamera(cameraId: string): void {
    this.buffers.delete(cameraId);
    this.clockEstimator.removeCamera(cameraId);
  }

  public clear(): void {
    this.buffers.clear();
    this.clockEstimator.clear();
  }

  public sampleSynchronizedFrames(
    tTargetMs: number,
    maxAgeMs = STALE_STREAM_MS
  ): SynchronizedFramesResult {
    const samples = new Map<string, SyncedCameraSample>();
    let minAligned = Infinity;
    let maxAligned = -Infinity;

    for (const [cameraId, buf] of this.buffers.entries()) {
      if (buf.length === 0) continue;

      const newest = buf[buf.length - 1];
      if (tTargetMs - newest.alignedTimeMs > maxAgeMs) {
        continue;
      }

      // Case 1: tTarget is at or after newest frame -> check damped extrapolation
      if (tTargetMs >= newest.alignedTimeMs) {
        const leadMs = tTargetMs - newest.alignedTimeMs;
        if (leadMs <= MAX_EXTRAP_LEAD_MS && buf.length >= 2) {
          const prev = buf[buf.length - 2];
          const dt = newest.alignedTimeMs - prev.alignedTimeMs;
          if (dt > 1 && dt <= MAX_INTERP_GAP_MS) {
            const rawAlpha = 1 + (leadMs / dt) * EXTRAP_DECAY;
            const packet = interpolatePackets(
              prev.packet,
              newest.packet,
              rawAlpha,
              tTargetMs,
              true
            );
            samples.set(cameraId, {
              cameraId,
              alignedTimeMs: tTargetMs,
              extrapolated: true,
              weightMultiplier: EXTRAP_WEIGHT_FACTOR,
              packet,
            });
            minAligned = Math.min(minAligned, newest.alignedTimeMs);
            maxAligned = Math.max(maxAligned, newest.alignedTimeMs);
            continue;
          }
        }
        // Fallback: use newest directly
        samples.set(cameraId, {
          cameraId,
          alignedTimeMs: newest.alignedTimeMs,
          extrapolated: false,
          weightMultiplier: 1.0,
          packet: newest.packet,
        });
        minAligned = Math.min(minAligned, newest.alignedTimeMs);
        maxAligned = Math.max(maxAligned, newest.alignedTimeMs);
        continue;
      }

      // Case 2: Find bracketing frames A (tA <= tTarget) and B (tB >= tTarget)
      let frameA: BufferedCameraFrame | null = null;
      let frameB: BufferedCameraFrame | null = null;
      for (let i = 0; i < buf.length; i++) {
        if (buf[i].alignedTimeMs <= tTargetMs) {
          frameA = buf[i];
        } else {
          frameB = buf[i];
          break;
        }
      }

      if (frameA && frameB) {
        const gap = frameB.alignedTimeMs - frameA.alignedTimeMs;
        if (gap > 0 && gap <= MAX_INTERP_GAP_MS) {
          const alpha = (tTargetMs - frameA.alignedTimeMs) / gap;
          const packet = interpolatePackets(
            frameA.packet,
            frameB.packet,
            alpha,
            tTargetMs,
            false
          );
          samples.set(cameraId, {
            cameraId,
            alignedTimeMs: tTargetMs,
            extrapolated: false,
            weightMultiplier: 1.0,
            packet,
          });
          minAligned = Math.min(minAligned, tTargetMs);
          maxAligned = Math.max(maxAligned, tTargetMs);
        } else {
          const dA = Math.abs(tTargetMs - frameA.alignedTimeMs);
          const dB = Math.abs(frameB.alignedTimeMs - tTargetMs);
          const pick = dA <= dB ? frameA : frameB;
          samples.set(cameraId, {
            cameraId,
            alignedTimeMs: pick.alignedTimeMs,
            extrapolated: false,
            weightMultiplier: 1.0,
            packet: pick.packet,
          });
          minAligned = Math.min(minAligned, pick.alignedTimeMs);
          maxAligned = Math.max(maxAligned, pick.alignedTimeMs);
        }
      } else {
        // Older than oldest buffered frame -> pick oldest available
        const pick = buf[0];
        samples.set(cameraId, {
          cameraId,
          alignedTimeMs: pick.alignedTimeMs,
          extrapolated: false,
          weightMultiplier: 1.0,
          packet: pick.packet,
        });
        minAligned = Math.min(minAligned, pick.alignedTimeMs);
        maxAligned = Math.max(maxAligned, pick.alignedTimeMs);
      }
    }

    const syncSpreadMs =
      samples.size >= 2 && Number.isFinite(minAligned) && Number.isFinite(maxAligned)
        ? Math.max(0, maxAligned - minAligned)
        : 0;

    return {
      samples,
      syncSpreadMs,
      tTargetMs,
    };
  }
}

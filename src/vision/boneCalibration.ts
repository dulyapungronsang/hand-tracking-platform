import type { FusedPoseLandmark3D } from './multiCameraFusion';

export interface BodyBoneProfile {
  pelvisToChest: number;
  shoulderWidth: number;
  hipWidth: number;
  neckLength: number;
  upperArm: number;
  forearm: number;
  thigh: number;
  shin: number;
  footLength: number;
  /** World-space Y coordinate of real floor (may be < 0 on tabletop-calibrated scenes) */
  calibratedFloorY: number;
  /** Vertical offset from real floor to ankle landmarks (#27/#28) */
  ankleHeightOffset: number;
  sampleCount: number;
  boneLengthStdMm: number;
  calibratedAt: number;
}

export type BoneCapturePhase = 'IDLE' | 'COUNTDOWN' | 'CAPTURING' | 'DONE';

export interface BoneCaptureStatus {
  phase: BoneCapturePhase;
  remainingSec: number;
  collectedSamples: number;
  targetSamples: number;
}

const STORAGE_KEY = 'ht_phase14_bone_profile_v1';
const COUNTDOWN_MS = 3000;
const CAPTURE_DURATION_MS = 2000;
export const BONE_CAPTURE_TARGET_SAMPLES = 30;
const MIN_VISIBILITY = 0.5;

const REQUIRED_LANDMARKS = [
  11, 12, // shoulders
  13, 14, // elbows
  15, 16, // wrists
  23, 24, // hips
  25, 26, // knees
  27, 28, // ankles
] as const;

export const DEFAULT_BODY_BONE_PROFILE: BodyBoneProfile = {
  pelvisToChest: 0.46,
  shoulderWidth: 0.38,
  hipWidth: 0.22,
  neckLength: 0.16,
  upperArm: 0.28,
  forearm: 0.26,
  thigh: 0.43,
  shin: 0.41,
  footLength: 0.16,
  calibratedFloorY: -0.75,
  ankleHeightOffset: 0.085,
  sampleCount: 0,
  boneLengthStdMm: 0,
  calibratedAt: 0,
};

function dist3(
  a: { x: number; y: number; z: number },
  b: { x: number; y: number; z: number }
): number {
  return Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);
}

function mid3(
  a: { x: number; y: number; z: number },
  b: { x: number; y: number; z: number }
): { x: number; y: number; z: number } {
  return {
    x: (a.x + b.x) * 0.5,
    y: (a.y + b.y) * 0.5,
    z: (a.z + b.z) * 0.5,
  };
}

function median(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = values.slice().sort((a, b) => a - b);
  const m = sorted.length >> 1;
  return (sorted.length & 1) === 1
    ? sorted[m]
    : (sorted[m - 1] + sorted[m]) * 0.5;
}

function stdDev(values: number[]): number {
  if (values.length < 2) return 0;
  let sum = 0;
  for (let i = 0; i < values.length; i++) sum += values[i];
  const mean = sum / values.length;
  let sq = 0;
  for (let i = 0; i < values.length; i++) {
    const d = values[i] - mean;
    sq += d * d;
  }
  return Math.sqrt(sq / values.length);
}

export function loadBodyBoneProfile(): BodyBoneProfile {
  try {
    if (typeof window === 'undefined') return { ...DEFAULT_BODY_BONE_PROFILE };
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return { ...DEFAULT_BODY_BONE_PROFILE };
    const parsed = JSON.parse(raw) as Partial<BodyBoneProfile>;
    if (
      typeof parsed.pelvisToChest === 'number' &&
      typeof parsed.upperArm === 'number' &&
      typeof parsed.thigh === 'number'
    ) {
      return { ...DEFAULT_BODY_BONE_PROFILE, ...parsed };
    }
  } catch {
    // Ignore storage errors
  }
  return { ...DEFAULT_BODY_BONE_PROFILE };
}

export function saveBodyBoneProfile(profile: BodyBoneProfile): void {
  try {
    if (typeof window === 'undefined') return;
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(profile));
  } catch {
    // Ignore quota errors
  }
}

export function resetToDefaultProfile(): BodyBoneProfile {
  const fresh = { ...DEFAULT_BODY_BONE_PROFILE };
  try {
    if (typeof window !== 'undefined') {
      window.localStorage.removeItem(STORAGE_KEY);
    }
  } catch {
    // Ignore
  }
  return fresh;
}

interface BoneSample {
  pelvisToChest: number;
  shoulderWidth: number;
  hipWidth: number;
  neckLength: number;
  upperArm: number;
  forearm: number;
  thigh: number;
  shin: number;
  footLength: number;
  floorY: number;
  ankleOffset: number;
}

/**
 * Non-blocking T-Pose / A-Pose bone calibration state machine:
 * `IDLE -> COUNTDOWN (3s) -> CAPTURING (2s, ~30 valid frames) -> DONE`
 */
export class BoneCalibrationController {
  private phase: BoneCapturePhase = 'IDLE';
  private phaseStartedMs = 0;
  private samples: BoneSample[] = [];
  private activeProfile: BodyBoneProfile;

  constructor(initialProfile?: BodyBoneProfile) {
    this.activeProfile = initialProfile
      ? { ...initialProfile }
      : loadBodyBoneProfile();
  }

  public getProfile(): BodyBoneProfile {
    return this.activeProfile;
  }

  public setFloorY(floorY: number): BodyBoneProfile {
    const clamped = Math.max(-2.5, Math.min(1.5, floorY));
    this.activeProfile = {
      ...this.activeProfile,
      calibratedFloorY: clamped,
    };
    saveBodyBoneProfile(this.activeProfile);
    return this.activeProfile;
  }

  public resetProfile(): BodyBoneProfile {
    this.phase = 'IDLE';
    this.samples = [];
    this.activeProfile = resetToDefaultProfile();
    return this.activeProfile;
  }

  public startCapture(nowMs: number): void {
    this.phase = 'COUNTDOWN';
    this.phaseStartedMs = nowMs;
    this.samples = [];
  }

  public cancelCapture(): void {
    this.phase = 'IDLE';
    this.samples = [];
  }

  public getStatus(nowMs: number): BoneCaptureStatus {
    if (this.phase === 'COUNTDOWN') {
      const elapsed = Math.max(0, nowMs - this.phaseStartedMs);
      return {
        phase: 'COUNTDOWN',
        remainingSec: Math.max(0, (COUNTDOWN_MS - elapsed) * 0.001),
        collectedSamples: 0,
        targetSamples: BONE_CAPTURE_TARGET_SAMPLES,
      };
    }
    if (this.phase === 'CAPTURING') {
      const elapsed = Math.max(0, nowMs - this.phaseStartedMs);
      return {
        phase: 'CAPTURING',
        remainingSec: Math.max(0, (CAPTURE_DURATION_MS - elapsed) * 0.001),
        collectedSamples: this.samples.length,
        targetSamples: BONE_CAPTURE_TARGET_SAMPLES,
      };
    }
    return {
      phase: this.phase,
      remainingSec: 0,
      collectedSamples: this.samples.length,
      targetSamples: BONE_CAPTURE_TARGET_SAMPLES,
    };
  }

  /**
   * Feeds one fused pose frame into the state machine.
   * Returns the newly saved `BodyBoneProfile` on the exact tick calibration finishes.
   */
  public ingestPoseFrame(
    landmarks: readonly FusedPoseLandmark3D[],
    nowMs: number
  ): BodyBoneProfile | null {
    if (this.phase === 'IDLE' || this.phase === 'DONE') return null;

    if (this.phase === 'COUNTDOWN') {
      if (nowMs - this.phaseStartedMs >= COUNTDOWN_MS) {
        this.phase = 'CAPTURING';
        this.phaseStartedMs = nowMs;
        this.samples = [];
      } else {
        return null;
      }
    }

    // Validate required landmarks visibility
    if (landmarks.length < 33) return null;
    for (let i = 0; i < REQUIRED_LANDMARKS.length; i++) {
      const lm = landmarks[REQUIRED_LANDMARKS[i]];
      if (!lm || lm.visibility < MIN_VISIBILITY) {
        return this.checkFinishByTime(nowMs);
      }
    }

    const lShoulder = landmarks[11];
    const rShoulder = landmarks[12];
    const lElbow = landmarks[13];
    const rElbow = landmarks[14];
    const lWrist = landmarks[15];
    const rWrist = landmarks[16];
    const lHip = landmarks[23];
    const rHip = landmarks[24];
    const lKnee = landmarks[25];
    const rKnee = landmarks[26];
    const lAnkle = landmarks[27];
    const rAnkle = landmarks[28];

    const pelvis = mid3(lHip, rHip);
    const chest = mid3(lShoulder, rShoulder);
    const nose = landmarks[0];

    // Symmetrized Left/Right bone pair lengths
    const upperArm = 0.5 * (dist3(lShoulder, lElbow) + dist3(rShoulder, rElbow));
    const forearm = 0.5 * (dist3(lElbow, lWrist) + dist3(rElbow, rWrist));
    const thigh = 0.5 * (dist3(lHip, lKnee) + dist3(rHip, rKnee));
    const shin = 0.5 * (dist3(lKnee, lAnkle) + dist3(rKnee, rAnkle));
    const shoulderWidth = dist3(lShoulder, rShoulder);
    const hipWidth = dist3(lHip, rHip);
    const pelvisToChest = dist3(pelvis, chest);
    const neckLength =
      nose && nose.visibility >= 0.4
        ? Math.max(0.09, Math.min(0.32, dist3(chest, nose)))
        : 0.16;

    // Foot landmarks (#29..#32) for real floor Y estimation
    let minFootY = Math.min(lAnkle.y, rAnkle.y) - 0.08;
    let footLenSum = 0;
    let footLenCount = 0;
    if (landmarks[29]?.visibility >= 0.35 && landmarks[31]?.visibility >= 0.35) {
      minFootY = Math.min(minFootY, landmarks[29].y, landmarks[31].y);
      footLenSum += dist3(landmarks[29], landmarks[31]);
      footLenCount += 1;
    }
    if (landmarks[30]?.visibility >= 0.35 && landmarks[32]?.visibility >= 0.35) {
      minFootY = Math.min(minFootY, landmarks[30].y, landmarks[32].y);
      footLenSum += dist3(landmarks[30], landmarks[32]);
      footLenCount += 1;
    }
    const avgAnkleY = 0.5 * (lAnkle.y + rAnkle.y);
    const ankleOffset = Math.max(0.03, Math.min(0.18, avgAnkleY - minFootY));
    const footLength = footLenCount > 0 ? footLenSum / footLenCount : 0.16;

    this.samples.push({
      pelvisToChest,
      shoulderWidth,
      hipWidth,
      neckLength,
      upperArm,
      forearm,
      thigh,
      shin,
      footLength,
      floorY: minFootY,
      ankleOffset,
    });

    if (this.samples.length >= BONE_CAPTURE_TARGET_SAMPLES) {
      return this.finalizeProfile(nowMs);
    }
    return this.checkFinishByTime(nowMs);
  }

  private checkFinishByTime(nowMs: number): BodyBoneProfile | null {
    if (nowMs - this.phaseStartedMs >= CAPTURE_DURATION_MS) {
      if (this.samples.length >= 6) {
        return this.finalizeProfile(nowMs);
      }
      this.phase = 'IDLE';
      this.samples = [];
    }
    return null;
  }

  private finalizeProfile(nowMs: number): BodyBoneProfile {
    const s = this.samples;
    const armStd = stdDev(s.map((x) => x.upperArm));
    const legStd = stdDev(s.map((x) => x.thigh));
    const profile: BodyBoneProfile = {
      pelvisToChest: median(s.map((x) => x.pelvisToChest)),
      shoulderWidth: median(s.map((x) => x.shoulderWidth)),
      hipWidth: median(s.map((x) => x.hipWidth)),
      neckLength: median(s.map((x) => x.neckLength)),
      upperArm: median(s.map((x) => x.upperArm)),
      forearm: median(s.map((x) => x.forearm)),
      thigh: median(s.map((x) => x.thigh)),
      shin: median(s.map((x) => x.shin)),
      footLength: median(s.map((x) => x.footLength)),
      calibratedFloorY: median(s.map((x) => x.floorY)),
      ankleHeightOffset: median(s.map((x) => x.ankleOffset)),
      sampleCount: s.length,
      boneLengthStdMm: Number(((armStd + legStd) * 500).toFixed(2)),
      calibratedAt: nowMs,
    };

    this.activeProfile = profile;
    saveBodyBoneProfile(profile);
    this.phase = 'DONE';
    return profile;
  }

  public snapFloorToFeet(landmarks: readonly FusedPoseLandmark3D[]): BodyBoneProfile {
    if (landmarks.length < 33) return this.activeProfile;
    let minY = Math.min(landmarks[27].y, landmarks[28].y);
    for (const idx of [29, 30, 31, 32]) {
      const lm = landmarks[idx];
      if (lm && lm.visibility >= 0.3 && lm.y < minY) minY = lm.y;
    }
    return this.setFloorY(minY);
  }
}

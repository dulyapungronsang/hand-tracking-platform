/**
 * Zero-GC 3D Adaptive Constant-Acceleration Kalman Filter (`[p, v, a]` per axis).
 * Pre-allocates flat `Float32Array` buffers for 21 Left hand, 21 Right hand, and
 * 33 Pose 3D landmarks (75 landmarks * 3 axes = 225 scalar filters).
 */

export const KALMAN_GATE_THRESHOLD = 16.0;
export const KALMAN_OCCLUSION_PREDICT_MAX_MS = 120;
export const KALMAN_RESET_AFTER_MS = 120;
const KALMAN_MAX_JUMP_M = 0.22;
const KALMAN_MAX_VEL_MPS = 2.5;
const KALMAN_MAX_ACC_MPS2 = 12.0;

export interface KalmanUpdateMeta {
  confidence: number; // [0..1]
  contributingCameras: number; // >= 2 triangulated vs 1 fallback
  triangulationErrorMeters?: number;
}

class AxisKalmanBank {
  public readonly count: number;
  // State [p, v, a] per axis -> count * 3
  private readonly x: Float32Array;
  // Symmetric 3x3 covariance [p00, p01, p02, p11, p12, p22] -> count * 6
  private readonly P: Float32Array;
  private readonly initialized: Uint8Array;
  private readonly lastSeenMs: Float64Array;

  constructor(count: number) {
    this.count = count;
    this.x = new Float32Array(count * 3);
    this.P = new Float32Array(count * 6);
    this.initialized = new Uint8Array(count);
    this.lastSeenMs = new Float64Array(count);
  }

  public resetAll(): void {
    this.initialized.fill(0);
    this.x.fill(0);
    this.P.fill(0);
    this.lastSeenMs.fill(0);
  }

  public resetIndex(idx: number): void {
    this.initialized[idx] = 0;
    const s = idx * 3;
    this.x[s] = 0;
    this.x[s + 1] = 0;
    this.x[s + 2] = 0;
    const c = idx * 6;
    this.P[c] = 1e-2;
    this.P[c + 1] = 0;
    this.P[c + 2] = 0;
    this.P[c + 3] = 1.0;
    this.P[c + 4] = 0;
    this.P[c + 5] = 4.0;
  }

  public isActive(idx: number): boolean {
    return this.initialized[idx] === 1;
  }

  public getPosition(idx: number): number {
    return this.x[idx * 3];
  }

  /**
   * Predict + Update step for one axis of one landmark.
   * Returns `{ value, gated }`.
   */
  public update(
    idx: number,
    measurement: number,
    nowMs: number,
    baseR: number,
    gateThreshold: number
  ): { value: number; gated: boolean } {
    const s = idx * 3;
    const c = idx * 6;

    if (
      this.initialized[idx] === 0 ||
      !Number.isFinite(measurement) ||
      nowMs - this.lastSeenMs[idx] > KALMAN_RESET_AFTER_MS ||
      Math.abs(measurement - this.x[s]) > KALMAN_MAX_JUMP_M
    ) {
      this.initialized[idx] = 1;
      this.lastSeenMs[idx] = nowMs;
      this.x[s] = Number.isFinite(measurement) ? measurement : 0;
      this.x[s + 1] = 0;
      this.x[s + 2] = 0;
      this.P[c] = Math.max(1e-4, baseR);
      this.P[c + 1] = 0;
      this.P[c + 2] = 0;
      this.P[c + 3] = 1.0;
      this.P[c + 4] = 0;
      this.P[c + 5] = 4.0;
      return { value: this.x[s], gated: false };
    }

    const dtMs = nowMs - this.lastSeenMs[idx];
    const dt = dtMs > 0 ? Math.min(0.05, Math.max(0.001, dtMs * 0.001)) : 1 / 60;
    const dt2 = dt * dt;
    const dt3 = dt2 * dt;
    const dt4 = dt2 * dt2;
    const resumedAfterGap = dtMs > 200;

    // Predict state: p' = p + v*dt + 0.5*a*dt^2, v' = v + a*dt, a' = 0.85*a
    const p0 = this.x[s];
    const v0 = this.x[s + 1];
    const a0 = this.x[s + 2];

    const pPred = p0 + v0 * dt + 0.5 * a0 * dt2;
    const vPred = v0 + a0 * dt;
    const aPred = a0 * 0.85;

    // Predict covariance using baseline Q first so a corrupt spike cannot
    // inflate its own innovation variance S0 to evade Mahalanobis gating.
    const p00 = this.P[c];
    const p01 = this.P[c + 1];
    const p02 = this.P[c + 2];
    const p11 = this.P[c + 3];
    const p12 = this.P[c + 4];
    const p22 = this.P[c + 5];

    const hDt2 = 0.5 * dt2;
    const fp00 = p00 + dt * p01 + hDt2 * p02;
    const fp01 = p01 + dt * p11 + hDt2 * p12;
    const fp02 = p02 + dt * p12 + hDt2 * p22;
    const fp11 = p11 + dt * p12;
    const fp12 = p12 + dt * p22;
    const fp22 = p22;

    const innov = measurement - pPred;
    const innovAbs = Math.abs(innov);
    const baseQ = 0.00012;
    const baseNp00 = fp00 + dt * fp01 + hDt2 * fp02 + baseQ;

    // Mahalanobis innovation gating
    let R = Math.max(1e-6, baseR);
    const S0 = baseNp00 + R;
    const d2 = (innov * innov) / S0;
    let gated = false;

    if (!resumedAfterGap && d2 > gateThreshold) {
      // Huber-style soft rejection: inflate R heavily
      R *= (d2 / Math.max(1, gateThreshold)) * 12.0;
      gated = true;
    }

    // Adaptive Q scales with innovation magnitude only for non-gated motion
    const qScale = gated ? 0.25 : innovAbs > 0.04 ? 4.0 : innovAbs > 0.015 ? 1.8 : 0.45;
    const qJerk2 = 12.0 * qScale;

    const np00 = Math.max(1e-6, fp00 + dt * fp01 + hDt2 * fp02 + 0.25 * dt4 * qJerk2);
    const np01 = fp01 + dt * fp11 + hDt2 * fp12 + 0.5 * dt3 * qJerk2;
    const np02 = fp02 + dt * fp12 + hDt2 * fp22 + 0.5 * dt2 * qJerk2;
    const np11 = Math.max(1e-6, fp11 + dt * fp12 + dt2 * qJerk2);
    const np12 = fp12 + dt * fp22 + dt * qJerk2;
    const np22 = Math.max(1e-6, fp22 + qJerk2 * dt);

    const S = np00 + R;
    const invS = 1 / S;
    const k0 = np00 * invS;
    const k1 = np01 * invS;
    const k2 = np02 * invS;

    this.x[s] = pPred + k0 * innov;
    const rawV = vPred + k1 * innov;
    const rawA = aPred + k2 * innov;
    this.x[s + 1] = Math.max(-KALMAN_MAX_VEL_MPS, Math.min(KALMAN_MAX_VEL_MPS, rawV));
    this.x[s + 2] = Math.max(-KALMAN_MAX_ACC_MPS2, Math.min(KALMAN_MAX_ACC_MPS2, rawA));

    this.P[c] = Math.min(1.0, Math.max(1e-6, (1 - k0) * np00));
    this.P[c + 1] = (1 - k0) * np01;
    this.P[c + 2] = (1 - k0) * np02;
    this.P[c + 3] = Math.min(4.0, Math.max(1e-6, np11 - k1 * np01));
    this.P[c + 4] = np12 - k1 * np02;
    this.P[c + 5] = Math.min(16.0, Math.max(1e-6, np22 - k2 * np02));

    this.lastSeenMs[idx] = nowMs;
    return { value: this.x[s], gated };
  }

  /**
   * Brief velocity-damped prediction-only step when a landmark drops out (<= 150ms).
   */
  public predictOnly(idx: number, nowMs: number): number | null {
    if (this.initialized[idx] === 0) return null;
    const gapMs = nowMs - this.lastSeenMs[idx];
    if (gapMs > KALMAN_OCCLUSION_PREDICT_MAX_MS) {
      return null;
    }

    const s = idx * 3;
    const dt = Math.min(0.05, Math.max(0.008, gapMs * 0.001 * 0.5));
    const dt2 = dt * dt;

    this.x[s] = this.x[s] + this.x[s + 1] * dt + 0.5 * this.x[s + 2] * dt2;
    this.x[s + 1] *= 0.85;
    this.x[s + 2] *= 0.65;
    return this.x[s];
  }
}

export class AdaptiveKalmanFilter3D {
  private readonly leftBank = new AxisKalmanBank(21 * 3);
  private readonly rightBank = new AxisKalmanBank(21 * 3);
  private readonly poseBank = new AxisKalmanBank(33 * 3);

  private computeAdaptiveR(meta: KalmanUpdateMeta): number {
    const conf = Math.max(0.15, Math.min(1.0, meta.confidence));
    const baseVar = meta.contributingCameras >= 2 ? 0.00018 : 0.00095;
    const errVar =
      meta.triangulationErrorMeters !== undefined &&
      Number.isFinite(meta.triangulationErrorMeters)
        ? meta.triangulationErrorMeters * meta.triangulationErrorMeters
        : 0;
    return baseVar / (conf * conf) + errVar * 0.6;
  }

  public filterHand(
    side: 'Left' | 'Right',
    joints: Array<{ x: number; y: number; z: number }>,
    nowMs: number,
    meta: KalmanUpdateMeta,
    gateThreshold = KALMAN_GATE_THRESHOLD
  ): number {
    const bank = side === 'Left' ? this.leftBank : this.rightBank;
    const R = this.computeAdaptiveR(meta);
    let gatedCount = 0;

    for (let i = 0; i < 21 && i < joints.length; i++) {
      const base = i * 3;
      const rx = bank.update(base, joints[i].x, nowMs, R, gateThreshold);
      const ry = bank.update(base + 1, joints[i].y, nowMs, R, gateThreshold);
      const rz = bank.update(base + 2, joints[i].z, nowMs, R, gateThreshold);
      joints[i].x = rx.value;
      joints[i].y = ry.value;
      joints[i].z = rz.value;
      if (rx.gated || ry.gated || rz.gated) gatedCount += 1;
    }

    return gatedCount;
  }

  public predictHandOcclusion(
    side: 'Left' | 'Right',
    outJoints: Array<{ x: number; y: number; z: number }>,
    nowMs: number
  ): boolean {
    const bank = side === 'Left' ? this.leftBank : this.rightBank;
    let valid = true;
    for (let i = 0; i < 21 && i < outJoints.length; i++) {
      const base = i * 3;
      const px = bank.predictOnly(base, nowMs);
      const py = bank.predictOnly(base + 1, nowMs);
      const pz = bank.predictOnly(base + 2, nowMs);
      if (px === null || py === null || pz === null) {
        valid = false;
        break;
      }
      outJoints[i].x = px;
      outJoints[i].y = py;
      outJoints[i].z = pz;
    }
    return valid;
  }

  public filterPose(
    joints: Array<{ x: number; y: number; z: number }>,
    nowMs: number,
    meta: KalmanUpdateMeta,
    gateThreshold = KALMAN_GATE_THRESHOLD
  ): number {
    const R = this.computeAdaptiveR(meta) * 1.4;
    let gatedCount = 0;
    for (let i = 0; i < 33 && i < joints.length; i++) {
      const base = i * 3;
      const rx = this.poseBank.update(base, joints[i].x, nowMs, R, gateThreshold);
      const ry = this.poseBank.update(base + 1, joints[i].y, nowMs, R, gateThreshold);
      const rz = this.poseBank.update(base + 2, joints[i].z, nowMs, R, gateThreshold);
      joints[i].x = rx.value;
      joints[i].y = ry.value;
      joints[i].z = rz.value;
      if (rx.gated || ry.gated || rz.gated) gatedCount += 1;
    }
    return gatedCount;
  }

  public resetHand(side: 'Left' | 'Right'): void {
    const bank = side === 'Left' ? this.leftBank : this.rightBank;
    for (let i = 0; i < 21 * 3; i++) bank.resetIndex(i);
  }

  public resetAll(): void {
    this.leftBank.resetAll();
    this.rightBank.resetAll();
    this.poseBank.resetAll();
  }
}

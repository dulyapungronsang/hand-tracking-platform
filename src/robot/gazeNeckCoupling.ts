import { ARKIT_BLENDSHAPE_NAMES } from '../types/tracking';
import type { GazeMode } from '../types/neuromotor';
import { JOINT_INDEX_BY_ID } from '../types/robot';
import type { GraspObjectState } from '../types/tactile';
import type { FusedHandFrame } from '../vision/multiCameraFusion';

const DEG2RAD = Math.PI / 180;
const EYE_MAX_YAW = 30 * DEG2RAD;
const EYE_MAX_PITCH = 20 * DEG2RAD;
const NECK_DEADZONE = 4 * DEG2RAD;
const TAU_EYE_SEC = 0.045;
const TAU_NECK_SEC = 0.18;

const BS_IDX = Object.fromEntries(
  ARKIT_BLENDSHAPE_NAMES.map((n, i) => [n, i])
) as Record<(typeof ARKIT_BLENDSHAPE_NAMES)[number], number>;

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

/**
 * Biologically realistic Eye-Lead (`45ms` saccade) / Neck-Follow (`180ms` lag + `±4°` deadzone)
 * Gaze Coupling Controller.
 */
export class GazeNeckCouplingController {
  public eyeYawRad = 0;
  public eyePitchRad = 0;
  private neckYawTarget = 0;
  private neckPitchTarget = 0;

  public reset(): void {
    this.eyeYawRad = 0;
    this.eyePitchRad = 0;
    this.neckYawTarget = 0;
    this.neckPitchTarget = 0;
  }

  public step(
    frame: FusedHandFrame | null,
    objects: readonly GraspObjectState[],
    qTarget: Float32Array,
    mode: GazeMode,
    dtSec: number
  ): void {
    let desYaw = 0;
    let desPitch = 0;
    let resolved = false;

    if (mode === 'USER_GAZE' && frame?.face3D?.blendshapes?.length) {
      const bs = frame.face3D.blendshapes;
      const lookL =
        ((bs[BS_IDX.eyeLookOutLeft] ?? 0) + (bs[BS_IDX.eyeLookInRight] ?? 0)) * 0.5;
      const lookR =
        ((bs[BS_IDX.eyeLookInLeft] ?? 0) + (bs[BS_IDX.eyeLookOutRight] ?? 0)) * 0.5;
      const lookU =
        ((bs[BS_IDX.eyeLookUpLeft] ?? 0) + (bs[BS_IDX.eyeLookUpRight] ?? 0)) * 0.5;
      const lookD =
        ((bs[BS_IDX.eyeLookDownLeft] ?? 0) + (bs[BS_IDX.eyeLookDownRight] ?? 0)) * 0.5;
      desYaw = clamp((lookR - lookL) * 0.9, -EYE_MAX_YAW, EYE_MAX_YAW);
      desPitch = clamp((lookD - lookU) * 0.7, -EYE_MAX_PITCH, EYE_MAX_PITCH);
      resolved = true;
    }

    if (!resolved && (mode === 'TRACK_OBJECT' || mode === 'USER_GAZE') && objects.length > 0) {
      const target = objects.find((o) => o.lifted || o.contactCount > 0) ?? objects[0];
      desYaw = Math.atan2(target.position[0], Math.max(0.25, target.position[2]));
      desPitch = Math.atan2(1.06 - target.position[1], Math.max(0.25, target.position[2]));
      resolved = true;
    }

    if (!resolved && frame?.hands?.length) {
      const h = frame.hands[0].landmarks3D[0];
      desYaw = Math.atan2(h.x, Math.max(0.25, h.z + 0.45));
      desPitch = Math.atan2(0.95 - h.y, Math.max(0.25, h.z + 0.45));
    }

    // Fast eye saccades (45ms)
    const eyeAlpha = 1 - Math.exp(-Math.max(1e-4, dtSec) / TAU_EYE_SEC);
    const clampedEyeYaw = clamp(desYaw, -EYE_MAX_YAW, EYE_MAX_YAW);
    const clampedEyePitch = clamp(desPitch, -EYE_MAX_PITCH, EYE_MAX_PITCH);
    this.eyeYawRad += (clampedEyeYaw - this.eyeYawRad) * eyeAlpha;
    this.eyePitchRad += (clampedEyePitch - this.eyePitchRad) * eyeAlpha;

    // Slower neck follow (180ms) with ±4° deadzone so tiny glances move eyes only
    const neckAlpha = 1 - Math.exp(-Math.max(1e-4, dtSec) / TAU_NECK_SEC);
    const reqNeckYaw = Math.abs(desYaw) > NECK_DEADZONE ? desYaw * 0.75 : 0;
    const reqNeckPitch = Math.abs(desPitch) > NECK_DEADZONE ? desPitch * 0.65 : 0;
    this.neckYawTarget += (reqNeckYaw - this.neckYawTarget) * neckAlpha;
    this.neckPitchTarget += (reqNeckPitch - this.neckPitchTarget) * neckAlpha;

    const nyIdx = JOINT_INDEX_BY_ID.get('neck_yaw');
    const npIdx = JOINT_INDEX_BY_ID.get('neck_pitch');
    if (nyIdx !== undefined && mode !== 'USER_GAZE') {
      qTarget[nyIdx] = clamp(this.neckYawTarget, -1.25, 1.25);
    }
    if (npIdx !== undefined && mode !== 'USER_GAZE') {
      qTarget[npIdx] = clamp(this.neckPitchTarget, -0.75, 0.8);
    }
  }
}

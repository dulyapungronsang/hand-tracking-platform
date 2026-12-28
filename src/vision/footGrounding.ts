import * as THREE from 'three';
import type { BodyBoneProfile } from './boneCalibration';
import type { FusedPoseLandmark3D } from './multiCameraFusion';

export type GroundingMode = 'OFF' | 'FOOT_LOCK' | 'FULL_BODY_SNAP';

const ENTER_PLANTED_HEIGHT_M = 0.045;
const ENTER_PLANTED_VEL_MPS = 0.12;
const EXIT_PLANTED_HEIGHT_M = 0.075;
const EXIT_PLANTED_VEL_MPS = 0.25;
const EXIT_PLANTED_DRIFT_M = 0.14;
const RELEASE_BLEND_TAU_SEC = 0.08; // 80ms exponential blend on step lift-off

interface FootLockState {
  planted: boolean;
  lockX: number;
  lockZ: number;
  prevAnkleX: number;
  prevAnkleZ: number;
  prevTimeMs: number;
  releaseOffsetX: number;
  releaseOffsetZ: number;
  initialized: boolean;
}

function createFootState(): FootLockState {
  return {
    planted: false,
    lockX: 0,
    lockZ: 0,
    prevAnkleX: 0,
    prevAnkleZ: 0,
    prevTimeMs: -Infinity,
    releaseOffsetX: 0,
    releaseOffsetZ: 0,
    initialized: false,
  };
}

export interface FootGroundingOutput {
  leftAnkleTarget: THREE.Vector3;
  rightAnkleTarget: THREE.Vector3;
  leftFootPlanted: boolean;
  rightFootPlanted: boolean;
  /** Applied only in FULL_BODY_SNAP mode so hands stay untouched in FOOT_LOCK */
  pelvisOffsetY: number;
  floorY: number;
}

/**
 * Per-foot anti-skating hysteresis lock & floor-penetration clamp.
 */
export class FootGroundingSolver {
  private readonly leftState = createFootState();
  private readonly rightState = createFootState();
  private readonly leftTarget = new THREE.Vector3();
  private readonly rightTarget = new THREE.Vector3();
  private smoothedPelvisOffsetY = 0;

  public reset(): void {
    Object.assign(this.leftState, createFootState());
    Object.assign(this.rightState, createFootState());
    this.smoothedPelvisOffsetY = 0;
  }

  public solve(
    landmarks: readonly FusedPoseLandmark3D[],
    profile: BodyBoneProfile,
    mode: GroundingMode,
    nowMs: number,
    dtSec: number
  ): FootGroundingOutput {
    const floorY = profile.calibratedFloorY;
    const minAnkleY = floorY + profile.ankleHeightOffset;

    this.leftTarget.set(landmarks[27].x, landmarks[27].y, landmarks[27].z);
    this.rightTarget.set(landmarks[28].x, landmarks[28].y, landmarks[28].z);

    if (mode === 'OFF' || landmarks.length < 33) {
      this.leftState.planted = false;
      this.rightState.planted = false;
      this.smoothedPelvisOffsetY *= 0.8;
      return {
        leftAnkleTarget: this.leftTarget,
        rightAnkleTarget: this.rightTarget,
        leftFootPlanted: false,
        rightFootPlanted: false,
        pelvisOffsetY: 0,
        floorY,
      };
    }

    const leftMinY = Math.min(
      landmarks[27].y - profile.ankleHeightOffset,
      landmarks[29]?.visibility >= 0.35 ? landmarks[29].y : Infinity,
      landmarks[31]?.visibility >= 0.35 ? landmarks[31].y : Infinity
    );
    const rightMinY = Math.min(
      landmarks[28].y - profile.ankleHeightOffset,
      landmarks[30]?.visibility >= 0.35 ? landmarks[30].y : Infinity,
      landmarks[32]?.visibility >= 0.35 ? landmarks[32].y : Infinity
    );

    const leftPlanted = this.updateFoot(
      this.leftState,
      this.leftTarget,
      leftMinY - floorY,
      minAnkleY,
      landmarks[27].visibility >= 0.4,
      nowMs,
      dtSec
    );
    const rightPlanted = this.updateFoot(
      this.rightState,
      this.rightTarget,
      rightMinY - floorY,
      minAnkleY,
      landmarks[28].visibility >= 0.4,
      nowMs,
      dtSec
    );

    let pelvisOffsetY = 0;
    if (mode === 'FULL_BODY_SNAP') {
      const lowestFoot = Math.min(leftMinY, rightMinY);
      const rawGap = floorY - lowestFoot;
      // Gently snap whole body vertically onto floorY when standing
      const targetOffset = Math.max(-0.5, Math.min(0.5, rawGap));
      const alpha = 1 - Math.exp(-Math.max(dtSec, 0.001) / 0.09);
      this.smoothedPelvisOffsetY +=
        (targetOffset - this.smoothedPelvisOffsetY) * alpha;
      pelvisOffsetY = this.smoothedPelvisOffsetY;
    } else {
      this.smoothedPelvisOffsetY *= 0.85;
    }

    return {
      leftAnkleTarget: this.leftTarget,
      rightAnkleTarget: this.rightTarget,
      leftFootPlanted: leftPlanted,
      rightFootPlanted: rightPlanted,
      pelvisOffsetY,
      floorY,
    };
  }

  private updateFoot(
    state: FootLockState,
    ankleTarget: THREE.Vector3,
    heightAboveFloor: number,
    minAnkleY: number,
    visible: boolean,
    nowMs: number,
    dtSec: number
  ): boolean {
    if (!visible) {
      state.planted = false;
      return false;
    }

    const rawX = ankleTarget.x;
    const rawZ = ankleTarget.z;
    const dt =
      state.initialized && nowMs > state.prevTimeMs
        ? Math.min(0.1, (nowMs - state.prevTimeMs) * 0.001)
        : Math.max(0.008, dtSec);
    const vXZ = state.initialized
      ? Math.hypot(rawX - state.prevAnkleX, rawZ - state.prevAnkleZ) / dt
      : 0;

    state.prevAnkleX = rawX;
    state.prevAnkleZ = rawZ;
    state.prevTimeMs = nowMs;
    state.initialized = true;

    const driftXZ = state.planted
      ? Math.hypot(rawX - state.lockX, rawZ - state.lockZ)
      : 0;

    if (!state.planted) {
      if (
        heightAboveFloor < ENTER_PLANTED_HEIGHT_M &&
        vXZ < ENTER_PLANTED_VEL_MPS
      ) {
        state.planted = true;
        state.lockX = rawX;
        state.lockZ = rawZ;
        state.releaseOffsetX = 0;
        state.releaseOffsetZ = 0;
      }
    } else if (
      heightAboveFloor > EXIT_PLANTED_HEIGHT_M ||
      vXZ > EXIT_PLANTED_VEL_MPS ||
      driftXZ > EXIT_PLANTED_DRIFT_M
    ) {
      // Smooth 80ms lift-off release blend
      state.planted = false;
      state.releaseOffsetX = state.lockX - rawX;
      state.releaseOffsetZ = state.lockZ - rawZ;
    }

    if (state.planted) {
      ankleTarget.x = state.lockX;
      ankleTarget.z = state.lockZ;
      ankleTarget.y = Math.max(minAnkleY, ankleTarget.y);
      return true;
    }

    // Apply exponential lift-off decay
    const decay = Math.exp(-Math.max(dtSec, 0.001) / RELEASE_BLEND_TAU_SEC);
    state.releaseOffsetX *= decay;
    state.releaseOffsetZ *= decay;
    ankleTarget.x = rawX + state.releaseOffsetX;
    ankleTarget.z = rawZ + state.releaseOffsetZ;
    if (ankleTarget.y < minAnkleY) {
      ankleTarget.y = minAnkleY;
    }
    return false;
  }
}

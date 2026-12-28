import * as THREE from 'three';
import type { BodyBoneProfile } from './boneCalibration';
import type { FootGroundingOutput } from './footGrounding';
import type { FusedHand, FusedPoseLandmark3D } from './multiCameraFusion';

export interface SolvedBodyPose {
  landmarks3D: Array<{ x: number; y: number; z: number }>; // length 33
  boneQuaternions: Record<string, [number, number, number, number]>;
  leftFootPlanted: boolean;
  rightFootPlanted: boolean;
  floorY: number;
  boneLengthDriftMm: number;
}

const MAX_REACH_RATIO = 0.995;
const MIN_BEND_RAD = (3 * Math.PI) / 180; // 3° minimum bend prevents singularity
const WRIST_STITCH_TAU_SEC = 0.12; // 120ms blend when hand leaves view
const UP_AXIS = new THREE.Vector3(0, 1, 0);

// Reusable scratch vectors for zero-GC two-bone IK
const _rootToTarget = new THREE.Vector3();
const _dir = new THREE.Vector3();
const _pole = new THREE.Vector3();
const _orthoPole = new THREE.Vector3();
const _boneDir = new THREE.Vector3();
const _tmpQ = new THREE.Quaternion();

/**
 * Zero-GC Analytical 2-Bone IK using Law of Cosines + Pole Vector projection.
 * Clamps reach to `0.995 * (len1 + len2)` and minimum bend angle `3°`.
 */
export function solveTwoBoneIK(
  root: THREE.Vector3,
  midHint: THREE.Vector3,
  target: THREE.Vector3,
  len1: number,
  len2: number,
  poleBias: THREE.Vector3 | null,
  outMid: THREE.Vector3,
  outEnd: THREE.Vector3
): void {
  const l1 = Math.max(0.05, len1);
  const l2 = Math.max(0.05, len2);
  const maxReach =
    (l1 + l2) * Math.min(MAX_REACH_RATIO, Math.cos(MIN_BEND_RAD * 0.5));
  const minReach = Math.max(0.02, Math.abs(l1 - l2) + 0.01);

  _rootToTarget.subVectors(target, root);
  let dist = _rootToTarget.length();
  if (dist < 1e-5) {
    _dir.set(0, -1, 0);
    dist = minReach;
  } else {
    _dir.copy(_rootToTarget).divideScalar(dist);
  }

  const clampedDist = dist > maxReach ? maxReach : dist < minReach ? minReach : dist;
  outEnd.copy(root).addScaledVector(_dir, clampedDist);

  // Law of cosines for elbow/knee bend angle
  const cosAngle = Math.max(
    -1,
    Math.min(1, (l1 * l1 + clampedDist * clampedDist - l2 * l2) / (2 * l1 * clampedDist))
  );
  const sinAngle = Math.sqrt(Math.max(0, 1 - cosAngle * cosAngle));

  // Build pole direction orthogonal to root->target
  _pole.subVectors(midHint, root);
  if (poleBias) {
    _pole.addScaledVector(poleBias, 0.25);
  }
  const proj = _pole.dot(_dir);
  _orthoPole.copy(_pole).addScaledVector(_dir, -proj);
  if (_orthoPole.lengthSq() < 1e-6) {
    if (Math.abs(_dir.y) < 0.9) {
      _orthoPole.crossVectors(_dir, UP_AXIS);
    } else {
      _orthoPole.set(0, 0, 1).addScaledVector(_dir, -_dir.z);
    }
  }
  _orthoPole.normalize();

  outMid
    .copy(root)
    .addScaledVector(_dir, l1 * cosAngle)
    .addScaledVector(_orthoPole, l1 * sinAngle);
}

function quatFromSegment(
  a: THREE.Vector3,
  b: THREE.Vector3,
  outArr: [number, number, number, number]
): void {
  _boneDir.subVectors(b, a);
  if (_boneDir.lengthSq() < 1e-7) {
    outArr[0] = 0;
    outArr[1] = 0;
    outArr[2] = 0;
    outArr[3] = 1;
    return;
  }
  _boneDir.normalize();
  _tmpQ.setFromUnitVectors(UP_AXIS, _boneDir);
  outArr[0] = _tmpQ.x;
  outArr[1] = _tmpQ.y;
  outArr[2] = _tmpQ.z;
  outArr[3] = _tmpQ.w;
}

/**
 * Zero-GC Whole-Body Analytical IK Solver:
 * - Stabilizes pelvis/chest orthonormal basis using `BodyBoneProfile`.
 * - Stitches arm IK targets directly to high-precision `FusedHand.landmarks3D[0]`
 *   WITHOUT modifying `FusedHand.landmarks3D` so cube grabbing stays 100% accurate.
 * - Anchors head/neck root cleanly above chest and solves forward-biased leg IK.
 */
export class WholeBodyIKSolver {
  private readonly outPts: THREE.Vector3[] = Array.from(
    { length: 33 },
    () => new THREE.Vector3()
  );
  private readonly outPlain: Array<{ x: number; y: number; z: number }> =
    Array.from({ length: 33 }, () => ({ x: 0, y: 0, z: 0 }));

  private readonly boneQuats: Record<string, [number, number, number, number]> = {
    spine: [0, 0, 0, 1],
    neck: [0, 0, 0, 1],
    leftUpperArm: [0, 0, 0, 1],
    leftForearm: [0, 0, 0, 1],
    rightUpperArm: [0, 0, 0, 1],
    rightForearm: [0, 0, 0, 1],
    leftThigh: [0, 0, 0, 1],
    leftShin: [0, 0, 0, 1],
    rightThigh: [0, 0, 0, 1],
    rightShin: [0, 0, 0, 1],
  };

  private readonly pelvis = new THREE.Vector3();
  private readonly chest = new THREE.Vector3();
  private readonly torsoRight = new THREE.Vector3(1, 0, 0);
  private readonly torsoUp = new THREE.Vector3(0, 1, 0);
  private readonly torsoFwd = new THREE.Vector3(0, 0, 1);

  private readonly tmpHint = new THREE.Vector3();
  private readonly tmpTarget = new THREE.Vector3();
  private readonly leftWristBlend = new THREE.Vector3();
  private readonly rightWristBlend = new THREE.Vector3();
  private leftWristInit = false;
  private rightWristInit = false;
  private leftKneeBias = new THREE.Vector3();
  private rightKneeBias = new THREE.Vector3();

  public solve(
    rawPose: readonly FusedPoseLandmark3D[],
    profile: BodyBoneProfile,
    fusedHands: readonly FusedHand[],
    grounding: FootGroundingOutput,
    wristStitchEnabled: boolean,
    dtSec: number
  ): SolvedBodyPose {
    // Copy raw landmarks into pre-allocated scratch buffers
    for (let i = 0; i < 33 && i < rawPose.length; i++) {
      this.outPts[i].set(
        rawPose[i].x,
        rawPose[i].y + grounding.pelvisOffsetY,
        rawPose[i].z
      );
    }

    const lHipRaw = this.outPts[23];
    const rHipRaw = this.outPts[24];
    const lShRaw = this.outPts[11];
    const rShRaw = this.outPts[12];

    // 1. Torso & Spine Orthonormal Basis
    this.pelvis.addVectors(lHipRaw, rHipRaw).multiplyScalar(0.5);
    this.chest.addVectors(lShRaw, rShRaw).multiplyScalar(0.5);

    this.torsoUp.subVectors(this.chest, this.pelvis);
    if (this.torsoUp.lengthSq() < 1e-5) {
      this.torsoUp.set(0, 1, 0);
    } else {
      this.torsoUp.normalize();
    }

    // MediaPipe: right shoulder (#12) to left shoulder (#11) approximates +X
    this.torsoRight.subVectors(lShRaw, rShRaw);
    const rDotU = this.torsoRight.dot(this.torsoUp);
    this.torsoRight.addScaledVector(this.torsoUp, -rDotU);
    if (this.torsoRight.lengthSq() < 1e-5) {
      this.torsoRight.set(1, 0, 0);
    } else {
      this.torsoRight.normalize();
    }

    this.torsoFwd.crossVectors(this.torsoRight, this.torsoUp).normalize();

    // Lock chest to exact pelvisToChest length from profile
    this.chest.copy(this.pelvis).addScaledVector(this.torsoUp, profile.pelvisToChest);

    // Project shoulders & hips onto locked widths
    const halfSh = profile.shoulderWidth * 0.5;
    const halfHip = profile.hipWidth * 0.5;
    this.outPts[11].copy(this.chest).addScaledVector(this.torsoRight, halfSh);
    this.outPts[12].copy(this.chest).addScaledVector(this.torsoRight, -halfSh);
    this.outPts[23].copy(this.pelvis).addScaledVector(this.torsoRight, halfHip);
    this.outPts[24].copy(this.pelvis).addScaledVector(this.torsoRight, -halfHip);

    // 2. Neck & Head Root Continuity (clamped orientation handled by FaceModel)
    const headRoot = this.tmpTarget
      .copy(this.chest)
      .addScaledVector(this.torsoUp, profile.neckLength);
    if (rawPose[0]?.visibility >= 0.35) {
      this.outPts[0].copy(headRoot);
    }

    // 3. High-Precision Arm-to-Wrist Stitching (NEVER modifies FusedHand!)
    let leftHand: FusedHand | undefined;
    let rightHand: FusedHand | undefined;
    for (let i = 0; i < fusedHands.length; i++) {
      if (fusedHands[i].handedness === 'Left') leftHand = fusedHands[i];
      else rightHand = fusedHands[i];
    }

    const blendAlpha = 1 - Math.exp(-Math.max(dtSec, 0.001) / WRIST_STITCH_TAU_SEC);

    // Left Arm (#11 -> #13 -> #15)
    const lPoseWrist = this.outPts[15];
    if (wristStitchEnabled && leftHand && leftHand.landmarks3D.length >= 1) {
      const hw = leftHand.landmarks3D[0];
      this.leftWristBlend.set(hw.x, hw.y, hw.z);
      this.leftWristInit = true;
    } else if (this.leftWristInit) {
      this.leftWristBlend.lerp(lPoseWrist, blendAlpha);
    } else {
      this.leftWristBlend.copy(lPoseWrist);
      this.leftWristInit = true;
    }
    this.tmpHint.copy(this.outPts[13]);
    solveTwoBoneIK(
      this.outPts[11],
      this.tmpHint,
      this.leftWristBlend,
      profile.upperArm,
      profile.forearm,
      null,
      this.outPts[13],
      this.outPts[15]
    );

    // Right Arm (#12 -> #14 -> #16)
    const rPoseWrist = this.outPts[16];
    if (wristStitchEnabled && rightHand && rightHand.landmarks3D.length >= 1) {
      const hw = rightHand.landmarks3D[0];
      this.rightWristBlend.set(hw.x, hw.y, hw.z);
      this.rightWristInit = true;
    } else if (this.rightWristInit) {
      this.rightWristBlend.lerp(rPoseWrist, blendAlpha);
    } else {
      this.rightWristBlend.copy(rPoseWrist);
      this.rightWristInit = true;
    }
    this.tmpHint.copy(this.outPts[14]);
    solveTwoBoneIK(
      this.outPts[12],
      this.tmpHint,
      this.rightWristBlend,
      profile.upperArm,
      profile.forearm,
      null,
      this.outPts[14],
      this.outPts[16]
    );

    // 4. Lower-Body 2-Bone Leg IK (forward-biased pole so knees never snap backward)
    this.leftKneeBias.copy(this.torsoFwd).multiplyScalar(0.35);
    this.rightKneeBias.copy(this.torsoFwd).multiplyScalar(0.35);

    this.tmpHint.copy(this.outPts[25]);
    solveTwoBoneIK(
      this.outPts[23],
      this.tmpHint,
      grounding.leftAnkleTarget,
      profile.thigh,
      profile.shin,
      this.leftKneeBias,
      this.outPts[25],
      this.outPts[27]
    );

    this.tmpHint.copy(this.outPts[26]);
    solveTwoBoneIK(
      this.outPts[24],
      this.tmpHint,
      grounding.rightAnkleTarget,
      profile.thigh,
      profile.shin,
      this.rightKneeBias,
      this.outPts[26],
      this.outPts[28]
    );

    // Compute bone quaternions
    quatFromSegment(this.pelvis, this.chest, this.boneQuats.spine);
    quatFromSegment(this.chest, this.outPts[0], this.boneQuats.neck);
    quatFromSegment(this.outPts[11], this.outPts[13], this.boneQuats.leftUpperArm);
    quatFromSegment(this.outPts[13], this.outPts[15], this.boneQuats.leftForearm);
    quatFromSegment(this.outPts[12], this.outPts[14], this.boneQuats.rightUpperArm);
    quatFromSegment(this.outPts[14], this.outPts[16], this.boneQuats.rightForearm);
    quatFromSegment(this.outPts[23], this.outPts[25], this.boneQuats.leftThigh);
    quatFromSegment(this.outPts[25], this.outPts[27], this.boneQuats.leftShin);
    quatFromSegment(this.outPts[24], this.outPts[26], this.boneQuats.rightThigh);
    quatFromSegment(this.outPts[26], this.outPts[28], this.boneQuats.rightShin);

    // Measure worst-case residual bone-length drift in mm (sanity check)
    const armDrift = Math.abs(
      this.outPts[11].distanceTo(this.outPts[13]) - profile.upperArm
    );
    const legDrift = Math.abs(
      this.outPts[23].distanceTo(this.outPts[25]) - profile.thigh
    );
    const boneLengthDriftMm = Number((Math.max(armDrift, legDrift) * 1000).toFixed(2));

    for (let i = 0; i < 33; i++) {
      this.outPlain[i].x = this.outPts[i].x;
      this.outPlain[i].y = this.outPts[i].y;
      this.outPlain[i].z = this.outPts[i].z;
    }

    return {
      landmarks3D: this.outPlain,
      boneQuaternions: this.boneQuats,
      leftFootPlanted: grounding.leftFootPlanted,
      rightFootPlanted: grounding.rightFootPlanted,
      floorY: grounding.floorY,
      boneLengthDriftMm,
    };
  }
}

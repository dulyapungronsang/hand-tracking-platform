import * as THREE from 'three';
import {
  JOINT_INDEX_BY_ID,
  UPPER_BODY_JOINTS,
} from '../types/robot';
import type { BodyBoneProfile } from '../vision/boneCalibration';
import type { FusedHand, FusedHandFrame } from '../vision/multiCameraFusion';

const _rotMat = new THREE.Matrix4();
const _transMat = new THREE.Matrix4();
const _vA = new THREE.Vector3();
const _vB = new THREE.Vector3();
const _vC = new THREE.Vector3();
const _euler = new THREE.Euler(0, 0, 0, 'YXZ');
const _quat = new THREE.Quaternion();

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

function jointFlexAngle(
  a: { x: number; y: number; z: number },
  b: { x: number; y: number; z: number },
  c: { x: number; y: number; z: number }
): number {
  _vA.set(b.x - a.x, b.y - a.y, b.z - a.z);
  _vB.set(c.x - b.x, c.y - b.y, c.z - b.z);
  const la = _vA.length();
  const lb = _vB.length();
  if (la < 1e-4 || lb < 1e-4) return 0;
  _vA.divideScalar(la);
  _vB.divideScalar(lb);
  return Math.acos(clamp(_vA.dot(_vB), -1, 1));
}

function setTarget(out: Float32Array, id: string, val: number): void {
  const idx = JOINT_INDEX_BY_ID.get(id);
  if (idx === undefined) return;
  const spec = UPPER_BODY_JOINTS[idx];
  out[idx] = clamp(val, spec.minRad, spec.maxRad);
}

/**
 * Vision-to-Joint Angle Retargeting from `FusedHandFrame` / `SolvedBodyPose`
 * directly into the 44-DOF robot target array (`outTargets`).
 */
export function extractUpperBodyTargets(
  frame: FusedHandFrame | null,
  outTargets: Float32Array,
  lastValidSeenMs: { value: number },
  nowMs: number
): void {
  const hasAnyTracking =
    Boolean(frame) &&
    (Boolean(frame!.solvedBody) ||
      Boolean(frame!.pose3D) ||
      Boolean(frame!.face3D) ||
      (frame!.hands?.length ?? 0) > 0);

  if (!hasAnyTracking || !frame) {
    // Smoothly decay targets toward relaxed standby pose if tracking drops > 300ms
    if (nowMs - lastValidSeenMs.value > 300) {
      for (let i = 0; i < UPPER_BODY_JOINTS.length; i++) {
        const sb = UPPER_BODY_JOINTS[i].standbyRad;
        outTargets[i] += (sb - outTargets[i]) * 0.08;
      }
    }
    return;
  }

  lastValidSeenMs.value = nowMs;

  // 1. Torso / Spine (from SolvedBodyPose or raw Pose3D)
  const pts = frame.solvedBody?.landmarks3D ?? frame.pose3D?.landmarks3D;
  if (pts && pts.length >= 25) {
    const px = (pts[23].x + pts[24].x) * 0.5;
    const py = (pts[23].y + pts[24].y) * 0.5;
    const pz = (pts[23].z + pts[24].z) * 0.5;
    const cx = (pts[11].x + pts[12].x) * 0.5;
    const cy = (pts[11].y + pts[12].y) * 0.5;
    const cz = (pts[11].z + pts[12].z) * 0.5;

    const dx = cx - px;
    const dy = Math.max(0.05, cy - py);
    const dz = cz - pz;

    setTarget(outTargets, 'spine_pitch', Math.atan2(dz, dy));
    setTarget(outTargets, 'spine_roll', -Math.atan2(dx, dy));

    const shX = pts[11].x - pts[12].x;
    const shZ = pts[11].z - pts[12].z;
    setTarget(outTargets, 'spine_yaw', Math.atan2(-shZ, shX));

    // 2. Arms (shoulder 3-DOF + elbow flex + wrist yaw/pitch)
    for (const side of ['l', 'r'] as const) {
      const shIdx = side === 'l' ? 11 : 12;
      const elIdx = side === 'l' ? 13 : 14;
      const wrIdx = side === 'l' ? 15 : 16;
      const sign = side === 'l' ? 1 : -1;

      const sh = pts[shIdx];
      const el = pts[elIdx];
      const wr = pts[wrIdx];

      _vA.set(el.x - sh.x, el.y - sh.y, el.z - sh.z);
      if (_vA.lengthSq() > 1e-4) {
        _vA.normalize();
        // Neutral hanging arm is (0, -1, 0)
        const pitch = Math.atan2(_vA.z, -_vA.y);
        const roll = Math.atan2(_vA.x, -_vA.y);
        setTarget(outTargets, `${side}_shoulder_pitch`, -pitch);
        setTarget(outTargets, `${side}_shoulder_roll`, roll);

        // Shoulder yaw from elbow -> wrist relative direction
        _vB.set(wr.x - el.x, wr.y - el.y, wr.z - el.z);
        if (_vB.lengthSq() > 1e-4) {
          _vB.normalize();
          setTarget(
            outTargets,
            `${side}_shoulder_yaw`,
            clamp(sign * _vB.x * 0.65, -1.2, 1.2)
          );
        }
      }

      const elbowFlex = jointFlexAngle(sh, el, wr);
      setTarget(outTargets, `${side}_elbow_flex`, elbowFlex);
    }
  }

  // 3. Neck & Head (from Face3D headPose preferred)
  if (frame.face3D?.headPose?.quaternion) {
    const q = frame.face3D.headPose.quaternion;
    _quat.set(q[0], q[1], q[2], q[3]).normalize();
    _euler.setFromQuaternion(_quat, 'YXZ');
    setTarget(outTargets, 'neck_pitch', _euler.x);
    setTarget(outTargets, 'neck_yaw', _euler.y);
    setTarget(outTargets, 'neck_roll', _euler.z);
  }

  // 4. Hands (12 DOF per hand, plus forearm pronation & wrist angles)
  for (const hand of frame.hands as FusedHand[]) {
    if (!hand || hand.landmarks3D.length < 21) continue;
    const s = hand.handedness === 'Left' ? 'l' : 'r';
    const lm = hand.landmarks3D;

    // Forearm pronation estimate from palm normal (#5 - #17)
    _vA.set(lm[5].x - lm[17].x, lm[5].y - lm[17].y, lm[5].z - lm[17].z);
    if (_vA.lengthSq() > 1e-5) {
      setTarget(
        outTargets,
        `${s}_forearm_pronation`,
        Math.atan2(_vA.z, Math.max(0.02, Math.abs(_vA.x))) * 1.1
      );
    }

    // Wrist pitch / yaw relative to arm direction
    _vB.set(lm[9].x - lm[0].x, lm[9].y - lm[0].y, lm[9].z - lm[0].z);
    if (_vB.lengthSq() > 1e-5) {
      _vB.normalize();
      setTarget(outTargets, `${s}_wrist_pitch`, _vB.z * 0.6);
      setTarget(outTargets, `${s}_wrist_yaw`, _vB.x * 0.35);
    }

    // Thumb (3 DOF)
    _vC.set(lm[2].x - lm[1].x, lm[2].y - lm[1].y, lm[2].z - lm[1].z);
    const thumbAbd = Math.atan2(Math.abs(_vC.x), Math.max(0.015, _vC.y));
    setTarget(outTargets, `${s}_thumb_cmc_abd`, thumbAbd);
    setTarget(outTargets, `${s}_thumb_mcp_flex`, jointFlexAngle(lm[1], lm[2], lm[3]));
    setTarget(outTargets, `${s}_thumb_ip_flex`, jointFlexAngle(lm[2], lm[3], lm[4]));

    // Index splay (between index #5->#6 and middle #9->#10)
    const idxMidAngle = jointFlexAngle(lm[5], lm[0], lm[9]);
    setTarget(outTargets, `${s}_index_splay`, (idxMidAngle - 0.16) * 0.8);

    // 4 fingers MCP + PIP (DIP coupled at 0.65 * pip in robotModel)
    const mapFinger = (name: string, mcp: number, pip: number, dip: number, tip: number) => {
      setTarget(
        outTargets,
        `${s}_${name}_mcp_flex`,
        jointFlexAngle(lm[0], lm[mcp], lm[pip])
      );
      setTarget(
        outTargets,
        `${s}_${name}_pip_flex`,
        jointFlexAngle(lm[mcp], lm[pip], lm[dip]) * 0.85 +
          jointFlexAngle(lm[pip], lm[dip], lm[tip]) * 0.15
      );
    };
    mapFinger('index', 5, 6, 7, 8);
    mapFinger('middle', 9, 10, 11, 12);
    mapFinger('ring', 13, 14, 15, 16);
    mapFinger('pinky', 17, 18, 19, 20);
  }
}

/**
 * Zero-GC Reduced-Coordinate Forward Kinematics Tree.
 * Pre-allocates all `THREE.Matrix4` and `THREE.Vector3` link pools once.
 */
export class RobotKinematicsTree {
  public readonly linkWorldMatrices: Record<string, THREE.Matrix4> = {};
  public readonly jointWorldPos: THREE.Vector3[] = [];
  public readonly jointWorldAxis: THREE.Vector3[] = [];
  public readonly linkWorldCom: THREE.Vector3[] = [];
  public readonly rootWorldMatrix = new THREE.Matrix4();
  public readonly dynamicOffsets: Array<[number, number, number]>;

  constructor() {
    this.linkWorldMatrices.pelvis_link = new THREE.Matrix4();
    this.dynamicOffsets = UPPER_BODY_JOINTS.map((j) => [...j.offset]);

    for (let i = 0; i < UPPER_BODY_JOINTS.length; i++) {
      this.linkWorldMatrices[UPPER_BODY_JOINTS[i].linkName] = new THREE.Matrix4();
      this.jointWorldPos.push(new THREE.Vector3());
      this.jointWorldAxis.push(new THREE.Vector3());
      this.linkWorldCom.push(new THREE.Vector3());
    }
  }

  public setBasePosition(x: number, y: number, z: number): void {
    this.rootWorldMatrix.makeTranslation(x, y, z);
  }

  /**
   * Scales torso / shoulder / arm lengths from Phase 14's `BodyBoneProfile`.
   */
  public applyBoneProfile(profile?: BodyBoneProfile | null): void {
    if (!profile) return;
    const halfSh = clamp(profile.shoulderWidth * 0.52, 0.17, 0.28);
    const upper = clamp(profile.upperArm, 0.22, 0.36);
    const fore = clamp(profile.forearm, 0.2, 0.34);

    const setOff = (id: string, x: number, y: number, z: number) => {
      const idx = JOINT_INDEX_BY_ID.get(id);
      if (idx !== undefined) {
        this.dynamicOffsets[idx][0] = x;
        this.dynamicOffsets[idx][1] = y;
        this.dynamicOffsets[idx][2] = z;
      }
    };
    setOff('l_shoulder_pitch', halfSh, 0.36, 0);
    setOff('r_shoulder_pitch', -halfSh, 0.36, 0);
    setOff('l_elbow_flex', 0, -upper, 0);
    setOff('r_elbow_flex', 0, -upper, 0);
    setOff('l_wrist_pitch', 0, -fore, 0);
    setOff('r_wrist_pitch', 0, -fore, 0);
  }

  /**
   * Computes exact world matrices, joint axes, and link CoMs via Forward Kinematics.
   */
  public updateFK(q: Float32Array): void {
    this.linkWorldMatrices.pelvis_link.copy(this.rootWorldMatrix);

    for (let i = 0; i < UPPER_BODY_JOINTS.length; i++) {
      const spec = UPPER_BODY_JOINTS[i];
      const parentMat =
        spec.parentId && this.linkWorldMatrices[spec.parentId]
          ? this.linkWorldMatrices[spec.parentId]
          : this.rootWorldMatrix;
      const off = this.dynamicOffsets[i];
      _transMat.makeTranslation(off[0], off[1], off[2]);

      const angle = q[i];
      if (spec.axis === 'x') _rotMat.makeRotationX(angle);
      else if (spec.axis === 'y') _rotMat.makeRotationY(angle);
      else _rotMat.makeRotationZ(angle);

      const outMat = this.linkWorldMatrices[spec.linkName];
      outMat.multiplyMatrices(parentMat, _transMat);
      this.jointWorldPos[i].setFromMatrixPosition(outMat);

      // Joint world rotation axis extracted from parent * offset * local axis
      const e = outMat.elements;
      if (spec.axis === 'x') this.jointWorldAxis[i].set(e[0], e[1], e[2]).normalize();
      else if (spec.axis === 'y') this.jointWorldAxis[i].set(e[4], e[5], e[6]).normalize();
      else this.jointWorldAxis[i].set(e[8], e[9], e[10]).normalize();

      outMat.multiply(_rotMat);

      // Link center-of-mass halfway along link length
      _vA.set(0, -spec.linkLengthM * 0.5, 0);
      this.linkWorldCom[i].copy(_vA).applyMatrix4(outMat);
    }
  }
}

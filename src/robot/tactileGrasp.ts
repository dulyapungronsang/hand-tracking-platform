import * as THREE from 'three';
import { JOINT_INDEX_BY_ID, UPPER_BODY_JOINTS } from '../types/robot';
import {
  TAXEL_IDS,
  type TactileControlSettings,
  type TactileGraspSnapshot,
  type TactileGraspTelemetry,
  type TaxelId,
  type TaxelReading,
  type TaxelSide,
} from '../types/tactile';
import type { FingerTendonActuator } from './fingerTendons';
import {
  createGraspObjectBodies,
  resetGraspObjectBodies,
  ROBOT_TABLE_Y,
  serializeGraspObjectStates,
  type GraspObjectBody,
} from './graspObjects';
import type { RobotKinematicsTree } from './robotKinematics';

interface TaxelDef {
  id: TaxelId;
  side: TaxelSide;
  linkName: string;
  localOffset: [number, number, number];
  radiusM: number;
  jointIndices: number[];
}

const PAD_RADIUS_TIP = 0.011;
const PAD_RADIUS_PALM = 0.026;
const GRAVITY_Y = -9.82;
const CONTACT_DAMPING = 22.0;

const _padPos = new THREE.Vector3();
const _normal = new THREE.Vector3();
const _localPt = new THREE.Vector3();
const _invQ = new THREE.Quaternion();
const _relVel = new THREE.Vector3();
const _vTan = new THREE.Vector3();
const _fContact = new THREE.Vector3();
const _rObj = new THREE.Vector3();
const _rFinger = new THREE.Vector3();
const _torque = new THREE.Vector3();
const _dQuat = new THREE.Quaternion();

function buildTaxelDefs(): TaxelDef[] {
  const defs: TaxelDef[] = [];
  for (const s of ['l', 'r'] as const) {
    const side: TaxelSide = s === 'l' ? 'L' : 'R';
    defs.push(
      {
        id: `${side}_THUMB` as TaxelId,
        side,
        linkName: `${s}_thumb_dist`,
        localOffset: [0, 0.026, 0],
        radiusM: PAD_RADIUS_TIP,
        jointIndices: [
          JOINT_INDEX_BY_ID.get(`${s}_thumb_mcp_flex`)!,
          JOINT_INDEX_BY_ID.get(`${s}_thumb_ip_flex`)!,
        ],
      },
      {
        id: `${side}_INDEX` as TaxelId,
        side,
        linkName: `${s}_index_mid`,
        localOffset: [0, 0.036, 0],
        radiusM: PAD_RADIUS_TIP,
        jointIndices: [
          JOINT_INDEX_BY_ID.get(`${s}_index_mcp_flex`)!,
          JOINT_INDEX_BY_ID.get(`${s}_index_pip_flex`)!,
        ],
      },
      {
        id: `${side}_MIDDLE` as TaxelId,
        side,
        linkName: `${s}_middle_mid`,
        localOffset: [0, 0.038, 0],
        radiusM: PAD_RADIUS_TIP,
        jointIndices: [
          JOINT_INDEX_BY_ID.get(`${s}_middle_mcp_flex`)!,
          JOINT_INDEX_BY_ID.get(`${s}_middle_pip_flex`)!,
        ],
      },
      {
        id: `${side}_RING` as TaxelId,
        side,
        linkName: `${s}_ring_mid`,
        localOffset: [0, 0.034, 0],
        radiusM: PAD_RADIUS_TIP,
        jointIndices: [
          JOINT_INDEX_BY_ID.get(`${s}_ring_mcp_flex`)!,
          JOINT_INDEX_BY_ID.get(`${s}_ring_pip_flex`)!,
        ],
      },
      {
        id: `${side}_PINKY` as TaxelId,
        side,
        linkName: `${s}_pinky_mid`,
        localOffset: [0, 0.028, 0],
        radiusM: PAD_RADIUS_TIP,
        jointIndices: [
          JOINT_INDEX_BY_ID.get(`${s}_pinky_mcp_flex`)!,
          JOINT_INDEX_BY_ID.get(`${s}_pinky_pip_flex`)!,
        ],
      },
      {
        id: `${side}_PALM` as TaxelId,
        side,
        linkName: `${s}_wrist_link`,
        localOffset: [0, 0.044, 0.015],
        radiusM: PAD_RADIUS_PALM,
        jointIndices: [],
      }
    );
  }
  return defs;
}

export interface ContactForceArrowData {
  active: boolean;
  pos: THREE.Vector3;
  normal: THREE.Vector3;
  tangent: THREE.Vector3;
  normalN: number;
  shearN: number;
}

/**
 * 240 Hz Compliant Penalty Contact + Coulomb Friction + Slip Detection +
 * Adaptive Impedance Control Solver for 12 virtual taxel pads and tabletop objects.
 */
export class TactileGraspSolver {
  public readonly objects: GraspObjectBody[] = createGraspObjectBodies();
  public readonly taxelDefs: readonly TaxelDef[] = buildTaxelDefs();
  public readonly taxels: Record<string, TaxelReading> = {};
  public readonly contactArrows: ContactForceArrowData[];
  public readonly reactionTorques = new Float32Array(UPPER_BODY_JOINTS.length);
  public readonly slipBoostFactor = { L: 1.0, R: 1.0 };

  private readonly prevPadPos: THREE.Vector3[];
  private readonly padVel: THREE.Vector3[];
  private initializedPads = false;
  private tableY = ROBOT_TABLE_Y;

  private lastTelemetry: TactileGraspTelemetry = {
    totalGripForceN: 0,
    activeSlipCount: 0,
    complianceMode: 'ADAPTIVE_COMPLIANCE',
    fragileCupCrushed: false,
    taxels: [],
    objects: [],
  };

  constructor() {
    this.prevPadPos = this.taxelDefs.map(() => new THREE.Vector3());
    this.padVel = this.taxelDefs.map(() => new THREE.Vector3());
    this.contactArrows = this.taxelDefs.map(() => ({
      active: false,
      pos: new THREE.Vector3(),
      normal: new THREE.Vector3(),
      tangent: new THREE.Vector3(),
      normalN: 0,
      shearN: 0,
    }));

    for (const def of this.taxelDefs) {
      this.taxels[def.id] = {
        id: def.id,
        side: def.side,
        worldPos: [0, 0, 0],
        normalForceN: 0,
        shearForceN: 0,
        slipSpeedMps: 0,
        slipping: false,
        loadRatio: 0,
        contactObjectId: null,
      };
    }
  }

  public resetObjects(baseX = 0): void {
    resetGraspObjectBodies(this.objects);
    for (const b of this.objects) {
      b.position.x = b.spec.initialPos[0] + baseX;
    }
  }

  public step(
    kinematics: RobotKinematicsTree,
    subDt: number,
    settings: TactileControlSettings,
    baseX: number
  ): void {
    this.reactionTorques.fill(0);
    const mats = kinematics.linkWorldMatrices;

    // Reset per-object accumulators
    for (let o = 0; o < this.objects.length; o++) {
      const b = this.objects[o];
      b.forceAccum.set(0, b.spec.massKg * GRAVITY_Y, 0);
      b.torqueAccum.set(0, 0, 0);
      b.totalNormalForceN = 0;
      b.contactCount = 0;
      b.squashAmount *= 0.88;
    }

    let totalGripForce = 0;
    let activeSlipCount = 0;
    let slipL = false;
    let slipR = false;

    for (let tIdx = 0; tIdx < this.taxelDefs.length; tIdx++) {
      const def = this.taxelDefs[tIdx];
      const linkMat = mats[def.linkName];
      const reading = this.taxels[def.id];
      const arrow = this.contactArrows[tIdx];
      arrow.active = false;
      reading.normalForceN = 0;
      reading.shearForceN = 0;
      reading.slipSpeedMps = 0;
      reading.slipping = false;
      reading.loadRatio = 0;
      reading.contactObjectId = null;

      if (!linkMat) continue;

      _padPos
        .set(def.localOffset[0], def.localOffset[1], def.localOffset[2])
        .applyMatrix4(linkMat);

      if (!this.initializedPads) {
        this.prevPadPos[tIdx].copy(_padPos);
        this.padVel[tIdx].set(0, 0, 0);
      } else {
        this.padVel[tIdx]
          .subVectors(_padPos, this.prevPadPos[tIdx])
          .divideScalar(Math.max(1e-4, subDt));
        // Clamp extreme teleport velocities
        const vLen = this.padVel[tIdx].length();
        if (vLen > 3.0) this.padVel[tIdx].multiplyScalar(3.0 / vLen);
        this.prevPadPos[tIdx].copy(_padPos);
      }

      reading.worldPos[0] = _padPos.x;
      reading.worldPos[1] = _padPos.y;
      reading.worldPos[2] = _padPos.z;

      // Test pad against all tabletop grasp objects
      for (let o = 0; o < this.objects.length; o++) {
        const obj = this.objects[o];
        const depth = this.computePenetration(_padPos, def.radiusM, obj, _normal);
        if (depth <= 0) continue;

        // Relative velocity of pad wrt object surface
        _rObj.subVectors(_padPos, obj.position);
        _relVel
          .crossVectors(obj.angularVel, _rObj)
          .add(obj.linearVel)
          .sub(this.padVel[tIdx]);

        const vNormal = _relVel.dot(_normal);
        const kEff =
          obj.spec.stiffnessNpm *
          (settings.complianceMode === 'ADAPTIVE_COMPLIANCE'
            ? 1 / Math.max(0.35, settings.complianceSoftness)
            : 1.35);

        let fN = Math.max(0, kEff * depth - CONTACT_DAMPING * vNormal);

        // Adaptive Compliance Force Limiting on fragile objects
        if (
          settings.complianceMode === 'ADAPTIVE_COMPLIANCE' &&
          obj.spec.crushThresholdN !== null
        ) {
          const safeCap = obj.spec.crushThresholdN * 0.78;
          if (fN > safeCap) fN = safeCap;
        }

        if (fN <= 1e-4) continue;

        // Tangential relative velocity & Coulomb friction cone
        _vTan.copy(_relVel).addScaledVector(_normal, -vNormal);
        const slipSpeed = _vTan.length();
        const mu = obj.spec.frictionMu * settings.frictionMuScale;
        const maxFt = mu * fN;
        let fT = 0;
        if (slipSpeed > 1e-4) {
          fT = Math.min(maxFt, slipSpeed * 38.0);
          _vTan.divideScalar(slipSpeed);
        }

        // Net force applied ON the object by this finger pad (opposite to outward normal)
        _fContact.copy(_normal).multiplyScalar(-fN);
        if (fT > 0) {
          _fContact.addScaledVector(_vTan, -fT);
        }
        obj.forceAccum.add(_fContact);
        _torque.crossVectors(_rObj, _fContact);
        obj.torqueAccum.add(_torque);

        obj.totalNormalForceN += fN;
        obj.contactCount += 1;

        // Crush check for FRAGILE_CUP
        if (
          obj.spec.crushThresholdN !== null &&
          !obj.crushed &&
          obj.totalNormalForceN > obj.spec.crushThresholdN
        ) {
          obj.crushed = true;
        }
        if (obj.spec.kind === 'SOFT_BALL') {
          obj.squashAmount = Math.min(
            0.42,
            Math.max(obj.squashAmount, obj.totalNormalForceN * 0.05)
          );
        }

        // Bidirectional reaction torque projected back onto contacting finger joints
        for (let k = 0; k < def.jointIndices.length; k++) {
          const jIdx = def.jointIndices[k];
          _rFinger.subVectors(_padPos, kinematics.jointWorldPos[jIdx]);
          _torque.crossVectors(_rFinger, _fContact);
          const proj = -_torque.dot(kinematics.jointWorldAxis[jIdx]);
          this.reactionTorques[jIdx] += proj;
        }

        const slipping =
          fN > 0.15 && (slipSpeed > 0.025 || (maxFt > 1e-4 && fT / maxFt > 0.88));
        if (slipping) {
          activeSlipCount += 1;
          if (def.side === 'L') slipL = true;
          else slipR = true;
        }

        totalGripForce += fN;
        reading.normalForceN = fN;
        reading.shearForceN = fT;
        reading.slipSpeedMps = slipSpeed;
        reading.slipping = slipping;
        reading.loadRatio = Math.min(1, fN / 6.0);
        reading.contactObjectId = obj.spec.id;

        arrow.active = true;
        arrow.pos.copy(_padPos);
        arrow.normal.copy(_normal);
        arrow.tangent.copy(_vTan);
        arrow.normalN = fN;
        arrow.shearN = fT;
        break;
      }
    }

    // Adaptive Micro-Slip Reflex (+15% burst on slipping hand, decays smoothly back to 1.0)
    if (settings.complianceMode === 'ADAPTIVE_COMPLIANCE') {
      this.slipBoostFactor.L = slipL
        ? Math.min(1.55, this.slipBoostFactor.L + 0.15 * subDt * 60)
        : Math.max(1.0, this.slipBoostFactor.L * 0.96);
      this.slipBoostFactor.R = slipR
        ? Math.min(1.55, this.slipBoostFactor.R + 0.15 * subDt * 60)
        : Math.max(1.0, this.slipBoostFactor.R * 0.96);
    } else {
      this.slipBoostFactor.L = 1.0;
      this.slipBoostFactor.R = 1.0;
    }

    // Integrate 6-DOF tabletop rigid bodies at 240 Hz
    for (let o = 0; o < this.objects.length; o++) {
      const b = this.objects[o];
      b.linearVel.addScaledVector(b.forceAccum, b.invMass * subDt);
      b.angularVel.addScaledVector(b.torqueAccum, b.invInertia * subDt);
      b.linearVel.multiplyScalar(0.996);
      b.angularVel.multiplyScalar(0.985);

      b.position.addScaledVector(b.linearVel, subDt);

      // Quaternion integration
      const wLen = b.angularVel.length();
      if (wLen > 1e-4) {
        _dQuat.setFromAxisAngle(
          _torque.copy(b.angularVel).divideScalar(wLen),
          Math.min(0.15, wLen * subDt)
        );
        b.quaternion.premultiply(_dQuat).normalize();
      }

      // Tabletop collision plane y = tableY with friction
      const bottomY = b.position.y - b.spec.halfExtents[1];
      if (bottomY < this.tableY) {
        b.position.y = this.tableY + b.spec.halfExtents[1];
        if (b.linearVel.y < 0) b.linearVel.y = -b.linearVel.y * 0.12;
        b.linearVel.x *= 0.84;
        b.linearVel.z *= 0.84;
        b.angularVel.multiplyScalar(0.8);
      }

      // Keep objects within tabletop bounds around robot
      const minX = baseX - 0.45;
      const maxX = baseX + 0.45;
      if (b.position.x < minX) { b.position.x = minX; b.linearVel.x *= -0.3; }
      if (b.position.x > maxX) { b.position.x = maxX; b.linearVel.x *= -0.3; }
      if (b.position.z < 0.15) { b.position.z = 0.15; b.linearVel.z *= -0.3; }
      if (b.position.z > 0.72) { b.position.z = 0.72; b.linearVel.z *= -0.3; }
    }

    this.initializedPads = true;

    const cup = this.objects.find((o) => o.spec.kind === 'FRAGILE_CUP');
    this.lastTelemetry = {
      totalGripForceN: Number(totalGripForce.toFixed(1)),
      activeSlipCount,
      complianceMode: settings.complianceMode,
      fragileCupCrushed: Boolean(cup?.crushed),
      taxels: TAXEL_IDS.map((id) => ({ ...this.taxels[id] })),
      objects: serializeGraspObjectStates(this.objects),
    };
  }

  private computePenetration(
    padPos: THREE.Vector3,
    padRadius: number,
    obj: GraspObjectBody,
    outNormal: THREE.Vector3
  ): number {
    if (obj.spec.kind === 'SOFT_BALL') {
      outNormal.subVectors(padPos, obj.position);
      const dist = outNormal.length();
      const sumR = padRadius + obj.spec.halfExtents[0];
      if (dist >= sumR || dist < 1e-5) return 0;
      outNormal.divideScalar(dist);
      return sumR - dist;
    }

    if (obj.spec.kind === 'FRAGILE_CUP') {
      // Analytical sphere vs vertical capped cylinder (handles both shallow & deep interior contacts)
      const dx = padPos.x - obj.position.x;
      const dz = padPos.z - obj.position.z;
      const dy = padPos.y - obj.position.y;
      const r = obj.spec.halfExtents[0];
      const h = obj.spec.halfExtents[1];
      const horizDist = Math.hypot(dx, dz);

      if (Math.abs(dy) <= h && horizDist <= r) {
        // Interior contact: push outward along radial cylinder wall
        const wallPen = r - horizDist + padRadius;
        if (horizDist > 1e-5) {
          outNormal.set(dx / horizDist, 0, dz / horizDist);
        } else {
          outNormal.set(1, 0, 0);
        }
        return wallPen;
      }

      const clampedR = horizDist > r ? r : horizDist;
      const clampedY = Math.max(-h, Math.min(h, dy));
      const cx = horizDist > 1e-5 ? (dx / horizDist) * clampedR : 0;
      const cz = horizDist > 1e-5 ? (dz / horizDist) * clampedR : 0;
      outNormal.set(dx - cx, dy - clampedY, dz - cz);
      const dist = outNormal.length();
      if (dist >= padRadius || dist < 1e-5) return 0;
      outNormal.divideScalar(dist);
      return padRadius - dist;
    }

    // RIGID_BLOCK: exact analytical sphere vs oriented box (OBB)
    _invQ.copy(obj.quaternion).invert();
    _localPt.subVectors(padPos, obj.position).applyQuaternion(_invQ);
    const hx = obj.spec.halfExtents[0];
    const hy = obj.spec.halfExtents[1];
    const hz = obj.spec.halfExtents[2];
    const cx = Math.max(-hx, Math.min(hx, _localPt.x));
    const cy = Math.max(-hy, Math.min(hy, _localPt.y));
    const cz = Math.max(-hz, Math.min(hz, _localPt.z));
    outNormal.set(_localPt.x - cx, _localPt.y - cy, _localPt.z - cz);
    const dist = outNormal.length();
    if (dist >= padRadius || dist < 1e-5) return 0;
    outNormal.divideScalar(dist).applyQuaternion(obj.quaternion);
    return padRadius - dist;
  }

  public getTelemetry(): TactileGraspTelemetry {
    return this.lastTelemetry;
  }

  public getSnapshot(
    nowMs: number,
    fingerTendons: FingerTendonActuator
  ): TactileGraspSnapshot {
    return {
      timestamp: nowMs,
      taxels: { ...this.taxels },
      fingerTendons: { ...fingerTendons.statesRecord },
      objects: serializeGraspObjectStates(this.objects),
      totalGripForceN: this.lastTelemetry.totalGripForceN,
      activeSlipCount: this.lastTelemetry.activeSlipCount,
      complianceMode: this.lastTelemetry.complianceMode,
    };
  }
}

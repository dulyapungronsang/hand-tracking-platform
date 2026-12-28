import * as THREE from 'three';
import type { GraspObjectSpec, GraspObjectState } from '../types/tactile';
import type { TrackedObject3D } from '../vision/objectFusion';

export const ROBOT_TABLE_Y = 0.67;
export const ROBOT_TABLE_CENTER_Z = 0.42;

export const DEFAULT_GRASP_OBJECT_SPECS: readonly GraspObjectSpec[] = [
  {
    id: 'rigid_block',
    kind: 'RIGID_BLOCK',
    label: 'RIGID BLOCK',
    massKg: 0.35,
    stiffnessNpm: 1650,
    frictionMu: 0.85,
    crushThresholdN: null,
    initialPos: [-0.22, ROBOT_TABLE_Y + 0.048, ROBOT_TABLE_CENTER_Z],
    halfExtents: [0.042, 0.048, 0.042],
  },
  {
    id: 'soft_ball',
    kind: 'SOFT_BALL',
    label: 'SOFT BALL',
    massKg: 0.14,
    stiffnessNpm: 420,
    frictionMu: 0.95,
    crushThresholdN: null,
    initialPos: [0.0, ROBOT_TABLE_Y + 0.048, ROBOT_TABLE_CENTER_Z + 0.02],
    halfExtents: [0.048, 0.048, 0.048],
  },
  {
    id: 'fragile_cup',
    kind: 'FRAGILE_CUP',
    label: 'FRAGILE CUP',
    massKg: 0.06,
    stiffnessNpm: 760,
    frictionMu: 0.75,
    crushThresholdN: 4.5,
    initialPos: [0.22, ROBOT_TABLE_Y + 0.058, ROBOT_TABLE_CENTER_Z],
    halfExtents: [0.04, 0.058, 0.04],
  },
];

export interface GraspObjectBody {
  spec: GraspObjectSpec;
  position: THREE.Vector3;
  quaternion: THREE.Quaternion;
  linearVel: THREE.Vector3;
  angularVel: THREE.Vector3;
  forceAccum: THREE.Vector3;
  torqueAccum: THREE.Vector3;
  invMass: number;
  invInertia: number;
  crushed: boolean;
  squashAmount: number;
  totalNormalForceN: number;
  contactCount: number;
}

export function createGraspObjectBodies(): GraspObjectBody[] {
  return DEFAULT_GRASP_OBJECT_SPECS.map((spec) => {
    const r = Math.max(spec.halfExtents[0], spec.halfExtents[1]);
    const inertia = 0.4 * spec.massKg * r * r;
    return {
      spec,
      position: new THREE.Vector3(...spec.initialPos),
      quaternion: new THREE.Quaternion(),
      linearVel: new THREE.Vector3(),
      angularVel: new THREE.Vector3(),
      forceAccum: new THREE.Vector3(),
      torqueAccum: new THREE.Vector3(),
      invMass: 1 / Math.max(0.02, spec.massKg),
      invInertia: 1 / Math.max(1e-4, inertia),
      crushed: false,
      squashAmount: 0,
      totalNormalForceN: 0,
      contactCount: 0,
    };
  });
}

export function resetGraspObjectBodies(bodies: GraspObjectBody[]): void {
  for (let i = 0; i < bodies.length; i++) {
    const b = bodies[i];
    b.position.set(...b.spec.initialPos);
    b.quaternion.identity();
    b.linearVel.set(0, 0, 0);
    b.angularVel.set(0, 0, 0);
    b.forceAccum.set(0, 0, 0);
    b.torqueAccum.set(0, 0, 0);
    b.crushed = false;
    b.squashAmount = 0;
    b.totalNormalForceN = 0;
    b.contactCount = 0;
  }
}

export function syncRealPropToObject(
  bodies: GraspObjectBody[],
  trackedProp: TrackedObject3D | undefined,
  robotBaseX: number
): void {
  if (!trackedProp || bodies.length === 0) return;
  const target = bodies[0]; // Map onto the primary rigid block when enabled
  target.position.set(
    robotBaseX + Math.max(-0.35, Math.min(0.35, trackedProp.position[0])),
    Math.max(
      ROBOT_TABLE_Y + target.spec.halfExtents[1],
      Math.min(ROBOT_TABLE_Y + 0.45, trackedProp.position[1] + 0.5)
    ),
    ROBOT_TABLE_CENTER_Z + Math.max(-0.18, Math.min(0.18, trackedProp.position[2]))
  );
  target.linearVel.set(0, 0, 0);
}

export function serializeGraspObjectStates(
  bodies: readonly GraspObjectBody[]
): GraspObjectState[] {
  return bodies.map((b) => ({
    id: b.spec.id,
    kind: b.spec.kind,
    position: [b.position.x, b.position.y, b.position.z],
    quaternion: [b.quaternion.x, b.quaternion.y, b.quaternion.z, b.quaternion.w],
    crushed: b.crushed,
    squashAmount: Number(b.squashAmount.toFixed(2)),
    lifted: b.position.y - b.spec.halfExtents[1] > ROBOT_TABLE_Y + 0.025,
    contactCount: b.contactCount,
    totalNormalForceN: Number(b.totalNormalForceN.toFixed(2)),
  }));
}

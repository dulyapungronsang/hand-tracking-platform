import type * as THREE from 'three';

export type JointAxis = 'x' | 'y' | 'z';
export type RobotViewMode = 'SANDBOX' | 'ROBOT_TWIN' | 'SIDE_BY_SIDE';

export interface JointSpec {
  id: string;
  parentId: string | null;
  linkName: string;
  axis: JointAxis;
  minRad: number;
  maxRad: number;
  maxVelRad: number;
  maxTorqueNm: number;
  linkMassKg: number;
  linkLengthM: number;
  effectiveInertia: number;
  kp: number;
  kd: number;
  damping: number;
  standbyRad: number;
  /** Optional local offset from parent link origin in meters (before rotation) */
  offset: [number, number, number];
}

export interface RobotJointState {
  id: string;
  q: number;
  qDot: number;
  qTarget: number;
  torqueCmdNm: number;
  gravityTorqueNm: number;
  limitHit: boolean;
  saturated: boolean;
}

export interface RobotTwinTelemetry {
  activeDof: number;
  peakTorqueNm: number;
  peakJointId: string;
  rmsTrackingErrorDeg: number;
  totalPowerWatts: number;
  selfCollisionActive: boolean;
  anySaturated: boolean;
  anyLimitHit: boolean;
}

export interface RobotTwinSnapshot {
  timestamp: number;
  joints: Record<string, RobotJointState>;
  linkWorldMatrices: Record<string, THREE.Matrix4>;
  peakTorqueNm: number;
  peakJointId: string;
  rmsTrackingErrorDeg: number;
  totalPowerWatts: number;
  selfCollisionActive: boolean;
}

export interface RobotControlSettings {
  kpScale: number; // 0.2 .. 2.0
  kdScale: number; // 0.2 .. 2.0
  gravityCompEnabled: boolean;
  selfCollisionEnabled: boolean;
  showTargetGhost: boolean;
}

const D2R = Math.PI / 180;

function makeFingerJoints(side: 'l' | 'r'): JointSpec[] {
  const wrist = `${side}_wrist_link`;
  const sign = side === 'l' ? 1 : -1;
  return [
    // Thumb (3 DOF)
    {
      id: `${side}_thumb_cmc_abd`,
      parentId: wrist,
      linkName: `${side}_thumb_meta`,
      axis: 'z',
      minRad: -25 * D2R,
      maxRad: 70 * D2R,
      maxVelRad: 6.5,
      maxTorqueNm: 1.8,
      linkMassKg: 0.03,
      linkLengthM: 0.038,
      effectiveInertia: 0.0025,
      kp: 2.2,
      kd: 0.14,
      damping: 0.06,
      standbyRad: 0.18,
      offset: [sign * 0.028, 0.025, 0.014],
    },
    {
      id: `${side}_thumb_mcp_flex`,
      parentId: `${side}_thumb_meta`,
      linkName: `${side}_thumb_prox`,
      axis: 'x',
      minRad: -15 * D2R,
      maxRad: 75 * D2R,
      maxVelRad: 7.0,
      maxTorqueNm: 1.4,
      linkMassKg: 0.02,
      linkLengthM: 0.03,
      effectiveInertia: 0.0018,
      kp: 1.8,
      kd: 0.11,
      damping: 0.05,
      standbyRad: 0.15,
      offset: [sign * 0.014, 0.028, 0.008],
    },
    {
      id: `${side}_thumb_ip_flex`,
      parentId: `${side}_thumb_prox`,
      linkName: `${side}_thumb_dist`,
      axis: 'x',
      minRad: 0,
      maxRad: 85 * D2R,
      maxVelRad: 7.5,
      maxTorqueNm: 1.1,
      linkMassKg: 0.012,
      linkLengthM: 0.026,
      effectiveInertia: 0.0012,
      kp: 1.4,
      kd: 0.09,
      damping: 0.04,
      standbyRad: 0.12,
      offset: [0, 0.028, 0],
    },
    // Index (3 DOF: splay + mcp + pip, DIP coupled at 0.65 * pip)
    {
      id: `${side}_index_splay`,
      parentId: wrist,
      linkName: `${side}_index_knuckle`,
      axis: 'z',
      minRad: -22 * D2R,
      maxRad: 22 * D2R,
      maxVelRad: 5.5,
      maxTorqueNm: 0.9,
      linkMassKg: 0.01,
      linkLengthM: 0.01,
      effectiveInertia: 0.001,
      kp: 1.2,
      kd: 0.08,
      damping: 0.04,
      standbyRad: 0,
      offset: [sign * 0.025, 0.082, 0],
    },
    {
      id: `${side}_index_mcp_flex`,
      parentId: `${side}_index_knuckle`,
      linkName: `${side}_index_prox`,
      axis: 'x',
      minRad: -15 * D2R,
      maxRad: 95 * D2R,
      maxVelRad: 7.5,
      maxTorqueNm: 1.2,
      linkMassKg: 0.018,
      linkLengthM: 0.042,
      effectiveInertia: 0.0016,
      kp: 1.7,
      kd: 0.1,
      damping: 0.045,
      standbyRad: 0.18,
      offset: [0, 0.002, 0],
    },
    {
      id: `${side}_index_pip_flex`,
      parentId: `${side}_index_prox`,
      linkName: `${side}_index_mid`,
      axis: 'x',
      minRad: 0,
      maxRad: 105 * D2R,
      maxVelRad: 8.0,
      maxTorqueNm: 0.9,
      linkMassKg: 0.014,
      linkLengthM: 0.028,
      effectiveInertia: 0.0012,
      kp: 1.4,
      kd: 0.085,
      damping: 0.04,
      standbyRad: 0.22,
      offset: [0, 0.042, 0],
    },
    // Middle (2 DOF)
    {
      id: `${side}_middle_mcp_flex`,
      parentId: wrist,
      linkName: `${side}_middle_prox`,
      axis: 'x',
      minRad: -15 * D2R,
      maxRad: 95 * D2R,
      maxVelRad: 7.5,
      maxTorqueNm: 1.2,
      linkMassKg: 0.02,
      linkLengthM: 0.046,
      effectiveInertia: 0.0017,
      kp: 1.7,
      kd: 0.1,
      damping: 0.045,
      standbyRad: 0.2,
      offset: [sign * 0.008, 0.086, 0],
    },
    {
      id: `${side}_middle_pip_flex`,
      parentId: `${side}_middle_prox`,
      linkName: `${side}_middle_mid`,
      axis: 'x',
      minRad: 0,
      maxRad: 105 * D2R,
      maxVelRad: 8.0,
      maxTorqueNm: 0.9,
      linkMassKg: 0.015,
      linkLengthM: 0.03,
      effectiveInertia: 0.0012,
      kp: 1.4,
      kd: 0.085,
      damping: 0.04,
      standbyRad: 0.24,
      offset: [0, 0.046, 0],
    },
    // Ring (2 DOF)
    {
      id: `${side}_ring_mcp_flex`,
      parentId: wrist,
      linkName: `${side}_ring_prox`,
      axis: 'x',
      minRad: -15 * D2R,
      maxRad: 95 * D2R,
      maxVelRad: 7.5,
      maxTorqueNm: 1.1,
      linkMassKg: 0.016,
      linkLengthM: 0.042,
      effectiveInertia: 0.0015,
      kp: 1.6,
      kd: 0.095,
      damping: 0.045,
      standbyRad: 0.22,
      offset: [sign * -0.01, 0.082, 0],
    },
    {
      id: `${side}_ring_pip_flex`,
      parentId: `${side}_ring_prox`,
      linkName: `${side}_ring_mid`,
      axis: 'x',
      minRad: 0,
      maxRad: 105 * D2R,
      maxVelRad: 8.0,
      maxTorqueNm: 0.85,
      linkMassKg: 0.012,
      linkLengthM: 0.027,
      effectiveInertia: 0.0011,
      kp: 1.35,
      kd: 0.08,
      damping: 0.04,
      standbyRad: 0.25,
      offset: [0, 0.042, 0],
    },
    // Pinky (2 DOF)
    {
      id: `${side}_pinky_mcp_flex`,
      parentId: wrist,
      linkName: `${side}_pinky_prox`,
      axis: 'x',
      minRad: -15 * D2R,
      maxRad: 95 * D2R,
      maxVelRad: 7.5,
      maxTorqueNm: 0.9,
      linkMassKg: 0.012,
      linkLengthM: 0.034,
      effectiveInertia: 0.0012,
      kp: 1.4,
      kd: 0.085,
      damping: 0.04,
      standbyRad: 0.24,
      offset: [sign * -0.026, 0.074, 0],
    },
    {
      id: `${side}_pinky_pip_flex`,
      parentId: `${side}_pinky_prox`,
      linkName: `${side}_pinky_mid`,
      axis: 'x',
      minRad: 0,
      maxRad: 105 * D2R,
      maxVelRad: 8.0,
      maxTorqueNm: 0.7,
      linkMassKg: 0.009,
      linkLengthM: 0.022,
      effectiveInertia: 0.0009,
      kp: 1.2,
      kd: 0.075,
      damping: 0.035,
      standbyRad: 0.26,
      offset: [0, 0.034, 0],
    },
  ];
}

function makeArmJoints(side: 'l' | 'r'): JointSpec[] {
  const s = side === 'l' ? 1 : -1;
  return [
    {
      id: `${side}_shoulder_pitch`,
      parentId: 'chest_link',
      linkName: `${side}_shoulder_p`,
      axis: 'x',
      minRad: -165 * D2R,
      maxRad: 65 * D2R,
      maxVelRad: 5.0,
      maxTorqueNm: 62,
      linkMassKg: 0.45,
      linkLengthM: 0.04,
      effectiveInertia: 0.28,
      kp: 115,
      kd: 14,
      damping: 1.2,
      standbyRad: -0.12,
      offset: [s * 0.21, 0.36, 0],
    },
    {
      id: `${side}_shoulder_roll`,
      parentId: `${side}_shoulder_p`,
      linkName: `${side}_shoulder_r`,
      axis: 'z',
      minRad: s > 0 ? -18 * D2R : -135 * D2R,
      maxRad: s > 0 ? 135 * D2R : 18 * D2R,
      maxVelRad: 4.8,
      maxTorqueNm: 54,
      linkMassKg: 0.4,
      linkLengthM: 0.04,
      effectiveInertia: 0.24,
      kp: 105,
      kd: 13,
      damping: 1.1,
      standbyRad: s * 0.16,
      offset: [0, 0, 0],
    },
    {
      id: `${side}_shoulder_yaw`,
      parentId: `${side}_shoulder_r`,
      linkName: `${side}_upper_arm_link`,
      axis: 'y',
      minRad: -95 * D2R,
      maxRad: 95 * D2R,
      maxVelRad: 5.5,
      maxTorqueNm: 38,
      linkMassKg: 2.1,
      linkLengthM: 0.28,
      effectiveInertia: 0.16,
      kp: 82,
      kd: 10,
      damping: 0.9,
      standbyRad: 0,
      offset: [0, 0, 0],
    },
    {
      id: `${side}_elbow_flex`,
      parentId: `${side}_upper_arm_link`,
      linkName: `${side}_elbow_link`,
      axis: 'x',
      minRad: 0,
      maxRad: 145 * D2R,
      maxVelRad: 6.0,
      maxTorqueNm: 34,
      linkMassKg: 1.25,
      linkLengthM: 0.25,
      effectiveInertia: 0.11,
      kp: 70,
      kd: 8.5,
      damping: 0.75,
      standbyRad: 0.55,
      offset: [0, -0.28, 0],
    },
    {
      id: `${side}_forearm_pronation`,
      parentId: `${side}_elbow_link`,
      linkName: `${side}_forearm_link`,
      axis: 'y',
      minRad: -85 * D2R,
      maxRad: 85 * D2R,
      maxVelRad: 6.5,
      maxTorqueNm: 14,
      linkMassKg: 0.5,
      linkLengthM: 0.04,
      effectiveInertia: 0.032,
      kp: 32,
      kd: 4.0,
      damping: 0.45,
      standbyRad: 0,
      offset: [0, 0, 0],
    },
    {
      id: `${side}_wrist_pitch`,
      parentId: `${side}_forearm_link`,
      linkName: `${side}_wrist_p`,
      axis: 'x',
      minRad: -70 * D2R,
      maxRad: 70 * D2R,
      maxVelRad: 7.0,
      maxTorqueNm: 9.5,
      linkMassKg: 0.2,
      linkLengthM: 0.04,
      effectiveInertia: 0.015,
      kp: 18,
      kd: 2.1,
      damping: 0.3,
      standbyRad: 0,
      offset: [0, -0.25, 0],
    },
    {
      id: `${side}_wrist_yaw`,
      parentId: `${side}_wrist_p`,
      linkName: `${side}_wrist_link`,
      axis: 'z',
      minRad: -38 * D2R,
      maxRad: 38 * D2R,
      maxVelRad: 7.0,
      maxTorqueNm: 7.5,
      linkMassKg: 0.42,
      linkLengthM: 0.09,
      effectiveInertia: 0.012,
      kp: 15,
      kd: 1.8,
      damping: 0.25,
      standbyRad: 0,
      offset: [0, 0, 0],
    },
  ];
}

/**
 * 44-DOF Upper-Body Humanoid Robot Joint Specification:
 * - Torso & Head: 6 DOF
 * - Left & Right Arms: 14 DOF (7 per side)
 * - Left & Right Hands: 24 DOF (12 per side; DIP coupled at 0.65 * pip_flex)
 */
export const UPPER_BODY_JOINTS: readonly JointSpec[] = [
  // Torso & Spine (3 DOF)
  {
    id: 'spine_pitch',
    parentId: 'pelvis_link',
    linkName: 'spine_p',
    axis: 'x',
    minRad: -32 * D2R,
    maxRad: 48 * D2R,
    maxVelRad: 3.5,
    maxTorqueNm: 140,
    linkMassKg: 1.2,
    linkLengthM: 0.08,
    effectiveInertia: 0.95,
    kp: 260,
    kd: 32,
    damping: 3.0,
    standbyRad: 0,
    offset: [0, 0.08, 0],
  },
  {
    id: 'spine_roll',
    parentId: 'spine_p',
    linkName: 'spine_r',
    axis: 'z',
    minRad: -28 * D2R,
    maxRad: 28 * D2R,
    maxVelRad: 3.5,
    maxTorqueNm: 130,
    linkMassKg: 1.2,
    linkLengthM: 0.08,
    effectiveInertia: 0.85,
    kp: 240,
    kd: 30,
    damping: 2.8,
    standbyRad: 0,
    offset: [0, 0, 0],
  },
  {
    id: 'spine_yaw',
    parentId: 'spine_r',
    linkName: 'chest_link',
    axis: 'y',
    minRad: -55 * D2R,
    maxRad: 55 * D2R,
    maxVelRad: 4.0,
    maxTorqueNm: 95,
    linkMassKg: 11.5,
    linkLengthM: 0.38,
    effectiveInertia: 0.72,
    kp: 190,
    kd: 24,
    damping: 2.4,
    standbyRad: 0,
    offset: [0, 0, 0],
  },
  // Neck & Head (3 DOF)
  {
    id: 'neck_pitch',
    parentId: 'chest_link',
    linkName: 'neck_p',
    axis: 'x',
    minRad: -50 * D2R,
    maxRad: 55 * D2R,
    maxVelRad: 4.8,
    maxTorqueNm: 26,
    linkMassKg: 0.45,
    linkLengthM: 0.08,
    effectiveInertia: 0.075,
    kp: 46,
    kd: 5.5,
    damping: 0.65,
    standbyRad: 0,
    offset: [0, 0.44, 0],
  },
  {
    id: 'neck_yaw',
    parentId: 'neck_p',
    linkName: 'neck_y',
    axis: 'y',
    minRad: -78 * D2R,
    maxRad: 78 * D2R,
    maxVelRad: 5.2,
    maxTorqueNm: 22,
    linkMassKg: 0.35,
    linkLengthM: 0.06,
    effectiveInertia: 0.065,
    kp: 42,
    kd: 5.0,
    damping: 0.6,
    standbyRad: 0,
    offset: [0, 0.04, 0],
  },
  {
    id: 'neck_roll',
    parentId: 'neck_y',
    linkName: 'head_link',
    axis: 'z',
    minRad: -42 * D2R,
    maxRad: 42 * D2R,
    maxVelRad: 4.8,
    maxTorqueNm: 20,
    linkMassKg: 4.2,
    linkLengthM: 0.2,
    effectiveInertia: 0.08,
    kp: 44,
    kd: 5.2,
    damping: 0.6,
    standbyRad: 0,
    offset: [0, 0.06, 0],
  },
  ...makeArmJoints('l'),
  ...makeArmJoints('r'),
  ...makeFingerJoints('l'),
  ...makeFingerJoints('r'),
];

export const JOINT_INDEX_BY_ID: ReadonlyMap<string, number> = new Map(
  UPPER_BODY_JOINTS.map((j, idx) => [j.id, idx])
);

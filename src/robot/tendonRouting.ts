import * as THREE from 'three';
import { JOINT_INDEX_BY_ID } from '../types/robot';
import type { MuscleSpec } from '../types/muscles';
import type { RobotKinematicsTree } from './robotKinematics';

/**
 * The 20 core upper-body DOFs actuated by antagonistic tendons in Phase 17.
 */
export const CORE_TENDON_JOINT_IDS: readonly string[] = [
  'spine_pitch',
  'spine_roll',
  'spine_yaw',
  'neck_pitch',
  'neck_yaw',
  'neck_roll',
  'l_shoulder_pitch',
  'l_shoulder_roll',
  'l_shoulder_yaw',
  'l_elbow_flex',
  'l_forearm_pronation',
  'l_wrist_pitch',
  'l_wrist_yaw',
  'r_shoulder_pitch',
  'r_shoulder_roll',
  'r_shoulder_yaw',
  'r_elbow_flex',
  'r_forearm_pronation',
  'r_wrist_pitch',
  'r_wrist_yaw',
];

export const CORE_TENDON_JOINT_INDEX: ReadonlyMap<string, number> = new Map(
  CORE_TENDON_JOINT_IDS.map((id, i) => [id, i])
);

function makeArmMuscles(side: 'l' | 'r'): MuscleSpec[] {
  const s = side === 'l' ? 1 : -1;
  const tag = side === 'l' ? 'L' : 'R';
  const sideKey = side === 'l' ? 'L' : 'R';
  const sh = `${side}_upper_arm_link`;
  const el = `${side}_elbow_link`;
  const fo = `${side}_forearm_link`;
  const wr = `${side}_wrist_link`;

  return [
    // Shoulder (6 per arm: Ant/Lat/Post Deltoid, Pec Major, Lat Dorsi, Rotator)
    {
      id: `${side}_ant_deltoid`,
      label: `${tag} Ant Delt`,
      side: sideKey,
      group: 'SHOULDER',
      maxForceN: 680,
      optimalLengthM: 0.14,
      slackLengthM: 0.08,
      maxVelocityMps: 1.2,
      bellySegmentIndex: 0,
      waypoints: [
        { linkName: 'chest_link', localOffset: [s * 0.17, 0.39, 0.06] },
        { linkName: sh, localOffset: [s * 0.025, -0.09, 0.042], isPulley: true },
        { linkName: sh, localOffset: [s * 0.015, -0.15, 0.032] },
      ],
      spannedJointIds: [`${side}_shoulder_pitch`, `${side}_shoulder_roll`, `${side}_shoulder_yaw`],
    },
    {
      id: `${side}_lat_deltoid`,
      label: `${tag} Lat Delt`,
      side: sideKey,
      group: 'SHOULDER',
      maxForceN: 640,
      optimalLengthM: 0.13,
      slackLengthM: 0.075,
      maxVelocityMps: 1.15,
      bellySegmentIndex: 0,
      waypoints: [
        { linkName: 'chest_link', localOffset: [s * 0.22, 0.41, 0.0] },
        { linkName: sh, localOffset: [s * 0.048, -0.06, 0.0], isPulley: true },
        { linkName: sh, localOffset: [s * 0.032, -0.14, 0.0] },
      ],
      spannedJointIds: [`${side}_shoulder_roll`, `${side}_shoulder_pitch`],
    },
    {
      id: `${side}_post_deltoid`,
      label: `${tag} Post Delt`,
      side: sideKey,
      group: 'SHOULDER',
      maxForceN: 660,
      optimalLengthM: 0.14,
      slackLengthM: 0.08,
      maxVelocityMps: 1.2,
      bellySegmentIndex: 0,
      waypoints: [
        { linkName: 'chest_link', localOffset: [s * 0.17, 0.38, -0.075] },
        { linkName: sh, localOffset: [s * 0.025, -0.08, -0.042], isPulley: true },
        { linkName: sh, localOffset: [s * 0.015, -0.15, -0.032] },
      ],
      spannedJointIds: [`${side}_shoulder_pitch`, `${side}_shoulder_roll`, `${side}_shoulder_yaw`],
    },
    {
      id: `${side}_pec_major`,
      label: `${tag} Pec Major`,
      side: sideKey,
      group: 'SHOULDER',
      maxForceN: 820,
      optimalLengthM: 0.19,
      slackLengthM: 0.11,
      maxVelocityMps: 1.35,
      bellySegmentIndex: 0,
      waypoints: [
        { linkName: 'chest_link', localOffset: [s * 0.06, 0.25, 0.11] },
        { linkName: sh, localOffset: [s * -0.015, -0.11, 0.04], isPulley: true },
        { linkName: sh, localOffset: [s * -0.01, -0.14, 0.028] },
      ],
      spannedJointIds: [`${side}_shoulder_pitch`, `${side}_shoulder_roll`, `${side}_shoulder_yaw`],
    },
    {
      id: `${side}_lat_dorsi`,
      label: `${tag} Lat Dorsi`,
      side: sideKey,
      group: 'SHOULDER',
      maxForceN: 820,
      optimalLengthM: 0.22,
      slackLengthM: 0.14,
      maxVelocityMps: 1.4,
      bellySegmentIndex: 0,
      waypoints: [
        { linkName: 'chest_link', localOffset: [s * 0.08, 0.12, -0.10] },
        { linkName: sh, localOffset: [s * -0.02, -0.11, -0.04], isPulley: true },
        { linkName: sh, localOffset: [s * -0.01, -0.15, -0.028] },
      ],
      spannedJointIds: [`${side}_shoulder_pitch`, `${side}_shoulder_roll`, `${side}_shoulder_yaw`],
    },
    {
      id: `${side}_rotator_ext`,
      label: `${tag} Infraspin`,
      side: sideKey,
      group: 'SHOULDER',
      maxForceN: 520,
      optimalLengthM: 0.12,
      slackLengthM: 0.06,
      maxVelocityMps: 1.0,
      bellySegmentIndex: 0,
      waypoints: [
        { linkName: 'chest_link', localOffset: [s * 0.11, 0.31, -0.105] },
        { linkName: sh, localOffset: [s * 0.045, -0.04, -0.032], isPulley: true },
        { linkName: sh, localOffset: [s * 0.036, -0.075, 0.02] },
      ],
      spannedJointIds: [`${side}_shoulder_yaw`, `${side}_shoulder_roll`],
    },
    // Elbow (2 per arm: Biceps vs Triceps)
    {
      id: `${side}_biceps`,
      label: `${tag} Biceps`,
      side: sideKey,
      group: 'ELBOW',
      maxForceN: 680,
      optimalLengthM: 0.18,
      slackLengthM: 0.11,
      maxVelocityMps: 1.25,
      bellySegmentIndex: 0,
      waypoints: [
        { linkName: sh, localOffset: [0, -0.03, 0.034] },
        { linkName: sh, localOffset: [0, -0.25, 0.038], isPulley: true },
        { linkName: el, localOffset: [0, -0.055, 0.034] },
      ],
      spannedJointIds: [`${side}_elbow_flex`],
    },
    {
      id: `${side}_triceps`,
      label: `${tag} Triceps`,
      side: sideKey,
      group: 'ELBOW',
      maxForceN: 720,
      optimalLengthM: 0.18,
      slackLengthM: 0.11,
      maxVelocityMps: 1.25,
      bellySegmentIndex: 0,
      waypoints: [
        { linkName: sh, localOffset: [0, -0.04, -0.034] },
        { linkName: sh, localOffset: [0, -0.26, -0.042], isPulley: true },
        { linkName: el, localOffset: [0, -0.035, -0.038] },
      ],
      spannedJointIds: [`${side}_elbow_flex`],
    },
    // Forearm (2 per arm: Pronator vs Supinator)
    {
      id: `${side}_pronator`,
      label: `${tag} Pronator`,
      side: sideKey,
      group: 'FOREARM',
      maxForceN: 340,
      optimalLengthM: 0.11,
      slackLengthM: 0.05,
      maxVelocityMps: 0.9,
      bellySegmentIndex: 0,
      waypoints: [
        { linkName: el, localOffset: [s * -0.03, -0.03, 0.025] },
        { linkName: fo, localOffset: [s * 0.032, -0.14, 0.03], isPulley: true },
        { linkName: fo, localOffset: [s * 0.025, -0.19, 0.015] },
      ],
      spannedJointIds: [`${side}_forearm_pronation`],
    },
    {
      id: `${side}_supinator`,
      label: `${tag} Supinator`,
      side: sideKey,
      group: 'FOREARM',
      maxForceN: 340,
      optimalLengthM: 0.11,
      slackLengthM: 0.05,
      maxVelocityMps: 0.9,
      bellySegmentIndex: 0,
      waypoints: [
        { linkName: el, localOffset: [s * -0.03, -0.03, -0.025] },
        { linkName: fo, localOffset: [s * 0.032, -0.14, -0.03], isPulley: true },
        { linkName: fo, localOffset: [s * 0.025, -0.19, -0.015] },
      ],
      spannedJointIds: [`${side}_forearm_pronation`],
    },
    // Wrist (2 slim flexor/extensor cables per arm covering pitch & yaw)
    {
      id: `${side}_flexor_carpi`,
      label: `${tag} Flex Carpi`,
      side: sideKey,
      group: 'WRIST',
      maxForceN: 260,
      optimalLengthM: 0.14,
      slackLengthM: 0.12,
      maxVelocityMps: 0.85,
      bellySegmentIndex: 0,
      waypoints: [
        { linkName: fo, localOffset: [s * 0.022, -0.08, 0.028] },
        { linkName: fo, localOffset: [s * 0.018, -0.23, 0.028], isPulley: true },
        { linkName: wr, localOffset: [s * 0.024, 0.06, 0.02] },
      ],
      spannedJointIds: [`${side}_wrist_pitch`, `${side}_wrist_yaw`],
    },
    {
      id: `${side}_extensor_carpi`,
      label: `${tag} Ext Carpi`,
      side: sideKey,
      group: 'WRIST',
      maxForceN: 260,
      optimalLengthM: 0.14,
      slackLengthM: 0.12,
      maxVelocityMps: 0.85,
      bellySegmentIndex: 0,
      waypoints: [
        { linkName: fo, localOffset: [s * -0.022, -0.08, -0.028] },
        { linkName: fo, localOffset: [s * -0.018, -0.23, -0.028], isPulley: true },
        { linkName: wr, localOffset: [s * -0.024, 0.06, -0.02] },
      ],
      spannedJointIds: [`${side}_wrist_pitch`, `${side}_wrist_yaw`],
    },
  ];
}

/**
 * 32 Anatomically Grounded Antagonistic Upper-Body Muscles:
 * - Neck: 4 (L/R SCM, L/R Splenius)
 * - Torso: 4 (L/R Rectus Abdominis, L/R Erector Spinae)
 * - Arms: 12 x 2 = 24
 */
export const UPPER_BODY_MUSCLES: readonly MuscleSpec[] = [
  // Neck (4)
  {
    id: 'l_scm',
    label: 'L SCM',
    side: 'L',
    group: 'NECK',
    maxForceN: 340,
    optimalLengthM: 0.12,
    slackLengthM: 0.05,
    maxVelocityMps: 0.9,
    bellySegmentIndex: 0,
    waypoints: [
      { linkName: 'chest_link', localOffset: [0.06, 0.4, 0.075] },
      { linkName: 'head_link', localOffset: [0.065, 0.04, 0.015] },
    ],
    spannedJointIds: ['neck_pitch', 'neck_yaw', 'neck_roll'],
  },
  {
    id: 'r_scm',
    label: 'R SCM',
    side: 'R',
    group: 'NECK',
    maxForceN: 340,
    optimalLengthM: 0.12,
    slackLengthM: 0.05,
    maxVelocityMps: 0.9,
    bellySegmentIndex: 0,
    waypoints: [
      { linkName: 'chest_link', localOffset: [-0.06, 0.4, 0.075] },
      { linkName: 'head_link', localOffset: [-0.065, 0.04, 0.015] },
    ],
    spannedJointIds: ['neck_pitch', 'neck_yaw', 'neck_roll'],
  },
  {
    id: 'l_splenius',
    label: 'L Splenius',
    side: 'L',
    group: 'NECK',
    maxForceN: 380,
    optimalLengthM: 0.12,
    slackLengthM: 0.05,
    maxVelocityMps: 0.9,
    bellySegmentIndex: 0,
    waypoints: [
      { linkName: 'chest_link', localOffset: [0.055, 0.4, -0.078] },
      { linkName: 'head_link', localOffset: [0.06, 0.05, -0.045] },
    ],
    spannedJointIds: ['neck_pitch', 'neck_yaw', 'neck_roll'],
  },
  {
    id: 'r_splenius',
    label: 'R Splenius',
    side: 'R',
    group: 'NECK',
    maxForceN: 380,
    optimalLengthM: 0.12,
    slackLengthM: 0.05,
    maxVelocityMps: 0.9,
    bellySegmentIndex: 0,
    waypoints: [
      { linkName: 'chest_link', localOffset: [-0.055, 0.4, -0.078] },
      { linkName: 'head_link', localOffset: [-0.06, 0.05, -0.045] },
    ],
    spannedJointIds: ['neck_pitch', 'neck_yaw', 'neck_roll'],
  },
  // Torso (4)
  {
    id: 'l_rectus_abd',
    label: 'L Rectus Abd',
    side: 'L',
    group: 'TORSO',
    maxForceN: 1200,
    optimalLengthM: 0.24,
    slackLengthM: 0.12,
    maxVelocityMps: 1.4,
    bellySegmentIndex: 0,
    waypoints: [
      { linkName: 'pelvis_link', localOffset: [0.11, 0.02, 0.08] },
      { linkName: 'chest_link', localOffset: [0.035, 0.24, 0.11] },
    ],
    spannedJointIds: ['spine_pitch', 'spine_roll', 'spine_yaw'],
  },
  {
    id: 'r_rectus_abd',
    label: 'R Rectus Abd',
    side: 'R',
    group: 'TORSO',
    maxForceN: 1200,
    optimalLengthM: 0.24,
    slackLengthM: 0.12,
    maxVelocityMps: 1.4,
    bellySegmentIndex: 0,
    waypoints: [
      { linkName: 'pelvis_link', localOffset: [-0.11, 0.02, 0.08] },
      { linkName: 'chest_link', localOffset: [-0.035, 0.24, 0.11] },
    ],
    spannedJointIds: ['spine_pitch', 'spine_roll', 'spine_yaw'],
  },
  {
    id: 'l_erector',
    label: 'L Erector Sp',
    side: 'L',
    group: 'TORSO',
    maxForceN: 1350,
    optimalLengthM: 0.24,
    slackLengthM: 0.12,
    maxVelocityMps: 1.4,
    bellySegmentIndex: 0,
    waypoints: [
      { linkName: 'pelvis_link', localOffset: [0.085, 0.02, -0.09] },
      { linkName: 'chest_link', localOffset: [0.095, 0.26, -0.1] },
    ],
    spannedJointIds: ['spine_pitch', 'spine_roll', 'spine_yaw'],
  },
  {
    id: 'r_erector',
    label: 'R Erector Sp',
    side: 'R',
    group: 'TORSO',
    maxForceN: 1350,
    optimalLengthM: 0.24,
    slackLengthM: 0.12,
    maxVelocityMps: 1.4,
    bellySegmentIndex: 0,
    waypoints: [
      { linkName: 'pelvis_link', localOffset: [-0.085, 0.02, -0.09] },
      { linkName: 'chest_link', localOffset: [-0.095, 0.26, -0.1] },
    ],
    spannedJointIds: ['spine_pitch', 'spine_roll', 'spine_yaw'],
  },
  ...makeArmMuscles('l'),
  ...makeArmMuscles('r'),
];

const _segU = new THREE.Vector3();
const _rVec = new THREE.Vector3();
const _cross = new THREE.Vector3();

/**
 * Zero-GC Tendon Router computing world-space waypoints, total polyline lengths,
 * shortening velocities, and the exact geometric Moment Arm Jacobian `J_m`
 * (`O(1)` per spanning segment — ZERO finite-difference FK perturbations).
 */
export class TendonRouter {
  public readonly worldWaypoints: THREE.Vector3[][];
  public readonly lengths = new Float32Array(UPPER_BODY_MUSCLES.length);
  public readonly prevLengths = new Float32Array(UPPER_BODY_MUSCLES.length);
  public readonly velocities = new Float32Array(UPPER_BODY_MUSCLES.length);
  public readonly optimalLengths = new Float32Array(UPPER_BODY_MUSCLES.length);
  public readonly slackLengths = new Float32Array(UPPER_BODY_MUSCLES.length);

  /** Flat Moment Arm Jacobian: row `m * numJoints + j` = r_{m,j} (meters) */
  public readonly jacobian = new Float32Array(
    UPPER_BODY_MUSCLES.length * CORE_TENDON_JOINT_IDS.length
  );

  private initializedLengths = false;

  constructor() {
    this.worldWaypoints = UPPER_BODY_MUSCLES.map((m) =>
      m.waypoints.map(() => new THREE.Vector3())
    );
    for (let i = 0; i < UPPER_BODY_MUSCLES.length; i++) {
      this.optimalLengths[i] = UPPER_BODY_MUSCLES[i].optimalLengthM;
      this.slackLengths[i] = UPPER_BODY_MUSCLES[i].slackLengthM;
    }
  }

  public initializeRestingLengths(kinematics: RobotKinematicsTree): void {
    this.update(kinematics, 1 / 240);
    for (let m = 0; m < UPPER_BODY_MUSCLES.length; m++) {
      const restL = Math.max(0.05, this.lengths[m]);
      const opt = restL * 0.58;
      const slack = restL * 0.42;
      this.optimalLengths[m] = opt;
      this.slackLengths[m] = slack;
      this.prevLengths[m] = restL;
      this.velocities[m] = 0;
    }
    this.initializedLengths = true;
  }

  public update(kinematics: RobotKinematicsTree, dtSec: number): void {
    const numM = UPPER_BODY_MUSCLES.length;
    const numJ = CORE_TENDON_JOINT_IDS.length;
    const mats = kinematics.linkWorldMatrices;
    this.jacobian.fill(0);

    for (let m = 0; m < numM; m++) {
      const spec = UPPER_BODY_MUSCLES[m];
      const wps = this.worldWaypoints[m];
      let totalL = 0;

      for (let w = 0; w < spec.waypoints.length; w++) {
        const wp = spec.waypoints[w];
        const lm = mats[wp.linkName];
        if (lm) {
          wps[w]
            .set(wp.localOffset[0], wp.localOffset[1], wp.localOffset[2])
            .applyMatrix4(lm);
        }
        if (w > 0) {
          totalL += wps[w].distanceTo(wps[w - 1]);
        }
      }

      if (!this.initializedLengths) {
        this.prevLengths[m] = totalL;
        this.velocities[m] = 0;
      } else {
        const vel = (totalL - this.prevLengths[m]) / Math.max(1e-4, dtSec);
        this.velocities[m] = this.velocities[m] * 0.6 + vel * 0.4;
        this.prevLengths[m] = totalL;
      }
      this.lengths[m] = totalL;

      // O(1) geometric moment arm: r_{m,j} = dot(cross(p_prox - p_j, u), a_j)
      for (let s = 0; s < spec.spannedJointIds.length; s++) {
        const jId = spec.spannedJointIds[s];
        const jCoreIdx = CORE_TENDON_JOINT_INDEX.get(jId);
        const jFullIdx = JOINT_INDEX_BY_ID.get(jId);
        if (jCoreIdx === undefined || jFullIdx === undefined) continue;

        const jPos = kinematics.jointWorldPos[jFullIdx];
        const jAxis = kinematics.jointWorldAxis[jFullIdx];

        let maxAbsR = 0;
        let bestR = 0;
        for (let seg = 0; seg < spec.waypoints.length - 1; seg++) {
          const pProx = wps[seg];
          const pDist = wps[seg + 1];
          _segU.subVectors(pDist, pProx);
          const len = _segU.length();
          if (len < 1e-5) continue;
          _segU.divideScalar(len);

          _rVec.subVectors(pProx, jPos);
          _cross.crossVectors(_rVec, _segU);
          const r = _cross.dot(jAxis);
          if (Math.abs(r) > maxAbsR) {
            maxAbsR = Math.abs(r);
            bestR = r;
          }
        }
        // Guarantee subtle minimum lever arm magnitude so singular alignments stay controllable
        if (Math.abs(bestR) > 0.002) {
          this.jacobian[m * numJ + jCoreIdx] = Math.max(-0.09, Math.min(0.09, bestR));
        }
      }
    }

    if (!this.initializedLengths) {
      this.initializedLengths = true;
    }
  }
}

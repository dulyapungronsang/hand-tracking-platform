import { JOINT_INDEX_BY_ID } from '../types/robot';
import type { FingerId, FingerTendonState, TaxelSide } from '../types/tactile';

interface FingerTendonChannel {
  id: string;
  side: TaxelSide;
  finger: FingerId;
  role: 'FLEXOR' | 'EXTENSOR';
  maxForceN: number;
  baseLengthM: number;
  momentArmM: number;
  jointIndices: number[];
  jointWeights: number[];
}

const FINGER_LIST: ReadonlyArray<{
  finger: FingerId;
  key: string;
  maxF: number;
  rM: number;
  baseL: number;
  joints: string[];
  weights: number[];
}> = [
  {
    finger: 'THUMB',
    key: 'thumb',
    maxF: 95,
    rM: 0.011,
    baseL: 0.24,
    joints: ['thumb_mcp_flex', 'thumb_ip_flex'],
    weights: [1.0, 0.85],
  },
  {
    finger: 'INDEX',
    key: 'index',
    maxF: 85,
    rM: 0.010,
    baseL: 0.26,
    joints: ['index_mcp_flex', 'index_pip_flex'],
    weights: [1.0, 0.85],
  },
  {
    finger: 'MIDDLE',
    key: 'middle',
    maxF: 90,
    rM: 0.010,
    baseL: 0.27,
    joints: ['middle_mcp_flex', 'middle_pip_flex'],
    weights: [1.0, 0.85],
  },
  {
    finger: 'RING',
    key: 'ring',
    maxF: 75,
    rM: 0.0095,
    baseL: 0.26,
    joints: ['ring_mcp_flex', 'ring_pip_flex'],
    weights: [1.0, 0.85],
  },
  {
    finger: 'PINKY',
    key: 'pinky',
    maxF: 60,
    rM: 0.0085,
    baseL: 0.25,
    joints: ['pinky_mcp_flex', 'pinky_pip_flex'],
    weights: [1.0, 0.85],
  },
];

const MIN_PRETENSION_RATIO = 0.025;

/**
 * 20 Forearm-to-Finger Antagonistic Tendon Channels (10 per hand: 5 Flexors + 5 Extensors).
 * Realizes desired finger flexion torques plus contact reaction torques with non-negative
 * cable tensions (`T >= T_min`), zero per-frame allocations.
 */
export class FingerTendonActuator {
  public readonly channels: FingerTendonChannel[] = [];
  public readonly tensions: Float32Array;
  public readonly lengths: Float32Array;
  public readonly loadRatios: Float32Array;
  public readonly statesRecord: Record<string, FingerTendonState> = {};

  constructor() {
    for (const side of ['l', 'r'] as const) {
      const sideUpper: TaxelSide = side === 'l' ? 'L' : 'R';
      for (const f of FINGER_LIST) {
        const jIndices = f.joints
          .map((jName) => JOINT_INDEX_BY_ID.get(`${side}_${jName}`) ?? -1)
          .filter((idx) => idx >= 0);
        for (const role of ['FLEXOR', 'EXTENSOR'] as const) {
          const id = `${side}_${f.key}_${role === 'FLEXOR' ? 'flex' : 'ext'}`;
          this.channels.push({
            id,
            side: sideUpper,
            finger: f.finger,
            role,
            maxForceN: role === 'FLEXOR' ? f.maxF : f.maxF * 0.65,
            baseLengthM: f.baseL,
            momentArmM: role === 'FLEXOR' ? f.rM : -f.rM * 0.9,
            jointIndices: jIndices,
            jointWeights: f.weights.slice(0, jIndices.length),
          });
        }
      }
    }

    const n = this.channels.length;
    this.tensions = new Float32Array(n);
    this.lengths = new Float32Array(n);
    this.loadRatios = new Float32Array(n);

    for (let i = 0; i < n; i++) {
      const ch = this.channels[i];
      this.tensions[i] = ch.maxForceN * MIN_PRETENSION_RATIO;
      this.lengths[i] = ch.baseLengthM;
      this.loadRatios[i] = MIN_PRETENSION_RATIO;
      this.statesRecord[ch.id] = {
        id: ch.id,
        side: ch.side,
        finger: ch.finger,
        role: ch.role,
        lengthM: ch.baseLengthM,
        tensionN: this.tensions[i],
        maxForceN: ch.maxForceN,
        loadRatio: MIN_PRETENSION_RATIO,
      };
    }
  }

  /**
   * Solves non-negative flexor/extensor cable tensions and writes realized joint
   * torques back into `outTorqueCmd` (while adding external contact reaction torque).
   */
  public solveAndApply(
    q: Float32Array,
    desiredTorqueCmd: Float32Array,
    contactReactTorque: Float32Array,
    slipBoostFactor: { L: number; R: number },
    applyToJoints: boolean,
    coContractionFloorRatio = MIN_PRETENSION_RATIO
  ): void {
    const n = this.channels.length;

    for (let i = 0; i < n; i += 2) {
      const flex = this.channels[i];
      const ext = this.channels[i + 1];

      // Aggregate cable excursion & required net torque across finger chain
      let excursion = 0;
      let netTauNeeded = 0;
      for (let k = 0; k < flex.jointIndices.length; k++) {
        const jIdx = flex.jointIndices[k];
        const w = flex.jointWeights[k];
        excursion += q[jIdx] * w * Math.abs(flex.momentArmM);
        netTauNeeded += (desiredTorqueCmd[jIdx] - contactReactTorque[jIdx]) * w;
      }

      const boost = flex.side === 'L' ? slipBoostFactor.L : slipBoostFactor.R;
      const effFloor = Math.max(MIN_PRETENSION_RATIO, coContractionFloorRatio);
      const fMinFlex = flex.maxForceN * effFloor;
      const fMinExt = ext.maxForceN * effFloor;

      let tFlex = fMinFlex;
      let tExt = fMinExt;

      if (netTauNeeded >= 0) {
        tFlex = Math.min(
          flex.maxForceN,
          Math.max(fMinFlex, (netTauNeeded / flex.momentArmM) * boost + fMinFlex)
        );
      } else {
        tExt = Math.min(
          ext.maxForceN,
          Math.max(fMinExt, netTauNeeded / ext.momentArmM + fMinExt)
        );
      }

      this.tensions[i] = tFlex;
      this.tensions[i + 1] = tExt;
      this.lengths[i] = Math.max(0.08, flex.baseLengthM - excursion);
      this.lengths[i + 1] = Math.max(0.08, ext.baseLengthM + excursion);

      this.loadRatios[i] = tFlex / flex.maxForceN;
      this.loadRatios[i + 1] = tExt / ext.maxForceN;

      const sF = this.statesRecord[flex.id];
      sF.lengthM = this.lengths[i];
      sF.tensionN = tFlex;
      sF.loadRatio = this.loadRatios[i];

      const sE = this.statesRecord[ext.id];
      sE.lengthM = this.lengths[i + 1];
      sE.tensionN = tExt;
      sE.loadRatio = this.loadRatios[i + 1];

      if (applyToJoints) {
        const realizedNet =
          tFlex * flex.momentArmM + tExt * ext.momentArmM;
        for (let k = 0; k < flex.jointIndices.length; k++) {
          const jIdx = flex.jointIndices[k];
          const w = flex.jointWeights[k];
          desiredTorqueCmd[jIdx] = realizedNet * w * 0.55;
        }
      }
    }
  }
}

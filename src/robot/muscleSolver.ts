import type {
  MuscleControlSettings,
  MusculoskeletalSnapshot,
  MusculoskeletalTelemetry,
  MuscleState,
} from '../types/muscles';
import {
  CORE_TENDON_JOINT_IDS,
  UPPER_BODY_MUSCLES,
  type TendonRouter,
} from './tendonRouting';

const SOLVER_SWEEPS = 10;
const TAU_ACT_SEC = 0.015;
const TAU_DEACT_SEC = 0.045;
const REG_LAMBDA = 0.002;
const PASSIVE_K_PE = 0.45;
const MIN_PRETENSION_RATIO = 0.015;

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

/**
 * Hill-Type Muscle Model + Fast Warm-Started Projected Coordinate-Descent
 * Non-Negative Tension Solver (`J_m^T * T = tau_desired`, `T >= 0`).
 */
export class MuscleTensionSolver {
  public readonly activations = new Float32Array(UPPER_BODY_MUSCLES.length);
  public readonly tensions = new Float32Array(UPPER_BODY_MUSCLES.length);
  public readonly targetTensions = new Float32Array(UPPER_BODY_MUSCLES.length);
  public readonly availForces = new Float32Array(UPPER_BODY_MUSCLES.length);
  public readonly passiveForces = new Float32Array(UPPER_BODY_MUSCLES.length);
  public readonly lNorms = new Float32Array(UPPER_BODY_MUSCLES.length);
  public readonly loadRatios = new Float32Array(UPPER_BODY_MUSCLES.length);
  public readonly residualTorques = new Float32Array(CORE_TENDON_JOINT_IDS.length);
  public readonly realizedTorques = new Float32Array(CORE_TENDON_JOINT_IDS.length);

  private readonly stateRecord: Record<string, MuscleState> = {};
  private lastTelemetry: MusculoskeletalTelemetry = {
    driveMode: 'TENDON_MUSCLE',
    totalTensionN: 0,
    peakMuscleId: '—',
    peakLoadRatio: 0,
    torqueResidualRmsNm: 0,
    topMuscles: [],
  };

  constructor() {
    for (let m = 0; m < UPPER_BODY_MUSCLES.length; m++) {
      const spec = UPPER_BODY_MUSCLES[m];
      this.activations[m] = MIN_PRETENSION_RATIO;
      this.tensions[m] = spec.maxForceN * MIN_PRETENSION_RATIO;
      this.stateRecord[spec.id] = {
        id: spec.id,
        lengthM: spec.optimalLengthM + spec.slackLengthM,
        velocityMps: 0,
        activation: MIN_PRETENSION_RATIO,
        tensionN: this.tensions[m],
        maxAvailableForceN: spec.maxForceN,
        passiveForceN: 0,
        loadRatio: MIN_PRETENSION_RATIO,
        residualLimited: false,
      };
    }
  }

  public solve(
    router: TendonRouter,
    desiredTorques: Float32Array,
    dtSec: number,
    settings: MuscleControlSettings,
    coContractionFloorRatio = MIN_PRETENSION_RATIO,
    capacityFactors?: Float32Array,
    tremorOffsets?: Float32Array
  ): Float32Array {
    const numM = UPPER_BODY_MUSCLES.length;
    const numJ = CORE_TENDON_JOINT_IDS.length;
    const J = router.jacobian;

    // 1. Evaluate Hill-Type Active & Passive force ceilings
    for (let m = 0; m < numM; m++) {
      const spec = UPPER_BODY_MUSCLES[m];
      const lOpt = Math.max(0.03, router.optimalLengths[m]);
      const slack = router.slackLengths[m];
      const lNorm = clamp((router.lengths[m] - slack) / lOpt, 0.35, 1.85);
      this.lNorms[m] = lNorm;

      const fL = Math.max(0.25, Math.exp(-((lNorm - 1.0) * (lNorm - 1.0)) / 0.45));

      let fV = 1.0;
      if (settings.forceVelocityEnabled) {
        const vNorm = clamp(router.velocities[m] / spec.maxVelocityMps, -1, 1);
        fV =
          vNorm < 0
            ? clamp(1 + 0.85 * vNorm, 0.15, 1.0)
            : clamp(1 + 0.3 * vNorm, 1.0, 1.3);
      }

      const stretch = Math.max(0, lNorm - 1.05);
      const fPassive = PASSIVE_K_PE * spec.maxForceN * stretch * stretch;
      const capFactor = capacityFactors ? capacityFactors[m] : 1.0;
      const fAvail = Math.max(
        5,
        spec.maxForceN * settings.strengthScale * capFactor * fL * fV
      );
      this.passiveForces[m] = fPassive;
      this.availForces[m] = fAvail;
    }

    // 2. Initialize residual r = tau_desired - J^T * (targetTensions + fPassive)
    for (let j = 0; j < numJ; j++) {
      let sum = 0;
      for (let m = 0; m < numM; m++) {
        sum += J[m * numJ + j] * (this.targetTensions[m] + this.passiveForces[m]);
      }
      this.residualTorques[j] = desiredTorques[j] - sum;
    }

    // 3. 10-sweep warm-started Projected Coordinate Descent (T_i >= T_min)
    for (let sweep = 0; sweep < SOLVER_SWEEPS; sweep++) {
      for (let m = 0; m < numM; m++) {
        const spec = UPPER_BODY_MUSCLES[m];
        const fMin = Math.min(
          this.availForces[m] * 0.9,
          this.availForces[m] * coContractionFloorRatio
        );
        const fMax = Math.max(fMin, this.availForces[m]);
        const rowOff = m * numJ;

        let num = 0;
        let denom = REG_LAMBDA / (spec.maxForceN * spec.maxForceN);
        for (let j = 0; j < numJ; j++) {
          const jmj = J[rowOff + j];
          if (jmj === 0) continue;
          num += jmj * this.residualTorques[j];
          denom += jmj * jmj;
        }
        if (denom < 1e-8) continue;

        const oldT = this.targetTensions[m];
        const rawNewT =
          oldT +
          (num - (REG_LAMBDA / (spec.maxForceN * spec.maxForceN)) * oldT) /
            denom;
        const newT = clamp(rawNewT, fMin, fMax);
        const deltaT = newT - oldT;
        if (Math.abs(deltaT) < 1e-5) continue;

        this.targetTensions[m] = newT;
        for (let j = 0; j < numJ; j++) {
          const jmj = J[rowOff + j];
          if (jmj !== 0) {
            this.residualTorques[j] -= jmj * deltaT;
          }
        }
      }
    }

    // 4. First-order asymmetric biological activation dynamics & realized torques
    this.realizedTorques.fill(0);
    let totalTension = 0;
    let peakRatio = 0;
    let peakId = '—';

    for (let m = 0; m < numM; m++) {
      const spec = UPPER_BODY_MUSCLES[m];
      const fAvail = this.availForces[m];
      const tremor = tremorOffsets ? tremorOffsets[m] : 0;
      const targetAct = clamp(this.targetTensions[m] / fAvail + tremor, 0, 1);
      const prevAct = this.activations[m];
      const tau = targetAct >= prevAct ? TAU_ACT_SEC : TAU_DEACT_SEC;
      const alpha = 1 - Math.exp(-Math.max(1e-4, dtSec) / tau);
      const nextAct = prevAct + (targetAct - prevAct) * alpha;
      this.activations[m] = nextAct;

      const tActual = nextAct * fAvail + this.passiveForces[m];
      this.tensions[m] = tActual;
      totalTension += tActual;

      const ratio = clamp(tActual / Math.max(1, spec.maxForceN), 0, 1.5);
      this.loadRatios[m] = ratio;
      if (ratio > peakRatio) {
        peakRatio = ratio;
        peakId = spec.id;
      }

      const rowOff = m * numJ;
      for (let j = 0; j < numJ; j++) {
        const jmj = J[rowOff + j];
        if (jmj !== 0) {
          this.realizedTorques[j] += jmj * tActual;
        }
      }

      const rec = this.stateRecord[spec.id];
      rec.lengthM = router.lengths[m];
      rec.velocityMps = router.velocities[m];
      rec.activation = nextAct;
      rec.tensionN = tActual;
      rec.maxAvailableForceN = fAvail;
      rec.passiveForceN = this.passiveForces[m];
      rec.loadRatio = ratio;
      rec.residualLimited = targetAct >= 0.99;
    }

    let resSq = 0;
    for (let j = 0; j < numJ; j++) {
      const d = this.realizedTorques[j] - desiredTorques[j];
      resSq += d * d;
    }

    const topMuscles = UPPER_BODY_MUSCLES.map((spec, idx) => ({
      id: spec.id,
      label: spec.label,
      loadRatio: this.loadRatios[idx],
      tensionN: this.tensions[idx],
    }))
      .sort((a, b) => b.loadRatio - a.loadRatio)
      .slice(0, 6);

    this.lastTelemetry = {
      driveMode: settings.driveMode,
      totalTensionN: Number(totalTension.toFixed(0)),
      peakMuscleId: peakId,
      peakLoadRatio: Number(peakRatio.toFixed(2)),
      torqueResidualRmsNm: Number(Math.sqrt(resSq / numJ).toFixed(2)),
      topMuscles,
    };

    return this.realizedTorques;
  }

  public getTelemetry(): MusculoskeletalTelemetry {
    return this.lastTelemetry;
  }

  public getSnapshot(
    nowMs: number,
    driveMode: MuscleControlSettings['driveMode']
  ): MusculoskeletalSnapshot {
    return {
      timestamp: nowMs,
      driveMode,
      muscles: this.stateRecord,
      totalTensionN: this.lastTelemetry.totalTensionN,
      peakMuscleId: this.lastTelemetry.peakMuscleId,
      peakLoadRatio: this.lastTelemetry.peakLoadRatio,
      torqueResidualRmsNm: this.lastTelemetry.torqueResidualRmsNm,
    };
  }
}

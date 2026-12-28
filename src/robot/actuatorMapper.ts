import { UPPER_BODY_JOINTS } from '../types/robot';
import type {
  ActuatorCommandPacket,
  HardwareFeedbackPacket,
  SpeedScalePreset,
  TendonChannelMapping,
} from '../types/hardware';
import type { FingerTendonActuator } from './fingerTendons';
import type { MuscleTensionSolver } from './muscleSolver';
import { TendonRouter, UPPER_BODY_MUSCLES } from './tendonRouting';

const RAD2DEG = 180 / Math.PI;
const DEFAULT_SPOOL_RADIUS_MM = 12;
const DEFAULT_GEAR_RATIO = 1.0;
const BASE_MAX_SPOOL_DEG_PER_SEC = 420;
const BASE_MAX_JOINT_RAD_PER_SEC = 4.5;
export const SOFT_START_DURATION_SEC = 1.5;

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

/**
 * Maps Phase 17 core muscles (32) + Phase 18 finger tendons (20) into ordered
 * spool actuator channels with soft-start ramp interpolation, slew-rate clamping,
 * tension limits, and Sim-vs-Real encoder/load-cell RMS comparison.
 */
export class ActuatorMapper {
  public readonly channels: TendonChannelMapping[] = [];
  public readonly coreCount = UPPER_BODY_MUSCLES.length;
  public readonly fingerCount: number;
  public readonly totalChannels: number;
  public readonly jointCount = UPPER_BODY_JOINTS.length;

  private readonly prevSpoolDeg: Float32Array;
  private readonly prevJointRad: Float32Array;
  private readonly startSpoolDeg: Float32Array;
  private readonly startJointRad: Float32Array;
  private readonly desiredSpoolDeg: Float32Array;
  private readonly outSpoolDeg: number[];
  private readonly outTensionLimitN: number[];
  private readonly outJointRad: number[];
  private zeroLengthsCalibrated = false;
  private softStartElapsedSec = 0;

  constructor(fingerTendons: FingerTendonActuator) {
    this.fingerCount = fingerTendons.channels.length;
    this.totalChannels = this.coreCount + this.fingerCount;

    let chIdx = 0;
    for (let i = 0; i < this.coreCount; i++) {
      const m = UPPER_BODY_MUSCLES[i];
      this.channels.push({
        channelIndex: chIdx++,
        muscleId: m.id,
        spoolRadiusMm: DEFAULT_SPOOL_RADIUS_MM,
        gearRatio: DEFAULT_GEAR_RATIO,
        zeroLengthM: m.optimalLengthM,
        maxTensionN: m.maxForceN,
        invertDir: false,
      });
    }
    for (let i = 0; i < this.fingerCount; i++) {
      const f = fingerTendons.channels[i];
      this.channels.push({
        channelIndex: chIdx++,
        muscleId: f.id,
        spoolRadiusMm: 8.5,
        gearRatio: DEFAULT_GEAR_RATIO,
        zeroLengthM: f.baseLengthM,
        maxTensionN: f.maxForceN,
        invertDir: false,
      });
    }

    this.prevSpoolDeg = new Float32Array(this.totalChannels);
    this.prevJointRad = new Float32Array(this.jointCount);
    this.startSpoolDeg = new Float32Array(this.totalChannels);
    this.startJointRad = new Float32Array(this.jointCount);
    this.desiredSpoolDeg = new Float32Array(this.totalChannels);
    this.outSpoolDeg = new Array<number>(this.totalChannels).fill(0);
    this.outTensionLimitN = new Array<number>(this.totalChannels).fill(0);
    this.outJointRad = new Array<number>(this.jointCount).fill(0);
  }

  public calibrateZeroLengths(
    tendonRouter: TendonRouter,
    fingerTendons: FingerTendonActuator
  ): void {
    for (let i = 0; i < this.coreCount; i++) {
      this.channels[i].zeroLengthM = tendonRouter.lengths[i];
    }
    for (let i = 0; i < this.fingerCount; i++) {
      this.channels[this.coreCount + i].zeroLengthM = fingerTendons.lengths[i];
    }
    this.zeroLengthsCalibrated = true;
  }

  public beginSoftStart(
    currentFeedback: HardwareFeedbackPacket | null,
    currentQ: Float32Array
  ): void {
    this.softStartElapsedSec = 0;
    this.startSpoolDeg.set(this.prevSpoolDeg);
    for (let i = 0; i < this.jointCount; i++) {
      const enc = currentFeedback?.encoderRad[i];
      const val = enc !== undefined && Number.isFinite(enc) ? enc : currentQ[i];
      this.startJointRad[i] = val;
      this.prevJointRad[i] = val;
    }
  }

  public updateChannelParams(
    channelIndex: number,
    patch: Partial<Pick<TendonChannelMapping, 'spoolRadiusMm' | 'gearRatio' | 'invertDir'>>
  ): void {
    const ch = this.channels[channelIndex];
    if (!ch) return;
    if (patch.spoolRadiusMm !== undefined) {
      ch.spoolRadiusMm = clamp(patch.spoolRadiusMm, 3, 40);
    }
    if (patch.gearRatio !== undefined) {
      ch.gearRatio = clamp(patch.gearRatio, 0.2, 20);
    }
    if (patch.invertDir !== undefined) {
      ch.invertDir = patch.invertDir;
    }
  }

  /**
   * Builds a rate-limited, tension-clamped ActuatorCommandPacket ready for TX.
   * Returns `softStartComplete = true` once the 1.5s ramp reaches 1.0.
   */
  public buildCommandPacket(
    seq: number,
    nowMs: number,
    dtSec: number,
    tendonRouter: TendonRouter,
    muscleSolver: MuscleTensionSolver,
    fingerTendons: FingerTendonActuator,
    simQ: Float32Array,
    armed: boolean,
    softStartActive: boolean,
    estop: boolean,
    maxSpeedScale: SpeedScalePreset,
    maxTensionLimitN: number
  ): { packet: ActuatorCommandPacket; softStartComplete: boolean } {
    if (!this.zeroLengthsCalibrated) {
      this.calibrateZeroLengths(tendonRouter, fingerTendons);
    }

    let ramp = 1.0;
    let softStartComplete = true;
    if (softStartActive) {
      this.softStartElapsedSec += Math.max(0.001, dtSec);
      ramp = clamp(this.softStartElapsedSec / SOFT_START_DURATION_SEC, 0, 1);
      // Smoothstep easing so motors accelerate gently off zero
      ramp = ramp * ramp * (3 - 2 * ramp);
      softStartComplete = this.softStartElapsedSec >= SOFT_START_DURATION_SEC;
    }

    const maxSpoolStep =
      BASE_MAX_SPOOL_DEG_PER_SEC * maxSpeedScale * Math.max(0.001, dtSec);
    const maxJointStep =
      BASE_MAX_JOINT_RAD_PER_SEC * maxSpeedScale * Math.max(0.001, dtSec);

    for (let i = 0; i < this.totalChannels; i++) {
      const ch = this.channels[i];
      const lenM =
        i < this.coreCount
          ? tendonRouter.lengths[i]
          : fingerTendons.lengths[i - this.coreCount];
      const deltaL = lenM - ch.zeroLengthM;
      const radiusM = Math.max(0.003, ch.spoolRadiusMm * 0.001);
      const dir = ch.invertDir ? -1 : 1;
      const rawDeg = (deltaL / radiusM) * RAD2DEG * ch.gearRatio * dir;
      this.desiredSpoolDeg[i] = rawDeg;

      if (!armed || estop) {
        this.outSpoolDeg[i] = this.prevSpoolDeg[i];
        this.outTensionLimitN[i] = 0;
        continue;
      }

      const blendedTarget = softStartActive
        ? this.startSpoolDeg[i] + (rawDeg - this.startSpoolDeg[i]) * ramp
        : rawDeg;
      const step = clamp(
        blendedTarget - this.prevSpoolDeg[i],
        -maxSpoolStep,
        maxSpoolStep
      );
      const nextDeg = this.prevSpoolDeg[i] + step;
      this.prevSpoolDeg[i] = nextDeg;
      this.outSpoolDeg[i] = Number(nextDeg.toFixed(2));

      const rawTension =
        i < this.coreCount
          ? muscleSolver.tensions[i]
          : fingerTendons.tensions[i - this.coreCount];
      const clampedT = clamp(
        Math.min(rawTension, ch.maxTensionN),
        0,
        maxTensionLimitN
      );
      this.outTensionLimitN[i] = Number((clampedT * ramp).toFixed(2));
    }

    for (let i = 0; i < this.jointCount; i++) {
      const spec = UPPER_BODY_JOINTS[i];
      if (!armed || estop) {
        this.outJointRad[i] = this.prevJointRad[i];
        continue;
      }
      const target = clamp(simQ[i], spec.minRad, spec.maxRad);
      const blended = softStartActive
        ? this.startJointRad[i] + (target - this.startJointRad[i]) * ramp
        : target;
      const step = clamp(
        blended - this.prevJointRad[i],
        -maxJointStep,
        maxJointStep
      );
      const nextQ = clamp(this.prevJointRad[i] + step, spec.minRad, spec.maxRad);
      this.prevJointRad[i] = nextQ;
      this.outJointRad[i] = Number(nextQ.toFixed(4));
    }

    return {
      packet: {
        seq,
        timestampMs: nowMs,
        armed: armed && !estop,
        estop,
        spoolTargetDeg: this.outSpoolDeg,
        tensionLimitN: this.outTensionLimitN,
        jointTargetRad: this.outJointRad,
      },
      softStartComplete,
    };
  }

  /**
   * Computes live Sim-vs-Real RMS encoder angle error (deg) and tendon tension error (N).
   */
  public computeTrackingErrors(
    simQ: Float32Array,
    muscleSolver: MuscleTensionSolver,
    fingerTendons: FingerTendonActuator,
    fb: HardwareFeedbackPacket | null
  ): { rmsDeg: number; tensionRmsN: number } {
    if (!fb) return { rmsDeg: 0, tensionRmsN: 0 };

    let errSqDeg = 0;
    const jCount = Math.min(this.jointCount, fb.encoderRad.length);
    for (let i = 0; i < jCount; i++) {
      const diffDeg = (simQ[i] - fb.encoderRad[i]) * RAD2DEG;
      errSqDeg += diffDeg * diffDeg;
    }
    const rmsDeg = jCount > 0 ? Math.sqrt(errSqDeg / jCount) : 0;

    let errSqT = 0;
    const tCount = Math.min(this.totalChannels, fb.loadCellN.length);
    for (let i = 0; i < tCount; i++) {
      const simT =
        i < this.coreCount
          ? muscleSolver.tensions[i]
          : fingerTendons.tensions[i - this.coreCount];
      const diffT = simT - fb.loadCellN[i];
      errSqT += diffT * diffT;
    }
    const tensionRmsN = tCount > 0 ? Math.sqrt(errSqT / tCount) : 0;

    return {
      rmsDeg: Number(rmsDeg.toFixed(2)),
      tensionRmsN: Number(tensionRmsN.toFixed(2)),
    };
  }
}

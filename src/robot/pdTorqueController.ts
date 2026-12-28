import {
  JOINT_INDEX_BY_ID,
  UPPER_BODY_JOINTS,
  type RobotControlSettings,
  type RobotJointState,
  type RobotTwinSnapshot,
  type RobotTwinTelemetry,
} from '../types/robot';
import type { FusedHandFrame } from '../vision/multiCameraFusion';
import type {
  MuscleControlSettings,
  MusculoskeletalSnapshot,
  MusculoskeletalTelemetry,
} from '../types/muscles';
import { MuscleTensionSolver } from './muscleSolver';
import type {
  NeuromotorSettings,
  NeuromotorSnapshot,
  NeuromotorTelemetry,
} from '../types/neuromotor';
import type {
  HardwareBridgeSettings,
  HardwareBridgeSnapshot,
} from '../types/hardware';
import { ActuatorMapper } from './actuatorMapper';
import { HardwareBridge } from './hardwareBridge';
import { CoContractionController } from './coContraction';
import { GazeNeckCouplingController } from './gazeNeckCoupling';
import { MuscleFatigueModel } from './muscleFatigue';
import { ReflexController } from './reflexController';
import {
  CORE_TENDON_JOINT_IDS,
  CORE_TENDON_JOINT_INDEX,
  TendonRouter,
  UPPER_BODY_MUSCLES,
} from './tendonRouting';
import type {
  TactileControlSettings,
  TactileGraspSnapshot,
  TactileGraspTelemetry,
} from '../types/tactile';
import { FingerTendonActuator } from './fingerTendons';
import { syncRealPropToObject } from './graspObjects';
import { TactileGraspSolver } from './tactileGrasp';
import {
  applyTestWaveTargets,
  extractUpperBodyTargets,
  RobotKinematicsTree,
} from './robotKinematics';

const FIXED_SUBSTEP_DT = 1 / 240;
const SUBSTEPS_PER_TICK = 4;
const GRAVITY_Y = -9.81;

/**
 * 240 Hz Reduced-Coordinate Articulated PD Torque Controller with:
 * - Descendant-mass gravitational torque (`tau_g`)
 * - Torque saturation & joint velocity/position limit clamping
 * - Fast capsule self-collision pushback guard
 * - Zero per-frame heap allocations during physics integration
 */
export class PdTorqueController {
  public readonly kinematics = new RobotKinematicsTree();
  public readonly tendonRouter = new TendonRouter();
  public readonly muscleSolver = new MuscleTensionSolver();
  public readonly fingerTendons = new FingerTendonActuator();
  public readonly tactileGrasp = new TactileGraspSolver();
  public readonly coContraction = new CoContractionController();
  public readonly fatigueModel = new MuscleFatigueModel();
  public readonly reflexController = new ReflexController();
  public readonly gazeNeck = new GazeNeckCouplingController();
  public readonly actuatorMapper: ActuatorMapper;
  public readonly hardwareBridge: HardwareBridge;
  private readonly desiredCoreTorques = new Float32Array(
    CORE_TENDON_JOINT_IDS.length
  );
  private restingLengthsInitialized = false;
  public readonly q = new Float32Array(UPPER_BODY_JOINTS.length);
  public readonly qDot = new Float32Array(UPPER_BODY_JOINTS.length);
  public readonly qTarget = new Float32Array(UPPER_BODY_JOINTS.length);
  public readonly torqueCmd = new Float32Array(UPPER_BODY_JOINTS.length);
  public readonly gravityTorque = new Float32Array(UPPER_BODY_JOINTS.length);
  public readonly limitHit = new Uint8Array(UPPER_BODY_JOINTS.length);
  public readonly saturated = new Uint8Array(UPPER_BODY_JOINTS.length);

  private readonly descendants: number[][] = [];
  private readonly lastSeenRef = { value: -Infinity };
  private readonly tmpLeverX = new Float32Array(3);
  private readonly tmpLeverY = new Float32Array(3);
  private readonly tmpLeverZ = new Float32Array(3);
  private readonly penaltyTorque = new Float32Array(UPPER_BODY_JOINTS.length);

  private readonly jointStatesRecord: Record<string, RobotJointState> = {};
  private lastTelemetry: RobotTwinTelemetry = {
    activeDof: UPPER_BODY_JOINTS.length,
    peakTorqueNm: 0,
    peakJointId: '—',
    rmsTrackingErrorDeg: 0,
    totalPowerWatts: 0,
    selfCollisionActive: false,
    anySaturated: false,
    anyLimitHit: false,
  };

  constructor() {
    // Precompute descendant joint indices for fast gravity torque summation
    const linkOwner = new Map<string, number>();
    for (let i = 0; i < UPPER_BODY_JOINTS.length; i++) {
      linkOwner.set(UPPER_BODY_JOINTS[i].linkName, i);
      this.descendants.push([]);
    }
    for (let i = 0; i < UPPER_BODY_JOINTS.length; i++) {
      let curParent = UPPER_BODY_JOINTS[i].parentId;
      while (curParent && curParent !== 'pelvis_link') {
        const ownerIdx = linkOwner.get(curParent);
        if (ownerIdx === undefined) break;
        this.descendants[ownerIdx].push(i);
        curParent = UPPER_BODY_JOINTS[ownerIdx].parentId;
      }
      this.descendants[i].push(i);
    }

    for (let i = 0; i < UPPER_BODY_JOINTS.length; i++) {
      const s = UPPER_BODY_JOINTS[i];
      this.jointStatesRecord[s.id] = {
        id: s.id,
        q: s.standbyRad,
        qDot: 0,
        qTarget: s.standbyRad,
        torqueCmdNm: 0,
        gravityTorqueNm: 0,
        limitHit: false,
        saturated: false,
      };
    }

    this.actuatorMapper = new ActuatorMapper(this.fingerTendons);
    this.hardwareBridge = new HardwareBridge(this.actuatorMapper);
    this.resetToStandby();
  }

  public resetToStandby(): void {
    for (let i = 0; i < UPPER_BODY_JOINTS.length; i++) {
      const sb = UPPER_BODY_JOINTS[i].standbyRad;
      this.q[i] = sb;
      this.qTarget[i] = sb;
      this.qDot[i] = 0;
      this.torqueCmd[i] = 0;
      this.gravityTorque[i] = 0;
      this.limitHit[i] = 0;
      this.saturated[i] = 0;
    }
    this.kinematics.updateFK(this.q);
  }

  public step(
    frame: FusedHandFrame | null,
    nowMs: number,
    frameDtSec: number,
    settings: RobotControlSettings,
    muscleSettings?: MuscleControlSettings,
    tactileSettings?: TactileControlSettings,
    robotBaseX = 0,
    neuromotorSettings?: NeuromotorSettings,
    hardwareSettings?: HardwareBridgeSettings,
    testWaveEnabled = false
  ): RobotTwinTelemetry {
    if (testWaveEnabled) {
      applyTestWaveTargets(this.qTarget, nowMs);
      this.lastSeenRef.value = nowMs;
    } else {
      extractUpperBodyTargets(frame, this.qTarget, this.lastSeenRef, nowMs);
    }

    if (tactileSettings?.syncRealProp && frame?.trackedObjects3D?.[0]) {
      syncRealPropToObject(
        this.tactileGrasp.objects,
        frame.trackedObjects3D[0],
        robotBaseX
      );
    }

    const clampedDt = Math.min(1 / 30, Math.max(0.001, frameDtSec));
    const subDt = Math.min(FIXED_SUBSTEP_DT, clampedDt / SUBSTEPS_PER_TICK);
    const n = UPPER_BODY_JOINTS.length;
    const useTendons = muscleSettings?.driveMode === 'TENDON_MUSCLE';
    let selfCollisionActive = false;

    if (!this.restingLengthsInitialized) {
      this.kinematics.updateFK(this.q);
      this.tendonRouter.initializeRestingLengths(this.kinematics);
      this.restingLengthsInitialized = true;
    }

    for (let step = 0; step < SUBSTEPS_PER_TICK; step++) {
      this.kinematics.updateFK(this.q);
      this.penaltyTorque.fill(0);

      // Fast capsule self-collision guard: keep forearms/wrists outside chest & head
      if (settings.selfCollisionEnabled) {
        const chestMat = this.kinematics.linkWorldMatrices.chest_link;
        const headMat = this.kinematics.linkWorldMatrices.head_link;
        const chestX = chestMat.elements[12];
        const chestY = chestMat.elements[13] + 0.18;
        const chestZ = chestMat.elements[14];
        const headX = headMat.elements[12];
        const headY = headMat.elements[13] + 0.06;
        const headZ = headMat.elements[14];

        for (const side of ['l', 'r'] as const) {
          const wrMat = this.kinematics.linkWorldMatrices[`${side}_wrist_link`];
          const wx = wrMat.elements[12];
          const wy = wrMat.elements[13];
          const wz = wrMat.elements[14];
          const dChest = Math.hypot(wx - chestX, (wy - chestY) * 0.7, wz - chestZ);
          const dHead = Math.hypot(wx - headX, wy - headY, wz - headZ);

          if (dChest < 0.21 || dHead < 0.17) {
            selfCollisionActive = true;
            const sign = side === 'l' ? 1 : -1;
            const pen = Math.max(0.21 - dChest, 0.17 - dHead);
            const shRoll = JOINT_INDEX_BY_ID.get(`${side}_shoulder_roll`);
            const shPitch = JOINT_INDEX_BY_ID.get(`${side}_shoulder_pitch`);
            if (shRoll !== undefined) {
              this.penaltyTorque[shRoll] += sign * pen * 220;
            }
            if (shPitch !== undefined) {
              this.penaltyTorque[shPitch] += -pen * 90;
            }
          }
        }
      }

      // Phase 19: Neuromotor co-contraction, fatigue/thermal/tremor, gaze & reflex
      if (neuromotorSettings) {
        this.coContraction.update(
          this.tactileGrasp.getTelemetry(),
          this.qDot,
          neuromotorSettings,
          subDt
        );
        this.gazeNeck.step(
          frame,
          this.tactileGrasp.getTelemetry().objects,
          this.qTarget,
          neuromotorSettings.gazeMode,
          subDt
        );
        let lOver = false;
        let rOver = false;
        for (let m = 0; m < UPPER_BODY_MUSCLES.length; m++) {
          if (this.muscleSolver.loadRatios[m] > 0.96) {
            if (UPPER_BODY_MUSCLES[m].side === 'L') lOver = true;
            else if (UPPER_BODY_MUSCLES[m].side === 'R') rOver = true;
          }
        }
        this.reflexController.step(
          this.qTarget,
          this.tactileGrasp.getTelemetry(),
          selfCollisionActive,
          lOver,
          rOver,
          this.fatigueModel.isCriticalThermal('L'),
          this.fatigueModel.isCriticalThermal('R'),
          subDt,
          neuromotorSettings.reflexEnabled
        );
        this.fatigueModel.step(
          this.muscleSolver.activations,
          this.muscleSolver.loadRatios,
          subDt,
          nowMs * 0.001,
          neuromotorSettings.fatigueEnabled,
          neuromotorSettings.fatigueRate
        );
      }

      const kpMult = neuromotorSettings
        ? this.coContraction.effectiveKpScale
        : 1.0;
      const kdMult = neuromotorSettings
        ? this.coContraction.effectiveKdScale
        : 1.0;

      // First pass: compute PD desired torques + gravity torque
      for (let i = 0; i < n; i++) {
        const spec = UPPER_BODY_JOINTS[i];

        let tauG = 0;
        const jPos = this.kinematics.jointWorldPos[i];
        const jAxis = this.kinematics.jointWorldAxis[i];
        const desc = this.descendants[i];
        for (let k = 0; k < desc.length; k++) {
          const dIdx = desc[k];
          const dMass = UPPER_BODY_JOINTS[dIdx].linkMassKg;
          const com = this.kinematics.linkWorldCom[dIdx];
          const rx = com.x - jPos.x;
          const rz = com.z - jPos.z;
          const fy = dMass * GRAVITY_Y;
          const tx = -rz * fy;
          const tz = rx * fy;
          tauG += tx * jAxis.x + tz * jAxis.z;
        }
        this.gravityTorque[i] = tauG;

        const err = this.qTarget[i] - this.q[i];
        const kp = spec.kp * settings.kpScale * kpMult;
        const kd = spec.kd * settings.kdScale * kdMult;
        const tauComp = settings.gravityCompEnabled ? tauG : 0;
        const tauRaw =
          kp * err - kd * this.qDot[i] + tauComp + this.penaltyTorque[i];

        let tauCmd = tauRaw;
        if (tauCmd > spec.maxTorqueNm) {
          tauCmd = spec.maxTorqueNm;
          this.saturated[i] = 1;
        } else if (tauCmd < -spec.maxTorqueNm) {
          tauCmd = -spec.maxTorqueNm;
          this.saturated[i] = 1;
        } else {
          this.saturated[i] = 0;
        }
        this.torqueCmd[i] = tauCmd;

        const coreIdx = CORE_TENDON_JOINT_INDEX.get(spec.id);
        if (coreIdx !== undefined) {
          this.desiredCoreTorques[coreIdx] = tauCmd;
        }
      }

      // Phase 17: Update tendon routing + solve non-negative muscle tensions
      this.tendonRouter.update(this.kinematics, subDt);
      if (muscleSettings) {
        const realized = this.muscleSolver.solve(
          this.tendonRouter,
          this.desiredCoreTorques,
          subDt,
          muscleSettings,
          neuromotorSettings ? this.coContraction.floorRatio : undefined,
          neuromotorSettings ? this.fatigueModel.capacityFactor : undefined,
          neuromotorSettings ? this.fatigueModel.tremorOffset : undefined
        );
        if (useTendons) {
          for (let j = 0; j < CORE_TENDON_JOINT_IDS.length; j++) {
            const fullIdx = JOINT_INDEX_BY_ID.get(CORE_TENDON_JOINT_IDS[j]);
            if (fullIdx !== undefined) {
              const spec = UPPER_BODY_JOINTS[fullIdx];
              const rt = realized[j];
              this.torqueCmd[fullIdx] =
                rt > spec.maxTorqueNm
                  ? spec.maxTorqueNm
                  : rt < -spec.maxTorqueNm
                    ? -spec.maxTorqueNm
                    : rt;
            }
          }
        }
      }

      // Phase 18: 240 Hz compliant fingertip/palm contact + slip + reaction torques
      if (tactileSettings) {
        this.tactileGrasp.step(
          this.kinematics,
          subDt,
          tactileSettings,
          robotBaseX
        );
        this.fingerTendons.solveAndApply(
          this.q,
          this.torqueCmd,
          this.tactileGrasp.reactionTorques,
          this.tactileGrasp.slipBoostFactor,
          useTendons,
          neuromotorSettings ? this.coContraction.floorRatio : undefined
        );
      }

      // Semi-implicit Euler integration using realized (tendon or PD) torque
      for (let i = 0; i < n; i++) {
        const spec = UPPER_BODY_JOINTS[i];
        const tauCmd = this.torqueCmd[i];
        const tauG = this.gravityTorque[i];

        const qDDot =
          (tauCmd - tauG - spec.damping * this.qDot[i]) /
          spec.effectiveInertia;
        let nextVel = this.qDot[i] + qDDot * subDt;
        if (nextVel > spec.maxVelRad) nextVel = spec.maxVelRad;
        else if (nextVel < -spec.maxVelRad) nextVel = -spec.maxVelRad;

        let nextQ = this.q[i] + nextVel * subDt;
        let hit = 0;
        if (nextQ >= spec.maxRad) {
          nextQ = spec.maxRad;
          if (nextVel > 0) nextVel = 0;
          hit = 1;
        } else if (nextQ <= spec.minRad) {
          nextQ = spec.minRad;
          if (nextVel < 0) nextVel = 0;
          hit = 1;
        }

        this.q[i] = nextQ;
        this.qDot[i] = nextVel;
        this.limitHit[i] = hit;
      }
    }

    // Final FK sync & telemetry aggregation
    this.kinematics.updateFK(this.q);

    let peakTorque = 0;
    let peakJointId = '—';
    let errSqSum = 0;
    let totalPower = 0;
    let anySat = false;
    let anyLim = false;

    for (let i = 0; i < n; i++) {
      const s = UPPER_BODY_JOINTS[i];
      const absTau = Math.abs(this.torqueCmd[i]);
      if (absTau > peakTorque) {
        peakTorque = absTau;
        peakJointId = s.id;
      }
      const errRad = this.qTarget[i] - this.q[i];
      errSqSum += errRad * errRad;
      totalPower += Math.abs(this.torqueCmd[i] * this.qDot[i]);
      if (this.saturated[i]) anySat = true;
      if (this.limitHit[i]) anyLim = true;

      const rec = this.jointStatesRecord[s.id];
      rec.q = this.q[i];
      rec.qDot = this.qDot[i];
      rec.qTarget = this.qTarget[i];
      rec.torqueCmdNm = this.torqueCmd[i];
      rec.gravityTorqueNm = this.gravityTorque[i];
      rec.limitHit = this.limitHit[i] === 1;
      rec.saturated = this.saturated[i] === 1;
    }

    void this.tmpLeverX;
    void this.tmpLeverY;
    void this.tmpLeverZ;

    this.lastTelemetry = {
      activeDof: n,
      peakTorqueNm: Number(peakTorque.toFixed(1)),
      peakJointId,
      rmsTrackingErrorDeg: Number(
        (Math.sqrt(errSqSum / n) * (180 / Math.PI)).toFixed(1)
      ),
      totalPowerWatts: Number(totalPower.toFixed(1)),
      selfCollisionActive,
      anySaturated: anySat,
      anyLimitHit: anyLim,
    };

    if (hardwareSettings) {
      this.hardwareBridge.step(
        nowMs,
        clampedDt,
        this.tendonRouter,
        this.muscleSolver,
        this.fingerTendons,
        this.q,
        this.lastTelemetry.peakTorqueNm,
        this.lastTelemetry.totalPowerWatts,
        this.reflexController.isSafetyCutActive(),
        hardwareSettings
      );
    }

    return this.lastTelemetry;
  }

  public getTelemetry(): RobotTwinTelemetry {
    return this.lastTelemetry;
  }

  public getMuscleTelemetry(): MusculoskeletalTelemetry {
    return this.muscleSolver.getTelemetry();
  }

  public getMusculoskeletalSnapshot(
    nowMs: number,
    driveMode: MuscleControlSettings['driveMode']
  ): MusculoskeletalSnapshot {
    return this.muscleSolver.getSnapshot(nowMs, driveMode);
  }

  public getTactileTelemetry(): TactileGraspTelemetry {
    return this.tactileGrasp.getTelemetry();
  }

  public getTactileSnapshot(nowMs: number): TactileGraspSnapshot {
    return this.tactileGrasp.getSnapshot(nowMs, this.fingerTendons);
  }

  public resetTableObjects(baseX = 0): void {
    this.tactileGrasp.resetObjects(baseX);
  }

  public getNeuromotorTelemetry(
    gazeMode: NeuromotorSettings['gazeMode'] = 'USER_GAZE'
  ): NeuromotorTelemetry {
    return {
      coContractionLevel: Number(this.coContraction.level.toFixed(2)),
      effectiveStiffnessScale: Number(
        this.coContraction.effectiveKpScale.toFixed(2)
      ),
      maxTempC: this.fatigueModel.maxTempC,
      hottestMuscleId: this.fatigueModel.hottestMuscleId,
      avgFatigue: this.fatigueModel.avgFatigue,
      tremorRms: this.fatigueModel.tremorRms,
      leftReflex: this.reflexController.getLeftState(),
      rightReflex: this.reflexController.getRightState(),
      gazeYawRad: this.gazeNeck.eyeYawRad,
      gazePitchRad: this.gazeNeck.eyePitchRad,
      gazeMode,
      safetyCutActive: this.reflexController.isSafetyCutActive(),
    };
  }

  public getNeuromotorSnapshot(
    nowMs: number,
    gazeMode: NeuromotorSettings['gazeMode'] = 'USER_GAZE'
  ): NeuromotorSnapshot {
    return {
      timestamp: nowMs,
      ...this.getNeuromotorTelemetry(gazeMode),
    };
  }

  public getHardwareSnapshot(): HardwareBridgeSnapshot {
    return this.hardwareBridge.getSnapshot();
  }

  /**
   * Phase-17-ready snapshot exposing per-joint torques `tau` and world link matrices.
   */
  public getSnapshot(nowMs: number): RobotTwinSnapshot {
    return {
      timestamp: nowMs,
      joints: this.jointStatesRecord,
      linkWorldMatrices: this.kinematics.linkWorldMatrices,
      peakTorqueNm: this.lastTelemetry.peakTorqueNm,
      peakJointId: this.lastTelemetry.peakJointId,
      rmsTrackingErrorDeg: this.lastTelemetry.rmsTrackingErrorDeg,
      totalPowerWatts: this.lastTelemetry.totalPowerWatts,
      selfCollisionActive: this.lastTelemetry.selfCollisionActive,
    };
  }
}

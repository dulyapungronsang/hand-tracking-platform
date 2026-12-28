import { JOINT_INDEX_BY_ID } from '../types/robot';
import type { ReflexSideState, ReflexTrigger } from '../types/neuromotor';
import type { TactileGraspTelemetry } from '../types/tactile';

const WITHDRAW_MS = 350;
const RECOVER_MS = 450;
const COOLDOWN_MS = 600;
const IMPACT_FORCE_THRESHOLD_N = 14.0;
const IMPACT_RATE_THRESHOLD_NPS = 220.0;
const OVERLOAD_HOLD_MS = 120;

interface InternalReflexSide {
  state: ReflexSideState;
  prevMaxFn: number;
  overloadTimerMs: number;
  cooldownMs: number;
  pendingPulse: boolean;
}

function createSide(side: 'L' | 'R'): InternalReflexSide {
  return {
    state: {
      side,
      phase: 'NORMAL',
      trigger: 'NONE',
      timerMs: 0,
      peakImpactN: 0,
    },
    prevMaxFn: 0,
    overloadTimerMs: 0,
    cooldownMs: 0,
    pendingPulse: false,
  };
}

/**
 * Spinal Impact / Overload / Thermal Withdrawal Reflex State Machine:
 * `NORMAL -> WITHDRAWING (350ms) -> RECOVERING (450ms) -> NORMAL` (600ms cooldown)
 */
export class ReflexController {
  private readonly left = createSide('L');
  private readonly right = createSide('R');

  public injectImpactPulse(side: 'L' | 'R'): void {
    const slot = side === 'L' ? this.left : this.right;
    slot.pendingPulse = true;
  }

  public reset(): void {
    Object.assign(this.left, createSide('L'));
    Object.assign(this.right, createSide('R'));
  }

  public getLeftState(): ReflexSideState {
    return { ...this.left.state };
  }

  public getRightState(): ReflexSideState {
    return { ...this.right.state };
  }

  public isSafetyCutActive(): boolean {
    return (
      this.left.state.phase === 'WITHDRAWING' ||
      this.right.state.phase === 'WITHDRAWING'
    );
  }

  public step(
    qTarget: Float32Array,
    tactileTelemetry: TactileGraspTelemetry | null,
    selfCollisionActive: boolean,
    leftOverloaded: boolean,
    rightOverloaded: boolean,
    leftThermalCrit: boolean,
    rightThermalCrit: boolean,
    subDt: number,
    enabled: boolean
  ): void {
    const dtMs = subDt * 1000;
    this.updateSide(
      this.left,
      qTarget,
      tactileTelemetry,
      selfCollisionActive,
      leftOverloaded,
      leftThermalCrit,
      subDt,
      dtMs,
      enabled
    );
    this.updateSide(
      this.right,
      qTarget,
      tactileTelemetry,
      selfCollisionActive,
      rightOverloaded,
      rightThermalCrit,
      subDt,
      dtMs,
      enabled
    );
  }

  private updateSide(
    slot: InternalReflexSide,
    qTarget: Float32Array,
    tactileTelemetry: TactileGraspTelemetry | null,
    selfCollisionActive: boolean,
    overloaded: boolean,
    thermalCrit: boolean,
    subDt: number,
    dtMs: number,
    enabled: boolean
  ): void {
    if (!enabled) {
      slot.state.phase = 'NORMAL';
      slot.state.trigger = 'NONE';
      slot.state.timerMs = 0;
      slot.pendingPulse = false;
      return;
    }

    const side = slot.state.side;
    const s = side === 'L' ? 'l' : 'r';

    // Measure peak normal contact force & rate of change on this side
    let maxFn = 0;
    if (tactileTelemetry) {
      for (const tx of tactileTelemetry.taxels) {
        if (tx.side === side && tx.normalForceN > maxFn) {
          maxFn = tx.normalForceN;
        }
      }
    }
    const dFnDt = (maxFn - slot.prevMaxFn) / Math.max(1e-4, subDt);
    slot.prevMaxFn = maxFn;

    if (overloaded) slot.overloadTimerMs += dtMs;
    else slot.overloadTimerMs = 0;

    if (slot.cooldownMs > 0) slot.cooldownMs = Math.max(0, slot.cooldownMs - dtMs);

    if (slot.state.phase === 'NORMAL') {
      let trig: ReflexTrigger = 'NONE';
      if (slot.pendingPulse) {
        slot.pendingPulse = false;
        trig = 'IMPACT';
        slot.state.peakImpactN = Math.max(slot.state.peakImpactN, 18.0);
      } else if (slot.cooldownMs <= 0) {
        if (maxFn > IMPACT_FORCE_THRESHOLD_N || dFnDt > IMPACT_RATE_THRESHOLD_NPS) {
          trig = 'IMPACT';
          slot.state.peakImpactN = maxFn;
        } else if (thermalCrit) {
          trig = 'THERMAL';
        } else if (slot.overloadTimerMs > OVERLOAD_HOLD_MS) {
          trig = 'OVERLOAD';
        } else if (selfCollisionActive) {
          trig = 'SELF_COLLISION';
        }
      }

      if (trig !== 'NONE') {
        slot.state.phase = 'WITHDRAWING';
        slot.state.trigger = trig;
        slot.state.timerMs = WITHDRAW_MS;
      }
    } else if (slot.state.phase === 'WITHDRAWING') {
      slot.state.timerMs -= dtMs;
      // Override shoulder & elbow toward safe retracted guard posture
      const shPitch = JOINT_INDEX_BY_ID.get(`${s}_shoulder_pitch`);
      const shRoll = JOINT_INDEX_BY_ID.get(`${s}_shoulder_roll`);
      const elFlex = JOINT_INDEX_BY_ID.get(`${s}_elbow_flex`);
      const sign = side === 'L' ? 1 : -1;
      if (shPitch !== undefined) qTarget[shPitch] = -0.35;
      if (shRoll !== undefined) qTarget[shRoll] = sign * 0.42;
      if (elFlex !== undefined) qTarget[elFlex] = 1.65;

      // Open hand flexors on THERMAL / OVERLOAD to release hot/heavy load safely
      if (slot.state.trigger === 'THERMAL' || slot.state.trigger === 'OVERLOAD') {
        for (const f of ['index', 'middle', 'ring', 'pinky'] as const) {
          const mcp = JOINT_INDEX_BY_ID.get(`${s}_${f}_mcp_flex`);
          if (mcp !== undefined) qTarget[mcp] = 0.05;
        }
      }

      if (slot.state.timerMs <= 0) {
        slot.state.phase = 'RECOVERING';
        slot.state.timerMs = RECOVER_MS;
      }
    } else if (slot.state.phase === 'RECOVERING') {
      slot.state.timerMs -= dtMs;
      if (slot.state.timerMs <= 0) {
        slot.state.phase = 'NORMAL';
        slot.state.trigger = 'NONE';
        slot.state.timerMs = 0;
        slot.cooldownMs = COOLDOWN_MS;
      }
    }
  }
}

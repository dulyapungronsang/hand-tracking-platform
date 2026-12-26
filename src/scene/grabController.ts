import * as THREE from 'three';
import {
  WORKSPACE_BOUNDS,
  type HandSlotKey,
  type MappedHand3D,
} from './handMapping';
import { CUBE_HALF_EXTENT, type PhysicsWorld } from './physicsWorld';

export type GrabState = 'IDLE' | 'PINCHING' | 'GRABBING';
export type HandInteractionMode = 'idle' | 'pinching' | 'grabbing';

export const PINCH_START_METERS = 0.045;
export const PINCH_END_METERS = 0.065;
export const GRAB_RADIUS = 0.24;
export const HAND_LOSS_TIMEOUT_MS = 150;
const PINCH_GRACE_WINDOW_MS = 180;
const MAX_RELEASE_SPEED = 4.5;
const HISTORY_CAPACITY = 8;

interface MotionSample {
  tMs: number;
  pos: THREE.Vector3;
}

interface SlotPinchState {
  isPinching: boolean;
  pinchStartedAtMs: number;
  lastSeenMs: number;
  samples: MotionSample[];
  sampleCount: number;
  sampleHead: number;
}

function createSlotPinchState(): SlotPinchState {
  return {
    isPinching: false,
    pinchStartedAtMs: -Infinity,
    lastSeenMs: -Infinity,
    samples: Array.from({ length: HISTORY_CAPACITY }, () => ({
      tMs: 0,
      pos: new THREE.Vector3(),
    })),
    sampleCount: 0,
    sampleHead: 0,
  };
}

function pushSample(
  state: SlotPinchState,
  tMs: number,
  pos: THREE.Vector3
): void {
  // Ignore duplicate timestamps when rAF ticks faster than video frames
  if (state.sampleCount > 0) {
    const lastIdx =
      (state.sampleHead - 1 + HISTORY_CAPACITY) % HISTORY_CAPACITY;
    if (tMs - state.samples[lastIdx].tMs < 2) {
      return;
    }
  }

  const entry = state.samples[state.sampleHead];
  entry.tMs = tMs;
  entry.pos.copy(pos);
  state.sampleHead = (state.sampleHead + 1) % HISTORY_CAPACITY;
  if (state.sampleCount < HISTORY_CAPACITY) {
    state.sampleCount += 1;
  }
}

function clearSamples(state: SlotPinchState): void {
  state.sampleCount = 0;
  state.sampleHead = 0;
}

function computeReleaseVelocity(
  state: SlotPinchState,
  out: THREE.Vector3
): THREE.Vector3 {
  out.set(0, 0, 0);
  if (state.sampleCount < 2) return out;

  const newestIdx =
    (state.sampleHead - 1 + HISTORY_CAPACITY) % HISTORY_CAPACITY;
  const newest = state.samples[newestIdx];

  // Pick a sample ~45..120ms earlier to capture arm throw motion cleanly
  let chosenOldest = state.samples[
    (state.sampleHead - state.sampleCount + HISTORY_CAPACITY) % HISTORY_CAPACITY
  ];

  for (let offset = 2; offset <= state.sampleCount; offset++) {
    const idx =
      (state.sampleHead - offset + HISTORY_CAPACITY) % HISTORY_CAPACITY;
    const candidate = state.samples[idx];
    const ageMs = newest.tMs - candidate.tMs;
    chosenOldest = candidate;
    if (ageMs >= 55) {
      break;
    }
  }

  const dtSec = (newest.tMs - chosenOldest.tMs) * 0.001;
  if (dtSec < 0.008 || dtSec > 0.35) {
    return out;
  }

  out.subVectors(newest.pos, chosenOldest.pos).divideScalar(dtSec);
  if (!Number.isFinite(out.x) || !Number.isFinite(out.y) || !Number.isFinite(out.z)) {
    return out.set(0, 0, 0);
  }

  const speed = out.length();
  if (speed > MAX_RELEASE_SPEED) {
    out.multiplyScalar(MAX_RELEASE_SPEED / speed);
  }
  return out;
}

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

export interface GrabUpdateResult {
  grabState: GrabState;
  handModes: Record<HandSlotKey, HandInteractionMode>;
}

/**
 * Hysteresis pinch detector & kinematic grab/release physics controller.
 */
export class GrabController {
  private readonly slots: Record<HandSlotKey, SlotPinchState> = {
    Left: createSlotPinchState(),
    Right: createSlotPinchState(),
    Secondary: createSlotPinchState(),
  };

  private activeGrabSlot: HandSlotKey | null = null;
  private readonly grabRotationOffset = new THREE.Quaternion();
  private readonly holdPosition = new THREE.Vector3();
  private readonly holdQuaternion = new THREE.Quaternion();

  private readonly tmpCubePos = new THREE.Vector3();
  private readonly tmpCubeQuat = new THREE.Quaternion();
  private readonly tmpTargetPos = new THREE.Vector3();
  private readonly tmpTargetQuat = new THREE.Quaternion();
  private readonly tmpReleaseVel = new THREE.Vector3();

  private readonly handModes: Record<HandSlotKey, HandInteractionMode> = {
    Left: 'idle',
    Right: 'idle',
    Secondary: 'idle',
  };

  /**
   * Called whenever a new `HandFramePacket` arrives and is mapped into 3D.
   */
  ingestMappedHands(mappedHands: MappedHand3D[], packetTimestampMs: number): void {
    for (const hand of mappedHands) {
      const slot = this.slots[hand.slotKey];
      slot.lastSeenMs = packetTimestampMs;

      if (!slot.isPinching && hand.metricPinchDistance < PINCH_START_METERS) {
        slot.isPinching = true;
        slot.pinchStartedAtMs = packetTimestampMs;
      } else if (
        slot.isPinching &&
        hand.metricPinchDistance > PINCH_END_METERS
      ) {
        slot.isPinching = false;
      }

      pushSample(slot, packetTimestampMs, hand.pinchMidpoint);
    }
  }

  /**
   * Steps grab/release logic on every animation frame.
   */
  update(
    currentHands: MappedHand3D[],
    nowMs: number,
    dtSec: number,
    physics: PhysicsWorld
  ): GrabUpdateResult {
    this.handModes.Left = 'idle';
    this.handModes.Right = 'idle';
    this.handModes.Secondary = 'idle';

    // 1. Expire lost hands (>150ms since last packet)
    for (const key of ['Left', 'Right', 'Secondary'] as const) {
      const slot = this.slots[key];
      if (nowMs - slot.lastSeenMs > HAND_LOSS_TIMEOUT_MS) {
        if (this.activeGrabSlot === key) {
          this.releaseGrab(slot, physics);
        }
        slot.isPinching = false;
        clearSamples(slot);
      }
    }

    physics.getCubePosition(this.tmpCubePos);
    physics.getCubeQuaternion(this.tmpCubeQuat);

    // 2. Update active kinematic grab or release if pinch ended
    if (this.activeGrabSlot !== null) {
      const grabSlotState = this.slots[this.activeGrabSlot];
      if (!grabSlotState.isPinching) {
        this.releaseGrab(grabSlotState, physics);
      } else {
        const activeHand = currentHands.find(
          (h) => h.slotKey === this.activeGrabSlot
        );
        if (activeHand) {
          this.tmpTargetPos.set(
            clamp(
              activeHand.pinchMidpoint.x,
              WORKSPACE_BOUNDS.minX,
              WORKSPACE_BOUNDS.maxX
            ),
            clamp(activeHand.pinchMidpoint.y, CUBE_HALF_EXTENT, 1.85),
            clamp(
              activeHand.pinchMidpoint.z,
              WORKSPACE_BOUNDS.minZ,
              WORKSPACE_BOUNDS.maxZ
            )
          );

          const posAlpha = 1 - Math.exp(-30 * Math.max(dtSec, 0.001));
          const rotAlpha = 1 - Math.exp(-22 * Math.max(dtSec, 0.001));

          this.holdPosition.lerp(this.tmpTargetPos, posAlpha);
          this.tmpTargetQuat
            .copy(activeHand.palmQuaternion)
            .multiply(this.grabRotationOffset);
          this.holdQuaternion.slerp(this.tmpTargetQuat, rotAlpha);

          physics.setCubeKinematic(this.holdPosition, this.holdQuaternion);
        }
      }
    }

    // 3. Attempt new grab if currently ungrabbed
    if (this.activeGrabSlot === null) {
      for (const hand of currentHands) {
        const slot = this.slots[hand.slotKey];
        if (!slot.isPinching) continue;

        const recentPinchStart =
          nowMs - slot.pinchStartedAtMs <= PINCH_GRACE_WINDOW_MS;
        const distToCube = hand.pinchMidpoint.distanceTo(this.tmpCubePos);

        if (recentPinchStart && distToCube <= GRAB_RADIUS) {
          this.activeGrabSlot = hand.slotKey;
          this.grabRotationOffset
            .copy(hand.palmQuaternion)
            .invert()
            .multiply(this.tmpCubeQuat);
          this.holdPosition.copy(this.tmpCubePos);
          this.holdQuaternion.copy(this.tmpCubeQuat);
          physics.beginKinematicGrab();
          break;
        }
      }
    }

    // 4. Compute per-hand visual feedback & cube proximity highlight
    let anyPinching = false;
    let anyHovering = false;

    for (const hand of currentHands) {
      const slot = this.slots[hand.slotKey];
      if (nowMs - slot.lastSeenMs > HAND_LOSS_TIMEOUT_MS) continue;

      if (this.activeGrabSlot === hand.slotKey) {
        this.handModes[hand.slotKey] = 'grabbing';
      } else if (slot.isPinching) {
        this.handModes[hand.slotKey] = 'pinching';
        anyPinching = true;
      } else {
        this.handModes[hand.slotKey] = 'idle';
      }

      if (
        this.activeGrabSlot === null &&
        hand.pinchMidpoint.distanceTo(this.tmpCubePos) <= GRAB_RADIUS
      ) {
        anyHovering = true;
      }
    }

    if (this.activeGrabSlot !== null) {
      physics.setCubeHighlight('grabbed');
    } else if (anyHovering) {
      physics.setCubeHighlight('hover');
    } else {
      physics.setCubeHighlight('idle');
    }

    const grabState: GrabState =
      this.activeGrabSlot !== null
        ? 'GRABBING'
        : anyPinching
          ? 'PINCHING'
          : 'IDLE';

    return {
      grabState,
      handModes: this.handModes,
    };
  }

  /**
   * Clears rolling velocity buffers on input-mode transitions (FUSED <-> AUTO/MANUAL)
   * so switching sources mid-session never injects synthetic throw velocity spikes.
   */
  clearMotionHistory(): void {
    for (const key of ['Left', 'Right', 'Secondary'] as const) {
      clearSamples(this.slots[key]);
    }
  }

  forceCancelGrab(physics: PhysicsWorld): void {
    if (this.activeGrabSlot !== null) {
      this.activeGrabSlot = null;
      this.tmpReleaseVel.set(0, 0, 0);
      physics.releaseCubeDynamic(this.tmpReleaseVel);
    }
    for (const key of ['Left', 'Right', 'Secondary'] as const) {
      this.slots[key].isPinching = false;
      clearSamples(this.slots[key]);
    }
  }

  private releaseGrab(slot: SlotPinchState, physics: PhysicsWorld): void {
    this.activeGrabSlot = null;
    computeReleaseVelocity(slot, this.tmpReleaseVel);
    physics.releaseCubeDynamic(this.tmpReleaseVel);
  }
}

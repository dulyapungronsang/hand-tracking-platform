import * as THREE from 'three';
import type { SharedRoomBridge } from '../hooks/useSharedRoom';
import type { Handedness } from '../types/tracking';
import {
  WORKSPACE_BOUNDS,
  type HandSlotKey,
  type MappedHand3D,
} from './handMapping';
import {
  getObjectBaseRadius,
  getObjectMinFloorHalfHeight,
  MAX_OBJECT_SCALE,
  MIN_OBJECT_SCALE,
  type SandboxObjectManager,
  type SandboxObjectRecord,
} from './sandboxObjects';

export type GrabState = 'IDLE' | 'PINCHING' | 'GRABBING';
export type HandInteractionMode = 'idle' | 'pinching' | 'grabbing';

export const PINCH_START_METERS = 0.045;
export const PINCH_END_METERS = 0.065;
export const BASE_GRAB_RADIUS = 0.22;
export const HAND_LOSS_TIMEOUT_MS = 150;
const PINCH_GRACE_WINDOW_MS = 220;
const MAX_RELEASE_SPEED = 4.5;
const HISTORY_CAPACITY = 8;

interface MotionSample {
  tMs: number;
  pos: THREE.Vector3;
}

interface HandGrabSlot {
  side: Handedness;
  rawSlotKey: HandSlotKey;
  isPinching: boolean;
  pinchStartedAtMs: number;
  lastSeenMs: number;
  heldObjectId: string | null;
  singleRotOffset: THREE.Quaternion;
  singleLocalPosOffset: THREE.Vector3;
  samples: MotionSample[];
  sampleCount: number;
  sampleHead: number;
}

interface HeldKinematicState {
  holdPosition: THREE.Vector3;
  holdQuaternion: THREE.Quaternion;
}

interface TwoHandTransformAnchor {
  objectId: string;
  initialScale: number;
  initialHandDist: number;
  initialAxis: THREE.Vector3;
  initialObjectQuat: THREE.Quaternion;
  initialMidpointOffset: THREE.Vector3;
}

function createHandGrabSlot(side: Handedness): HandGrabSlot {
  return {
    side,
    rawSlotKey: side,
    isPinching: false,
    pinchStartedAtMs: -Infinity,
    lastSeenMs: -Infinity,
    heldObjectId: null,
    singleRotOffset: new THREE.Quaternion(),
    singleLocalPosOffset: new THREE.Vector3(),
    samples: Array.from({ length: HISTORY_CAPACITY }, () => ({
      tMs: 0,
      pos: new THREE.Vector3(),
    })),
    sampleCount: 0,
    sampleHead: 0,
  };
}

function pushSample(
  state: HandGrabSlot,
  tMs: number,
  pos: THREE.Vector3
): void {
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

function clearSamples(state: HandGrabSlot): void {
  state.sampleCount = 0;
  state.sampleHead = 0;
}

function computeReleaseVelocity(
  state: HandGrabSlot,
  out: THREE.Vector3
): THREE.Vector3 {
  out.set(0, 0, 0);
  if (state.sampleCount < 2) return out;

  const newestIdx =
    (state.sampleHead - 1 + HISTORY_CAPACITY) % HISTORY_CAPACITY;
  const newest = state.samples[newestIdx];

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
  if (
    !Number.isFinite(out.x) ||
    !Number.isFinite(out.y) ||
    !Number.isFinite(out.z)
  ) {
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

function computeEffectiveGrabRadius(obj: SandboxObjectRecord): number {
  return (
    BASE_GRAB_RADIUS +
    getObjectBaseRadius(obj.kind) * Math.max(0, obj.scale - 0.5) * 0.75
  );
}

export interface GrabUpdateResult {
  grabState: GrabState;
  handModes: Record<HandSlotKey, HandInteractionMode>;
  anyHandGrabbing: boolean;
  activeTwoHandScale: number | null;
}

/**
 * Multi-object hysteresis pinch detector supporting:
 * - Independent Left/Right single-hand grabbing (or holding two separate objects)
 * - Seamless hand-to-hand passing without dropping
 * - Simultaneous two-handed uniform scaling `[0.5, 2.5]` & 3D axis rotation
 */
export class GrabController {
  private readonly hands: Record<Handedness, HandGrabSlot> = {
    Left: createHandGrabSlot('Left'),
    Right: createHandGrabSlot('Right'),
  };

  private readonly heldPoses = new Map<string, HeldKinematicState>();
  private twoHandAnchor: TwoHandTransformAnchor | null = null;

  private readonly handModes: Record<HandSlotKey, HandInteractionMode> = {
    Left: 'idle',
    Right: 'idle',
    Secondary: 'idle',
  };

  private readonly tmpObjPos = new THREE.Vector3();
  private readonly tmpInvPalm = new THREE.Quaternion();
  private readonly tmpTargetPos = new THREE.Vector3();
  private readonly tmpTargetQuat = new THREE.Quaternion();
  private readonly tmpMidpoint = new THREE.Vector3();
  private readonly tmpAxis = new THREE.Vector3();
  private readonly tmpDeltaQuat = new THREE.Quaternion();
  private readonly tmpOffset = new THREE.Vector3();
  private readonly tmpReleaseVel = new THREE.Vector3();

  private resolveHandSide(
    hand: MappedHand3D,
    usedSides?: Set<Handedness>
  ): Handedness {
    if (hand.slotKey === 'Left') return 'Left';
    if (hand.slotKey === 'Right') return 'Right';
    if (usedSides && !usedSides.has(hand.handedness)) return hand.handedness;
    return usedSides?.has('Left') ? 'Right' : 'Left';
  }

  /**
   * Called whenever a new frame's 3D hands arrive.
   */
  ingestMappedHands(
    mappedHands: MappedHand3D[],
    packetTimestampMs: number
  ): void {
    const used = new Set<Handedness>();
    for (const hand of mappedHands) {
      const side = this.resolveHandSide(hand, used);
      used.add(side);

      const slot = this.hands[side];
      slot.rawSlotKey = hand.slotKey;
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

  update(
    currentHands: MappedHand3D[],
    nowMs: number,
    dtSec: number,
    sandbox: SandboxObjectManager,
    grabEnabled = true,
    sharedBridge?: SharedRoomBridge
  ): GrabUpdateResult {
    this.handModes.Left = 'idle';
    this.handModes.Right = 'idle';
    this.handModes.Secondary = 'idle';

    // Map live hands by resolved Left/Right side
    const liveHandBySide: Partial<Record<Handedness, MappedHand3D>> = {};
    const used = new Set<Handedness>();
    for (const h of currentHands) {
      const side = this.resolveHandSide(h, used);
      used.add(side);
      liveHandBySide[side] = h;
      this.hands[side].rawSlotKey = h.slotKey;
    }

    // If mode switched to DRAW-only, cleanly release any held objects
    if (!grabEnabled) {
      this.releaseAllHeldObjects(sandbox, liveHandBySide, sharedBridge);
    }

    // 1. Handle tracking loss (>150ms), deleted objects, or pinch release per hand
    for (const side of ['Left', 'Right'] as const) {
      const slot = this.hands[side];
      const lost = nowMs - slot.lastSeenMs > HAND_LOSS_TIMEOUT_MS;

      if (lost) {
        if (slot.heldObjectId !== null) {
          this.detachHandFromObject(slot, sandbox, liveHandBySide, sharedBridge);
        }
        slot.isPinching = false;
        clearSamples(slot);
        continue;
      }

      if (slot.heldObjectId !== null) {
        const obj = sandbox.getObjectById(slot.heldObjectId);
        if (!obj) {
          slot.heldObjectId = null;
          if (this.twoHandAnchor) this.twoHandAnchor = null;
        } else if (!slot.isPinching) {
          this.detachHandFromObject(slot, sandbox, liveHandBySide, sharedBridge);
        }
      }
    }

    // 2. Attempt new pinch grabs for free pinching hands
    if (grabEnabled) {
      for (const side of ['Left', 'Right'] as const) {
        const slot = this.hands[side];
        const liveHand = liveHandBySide[side];
        if (!liveHand || !slot.isPinching || slot.heldObjectId !== null) {
          continue;
        }

        const recentPinchStart =
          nowMs - slot.pinchStartedAtMs <= PINCH_GRACE_WINDOW_MS;
        if (!recentPinchStart) continue;

        let nearestObj: SandboxObjectRecord | null = null;
        let nearestDist = Infinity;

        for (const obj of sandbox.getObjects()) {
          // Phase 10 atomic lock guard: skip objects locked by another user
          if (sharedBridge && !sharedBridge.canGrabObject(obj.id)) {
            continue;
          }

          this.tmpObjPos.set(
            obj.body.position.x,
            obj.body.position.y,
            obj.body.position.z
          );
          const dist = liveHand.pinchMidpoint.distanceTo(this.tmpObjPos);
          const maxR = computeEffectiveGrabRadius(obj);
          if (dist <= maxR && dist < nearestDist) {
            nearestDist = dist;
            nearestObj = obj;
          }
        }

        if (nearestObj) {
          this.attachHandToObject(
            slot,
            liveHand,
            nearestObj,
            sandbox,
            liveHandBySide,
            sharedBridge
          );
        }
      }
    }

    // 3. Drive kinematic poses (Two-Handed Scale & Rotate vs Single-Hand Hold)
    const posAlpha = 1 - Math.exp(-30 * Math.max(dtSec, 0.001));
    const rotAlpha = 1 - Math.exp(-22 * Math.max(dtSec, 0.001));
    let activeTwoHandScale: number | null = null;

    const leftSlot = this.hands.Left;
    const rightSlot = this.hands.Right;
    const sharedObjId =
      leftSlot.heldObjectId !== null &&
      leftSlot.heldObjectId === rightSlot.heldObjectId
        ? leftSlot.heldObjectId
        : null;

    if (sharedObjId !== null) {
      const obj = sandbox.getObjectById(sharedObjId);
      const leftHand = liveHandBySide.Left;
      const rightHand = liveHandBySide.Right;
      const heldPose = this.heldPoses.get(sharedObjId);

      if (obj && leftHand && rightHand && heldPose) {
        if (!this.twoHandAnchor || this.twoHandAnchor.objectId !== sharedObjId) {
          this.latchTwoHandAnchor(obj, heldPose, leftHand, rightHand);
        }

        const anchor = this.twoHandAnchor!;
        this.tmpMidpoint
          .addVectors(leftHand.pinchMidpoint, rightHand.pinchMidpoint)
          .multiplyScalar(0.5);

        this.tmpAxis.subVectors(
          rightHand.pinchMidpoint,
          leftHand.pinchMidpoint
        );
        const currDist = this.tmpAxis.length();

        // Uniform scale clamped [0.5, 2.5]
        const rawRatio = currDist / Math.max(0.04, anchor.initialHandDist);
        const targetScale = clamp(
          anchor.initialScale * rawRatio,
          MIN_OBJECT_SCALE,
          MAX_OBJECT_SCALE
        );
        const appliedScale = sandbox.applyObjectScale(obj, targetScale, false);
        activeTwoHandScale = appliedScale;

        // 3D rotation delta from initial-to-current two-hand axis vector
        if (currDist > 0.025) {
          this.tmpAxis.divideScalar(currDist);
          this.tmpDeltaQuat.setFromUnitVectors(anchor.initialAxis, this.tmpAxis);
        } else {
          this.tmpDeltaQuat.identity();
        }

        this.tmpTargetQuat
          .copy(this.tmpDeltaQuat)
          .multiply(anchor.initialObjectQuat);

        const scaleRatio = appliedScale / Math.max(0.1, anchor.initialScale);
        this.tmpOffset
          .copy(anchor.initialMidpointOffset)
          .multiplyScalar(scaleRatio)
          .applyQuaternion(this.tmpDeltaQuat);

        const minY = getObjectMinFloorHalfHeight(obj.kind) * appliedScale;
        this.tmpTargetPos.set(
          clamp(
            this.tmpMidpoint.x + this.tmpOffset.x,
            WORKSPACE_BOUNDS.minX,
            WORKSPACE_BOUNDS.maxX
          ),
          clamp(this.tmpMidpoint.y + this.tmpOffset.y, minY, 1.85),
          clamp(
            this.tmpMidpoint.z + this.tmpOffset.z,
            WORKSPACE_BOUNDS.minZ,
            WORKSPACE_BOUNDS.maxZ
          )
        );

        heldPose.holdPosition.lerp(this.tmpTargetPos, posAlpha);
        heldPose.holdQuaternion.slerp(this.tmpTargetQuat, rotAlpha);
        sandbox.setObjectKinematic(
          obj,
          heldPose.holdPosition,
          heldPose.holdQuaternion
        );
        sharedBridge?.publishGrabbedObjectMove(
          obj.id,
          [
            Number(heldPose.holdPosition.x.toFixed(4)),
            Number(heldPose.holdPosition.y.toFixed(4)),
            Number(heldPose.holdPosition.z.toFixed(4)),
          ],
          [
            Number(heldPose.holdQuaternion.x.toFixed(4)),
            Number(heldPose.holdQuaternion.y.toFixed(4)),
            Number(heldPose.holdQuaternion.z.toFixed(4)),
            Number(heldPose.holdQuaternion.w.toFixed(4)),
          ],
          Number(obj.scale.toFixed(3)),
          nowMs
        );
      }
    } else {
      this.twoHandAnchor = null;

      // Update independent single-hand grabs (Left and/or Right holding distinct objects)
      for (const side of ['Left', 'Right'] as const) {
        const slot = this.hands[side];
        if (!slot.heldObjectId) continue;

        const obj = sandbox.getObjectById(slot.heldObjectId);
        const liveHand = liveHandBySide[side];
        const heldPose = this.heldPoses.get(slot.heldObjectId);
        if (!obj || !liveHand || !heldPose) continue;

        this.tmpOffset
          .copy(slot.singleLocalPosOffset)
          .applyQuaternion(liveHand.palmQuaternion);

        const minY = getObjectMinFloorHalfHeight(obj.kind) * obj.scale;
        this.tmpTargetPos.set(
          clamp(
            liveHand.pinchMidpoint.x + this.tmpOffset.x,
            WORKSPACE_BOUNDS.minX,
            WORKSPACE_BOUNDS.maxX
          ),
          clamp(liveHand.pinchMidpoint.y + this.tmpOffset.y, minY, 1.85),
          clamp(
            liveHand.pinchMidpoint.z + this.tmpOffset.z,
            WORKSPACE_BOUNDS.minZ,
            WORKSPACE_BOUNDS.maxZ
          )
        );

        this.tmpTargetQuat
          .copy(liveHand.palmQuaternion)
          .multiply(slot.singleRotOffset);

        heldPose.holdPosition.lerp(this.tmpTargetPos, posAlpha);
        heldPose.holdQuaternion.slerp(this.tmpTargetQuat, rotAlpha);
        sandbox.setObjectKinematic(
          obj,
          heldPose.holdPosition,
          heldPose.holdQuaternion
        );
        sharedBridge?.publishGrabbedObjectMove(
          obj.id,
          [
            Number(heldPose.holdPosition.x.toFixed(4)),
            Number(heldPose.holdPosition.y.toFixed(4)),
            Number(heldPose.holdPosition.z.toFixed(4)),
          ],
          [
            Number(heldPose.holdQuaternion.x.toFixed(4)),
            Number(heldPose.holdQuaternion.y.toFixed(4)),
            Number(heldPose.holdQuaternion.z.toFixed(4)),
            Number(heldPose.holdQuaternion.w.toFixed(4)),
          ],
          Number(obj.scale.toFixed(3)),
          nowMs
        );
      }
    }

    // 4. Update per-hand interaction modes & per-object hover/grab highlights
    let anyGrabbing = false;
    let anyPinching = false;

    for (const side of ['Left', 'Right'] as const) {
      const slot = this.hands[side];
      if (nowMs - slot.lastSeenMs > HAND_LOSS_TIMEOUT_MS) continue;

      if (slot.heldObjectId !== null) {
        this.handModes[slot.rawSlotKey] = 'grabbing';
        anyGrabbing = true;
      } else if (slot.isPinching) {
        this.handModes[slot.rawSlotKey] = 'pinching';
        anyPinching = true;
      } else {
        this.handModes[slot.rawSlotKey] = 'idle';
      }
    }

    for (const obj of sandbox.getObjects()) {
      if (obj.grabbedBy.size > 0) {
        sandbox.setObjectHighlight(obj, 'grabbed');
        continue;
      }

      let hovered = false;
      if (grabEnabled) {
        this.tmpObjPos.set(
          obj.body.position.x,
          obj.body.position.y,
          obj.body.position.z
        );
        const radius = computeEffectiveGrabRadius(obj);
        for (const side of ['Left', 'Right'] as const) {
          const liveHand = liveHandBySide[side];
          if (
            liveHand &&
            this.hands[side].heldObjectId === null &&
            liveHand.pinchMidpoint.distanceTo(this.tmpObjPos) <= radius
          ) {
            hovered = true;
            break;
          }
        }
      }

      sandbox.setObjectHighlight(obj, hovered ? 'hover' : 'idle');
    }

    const grabState: GrabState = anyGrabbing
      ? 'GRABBING'
      : anyPinching
        ? 'PINCHING'
        : 'IDLE';

    return {
      grabState,
      handModes: this.handModes,
      anyHandGrabbing: anyGrabbing,
      activeTwoHandScale,
    };
  }

  private attachHandToObject(
    slot: HandGrabSlot,
    hand: MappedHand3D,
    obj: SandboxObjectRecord,
    sandbox: SandboxObjectManager,
    liveHandBySide: Partial<Record<Handedness, MappedHand3D>>,
    sharedBridge?: SharedRoomBridge
  ): void {
    const firstLocalGrab = obj.grabbedBy.size === 0;
    slot.heldObjectId = obj.id;
    obj.grabbedBy.add(slot.side);

    if (firstLocalGrab && sharedBridge) {
      sharedBridge.claimObjectGrab(obj.id, () => {
        // Server rejected atomic lock (another Display grabbed it simultaneously) -> revert cleanly
        for (const s of ['Left', 'Right'] as const) {
          if (this.hands[s].heldObjectId === obj.id) {
            this.hands[s].heldObjectId = null;
          }
        }
        obj.grabbedBy.clear();
        this.heldPoses.delete(obj.id);
        if (this.twoHandAnchor?.objectId === obj.id) {
          this.twoHandAnchor = null;
        }
      });
    }

    let heldPose = this.heldPoses.get(obj.id);
    if (!heldPose) {
      heldPose = {
        holdPosition: new THREE.Vector3(
          obj.body.position.x,
          obj.body.position.y,
          obj.body.position.z
        ),
        holdQuaternion: new THREE.Quaternion(
          obj.body.quaternion.x,
          obj.body.quaternion.y,
          obj.body.quaternion.z,
          obj.body.quaternion.w
        ),
      };
      this.heldPoses.set(obj.id, heldPose);
    }

    sandbox.beginKinematicGrab(obj);
    this.latchSingleHandOffset(slot, hand, heldPose);

    // If BOTH Left & Right now hold this same object, latch two-handed scale/rotate anchor
    if (
      obj.grabbedBy.has('Left') &&
      obj.grabbedBy.has('Right') &&
      liveHandBySide.Left &&
      liveHandBySide.Right
    ) {
      this.latchTwoHandAnchor(
        obj,
        heldPose,
        liveHandBySide.Left,
        liveHandBySide.Right
      );
    }
  }

  private latchSingleHandOffset(
    slot: HandGrabSlot,
    hand: MappedHand3D,
    heldPose: HeldKinematicState
  ): void {
    this.tmpInvPalm.copy(hand.palmQuaternion).invert();
    slot.singleRotOffset
      .copy(this.tmpInvPalm)
      .multiply(heldPose.holdQuaternion);
    slot.singleLocalPosOffset
      .subVectors(heldPose.holdPosition, hand.pinchMidpoint)
      .applyQuaternion(this.tmpInvPalm);
  }

  private latchTwoHandAnchor(
    obj: SandboxObjectRecord,
    heldPose: HeldKinematicState,
    leftHand: MappedHand3D,
    rightHand: MappedHand3D
  ): void {
    const mid = new THREE.Vector3()
      .addVectors(leftHand.pinchMidpoint, rightHand.pinchMidpoint)
      .multiplyScalar(0.5);
    const axis = new THREE.Vector3().subVectors(
      rightHand.pinchMidpoint,
      leftHand.pinchMidpoint
    );
    const dist = Math.max(0.05, axis.length());
    if (axis.lengthSq() > 1e-6) {
      axis.normalize();
    } else {
      axis.set(1, 0, 0);
    }

    this.twoHandAnchor = {
      objectId: obj.id,
      initialScale: obj.scale,
      initialHandDist: dist,
      initialAxis: axis,
      initialObjectQuat: heldPose.holdQuaternion.clone(),
      initialMidpointOffset: new THREE.Vector3().subVectors(
        heldPose.holdPosition,
        mid
      ),
    };
  }

  private detachHandFromObject(
    releasingSlot: HandGrabSlot,
    sandbox: SandboxObjectManager,
    liveHandBySide: Partial<Record<Handedness, MappedHand3D>>,
    sharedBridge?: SharedRoomBridge
  ): void {
    const objId = releasingSlot.heldObjectId;
    if (!objId) return;
    releasingSlot.heldObjectId = null;

    if (this.twoHandAnchor?.objectId === objId) {
      this.twoHandAnchor = null;
    }

    const obj = sandbox.getObjectById(objId);
    if (!obj) {
      this.heldPoses.delete(objId);
      return;
    }

    obj.grabbedBy.delete(releasingSlot.side);

    // Seamless Hand-to-Hand Transfer: other hand still holds this object!
    if (obj.grabbedBy.size > 0) {
      const remainingSide: Handedness =
        releasingSlot.side === 'Left' ? 'Right' : 'Left';
      const remainingSlot = this.hands[remainingSide];
      const remainingHand = liveHandBySide[remainingSide];
      const heldPose = this.heldPoses.get(objId);

      if (remainingHand && heldPose) {
        this.latchSingleHandOffset(remainingSlot, remainingHand, heldPose);
      }
      return;
    }

    // Final release (0 hands holding): rebuild collider scale, restore DYNAMIC, apply throw velocity
    this.heldPoses.delete(objId);
    computeReleaseVelocity(releasingSlot, this.tmpReleaseVel);
    sandbox.releaseObjectDynamic(obj, this.tmpReleaseVel);

    sharedBridge?.publishObjectGrabRelease(
      obj.id,
      [
        Number(obj.body.position.x.toFixed(4)),
        Number(obj.body.position.y.toFixed(4)),
        Number(obj.body.position.z.toFixed(4)),
      ],
      [
        Number(obj.body.quaternion.x.toFixed(4)),
        Number(obj.body.quaternion.y.toFixed(4)),
        Number(obj.body.quaternion.z.toFixed(4)),
        Number(obj.body.quaternion.w.toFixed(4)),
      ],
      Number(obj.scale.toFixed(3)),
      [
        Number(this.tmpReleaseVel.x.toFixed(4)),
        Number(this.tmpReleaseVel.y.toFixed(4)),
        Number(this.tmpReleaseVel.z.toFixed(4)),
      ]
    );
  }

  private releaseAllHeldObjects(
    sandbox: SandboxObjectManager,
    liveHandBySide: Partial<Record<Handedness, MappedHand3D>>,
    sharedBridge?: SharedRoomBridge
  ): void {
    for (const side of ['Left', 'Right'] as const) {
      if (this.hands[side].heldObjectId !== null) {
        this.detachHandFromObject(
          this.hands[side],
          sandbox,
          liveHandBySide,
          sharedBridge
        );
      }
    }
  }

  clearMotionHistory(): void {
    for (const side of ['Left', 'Right'] as const) {
      clearSamples(this.hands[side]);
    }
  }

  forceCancelGrab(sandbox: SandboxObjectManager): void {
    this.twoHandAnchor = null;
    this.heldPoses.clear();
    this.tmpReleaseVel.set(0, 0, 0);

    for (const obj of sandbox.getObjects()) {
      if (obj.grabbedBy.size > 0) {
        obj.grabbedBy.clear();
        sandbox.releaseObjectDynamic(obj, this.tmpReleaseVel);
      }
    }

    for (const side of ['Left', 'Right'] as const) {
      this.hands[side].heldObjectId = null;
      this.hands[side].isPinching = false;
      clearSamples(this.hands[side]);
    }
  }
}

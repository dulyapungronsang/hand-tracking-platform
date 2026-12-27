import type { HandGesture, InteractionMode } from '../types/sandbox';
import type { Handedness } from '../types/tracking';
import type { MappedHand3D } from './handMapping';

export const GESTURE_HOLD_DURATION_MS = 600;
export const GESTURE_COOLDOWN_MS = 1200;
const GESTURE_GLITCH_GRACE_MS = 95;
const PINCH_GESTURE_METERS = 0.05;

export type DiscreteGestureCommand =
  | 'SPAWN_OBJECT'
  | 'UNDO_STROKE'
  | 'TOGGLE_GRAVITY';

export interface GestureFrameEvaluation {
  leftGesture: HandGesture;
  rightGesture: HandGesture;
  holdCommandLabel: string | null;
  holdProgress: number; // 0..1
  triggeredCommand: DiscreteGestureCommand | null;
}

interface Point3Like {
  x: number;
  y: number;
  z: number;
}

function dist3(a: Point3Like, b: Point3Like): number {
  return Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);
}

/**
 * Scale-invariant per-hand gesture classifier operating directly on 21 3D landmarks
 * normalized by palm length (`#0 -> #9`), invariant to hand size and camera distance.
 */
export function classifyHandGesture3D(
  landmarks3D: readonly Point3Like[],
  pinchDistanceMeters: number
): HandGesture {
  if (landmarks3D.length < 21) return 'NONE';

  const wrist = landmarks3D[0];
  const palmLen = Math.max(0.035, dist3(wrist, landmarks3D[9]));

  // 1. Compare fingertip-to-wrist vs PIP-to-wrist distances normalized by palm length
  const isFingerExtended = (
    pipIdx: number,
    tipIdx: number,
    minTipRatio: number
  ): boolean => {
    const tipRatio = dist3(landmarks3D[tipIdx], wrist) / palmLen;
    const pipRatio = dist3(landmarks3D[pipIdx], wrist) / palmLen;
    return tipRatio - pipRatio > 0.15 && tipRatio > minTipRatio;
  };

  const isFingerCurled = (
    pipIdx: number,
    tipIdx: number,
    maxTipRatio: number
  ): boolean => {
    const tipRatio = dist3(landmarks3D[tipIdx], wrist) / palmLen;
    const pipRatio = dist3(landmarks3D[pipIdx], wrist) / palmLen;
    return tipRatio - pipRatio < 0.1 || tipRatio < maxTipRatio;
  };

  const indexExt = isFingerExtended(6, 8, 1.24);
  const middleExt = isFingerExtended(10, 12, 1.26);
  const ringExt = isFingerExtended(14, 16, 1.2);
  const pinkyExt = isFingerExtended(18, 20, 1.06);

  const indexCurled = isFingerCurled(6, 8, 1.16);
  const middleCurled = isFingerCurled(10, 12, 1.18);
  const ringCurled = isFingerCurled(14, 16, 1.14);
  const pinkyCurled = isFingerCurled(18, 20, 1.02);

  // 2. Pinch check driven directly by FusedHand.pinchDistance
  if (pinchDistanceMeters < PINCH_GESTURE_METERS) {
    return 'PINCH';
  }

  // Thumb abduction check for full OPEN_PALM
  const thumbSpread =
    dist3(landmarks3D[4], landmarks3D[17]) / palmLen > 0.82 &&
    dist3(landmarks3D[4], landmarks3D[9]) / palmLen > 0.45;

  if (indexExt && middleExt && ringExt && pinkyExt && thumbSpread) {
    return 'OPEN_PALM';
  }

  if (indexExt && !middleExt && ringCurled && pinkyCurled) {
    return 'POINT';
  }

  if (indexExt && middleExt && ringCurled && pinkyCurled) {
    return 'PEACE';
  }

  if (indexCurled && middleCurled && ringCurled && pinkyCurled) {
    return 'FIST';
  }

  return 'NONE';
}

/**
 * Debounced scale-invariant Gesture Command recognizer:
 * - Suppresses discrete commands whenever any hand is grabbing an object.
 * - Requires continuous `600ms` hold + `1200ms` post-trigger cooldown.
 */
export class GestureRecognizer {
  private activeCandidate: DiscreteGestureCommand | null = null;
  private holdStartedAtMs = -Infinity;
  private lastMatchedAtMs = -Infinity;
  private cooldownUntilMs = -Infinity;

  private latestByHand: Record<Handedness, HandGesture> = {
    Left: 'NONE',
    Right: 'NONE',
  };

  reset(): void {
    this.activeCandidate = null;
    this.holdStartedAtMs = -Infinity;
    this.lastMatchedAtMs = -Infinity;
    this.cooldownUntilMs = -Infinity;
    this.latestByHand.Left = 'NONE';
    this.latestByHand.Right = 'NONE';
  }

  evaluate(
    hands: readonly MappedHand3D[],
    nowMs: number,
    anyHandGrabbing: boolean,
    interactionMode: InteractionMode
  ): GestureFrameEvaluation {
    this.latestByHand.Left = 'NONE';
    this.latestByHand.Right = 'NONE';

    for (const hand of hands) {
      const gesture = classifyHandGesture3D(
        hand.joints,
        hand.metricPinchDistance
      );
      if (hand.handedness === 'Left') {
        this.latestByHand.Left = gesture;
      } else {
        this.latestByHand.Right = gesture;
      }
    }

    const leftGesture = this.latestByHand.Left;
    const rightGesture = this.latestByHand.Right;

    // Suppress discrete gesture commands while grabbing or during post-trigger cooldown
    if (anyHandGrabbing || nowMs < this.cooldownUntilMs) {
      this.activeCandidate = null;
      this.holdStartedAtMs = -Infinity;
      return {
        leftGesture,
        rightGesture,
        holdCommandLabel: null,
        holdProgress: 0,
        triggeredCommand: null,
      };
    }

    // Resolve candidate discrete command
    let candidate: DiscreteGestureCommand | null = null;
    if (leftGesture === 'OPEN_PALM' && rightGesture === 'OPEN_PALM') {
      candidate =
        interactionMode === 'DRAW' ? 'UNDO_STROKE' : 'TOGGLE_GRAVITY';
    } else if (leftGesture === 'PEACE' || rightGesture === 'PEACE') {
      candidate = 'SPAWN_OBJECT';
    }

    if (candidate !== null) {
      if (this.activeCandidate !== candidate) {
        this.activeCandidate = candidate;
        this.holdStartedAtMs = nowMs;
      }
      this.lastMatchedAtMs = nowMs;
    } else if (
      this.activeCandidate !== null &&
      nowMs - this.lastMatchedAtMs > GESTURE_GLITCH_GRACE_MS
    ) {
      this.activeCandidate = null;
      this.holdStartedAtMs = -Infinity;
    }

    if (this.activeCandidate === null) {
      return {
        leftGesture,
        rightGesture,
        holdCommandLabel: null,
        holdProgress: 0,
        triggeredCommand: null,
      };
    }

    const heldMs = Math.max(0, nowMs - this.holdStartedAtMs);
    const progress = Math.min(1, heldMs / GESTURE_HOLD_DURATION_MS);
    const label = this.describeCommand(this.activeCandidate);

    if (heldMs >= GESTURE_HOLD_DURATION_MS) {
      const fired = this.activeCandidate;
      this.activeCandidate = null;
      this.holdStartedAtMs = -Infinity;
      this.cooldownUntilMs = nowMs + GESTURE_COOLDOWN_MS;
      return {
        leftGesture,
        rightGesture,
        holdCommandLabel: label,
        holdProgress: 1,
        triggeredCommand: fired,
      };
    }

    return {
      leftGesture,
      rightGesture,
      holdCommandLabel: label,
      holdProgress: progress,
      triggeredCommand: null,
    };
  }

  private describeCommand(cmd: DiscreteGestureCommand): string {
    switch (cmd) {
      case 'SPAWN_OBJECT':
        return 'PEACE → SPAWN';
      case 'UNDO_STROKE':
        return '2× PALM → UNDO';
      case 'TOGGLE_GRAVITY':
        return '2× PALM → ZERO-G';
    }
  }
}

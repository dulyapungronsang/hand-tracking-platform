import * as THREE from 'three';
import type { Handedness, HandFramePacket, TrackedHand } from '../types/tracking';
import { HandLandmarkFilterBank } from '../utils/oneEuroFilter';

export const WORKSPACE_BOUNDS = {
  minX: -1.0,
  maxX: 1.0,
  minY: 0.08,
  maxY: 1.5,
  minZ: -0.6,
  maxZ: 0.6,
} as const;

export type HandSlotKey = 'Left' | 'Right' | 'Secondary';

export interface MappedHand3D {
  slotKey: HandSlotKey;
  handedness: Handedness;
  score: number;
  joints: THREE.Vector3[];
  pinchMidpoint: THREE.Vector3;
  palmPosition: THREE.Vector3;
  palmQuaternion: THREE.Quaternion;
  metricPinchDistance: number;
}

const PALM_LANDMARK_INDICES = [0, 5, 9, 13, 17] as const;
const NEUTRAL_PALM_SCALE = 0.23; // Comfortable ~50cm webcam distance -> Z = 0
const PALM_SCALE_SPAN = 0.13;
const HAND_TIMEOUT_MS = 150;

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

interface HandSlotBuffer {
  mapped: MappedHand3D;
  filters: HandLandmarkFilterBank;
  lastSeenMs: number;
}

function createSlotBuffer(slotKey: HandSlotKey): HandSlotBuffer {
  return {
    mapped: {
      slotKey,
      handedness: slotKey === 'Left' ? 'Left' : 'Right',
      score: 0,
      joints: Array.from({ length: 21 }, () => new THREE.Vector3()),
      pinchMidpoint: new THREE.Vector3(),
      palmPosition: new THREE.Vector3(),
      palmQuaternion: new THREE.Quaternion(),
      metricPinchDistance: 1,
    },
    filters: new HandLandmarkFilterBank(),
    lastSeenMs: -Infinity,
  };
}

/**
 * Maps Phase 1 `HandFramePacket` landmarks into a bounded 3D Three.js workspace
 * by combining normalized palm translation + apparent palm-scale Z depth with
 * metric 3D `worldLandmarks` offsets.
 */
export class HandWorkspaceMapper {
  private readonly slots: Record<HandSlotKey, HandSlotBuffer> = {
    Left: createSlotBuffer('Left'),
    Right: createSlotBuffer('Right'),
    Secondary: createSlotBuffer('Secondary'),
  };

  private readonly activeOutput: MappedHand3D[] = [];
  private readonly tmpUp = new THREE.Vector3();
  private readonly tmpAcross = new THREE.Vector3();
  private readonly tmpX = new THREE.Vector3();
  private readonly tmpZ = new THREE.Vector3();
  private readonly tmpBasis = new THREE.Matrix4();

  mapPacket(
    packet: HandFramePacket,
    isMirrored: boolean,
    videoAspect: number,
    smoothingEnabled: boolean
  ): MappedHand3D[] {
    this.activeOutput.length = 0;
    const timestampMs = packet.timestamp;
    const timestampSec = timestampMs * 0.001;
    const aspect = Number.isFinite(videoAspect) && videoAspect > 0.2 ? videoAspect : 4 / 3;

    // Reset expired filter banks so re-appearing hands snap cleanly without stale lag
    for (const key of ['Left', 'Right', 'Secondary'] as const) {
      const slot = this.slots[key];
      if (timestampMs - slot.lastSeenMs > HAND_TIMEOUT_MS) {
        slot.filters.reset();
      }
    }

    let usedLeft = false;
    let usedRight = false;

    const maxHands = Math.min(2, packet.hands.length);
    for (let h = 0; h < maxHands; h++) {
      const hand = packet.hands[h];
      if (hand.landmarks.length < 21 || hand.worldLandmarks.length < 21) {
        continue;
      }

      let slotKey: HandSlotKey;
      if (hand.handedness === 'Left' && !usedLeft) {
        slotKey = 'Left';
        usedLeft = true;
      } else if (hand.handedness === 'Right' && !usedRight) {
        slotKey = 'Right';
        usedRight = true;
      } else {
        slotKey = 'Secondary';
      }

      const slot = this.slots[slotKey];
      slot.lastSeenMs = timestampMs;

      this.mapSingleHand(
        hand,
        slot,
        isMirrored,
        aspect,
        smoothingEnabled,
        timestampSec
      );
      this.activeOutput.push(slot.mapped);
    }

    return this.activeOutput;
  }

  private mapSingleHand(
    hand: TrackedHand,
    slot: HandSlotBuffer,
    isMirrored: boolean,
    videoAspect: number,
    smoothingEnabled: boolean,
    timestampSec: number
  ): void {
    const { landmarks, worldLandmarks } = hand;
    const out = slot.mapped;
    out.handedness = hand.handedness;
    out.score = hand.score;

    // 1. Compute stable palm center in both normalized 2D space and metric 3D space
    let normPalmX = 0;
    let normPalmY = 0;
    let worldPalmX = 0;
    let worldPalmY = 0;
    let worldPalmZ = 0;

    for (const idx of PALM_LANDMARK_INDICES) {
      const nlm = landmarks[idx];
      const wlm = worldLandmarks[idx];
      normPalmX += nlm.x;
      normPalmY += nlm.y;
      worldPalmX += wlm.x;
      worldPalmY += wlm.y;
      worldPalmZ += wlm.z;
    }

    const invCount = 1 / PALM_LANDMARK_INDICES.length;
    normPalmX *= invCount;
    normPalmY *= invCount;
    worldPalmX *= invCount;
    worldPalmY *= invCount;
    worldPalmZ *= invCount;

    // 2. Map normalized palm X/Y to bounded 3D workspace
    const screenU = isMirrored ? 1 - normPalmX : normPalmX;
    const anchorX = clamp(
      (screenU - 0.5) / 0.38,
      WORKSPACE_BOUNDS.minX,
      WORKSPACE_BOUNDS.maxX
    );

    const tY = clamp((0.82 - normPalmY) / (0.82 - 0.15), 0, 1);
    const anchorY =
      WORKSPACE_BOUNDS.minY +
      tY * (WORKSPACE_BOUNDS.maxY - WORKSPACE_BOUNDS.minY);

    // 3. Estimate Z depth from apparent palm scale (wrist #0 to middle MCP #9)
    // Aspect-normalized and tilt-compensated using metric worldLandmarks so pitching
    // the wrist to grab from above doesn't falsely push the hand backward in Z.
    const lm0 = landmarks[0];
    const lm9 = landmarks[9];
    const dx2d = (lm9.x - lm0.x) * videoAspect;
    const dy2d = lm9.y - lm0.y;
    const rawApparentScale = Math.hypot(dx2d, dy2d);

    const w0 = worldLandmarks[0];
    const w9 = worldLandmarks[9];
    const wDx = w9.x - w0.x;
    const wDy = w9.y - w0.y;
    const wDz = w9.z - w0.z;
    const worldLen3D = Math.hypot(wDx, wDy, wDz);
    const worldLen2D = Math.hypot(wDx, wDy);
    const cosTilt =
      worldLen3D > 0.03 ? clamp(worldLen2D / worldLen3D, 0.52, 1.0) : 1.0;

    const compensatedScale = rawApparentScale / cosTilt;
    // Larger apparent palm (closer to screen/camera) reaches forward into -Z;
    // Smaller apparent palm (closer to user's body) pulls back toward +Z.
    const rawZ = clamp(
      -((compensatedScale - NEUTRAL_PALM_SCALE) / PALM_SCALE_SPAN) * 0.6,
      WORKSPACE_BOUNDS.minZ,
      WORKSPACE_BOUNDS.maxZ
    );

    const anchorZ = smoothingEnabled
      ? slot.filters.depthFilter.filter(rawZ, timestampSec)
      : rawZ;

    if (!smoothingEnabled) {
      slot.filters.reset();
    }

    out.palmPosition.set(anchorX, anchorY, anchorZ);

    // 4. Add metric relative offsets (converted to right-handed Three.js coordinates)
    // MediaPipe worldLandmarks: +X right (raw image), +Y down, +Z away from camera.
    // Under mirror mode: (-dx, -dy, +dz) has det = +1 (proper rotation, right-handed).
    // Under unmirrored mode: (+dx, -dy, -dz) also has det = +1.
    for (let i = 0; i < 21; i++) {
      const w = worldLandmarks[i];
      const relX = isMirrored ? -(w.x - worldPalmX) : w.x - worldPalmX;
      const relY = -(w.y - worldPalmY);
      const relZ = isMirrored ? w.z - worldPalmZ : -(w.z - worldPalmZ);

      const targetX = anchorX + relX;
      const targetY = anchorY + relY;
      const targetZ = anchorZ + relZ;

      if (smoothingEnabled) {
        slot.filters.joints[i].filterInto(
          targetX,
          targetY,
          targetZ,
          timestampSec,
          out.joints[i]
        );
      } else {
        out.joints[i].set(targetX, targetY, targetZ);
      }
    }

    // 5. Metric pinch distance between thumb tip (#4) and index tip (#8)
    const wt4 = worldLandmarks[4];
    const wt8 = worldLandmarks[8];
    out.metricPinchDistance = Math.hypot(
      wt4.x - wt8.x,
      wt4.y - wt8.y,
      wt4.z - wt8.z
    );

    // 6. 3D pinch midpoint in workspace coordinates
    out.pinchMidpoint
      .copy(out.joints[4])
      .add(out.joints[8])
      .multiplyScalar(0.5);

    // 7. Orthonormal right-handed palm orientation quaternion
    this.tmpUp.subVectors(out.joints[9], out.joints[0]);
    this.tmpAcross.subVectors(out.joints[17], out.joints[5]);

    if (this.tmpUp.lengthSq() > 1e-8 && this.tmpAcross.lengthSq() > 1e-8) {
      this.tmpUp.normalize();
      this.tmpAcross.normalize();
      this.tmpZ.crossVectors(this.tmpAcross, this.tmpUp);

      if (this.tmpZ.lengthSq() > 1e-8) {
        this.tmpZ.normalize();
        this.tmpX.crossVectors(this.tmpUp, this.tmpZ).normalize();
        this.tmpBasis.makeBasis(this.tmpX, this.tmpUp, this.tmpZ);
        out.palmQuaternion.setFromRotationMatrix(this.tmpBasis);
      }
    }
  }
}

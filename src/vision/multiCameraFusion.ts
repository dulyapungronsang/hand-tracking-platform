import * as THREE from 'three';
import {
  HandWorkspaceMapper,
  WORKSPACE_BOUNDS,
  type HandSlotKey,
  type MappedHand3D,
} from '../scene/handMapping';
import type { CameraStreamEntry, RelayedHandFramePacket } from '../types/stream';
import type { Handedness, TrackedPose } from '../types/tracking';
import {
  HandLandmarkFilterBank,
  OneEuroFilter3D,
} from '../utils/oneEuroFilter';
import {
  composeEffectiveWorldMatrix,
  type CameraCalibration,
} from './calibration';

export interface FusedPoseLandmark3D {
  x: number;
  y: number;
  z: number;
  visibility: number;
}

export interface FusedPose3D {
  landmarks3D: FusedPoseLandmark3D[]; // 33 World-Space 3D points
  confidence: number;
  contributingCameras: string[];
}

export interface FusedHand {
  handedness: 'Left' | 'Right';
  landmarks3D: Array<{ x: number; y: number; z: number }>; // 21 World-Space 3D points
  confidence: number;
  contributingCameras: string[];
  pinchDistance: number; // metric distance between fused #4 and #8
}

export interface FusedHandFrame {
  timestamp: number;
  hands: FusedHand[];
  pose3D?: FusedPose3D;
  activeCameraCount: number;
}

export interface DebugCameraPose {
  cameraId: string;
  label: string;
  isReference: boolean;
  worldMatrix: THREE.Matrix4;
}

export interface DebugGhostHand {
  cameraId: string;
  handedness: Handedness;
  joints: THREE.Vector3[]; // 21 World-Space 3D points from this single camera
}

const MAX_PACKET_AGE_MS = 180;
const BORDER_MARGIN = 0.08; // < 0.08 or > 0.92 down-weighted
const OUTLIER_MAX_DEVIATION_METERS = 0.30;
const PHANTOM_HAND_OVERLAP_METERS = 0.14;
const HANDOFF_TAU_SEC = 0.095; // ~95ms exponential camera-set transition dampener
const POSE_HOLD_GRACE_MS = 120; // 120ms occlusion pose-hold grace window
const PALM_CENTER_INDICES = [0, 5, 9, 13, 17] as const;

interface CameraTransformCache {
  mapper: HandWorkspaceMapper;
  worldMatrix: THREE.Matrix4;
  transformedHands: Array<{
    handedness: Handedness;
    score: number;
    weight: number;
    worldPalm: THREE.Vector3;
    worldJoints: THREE.Vector3[];
  }>;
  transformedPoseJoints: THREE.Vector3[];
  poseVisibilities: Float32Array;
}

interface HandFusionSlotState {
  filterBank: HandLandmarkFilterBank;
  prevCameraSignature: string;
  handoffOffsets: THREE.Vector3[];
  smoothedJoints: THREE.Vector3[];
  lastValidSeenMs: number;
  lastConfidence: number;
  lastContributors: string[];
  mappedWorldHand: MappedHand3D;
}

function createCameraTransformCache(): CameraTransformCache {
  return {
    mapper: new HandWorkspaceMapper(),
    worldMatrix: new THREE.Matrix4(),
    transformedHands: Array.from({ length: 2 }, () => ({
      handedness: 'Right' as Handedness,
      score: 0,
      weight: 0,
      worldPalm: new THREE.Vector3(),
      worldJoints: Array.from({ length: 21 }, () => new THREE.Vector3()),
    })),
    transformedPoseJoints: Array.from({ length: 33 }, () => new THREE.Vector3()),
    poseVisibilities: new Float32Array(33),
  };
}

function clampVal(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

interface PoseCandidateObservation {
  cameraId: string;
  score: number;
  freshnessDecay: number;
  worldJoints: THREE.Vector3[];
  visibilities: Float32Array;
}

function createHandFusionSlot(handedness: Handedness): HandFusionSlotState {
  const slotKey: HandSlotKey = handedness === 'Left' ? 'Left' : 'Right';
  return {
    filterBank: new HandLandmarkFilterBank(),
    prevCameraSignature: '',
    handoffOffsets: Array.from({ length: 21 }, () => new THREE.Vector3()),
    smoothedJoints: Array.from({ length: 21 }, () => new THREE.Vector3()),
    lastValidSeenMs: -Infinity,
    lastConfidence: 0,
    lastContributors: [],
    mappedWorldHand: {
      slotKey,
      handedness,
      score: 0,
      joints: Array.from({ length: 21 }, () => new THREE.Vector3()),
      pinchMidpoint: new THREE.Vector3(),
      palmPosition: new THREE.Vector3(),
      palmQuaternion: new THREE.Quaternion(),
      metricPinchDistance: 1,
    },
  };
}

function computeBorderPenalty(
  landmarks2D: ReadonlyArray<{ x: number; y: number; z: number }>
): number {
  let px = 0;
  let py = 0;
  for (const idx of PALM_CENTER_INDICES) {
    px += landmarks2D[idx].x;
    py += landmarks2D[idx].y;
  }
  px /= PALM_CENTER_INDICES.length;
  py /= PALM_CENTER_INDICES.length;

  const minEdgeDist = Math.min(px, 1 - px, py, 1 - py);
  if (minEdgeDist >= BORDER_MARGIN) return 1.0;
  if (minEdgeDist <= 0) return 0.15;
  return Math.max(0.15, minEdgeDist / BORDER_MARGIN);
}

interface CandidateObservation {
  cameraId: string;
  handedness: Handedness;
  score: number;
  weight: number;
  worldPalm: THREE.Vector3;
  worldJoints: THREE.Vector3[];
}

/**
 * Real-time Confidence-Weighted Multi-Camera 3D Hand Fusion Engine.
 * Aligns calibrated camera observations into World Space, rejects spatial outliers,
 * dampens camera-set handoff transitions (~95ms), and bridges brief 120ms dropouts.
 */
export class MultiCameraFusionEngine {
  private readonly cameraCaches = new Map<string, CameraTransformCache>();
  private readonly slots: Record<Handedness, HandFusionSlotState> = {
    Left: createHandFusionSlot('Left'),
    Right: createHandFusionSlot('Right'),
  };

  private readonly mappedOutput: MappedHand3D[] = [];
  private readonly debugPoses: DebugCameraPose[] = [];
  private readonly debugGhosts: DebugGhostHand[] = [];

  private readonly rawBlended = Array.from(
    { length: 21 },
    () => new THREE.Vector3()
  );
  private readonly poseFilters = Array.from(
    { length: 33 },
    () => new OneEuroFilter3D({ minCutoff: 1.2, beta: 4.5, dCutoff: 1.0 })
  );
  private readonly singlePoseCache = createCameraTransformCache();
  private lastPoseSeenMs = -Infinity;
  private readonly filteredJoint = new THREE.Vector3();
  private readonly tmpUp = new THREE.Vector3();
  private readonly tmpAcross = new THREE.Vector3();
  private readonly tmpX = new THREE.Vector3();
  private readonly tmpZ = new THREE.Vector3();
  private readonly tmpBasis = new THREE.Matrix4();

  fuseFrame(
    streams: Map<string, CameraStreamEntry>,
    calibrations: Map<string, CameraCalibration>,
    referenceCameraId: string | null,
    nowMs: number,
    dtSec: number,
    videoAspect: number,
    smoothingEnabled: boolean,
    collectDebug: boolean
  ): {
    fusedFrame: FusedHandFrame;
    worldHands: MappedHand3D[];
    debugPoses: DebugCameraPose[];
    debugGhosts: DebugGhostHand[];
  } {
    this.mappedOutput.length = 0;
    this.debugPoses.length = 0;
    this.debugGhosts.length = 0;

    const leftCandidates: CandidateObservation[] = [];
    const rightCandidates: CandidateObservation[] = [];
    const poseCandidates: PoseCandidateObservation[] = [];
    let activeCameraCount = 0;
    let maxSingleCameraHandCount = 0;

    // Prune caches for disconnected cameras
    this.cameraCaches.forEach((_val, camId) => {
      if (!streams.has(camId)) {
        this.cameraCaches.delete(camId);
      }
    });

    // 1. Collect & transform fresh observations from all calibrated/reference cameras
    streams.forEach((entry, camId) => {
      const isRef = referenceCameraId !== null && camId === referenceCameraId;
      const cal = calibrations.get(camId);

      // Only include Reference Camera or cameras calibrated to the active Reference Camera
      const isCalibratedToRef =
        isRef ||
        Boolean(
          cal &&
            (!referenceCameraId || cal.referenceCameraId === referenceCameraId)
        );
      if (!isCalibratedToRef) return;

      let cache = this.cameraCaches.get(camId);
      if (!cache) {
        cache = createCameraTransformCache();
        this.cameraCaches.set(camId, cache);
      }

      if (isRef) {
        cache.worldMatrix.identity();
      } else if (cal) {
        composeEffectiveWorldMatrix(cal, cache.worldMatrix);
      }

      if (collectDebug && entry.status === 'ONLINE') {
        this.debugPoses.push({
          cameraId: camId,
          label: entry.label,
          isReference: isRef,
          worldMatrix: cache.worldMatrix,
        });
      }

      if (entry.status === 'STALE' || !entry.lastPacket) return;
      const ageMs = nowMs - entry.lastReceivedAt;
      if (ageMs > MAX_PACKET_AGE_MS || ageMs < -50) return;

      activeCameraCount += 1;

      const packet = entry.lastPacket;
      if (packet.hands.length === 0 && !packet.pose) return;
      if (packet.hands.length > maxSingleCameraHandCount) {
        maxSingleCameraHandCount = packet.hands.length;
      }

      const isMirrored =
        typeof packet.isMirrored === 'boolean' ? packet.isMirrored : true;
      const localHands =
        packet.hands.length > 0
          ? cache.mapper.mapPacket(packet, isMirrored, videoAspect, false)
          : [];

      const freshnessDecay = Math.max(0.05, 1 - ageMs / MAX_PACKET_AGE_MS);

      // Map & transform optional 33-landmark body pose into shared World Space
      if (
        packet.pose &&
        packet.pose.landmarks.length >= 33 &&
        packet.pose.worldLandmarks.length >= 33
      ) {
        this.mapPoseToCameraWorld(
          packet.pose,
          localHands,
          isMirrored,
          videoAspect,
          cache.worldMatrix,
          cache.transformedPoseJoints,
          cache.poseVisibilities
        );
        poseCandidates.push({
          cameraId: camId,
          score: packet.pose.score,
          freshnessDecay,
          worldJoints: cache.transformedPoseJoints,
          visibilities: cache.poseVisibilities,
        });
      }

      for (let h = 0; h < localHands.length && h < 2; h++) {
        const localHand = localHands[h];
        const rawHand = packet.hands[h];
        if (!rawHand || rawHand.landmarks.length < 21) continue;

        const borderPenalty = computeBorderPenalty(rawHand.landmarks);
        const weight =
          localHand.score * localHand.score * freshnessDecay * borderPenalty;
        if (weight <= 1e-5) continue;

        const tHand = cache.transformedHands[h];
        tHand.handedness = localHand.handedness;
        tHand.score = localHand.score;
        tHand.weight = weight;

        tHand.worldPalm.set(0, 0, 0);
        for (let j = 0; j < 21; j++) {
          tHand.worldJoints[j]
            .copy(localHand.joints[j])
            .applyMatrix4(cache.worldMatrix);
        }
        for (const pIdx of PALM_CENTER_INDICES) {
          tHand.worldPalm.add(tHand.worldJoints[pIdx]);
        }
        tHand.worldPalm.multiplyScalar(1 / PALM_CENTER_INDICES.length);

        const obs: CandidateObservation = {
          cameraId: camId,
          handedness: tHand.handedness,
          score: tHand.score,
          weight: tHand.weight,
          worldPalm: tHand.worldPalm,
          worldJoints: tHand.worldJoints,
        };

        if (tHand.handedness === 'Left') {
          leftCandidates.push(obs);
        } else {
          rightCandidates.push(obs);
        }

        if (collectDebug) {
          this.debugGhosts.push({
            cameraId: camId,
            handedness: tHand.handedness,
            joints: tHand.worldJoints,
          });
        }
      }
    });

    // Cross-handedness duplicate guard: if only 1 hand is visible to any single camera,
    // prevent a steep side-angle camera's Left/Right label flip from spawning a second ghost hand
    // on top of the consensus hand (< 0.14m apart).
    if (
      maxSingleCameraHandCount === 1 &&
      leftCandidates.length > 0 &&
      rightCandidates.length > 0
    ) {
      const topLeft = this.findHighestWeight(leftCandidates);
      const topRight = this.findHighestWeight(rightCandidates);
      if (
        topLeft &&
        topRight &&
        topLeft.worldPalm.distanceTo(topRight.worldPalm) <
          PHANTOM_HAND_OVERLAP_METERS
      ) {
        if (topRight.weight >= topLeft.weight) {
          leftCandidates.length = 0;
        } else {
          rightCandidates.length = 0;
        }
      }
    }

    const fusedHands: FusedHand[] = [];
    const nowSec = nowMs * 0.001;

    for (const handedness of ['Left', 'Right'] as const) {
      const candidates =
        handedness === 'Left' ? leftCandidates : rightCandidates;
      const fused = this.processHandBucket(
        handedness,
        candidates,
        nowMs,
        nowSec,
        dtSec,
        smoothingEnabled
      );
      if (fused) {
        fusedHands.push(fused);
      }
    }

    const fusedPose = this.fusePoseCandidates(
      poseCandidates,
      nowMs,
      nowSec,
      smoothingEnabled
    );

    return {
      fusedFrame: {
        timestamp: nowMs,
        hands: fusedHands,
        pose3D: fusedPose,
        activeCameraCount,
      },
      worldHands: this.mappedOutput,
      debugPoses: this.debugPoses,
      debugGhosts: this.debugGhosts,
    };
  }

  /**
   * Single-camera pose mapping fallback for AUTO / MANUAL modes.
   */
  mapSingleCameraPose(
    packet: RelayedHandFramePacket,
    localHands: readonly MappedHand3D[],
    isMirrored: boolean,
    videoAspect: number,
    nowMs: number,
    smoothingEnabled: boolean
  ): FusedPose3D | undefined {
    if (
      !packet.pose ||
      packet.pose.landmarks.length < 33 ||
      packet.pose.worldLandmarks.length < 33
    ) {
      return undefined;
    }

    this.singlePoseCache.worldMatrix.identity();
    this.mapPoseToCameraWorld(
      packet.pose,
      localHands,
      isMirrored,
      videoAspect,
      this.singlePoseCache.worldMatrix,
      this.singlePoseCache.transformedPoseJoints,
      this.singlePoseCache.poseVisibilities
    );

    return this.fusePoseCandidates(
      [
        {
          cameraId: packet.cameraId,
          score: packet.pose.score,
          freshnessDecay: 1,
          worldJoints: this.singlePoseCache.transformedPoseJoints,
          visibilities: this.singlePoseCache.poseVisibilities,
        },
      ],
      nowMs,
      nowMs * 0.001,
      smoothingEnabled
    );
  }

  reset(): void {
    for (const h of ['Left', 'Right'] as const) {
      const slot = this.slots[h];
      slot.filterBank.reset();
      slot.prevCameraSignature = '';
      slot.lastValidSeenMs = -Infinity;
      for (let i = 0; i < 21; i++) {
        slot.handoffOffsets[i].set(0, 0, 0);
      }
    }
    for (let i = 0; i < this.poseFilters.length; i++) {
      this.poseFilters[i].reset();
    }
    this.lastPoseSeenMs = -Infinity;
  }

  private mapPoseToCameraWorld(
    pose: TrackedPose,
    localHands: readonly MappedHand3D[],
    isMirrored: boolean,
    videoAspect: number,
    worldMatrix: THREE.Matrix4,
    outJoints: THREE.Vector3[],
    outVisibilities: Float32Array
  ): void {
    const lm11 = pose.landmarks[11];
    const lm12 = pose.landmarks[12];
    const w11 = pose.worldLandmarks[11];
    const w12 = pose.worldLandmarks[12];

    const normShoulderX = (lm11.x + lm12.x) * 0.5;
    const normShoulderY = (lm11.y + lm12.y) * 0.5;
    const worldShoulderX = (w11.x + w12.x) * 0.5;
    const worldShoulderY = (w11.y + w12.y) * 0.5;
    const worldShoulderZ = (w11.z + w12.z) * 0.5;

    const screenU = isMirrored ? 1 - normShoulderX : normShoulderX;
    let anchorX = clampVal((screenU - 0.5) / 0.38, -1.25, 1.25);

    const tY = clampVal((0.82 - normShoulderY) / (0.82 - 0.15), -0.15, 1.25);
    let anchorY =
      WORKSPACE_BOUNDS.minY +
      tY * (WORKSPACE_BOUNDS.maxY - WORKSPACE_BOUNDS.minY);

    // Estimate Z depth from apparent shoulder span (shoulder width ~3.6x palm scale)
    const aspect =
      Number.isFinite(videoAspect) && videoAspect > 0.2 ? videoAspect : 4 / 3;
    const shoulderSpan2D = Math.hypot(
      (lm12.x - lm11.x) * aspect,
      lm12.y - lm11.y
    );
    const equivPalmScale = shoulderSpan2D / 3.6;
    let anchorZ = clampVal(
      -((equivPalmScale - 0.23) / 0.13) * 0.6 + 0.18,
      -0.75,
      0.75
    );

    // If a hand is simultaneously tracked in this camera, gently couple body wrist to hand wrist
    for (let h = 0; h < localHands.length; h++) {
      const hand = localHands[h];
      // Note: In mirrored egocentric view, MediaPipe Pose #15/#16 aligns by wrist proximity
      const p15 = pose.worldLandmarks[15];
      const p16 = pose.worldLandmarks[16];
      const v15 = pose.landmarks[15]?.visibility ?? 0;
      const v16 = pose.landmarks[16]?.visibility ?? 0;

      const rel15X = isMirrored
        ? -(p15.x - worldShoulderX)
        : p15.x - worldShoulderX;
      const rel16X = isMirrored
        ? -(p16.x - worldShoulderX)
        : p16.x - worldShoulderX;

      const dist15 = Math.abs(anchorX + rel15X - hand.joints[0].x);
      const dist16 = Math.abs(anchorX + rel16X - hand.joints[0].x);
      const use15 = dist15 <= dist16;
      const chosenVis = use15 ? v15 : v16;
      const chosenW = use15 ? p15 : p16;

      if (chosenVis >= 0.5) {
        const relX = isMirrored
          ? -(chosenW.x - worldShoulderX)
          : chosenW.x - worldShoulderX;
        const relY = -(chosenW.y - worldShoulderY);
        const relZ = isMirrored
          ? chosenW.z - worldShoulderZ
          : -(chosenW.z - worldShoulderZ);

        anchorX = anchorX * 0.35 + (hand.joints[0].x - relX) * 0.65;
        anchorY = anchorY * 0.35 + (hand.joints[0].y - relY) * 0.65;
        anchorZ = anchorZ * 0.25 + (hand.joints[0].z - relZ) * 0.75;
        break;
      }
    }

    for (let i = 0; i < 33; i++) {
      const w = pose.worldLandmarks[i];
      const relX = isMirrored
        ? -(w.x - worldShoulderX)
        : w.x - worldShoulderX;
      const relY = -(w.y - worldShoulderY);
      const relZ = isMirrored
        ? w.z - worldShoulderZ
        : -(w.z - worldShoulderZ);

      outJoints[i]
        .set(anchorX + relX, anchorY + relY, anchorZ + relZ)
        .applyMatrix4(worldMatrix);
      outVisibilities[i] = pose.landmarks[i]?.visibility ?? 0;
    }
  }

  private fusePoseCandidates(
    candidates: readonly PoseCandidateObservation[],
    nowMs: number,
    nowSec: number,
    smoothingEnabled: boolean
  ): FusedPose3D | undefined {
    if (candidates.length === 0) {
      if (nowMs - this.lastPoseSeenMs > 300) {
        for (let i = 0; i < 33; i++) {
          this.poseFilters[i].reset();
        }
      }
      return undefined;
    }

    if (!smoothingEnabled || nowMs - this.lastPoseSeenMs > 350) {
      for (let i = 0; i < 33; i++) {
        this.poseFilters[i].reset();
      }
    }
    this.lastPoseSeenMs = nowMs;

    const landmarks3D: FusedPoseLandmark3D[] = new Array(33);
    let confSum = 0;
    let confWeight = 0;
    const contributors: string[] = [];

    for (let c = 0; c < candidates.length; c++) {
      contributors.push(candidates[c].cameraId);
      const cw = candidates[c].score * candidates[c].freshnessDecay;
      confSum += candidates[c].score * cw;
      confWeight += cw;
    }

    for (let i = 0; i < 33; i++) {
      let wx = 0;
      let wy = 0;
      let wz = 0;
      let wSum = 0;
      let maxVis = 0;

      for (let c = 0; c < candidates.length; c++) {
        const obs = candidates[c];
        const vis = obs.visibilities[i];
        if (vis > maxVis) maxVis = vis;
        const w =
          Math.max(0.02, obs.score * vis) *
          Math.max(0.02, obs.score * vis) *
          obs.freshnessDecay;
        const pt = obs.worldJoints[i];
        wx += pt.x * w;
        wy += pt.y * w;
        wz += pt.z * w;
        wSum += w;
      }

      const bx = wSum > 1e-6 ? wx / wSum : candidates[0].worldJoints[i].x;
      const by = wSum > 1e-6 ? wy / wSum : candidates[0].worldJoints[i].y;
      const bz = wSum > 1e-6 ? wz / wSum : candidates[0].worldJoints[i].z;

      if (smoothingEnabled) {
        this.poseFilters[i].filterInto(
          bx,
          by,
          bz,
          nowSec,
          this.filteredJoint
        );
      } else {
        this.filteredJoint.set(bx, by, bz);
      }

      landmarks3D[i] = {
        x: this.filteredJoint.x,
        y: this.filteredJoint.y,
        z: this.filteredJoint.z,
        visibility: maxVis,
      };
    }

    return {
      landmarks3D,
      confidence: confWeight > 1e-6 ? confSum / confWeight : candidates[0].score,
      contributingCameras: contributors,
    };
  }

  private findHighestWeight(
    list: readonly CandidateObservation[]
  ): CandidateObservation | null {
    let best: CandidateObservation | null = null;
    for (let i = 0; i < list.length; i++) {
      if (!best || list[i].weight > best.weight) {
        best = list[i];
      }
    }
    return best;
  }

  private processHandBucket(
    handedness: Handedness,
    candidates: readonly CandidateObservation[],
    nowMs: number,
    nowSec: number,
    dtSec: number,
    smoothingEnabled: boolean
  ): FusedHand | null {
    const slot = this.slots[handedness];
    const leader = this.findHighestWeight(candidates);

    // 120ms pose-hold grace window if all cameras momentarily lose sight during fast rotation
    if (!leader) {
      const missingMs = nowMs - slot.lastValidSeenMs;
      if (missingMs <= POSE_HOLD_GRACE_MS) {
        this.populateMappedWorldHand(slot, slot.lastConfidence);
        this.mappedOutput.push(slot.mappedWorldHand);
        return this.buildFusedHandOutput(
          handedness,
          slot,
          slot.lastConfidence,
          []
        );
      }

      if (missingMs > 250) {
        slot.filterBank.reset();
        slot.prevCameraSignature = '';
        for (let i = 0; i < 21; i++) {
          slot.handoffOffsets[i].set(0, 0, 0);
        }
      }
      return null;
    }

    // Outlier Guard: exclude any camera deviating > 0.30 units from highest-weight consensus
    let totalWeight = 0;
    let weightedScoreSum = 0;
    const contributors: string[] = [];

    for (let j = 0; j < 21; j++) {
      this.rawBlended[j].set(0, 0, 0);
    }

    for (let i = 0; i < candidates.length; i++) {
      const obs = candidates[i];
      if (
        obs !== leader &&
        obs.worldPalm.distanceTo(leader.worldPalm) >
          OUTLIER_MAX_DEVIATION_METERS
      ) {
        continue;
      }

      totalWeight += obs.weight;
      weightedScoreSum += obs.score * obs.weight;
      contributors.push(obs.cameraId);

      for (let j = 0; j < 21; j++) {
        this.rawBlended[j].addScaledVector(obs.worldJoints[j], obs.weight);
      }
    }

    if (totalWeight <= 1e-6) return null;

    const invWeight = 1 / totalWeight;
    for (let j = 0; j < 21; j++) {
      this.rawBlended[j].multiplyScalar(invWeight);
    }

    contributors.sort();
    const signature = contributors.join('|');
    const wasRecentlyTracked = nowMs - slot.lastValidSeenMs <= 220;
    const cameraSetChanged =
      wasRecentlyTracked &&
      slot.prevCameraSignature !== '' &&
      slot.prevCameraSignature !== signature;

    const handoffDecay = Math.exp(-Math.max(dtSec, 0.001) / HANDOFF_TAU_SEC);

    if (!smoothingEnabled) {
      slot.filterBank.reset();
    }

    for (let j = 0; j < 21; j++) {
      const rawPt = this.rawBlended[j];
      if (smoothingEnabled) {
        slot.filterBank.joints[j].filterInto(
          rawPt.x,
          rawPt.y,
          rawPt.z,
          nowSec,
          this.filteredJoint
        );
      } else {
        this.filteredJoint.copy(rawPt);
      }

      if (cameraSetChanged) {
        // Capture continuity delta so changing contributing camera set produces zero snap
        slot.handoffOffsets[j].subVectors(
          slot.smoothedJoints[j],
          this.filteredJoint
        );
      } else {
        slot.handoffOffsets[j].multiplyScalar(handoffDecay);
      }

      slot.smoothedJoints[j]
        .copy(this.filteredJoint)
        .add(slot.handoffOffsets[j]);
    }

    const blendedConfidence = weightedScoreSum * invWeight;
    slot.prevCameraSignature = signature;
    slot.lastValidSeenMs = nowMs;
    slot.lastConfidence = blendedConfidence;
    slot.lastContributors = contributors;

    this.populateMappedWorldHand(slot, blendedConfidence);
    this.mappedOutput.push(slot.mappedWorldHand);

    return this.buildFusedHandOutput(
      handedness,
      slot,
      blendedConfidence,
      contributors
    );
  }

  private populateMappedWorldHand(
    slot: HandFusionSlotState,
    confidence: number
  ): void {
    const out = slot.mappedWorldHand;
    out.score = confidence;

    out.palmPosition.set(0, 0, 0);
    for (let j = 0; j < 21; j++) {
      out.joints[j].copy(slot.smoothedJoints[j]);
    }
    for (const idx of PALM_CENTER_INDICES) {
      out.palmPosition.add(out.joints[idx]);
    }
    out.palmPosition.multiplyScalar(1 / PALM_CENTER_INDICES.length);

    // Metric pinch distance directly between fused World-Space #4 and #8
    out.metricPinchDistance = out.joints[4].distanceTo(out.joints[8]);

    // 3D pinch midpoint
    out.pinchMidpoint
      .copy(out.joints[4])
      .add(out.joints[8])
      .multiplyScalar(0.5);

    // Orthonormal right-handed palm orientation quaternion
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

  private buildFusedHandOutput(
    handedness: Handedness,
    slot: HandFusionSlotState,
    confidence: number,
    contributingCameras: string[]
  ): FusedHand {
    return {
      handedness,
      landmarks3D: slot.smoothedJoints.map((pt) => ({
        x: pt.x,
        y: pt.y,
        z: pt.z,
      })),
      confidence,
      contributingCameras,
      pinchDistance: slot.mappedWorldHand.metricPinchDistance,
    };
  }
}

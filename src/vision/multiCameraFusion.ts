import * as THREE from 'three';
import {
  HandWorkspaceMapper,
  WORKSPACE_BOUNDS,
  type HandSlotKey,
  type MappedHand3D,
} from '../scene/handMapping';
import type {
  CameraStreamEntry,
  FilterMode,
  RelayedHandFramePacket,
  SyncTelemetrySnapshot,
} from '../types/stream';
import {
  EpipolarGeometryCache,
  filterObservationsEpipolar,
  resolveHandednessSwapsEpipolar,
  type EpipolarCameraView,
} from './epipolarFilter';
import { AdaptiveKalmanFilter3D } from './kalmanFilter3D';
import {
  computeAdaptiveSyncDelayMs,
  type TemporalSyncBuffer,
} from './temporalSync';
import type {
  BodyBoneProfile,
  BoneCalibrationController,
} from './boneCalibration';
import {
  FootGroundingSolver,
  type GroundingMode,
} from './footGrounding';
import {
  WholeBodyIKSolver,
  type SolvedBodyPose,
} from './wholeBodyIK';
import {
  ObjectFusionEngine,
  type TrackedObject3D,
} from './objectFusion';
import type {
  FaceTrackingData,
  Handedness,
  TrackedPose,
} from '../types/tracking';
import {
  HandLandmarkFilterBank,
  OneEuroFilter,
  OneEuroFilter3D,
} from '../utils/oneEuroFilter';
import type { CameraIntrinsics } from './arucoDetector';
import {
  composeEffectiveWorldMatrix,
  type CameraCalibration,
} from './calibration';
import type { DistortionCoeffs } from './lensCalibration';
import {
  applyHandIK,
  createHandIKBoneState,
  type HandIKBoneState,
} from './handIK';
import {
  triangulateHand21,
  triangulatePoint3D,
  type CameraHandObservation2D,
  type RayObservation2D,
} from './triangulation';

export interface FusedPoseLandmark3D {
  x: number;
  y: number;
  z: number;
  visibility: number;
  normY?: number;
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
  triangulated?: boolean;
  triangulationErrorMeters?: number;
}

export interface FusedFace3D {
  score: number;
  headPose: {
    position: [number, number, number];
    quaternion: [number, number, number, number];
  };
  blendshapes: number[]; // 52 smoothed [0..1] ARKit blendshapes
  landmarks3D?: Array<{ x: number; y: number; z: number }>; // optional 478 World-Space points
  contributingCameras: string[];
}

export interface FusedHandFrame {
  timestamp: number;
  hands: FusedHand[];
  pose3D?: FusedPose3D;
  face3D?: FusedFace3D;
  solvedBody?: SolvedBodyPose;
  trackedObjects3D?: TrackedObject3D[];
  activeCameraCount: number;
  meanTriangulationErrorMeters?: number | null;
  syncTelemetry?: SyncTelemetrySnapshot;
}

export interface Phase14BodyIKOptions {
  wholeBodyIKEnabled?: boolean;
  wristStitchEnabled?: boolean;
  groundingMode?: GroundingMode;
  boneProfile?: BodyBoneProfile;
  boneCalibrator?: BoneCalibrationController | null;
}

export interface Phase13FusionOptions {
  temporalSync?: TemporalSyncBuffer | null;
  temporalSyncEnabled?: boolean;
  epipolarFilterEnabled?: boolean;
  filterMode?: FilterMode;
  syncDelayMode?: 'AUTO' | 'MANUAL';
  syncDelayManualMs?: number;
  epipolarThresholdPx?: number;
}

export interface DebugCameraPose {
  cameraId: string;
  label: string;
  isReference: boolean;
  isAruco?: boolean;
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
  ikBoneState: HandIKBoneState;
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
  isAruco?: boolean;
  extrinsic?: THREE.Matrix4;
  intrinsics?: CameraIntrinsics;
  rawLandmarks2D?: ReadonlyArray<{
    x: number;
    y: number;
    z: number;
    visibility: number;
  }>;
}

interface FaceCandidateObservation {
  cameraId: string;
  face: FaceTrackingData;
  weight: number;
}

function computeFaceFrontalityWeight(face: FaceTrackingData): number {
  const [qx, qy, qz, qw] = face.headPose.quaternion;
  // Forward vector z-component from head quaternion: 1 - 2*(x^2 + y^2)
  const forwardZ = Math.abs(1 - 2 * (qx * qx + qy * qy + 0 * qz * qw));
  return Math.max(0.25, Math.min(1.0, forwardZ));
}

function createHandFusionSlot(handedness: Handedness): HandFusionSlotState {
  const slotKey: HandSlotKey = handedness === 'Left' ? 'Left' : 'Right';
  return {
    filterBank: new HandLandmarkFilterBank(),
    ikBoneState: createHandIKBoneState(),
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
  isAruco: boolean;
  extrinsic?: THREE.Matrix4;
  intrinsics?: CameraIntrinsics;
  distortion?: DistortionCoeffs;
  rawLandmarks2D?: ReadonlyArray<{ x: number; y: number; z: number }>;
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
  private readonly triangulatedPts = Array.from(
    { length: 21 },
    () => new THREE.Vector3()
  );
  private readonly poseFilters = Array.from(
    { length: 33 },
    () => new OneEuroFilter3D({ minCutoff: 1.2, beta: 4.5, dCutoff: 1.0 })
  );
  private readonly blendshapeFilters = Array.from(
    { length: 52 },
    () => new OneEuroFilter({ minCutoff: 2.2, beta: 6.0, dCutoff: 1.0 })
  );
  private readonly smoothedFacePos = new THREE.Vector3(0, 0.9, -0.35);
  private readonly smoothedFaceQuat = new THREE.Quaternion();
  private lastFaceSeenMs = -Infinity;
  private readonly singlePoseCache = createCameraTransformCache();
  private lastPoseSeenMs = -Infinity;
  private readonly filteredJoint = new THREE.Vector3();
  private readonly epipolarCache = new EpipolarGeometryCache();
  private readonly kalmanFilter = new AdaptiveKalmanFilter3D();
  private readonly footGrounding = new FootGroundingSolver();
  private readonly wholeBodyIK = new WholeBodyIKSolver();
  private readonly objectFusion = new ObjectFusionEngine();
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
    collectDebug: boolean,
    triangulationEnabled = true,
    ikEnabled = true,
    undistortEnabled = true,
    phase13?: Phase13FusionOptions,
    phase14?: Phase14BodyIKOptions
  ): {
    fusedFrame: FusedHandFrame;
    worldHands: MappedHand3D[];
    debugPoses: DebugCameraPose[];
    debugGhosts: DebugGhostHand[];
  } {
    this.mappedOutput.length = 0;
    this.debugPoses.length = 0;
    this.debugGhosts.length = 0;

    const temporalSync = phase13?.temporalSync ?? null;
    const temporalSyncEnabled = phase13?.temporalSyncEnabled ?? false;
    const epipolarEnabled = phase13?.epipolarFilterEnabled ?? true;
    const filterMode: FilterMode = phase13?.filterMode ?? 'KALMAN_3D';
    const epipolarThresholdPx = phase13?.epipolarThresholdPx ?? 15;

    let syncSpreadMs = 0;
    let epipolarRejectedCount = 0;
    let handednessSwapsFixed = 0;
    let epipolarErrSum = 0;
    let epipolarErrGroups = 0;
    let kalmanGatedCount = 0;

    let syncedMap: Map<string, { packet: RelayedHandFramePacket; weightMultiplier: number }> | null = null;
    if (temporalSyncEnabled && temporalSync) {
      let maxHalfRtt = 0;
      streams.forEach((s, cid) => {
        if (s.status === 'ONLINE' && !s.isLocal) {
          const hr = temporalSync.clockEstimator.getHalfRttMs(cid);
          if (hr > maxHalfRtt) maxHalfRtt = hr;
        }
      });
      const delayMs =
        phase13?.syncDelayMode === 'MANUAL' &&
        typeof phase13.syncDelayManualMs === 'number'
          ? phase13.syncDelayManualMs
          : computeAdaptiveSyncDelayMs(maxHalfRtt);
      const tTargetMs = Date.now() - delayMs;
      const syncRes = temporalSync.sampleSynchronizedFrames(tTargetMs, MAX_PACKET_AGE_MS);
      syncSpreadMs = syncRes.syncSpreadMs;
      syncedMap = syncRes.samples;
    }

    if (epipolarEnabled && calibrations.size >= 2) {
      this.epipolarCache.updateFromCalibrations(calibrations);
    }

    const leftCandidates: CandidateObservation[] = [];
    const rightCandidates: CandidateObservation[] = [];
    const poseCandidates: PoseCandidateObservation[] = [];
    const faceCandidates: FaceCandidateObservation[] = [];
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
      const cal = calibrations.get(camId);
      const isArucoCal = Boolean(
        cal &&
          (cal.method === 'ARUCO' || cal.method === 'CHARUCO_BA') &&
          cal.intrinsics
      );
      const isRef =
        !isArucoCal && referenceCameraId !== null && camId === referenceCameraId;

      // Include any ArUco-calibrated camera (shared Table Origin) OR Reference/Palm-calibrated cameras
      const isCalibratedToWorld =
        isArucoCal ||
        isRef ||
        Boolean(
          cal &&
            (!referenceCameraId || cal.referenceCameraId === referenceCameraId)
        );
      if (!isCalibratedToWorld) return;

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
          isAruco: isArucoCal,
          worldMatrix: cache.worldMatrix,
        });
      }

      if (entry.status === 'STALE' || !entry.lastPacket) return;
      const ageMs = nowMs - entry.lastReceivedAt;
      if (ageMs > MAX_PACKET_AGE_MS || ageMs < -50) return;

      activeCameraCount += 1;

      const syncedSample = syncedMap?.get(camId);
      const packet = syncedSample?.packet ?? entry.lastPacket;
      const syncWeightMult = syncedSample?.weightMultiplier ?? 1.0;
      if (packet.hands.length === 0 && !packet.pose && !packet.face) return;

      if (packet.hands.length > maxSingleCameraHandCount) {
        maxSingleCameraHandCount = packet.hands.length;
      }

      const isMirrored =
        typeof packet.isMirrored === 'boolean' ? packet.isMirrored : true;
      const localHands =
        !isArucoCal && packet.hands.length > 0
          ? cache.mapper.mapPacket(packet, isMirrored, videoAspect, false)
          : [];

      const freshnessDecay =
        Math.max(0.05, 1 - ageMs / MAX_PACKET_AGE_MS) * syncWeightMult;

      if (packet.face && packet.face.blendshapes.length >= 52) {
        const frontality = computeFaceFrontalityWeight(packet.face);
        const fWeight =
          Math.max(0.05, packet.face.score * packet.face.score) *
          freshnessDecay *
          frontality;
        faceCandidates.push({
          cameraId: camId,
          face: packet.face,
          weight: fWeight,
        });
      }

      // Map & transform optional 33-landmark body pose into shared World Space
      if (
        packet.pose &&
        packet.pose.landmarks.length >= 33 &&
        packet.pose.worldLandmarks.length >= 33
      ) {
        if (isArucoCal && cal?.intrinsics) {
          this.mapArucoPinholePoseToWorld(
            packet.pose,
            cal.intrinsics,
            cache.worldMatrix,
            cache.transformedPoseJoints,
            cache.poseVisibilities
          );
        } else {
          this.mapPoseToCameraWorld(
            packet.pose,
            localHands,
            isMirrored,
            videoAspect,
            cache.worldMatrix,
            cache.transformedPoseJoints,
            cache.poseVisibilities
          );
        }
        poseCandidates.push({
          cameraId: camId,
          score: packet.pose.score,
          freshnessDecay,
          worldJoints: cache.transformedPoseJoints,
          visibilities: cache.poseVisibilities,
          isAruco: isArucoCal,
          extrinsic: cache.worldMatrix,
          intrinsics: cal?.intrinsics,
          rawLandmarks2D: packet.pose.landmarks,
        });
      }

      const handLoopCount = Math.min(2, packet.hands.length);
      for (let h = 0; h < handLoopCount; h++) {
        const rawHand = packet.hands[h];
        if (
          !rawHand ||
          rawHand.landmarks.length < 21 ||
          rawHand.worldLandmarks.length < 21
        ) {
          continue;
        }

        const borderPenalty = computeBorderPenalty(rawHand.landmarks);
        const weight =
          rawHand.score * rawHand.score * freshnessDecay * borderPenalty;
        if (weight <= 1e-5) continue;

        const tHand = cache.transformedHands[h];
        tHand.handedness = rawHand.handedness;
        tHand.score = rawHand.score;
        tHand.weight = weight;

        if (isArucoCal && cal?.intrinsics) {
          this.mapArucoPinholeHandToWorld(
            rawHand.landmarks,
            rawHand.worldLandmarks,
            cal.intrinsics,
            cache.worldMatrix,
            tHand.worldJoints
          );
        } else {
          const localHand = localHands[h];
          if (!localHand) continue;
          tHand.handedness = localHand.handedness;
          for (let j = 0; j < 21; j++) {
            tHand.worldJoints[j]
              .copy(localHand.joints[j])
              .applyMatrix4(cache.worldMatrix);
          }
        }

        tHand.worldPalm.set(0, 0, 0);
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
          isAruco: isArucoCal,
          extrinsic: cache.worldMatrix,
          intrinsics: cal?.intrinsics,
          distortion: cal?.distortion,
          rawLandmarks2D: rawHand.landmarks,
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

    // Phase 13 Stage A: Epipolar handedness swap recovery across calibrated camera pairs
    let finalLeftCandidates = leftCandidates;
    let finalRightCandidates = rightCandidates;
    if (epipolarEnabled && calibrations.size >= 2 && (leftCandidates.length > 0 || rightCandidates.length > 0)) {
      const toEpiView = (c: CandidateObservation): EpipolarCameraView | null => {
        if (!c.isAruco || !c.intrinsics || !c.rawLandmarks2D || c.rawLandmarks2D.length < 21) {
          return null;
        }
        return {
          cameraId: c.cameraId,
          handedness: c.handedness,
          score: c.score,
          weight: c.weight,
          intrinsics: c.intrinsics,
          distortion: c.distortion,
          undistortEnabled,
          landmarks2D: c.rawLandmarks2D,
        };
      };
      const leftEpi = leftCandidates.map(toEpiView).filter((v): v is EpipolarCameraView => v !== null);
      const rightEpi = rightCandidates.map(toEpiView).filter((v): v is EpipolarCameraView => v !== null);
      if (leftEpi.length + rightEpi.length >= 2) {
        const swapRes = resolveHandednessSwapsEpipolar(leftEpi, rightEpi, this.epipolarCache);
        if (swapRes.handednessSwapsFixed > 0) {
          handednessSwapsFixed = swapRes.handednessSwapsFixed;
          const swappedToRight = new Set(
            swapRes.rightViews
              .filter((v) => leftCandidates.some((c) => c.cameraId === v.cameraId))
              .map((v) => v.cameraId)
          );
          const swappedToLeft = new Set(
            swapRes.leftViews
              .filter((v) => rightCandidates.some((c) => c.cameraId === v.cameraId))
              .map((v) => v.cameraId)
          );
          const nextL: CandidateObservation[] = [];
          const nextR: CandidateObservation[] = [];
          for (const c of leftCandidates) {
            if (swappedToRight.has(c.cameraId)) nextR.push({ ...c, handedness: 'Right' });
            else nextL.push(c);
          }
          for (const c of rightCandidates) {
            if (swappedToLeft.has(c.cameraId)) nextL.push({ ...c, handedness: 'Left' });
            else nextR.push(c);
          }
          finalLeftCandidates = nextL;
          finalRightCandidates = nextR;
        }
      }
    }

    const fusedHands: FusedHand[] = [];
    const nowSec = nowMs * 0.001;
    let triErrSum = 0;
    let triHandCount = 0;

    for (const handedness of ['Left', 'Right'] as const) {
      const candidates =
        handedness === 'Left' ? finalLeftCandidates : finalRightCandidates;
      const bucketEpi =
        epipolarEnabled && calibrations.size >= 2
          ? this.runStageBEpipolar(candidates, epipolarThresholdPx, undistortEnabled)
          : null;
      if (bucketEpi) {
        epipolarRejectedCount += bucketEpi.epipolarRejectedCount;
        if (bucketEpi.meanEpipolarErrorPx > 0) {
          epipolarErrSum += bucketEpi.meanEpipolarErrorPx;
          epipolarErrGroups += 1;
        }
      }

      const fused = this.processHandBucket(
        handedness,
        candidates,
        nowMs,
        nowSec,
        dtSec,
        smoothingEnabled,
        triangulationEnabled,
        ikEnabled,
        undistortEnabled,
        filterMode,
        bucketEpi?.allowedByLandmark ?? null
      );
      if (fused) {
        if (filterMode === 'KALMAN_3D' && smoothingEnabled) {
          kalmanGatedCount += this.kalmanFilter.filterHand(handedness, fused.landmarks3D, nowMs, {
            confidence: fused.confidence,
            contributingCameras: fused.contributingCameras.length,
            triangulationErrorMeters: fused.triangulationErrorMeters,
          });
          const slot = this.slots[handedness];
          for (let j = 0; j < 21; j++) {
            slot.smoothedJoints[j].set(
              fused.landmarks3D[j].x,
              fused.landmarks3D[j].y,
              fused.landmarks3D[j].z
            );
          }
          this.populateMappedWorldHand(slot, fused.confidence);
        }
        fusedHands.push(fused);
        if (
          fused.triangulated &&
          typeof fused.triangulationErrorMeters === 'number'
        ) {
          triErrSum += fused.triangulationErrorMeters;
          triHandCount += 1;
        }
      }
    }

    const fusedPose = this.fusePoseCandidates(
      poseCandidates,
      nowMs,
      nowSec,
      smoothingEnabled,
      triangulationEnabled
    );

    // Wrist-to-Arm Alignment: softly pull minor hand wrist drift toward Pose wrists (#15/#16)
    // while translating all 21 joints uniformly so exact pinch distance is preserved!
    if (fusedPose && fusedPose.landmarks3D.length >= 17) {
      for (const fHand of fusedHands) {
        const pWristIdx = fHand.handedness === 'Left' ? 15 : 16;
        const pWrist = fusedPose.landmarks3D[pWristIdx];
        if (!pWrist || pWrist.visibility < 0.55) continue;
        const hWrist = fHand.landmarks3D[0];
        const dx = pWrist.x - hWrist.x;
        const dy = pWrist.y - hWrist.y;
        const dz = pWrist.z - hWrist.z;
        const dist = Math.hypot(dx, dy, dz);
        if (dist > 0.01 && dist < 0.14) {
          const pull = 0.22;
          const slot = this.slots[fHand.handedness];
          for (let j = 0; j < 21; j++) {
            fHand.landmarks3D[j].x += dx * pull;
            fHand.landmarks3D[j].y += dy * pull;
            fHand.landmarks3D[j].z += dz * pull;
            slot.mappedWorldHand.joints[j].set(
              fHand.landmarks3D[j].x,
              fHand.landmarks3D[j].y,
              fHand.landmarks3D[j].z
            );
          }
          slot.mappedWorldHand.pinchMidpoint
            .addVectors(
              slot.mappedWorldHand.joints[4],
              slot.mappedWorldHand.joints[8]
            )
            .multiplyScalar(0.5);
        }
      }
    }

    const fusedFace = this.fuseFaceCandidates(
      faceCandidates,
      fusedPose,
      nowMs,
      nowSec,
      smoothingEnabled
    );

    if (fusedPose && filterMode === 'KALMAN_3D' && smoothingEnabled) {
      kalmanGatedCount += this.kalmanFilter.filterPose(
        fusedPose.landmarks3D,
        nowMs,
        {
          confidence: fusedPose.confidence,
          contributingCameras: fusedPose.contributingCameras.length,
        }
      );
    }

    // Phase 14: T-Pose capture feed + Foot Grounding + Whole-Body Analytical IK
    let solvedBody: SolvedBodyPose | undefined = undefined;
    if (fusedPose && fusedPose.landmarks3D.length >= 33) {
      if (phase14?.boneCalibrator) {
        phase14.boneCalibrator.ingestPoseFrame(fusedPose.landmarks3D, nowMs);
      }
      if (phase14?.wholeBodyIKEnabled && phase14.boneProfile) {
        const grounding = this.footGrounding.solve(
          fusedPose.landmarks3D,
          phase14.boneProfile,
          phase14.groundingMode ?? 'FOOT_LOCK',
          nowMs,
          dtSec
        );
        solvedBody = this.wholeBodyIK.solve(
          fusedPose.landmarks3D,
          phase14.boneProfile,
          fusedHands,
          grounding,
          phase14.wristStitchEnabled ?? true,
          dtSec
        );
      }
    }

    const trackedObjects3D = this.objectFusion.fuseObjects(
      streams,
      calibrations,
      nowMs,
      undistortEnabled
    );

    return {
      fusedFrame: {
        timestamp: nowMs,
        hands: fusedHands,
        pose3D: fusedPose,
        face3D: fusedFace,
        solvedBody,
        trackedObjects3D:
          trackedObjects3D.length > 0 ? trackedObjects3D : undefined,
        activeCameraCount,
        meanTriangulationErrorMeters:
          triHandCount > 0 ? triErrSum / triHandCount : null,
        syncTelemetry: {
          syncSpreadMs: Number(syncSpreadMs.toFixed(1)),
          epipolarRejectedCount,
          handednessSwapsFixed,
          meanEpipolarErrorPx:
            epipolarErrGroups > 0
              ? Number((epipolarErrSum / epipolarErrGroups).toFixed(1))
              : 0,
          kalmanGatedCount,
        },
      },
      worldHands: this.mappedOutput,
      debugPoses: this.debugPoses,
      debugGhosts: this.debugGhosts,
    };
  }

  /**
   * Single-camera face mapping helper for AUTO / MANUAL modes.
   */
  mapSingleCameraFace(
    face: FaceTrackingData | undefined,
    pose: FusedPose3D | undefined,
    nowMs: number,
    smoothingEnabled: boolean,
    cameraId = 'local'
  ): FusedFace3D | undefined {
    if (!face || face.blendshapes.length < 52) return undefined;
    return this.fuseFaceCandidates(
      [{ cameraId, face, weight: Math.max(0.1, face.score) }],
      pose,
      nowMs,
      nowMs * 0.001,
      smoothingEnabled
    );
  }

  private fuseFaceCandidates(
    candidates: readonly FaceCandidateObservation[],
    pose: FusedPose3D | undefined,
    nowMs: number,
    nowSec: number,
    smoothingEnabled: boolean
  ): FusedFace3D | undefined {
    if (candidates.length === 0) {
      if (nowMs - this.lastFaceSeenMs > 350) {
        for (let i = 0; i < 52; i++) {
          this.blendshapeFilters[i].reset();
        }
      }
      return undefined;
    }

    if (!smoothingEnabled || nowMs - this.lastFaceSeenMs > 350) {
      for (let i = 0; i < 52; i++) {
        this.blendshapeFilters[i].reset();
      }
    }
    this.lastFaceSeenMs = nowMs;

    let wSum = 0;
    let scoreSum = 0;
    let px = 0;
    let py = 0;
    let pz = 0;
    let qx = 0;
    let qy = 0;
    let qz = 0;
    let qw = 0;
    let refQuat: THREE.Quaternion | null = null;
    const rawBs = new Float32Array(52);
    const contributors: string[] = [];

    let bestMeshObs: FaceCandidateObservation | null = null;
    const tmpQ = new THREE.Quaternion();

    for (let i = 0; i < candidates.length; i++) {
      const obs = candidates[i];
      const w = obs.weight;
      wSum += w;
      scoreSum += obs.face.score * w;
      contributors.push(obs.cameraId);

      px += obs.face.headPose.position[0] * w;
      py += obs.face.headPose.position[1] * w;
      pz += obs.face.headPose.position[2] * w;

      tmpQ
        .set(
          obs.face.headPose.quaternion[0],
          obs.face.headPose.quaternion[1],
          obs.face.headPose.quaternion[2],
          obs.face.headPose.quaternion[3]
        )
        .normalize();
      if (!refQuat) {
        refQuat = tmpQ.clone();
      } else if (refQuat.dot(tmpQ) < 0) {
        tmpQ.set(-tmpQ.x, -tmpQ.y, -tmpQ.z, -tmpQ.w);
      }
      qx += tmpQ.x * w;
      qy += tmpQ.y * w;
      qz += tmpQ.z * w;
      qw += tmpQ.w * w;

      for (let b = 0; b < 52; b++) {
        rawBs[b] += (obs.face.blendshapes[b] ?? 0) * w;
      }

      if (obs.face.landmarks && obs.face.landmarks.length >= 478) {
        if (!bestMeshObs || obs.weight > bestMeshObs.weight) {
          bestMeshObs = obs;
        }
      }
    }

    if (wSum <= 1e-6) return undefined;
    const invW = 1 / wSum;

    const targetPos = new THREE.Vector3(px * invW, py * invW, pz * invW);
    const targetQuat = new THREE.Quaternion(
      qx * invW,
      qy * invW,
      qz * invW,
      qw * invW
    ).normalize();

    this.smoothedFacePos.lerp(targetPos, smoothingEnabled ? 0.35 : 1.0);
    this.smoothedFaceQuat.slerp(targetQuat, smoothingEnabled ? 0.35 : 1.0);

    const blendshapes = new Array<number>(52);
    for (let b = 0; b < 52; b++) {
      const avg = clampVal(rawBs[b] * invW, 0, 1);
      blendshapes[b] = smoothingEnabled
        ? clampVal(this.blendshapeFilters[b].filter(avg, nowSec), 0, 1)
        : avg;
    }

    // Transform optional 478-point face mesh into World Space anchored to fused headPose / Pose nose
    let landmarks3D: Array<{ x: number; y: number; z: number }> | undefined =
      undefined;
    if (bestMeshObs?.face.landmarks && bestMeshObs.face.landmarks.length >= 478) {
      const lms = bestMeshObs.face.landmarks;
      const anchor2D = lms[1] ?? lms[0];
      const worldCenter =
        pose && pose.landmarks3D[0] && pose.landmarks3D[0].visibility > 0.35
          ? pose.landmarks3D[0]
          : {
              x: this.smoothedFacePos.x * 0.45,
              y: 0.9 + this.smoothedFacePos.y * 0.35,
              z: -0.38 + this.smoothedFacePos.z * 0.35,
            };

      const scaleFactor = 1.05;
      landmarks3D = new Array(478);
      for (let i = 0; i < 478; i++) {
        const pt = lms[i];
        landmarks3D[i] = {
          x: worldCenter.x + (pt.x - anchor2D.x) * scaleFactor,
          y: worldCenter.y - (pt.y - anchor2D.y) * scaleFactor,
          z: worldCenter.z - (pt.z - anchor2D.z) * scaleFactor,
        };
      }
    }

    return {
      score: scoreSum * invW,
      headPose: {
        position: [
          this.smoothedFacePos.x,
          this.smoothedFacePos.y,
          this.smoothedFacePos.z,
        ],
        quaternion: [
          this.smoothedFaceQuat.x,
          this.smoothedFaceQuat.y,
          this.smoothedFaceQuat.z,
          this.smoothedFaceQuat.w,
        ],
      },
      blendshapes,
      ...(landmarks3D ? { landmarks3D } : {}),
      contributingCameras: contributors,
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
          rawLandmarks2D: packet.pose.landmarks,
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
      slot.ikBoneState.initialized = false;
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

  /**
   * Monocular pinhole Camera-Space -> Table World-Space hand mapping for ArUco-calibrated cameras.
   * Ensures 1-camera occlusion fallback shares the exact same metric coordinate frame as 2+ camera ray triangulation.
   */
  private mapArucoPinholeHandToWorld(
    landmarks2D: ReadonlyArray<{ x: number; y: number; z: number }>,
    worldLandmarks: ReadonlyArray<{ x: number; y: number; z: number }>,
    intrinsics: CameraIntrinsics,
    camToWorld: THREE.Matrix4,
    outWorldJoints: THREE.Vector3[]
  ): void {
    let uPalm = 0;
    let vPalm = 0;
    let wxPalm = 0;
    let wyPalm = 0;
    let wzPalm = 0;

    for (const idx of PALM_CENTER_INDICES) {
      uPalm += landmarks2D[idx].x;
      vPalm += landmarks2D[idx].y;
      wxPalm += worldLandmarks[idx].x;
      wyPalm += worldLandmarks[idx].y;
      wzPalm += worldLandmarks[idx].z;
    }
    const invCount = 1 / PALM_CENTER_INDICES.length;
    uPalm *= invCount;
    vPalm *= invCount;
    wxPalm *= invCount;
    wyPalm *= invCount;
    wzPalm *= invCount;

    const duPx = (landmarks2D[9].x - landmarks2D[0].x) * intrinsics.width;
    const dvPx = (landmarks2D[9].y - landmarks2D[0].y) * intrinsics.height;
    const pxLen = Math.max(8, Math.hypot(duPx, dvPx));

    const wDx = worldLandmarks[9].x - worldLandmarks[0].x;
    const wDy = worldLandmarks[9].y - worldLandmarks[0].y;
    const wDz = worldLandmarks[9].z - worldLandmarks[0].z;
    const metric3D = clampVal(Math.hypot(wDx, wDy, wDz), 0.055, 0.125);
    const metricXY = Math.max(metric3D * 0.45, Math.hypot(wDx, wDy));

    const zCam = clampVal((intrinsics.fx * metricXY) / pxLen, 0.18, 2.6);
    const xCamPalm =
      ((uPalm * intrinsics.width - intrinsics.cx) / intrinsics.fx) * zCam;
    const yCamPalm =
      ((vPalm * intrinsics.height - intrinsics.cy) / intrinsics.fy) * zCam;

    for (let j = 0; j < 21; j++) {
      const w = worldLandmarks[j];
      outWorldJoints[j]
        .set(
          xCamPalm + (w.x - wxPalm),
          yCamPalm + (w.y - wyPalm),
          zCam + (w.z - wzPalm)
        )
        .applyMatrix4(camToWorld);
    }
  }

  private mapArucoPinholePoseToWorld(
    pose: TrackedPose,
    intrinsics: CameraIntrinsics,
    camToWorld: THREE.Matrix4,
    outJoints: THREE.Vector3[],
    outVisibilities: Float32Array
  ): void {
    const lm11 = pose.landmarks[11];
    const lm12 = pose.landmarks[12];
    const w11 = pose.worldLandmarks[11];
    const w12 = pose.worldLandmarks[12];

    const uMid = (lm11.x + lm12.x) * 0.5;
    const vMid = (lm11.y + lm12.y) * 0.5;
    const wxMid = (w11.x + w12.x) * 0.5;
    const wyMid = (w11.y + w12.y) * 0.5;
    const wzMid = (w11.z + w12.z) * 0.5;

    const pxSpan = Math.max(
      14,
      Math.hypot(
        (lm12.x - lm11.x) * intrinsics.width,
        (lm12.y - lm11.y) * intrinsics.height
      )
    );
    const metricXY = Math.max(
      0.14,
      Math.hypot(w12.x - w11.x, w12.y - w11.y)
    );
    const zCam = clampVal((intrinsics.fx * metricXY) / pxSpan, 0.3, 4.0);
    const xCam =
      ((uMid * intrinsics.width - intrinsics.cx) / intrinsics.fx) * zCam;
    const yCam =
      ((vMid * intrinsics.height - intrinsics.cy) / intrinsics.fy) * zCam;

    for (let i = 0; i < 33; i++) {
      const w = pose.worldLandmarks[i];
      outJoints[i]
        .set(
          xCam + (w.x - wxMid),
          yCam + (w.y - wyMid),
          zCam + (w.z - wzMid)
        )
        .applyMatrix4(camToWorld);
      outVisibilities[i] = pose.landmarks[i]?.visibility ?? 0;
    }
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
    smoothingEnabled: boolean,
    triangulationEnabled = false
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

    const arucoPoseObs = triangulationEnabled
      ? candidates.filter(
          (c) =>
            Boolean(c.isAruco && c.extrinsic && c.intrinsics && c.rawLandmarks2D)
        )
      : [];
    const triPt = new THREE.Vector3();

    for (let i = 0; i < 33; i++) {
      let bx = 0;
      let by = 0;
      let bz = 0;
      let maxVis = 0;
      let solvedByTri = false;

      if (arucoPoseObs.length >= 2) {
        const rays: RayObservation2D[] = [];
        for (let c = 0; c < arucoPoseObs.length; c++) {
          const obs = arucoPoseObs[c];
          const vis = obs.visibilities[i];
          if (vis > maxVis) maxVis = vis;
          if (vis >= 0.35 && obs.rawLandmarks2D && obs.extrinsic && obs.intrinsics) {
            rays.push({
              cameraId: obs.cameraId,
              uNorm: obs.rawLandmarks2D[i].x,
              vNorm: obs.rawLandmarks2D[i].y,
              weight: obs.score * vis * obs.freshnessDecay,
              extrinsic: obs.extrinsic,
              intrinsics: obs.intrinsics,
            });
          }
        }
        if (rays.length >= 2) {
          const tri = triangulatePoint3D(rays, triPt);
          if (tri) {
            bx = tri.point.x;
            by = tri.point.y;
            bz = tri.point.z;
            solvedByTri = true;
          }
        }
      }

      if (!solvedByTri) {
        let wx = 0;
        let wy = 0;
        let wz = 0;
        let wSum = 0;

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

        bx = wSum > 1e-6 ? wx / wSum : candidates[0].worldJoints[i].x;
        by = wSum > 1e-6 ? wy / wSum : candidates[0].worldJoints[i].y;
        bz = wSum > 1e-6 ? wz / wSum : candidates[0].worldJoints[i].z;
      }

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

      let bestNormY: number | undefined = undefined;
      let bestNormVis = -1;
      for (let c = 0; c < candidates.length; c++) {
        const obs = candidates[c];
        const vis = obs.visibilities[i];
        if (obs.rawLandmarks2D && obs.rawLandmarks2D[i] && vis > bestNormVis) {
          bestNormVis = vis;
          bestNormY = obs.rawLandmarks2D[i].y;
        }
      }

      landmarks3D[i] = {
        x: this.filteredJoint.x,
        y: this.filteredJoint.y,
        z: this.filteredJoint.z,
        visibility: maxVis,
        ...(bestNormY !== undefined ? { normY: bestNormY } : {}),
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

  private runStageBEpipolar(
    candidates: readonly CandidateObservation[],
    epipolarThresholdPx: number,
    undistortEnabled: boolean
  ): {
    allowedByLandmark: Array<Set<string>>;
    epipolarRejectedCount: number;
    meanEpipolarErrorPx: number;
  } | null {
    const views: EpipolarCameraView[] = [];
    for (let i = 0; i < candidates.length; i++) {
      const c = candidates[i];
      if (!c.isAruco || !c.intrinsics || !c.rawLandmarks2D || c.rawLandmarks2D.length < 21) {
        continue;
      }
      views.push({
        cameraId: c.cameraId,
        handedness: c.handedness,
        score: c.score,
        weight: c.weight,
        intrinsics: c.intrinsics,
        distortion: c.distortion,
        undistortEnabled,
        landmarks2D: c.rawLandmarks2D,
      });
    }
    if (views.length < 2) return null;
    return filterObservationsEpipolar(views, this.epipolarCache, epipolarThresholdPx, 21);
  }

  private processHandBucket(
    handedness: Handedness,
    candidates: readonly CandidateObservation[],
    nowMs: number,
    nowSec: number,
    dtSec: number,
    smoothingEnabled: boolean,
    triangulationEnabled: boolean,
    ikEnabled: boolean,
    undistortEnabled = true,
    filterMode: FilterMode = 'KALMAN_3D',
    allowedByLandmark: Array<Set<string>> | null = null
  ): FusedHand | null {
    const slot = this.slots[handedness];
    const leader = this.findHighestWeight(candidates);

    // 120ms pose-hold grace window if all cameras momentarily lose sight during fast rotation
    if (!leader) {
      const missingMs = nowMs - slot.lastValidSeenMs;
      if (missingMs <= POSE_HOLD_GRACE_MS) {
        if (filterMode === 'KALMAN_3D' && smoothingEnabled) {
          this.kalmanFilter.predictHandOcclusion(handedness, slot.smoothedJoints, nowMs);
        }
        this.populateMappedWorldHand(slot, slot.lastConfidence);
        this.mappedOutput.push(slot.mappedWorldHand);
        return this.buildFusedHandOutput(
          handedness,
          slot,
          slot.lastConfidence,
          [],
          false,
          undefined
        );
      }

      if (missingMs > 250) {
        slot.filterBank.reset();
        this.kalmanFilter.resetHand(handedness);
        slot.ikBoneState.initialized = false;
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
    const inliers: CandidateObservation[] = [];
    let contributors: string[] = [];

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
      inliers.push(obs);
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

    // Phase 8: True 2D-to-3D Multi-Camera Ray Triangulation when >= 2 ArUco-calibrated cameras see this hand
    let triangulated = false;
    let triangulationErrorMeters: number | undefined = undefined;

    if (triangulationEnabled) {
      const arucoViews: CameraHandObservation2D[] = [];
      for (let i = 0; i < inliers.length; i++) {
        const obs = inliers[i];
        if (
          obs.isAruco &&
          obs.extrinsic &&
          obs.intrinsics &&
          obs.rawLandmarks2D &&
          obs.rawLandmarks2D.length >= 21
        ) {
          arucoViews.push({
            cameraId: obs.cameraId,
            landmarks2D: obs.rawLandmarks2D,
            weight: obs.weight,
            extrinsic: obs.extrinsic,
            intrinsics: obs.intrinsics,
            distortion: obs.distortion,
            undistortEnabled,
          });
        }
      }

      if (arucoViews.length >= 2) {
        const triRes = triangulateHand21(arucoViews, this.triangulatedPts);
        if (triRes) {
          for (let j = 0; j < 21; j++) {
            const allowed = allowedByLandmark?.[j];
            if (allowed && allowed.size === 1) {
              const keepId = allowed.values().next().value;
              const keepObs = inliers.find((o) => o.cameraId === keepId);
              if (keepObs) {
                this.rawBlended[j].copy(keepObs.worldJoints[j]);
                continue;
              }
            }
            this.rawBlended[j].copy(triRes.points[j]);
          }
          triangulated = true;
          triangulationErrorMeters = triRes.meanErrorMeters;
          contributors = triRes.contributingCameras;
        }
      }
    }

    // Phase 8: Anatomical Finger Joint Constraints & Bone-Length Stabilization (IK)
    if (ikEnabled) {
      applyHandIK(
        this.rawBlended,
        handedness,
        slot.ikBoneState,
        this.rawBlended
      );
    }

    contributors.sort();
    const signature = `${triangulated ? 'TRI' : '3D'}:${contributors.join('|')}`;
    const wasRecentlyTracked = nowMs - slot.lastValidSeenMs <= 220;
    const cameraSetChanged =
      wasRecentlyTracked &&
      slot.prevCameraSignature !== '' &&
      slot.prevCameraSignature !== signature;

    const handoffDecay = Math.exp(-Math.max(dtSec, 0.001) / HANDOFF_TAU_SEC);

    const useOneEuro = smoothingEnabled && filterMode === 'ONE_EURO';
    if (!useOneEuro) {
      slot.filterBank.reset();
    }

    for (let j = 0; j < 21; j++) {
      const rawPt = this.rawBlended[j];
      if (useOneEuro) {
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
        // Capture continuity delta so changing contributing camera set or 2-cam TRI <-> 1-cam fallback produces zero snap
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

    // Emergency Stability Guard: reject any corrupted hand (NaN, >0.28m span from wrist #0)
    const w0 = slot.smoothedJoints[0];
    let handValid =
      Number.isFinite(w0.x) && Number.isFinite(w0.y) && Number.isFinite(w0.z);
    if (handValid) {
      for (let j = 1; j < 21; j++) {
        const pt = slot.smoothedJoints[j];
        if (
          !Number.isFinite(pt.x) ||
          !Number.isFinite(pt.y) ||
          !Number.isFinite(pt.z)
        ) {
          handValid = false;
          break;
        }
        const dx = pt.x - w0.x;
        const dy = pt.y - w0.y;
        const dz = pt.z - w0.z;
        if (dx * dx + dy * dy + dz * dz > 0.28 * 0.28) {
          handValid = false;
          break;
        }
      }
    }
    if (!handValid) {
      return null;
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
      contributors,
      triangulated,
      triangulationErrorMeters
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
    contributingCameras: string[],
    triangulated: boolean,
    triangulationErrorMeters?: number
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
      triangulated,
      triangulationErrorMeters,
    };
  }
}

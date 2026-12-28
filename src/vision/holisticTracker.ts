import {
  FaceLandmarker,
  FilesetResolver,
  HandLandmarker,
  HolisticLandmarker,
  PoseLandmarker,
  type Category,
  type FaceLandmarkerResult,
  type HandLandmarkerResult,
  type HolisticLandmarkerResult,
  type PoseLandmarkerResult,
} from '@mediapipe/tasks-vision';
import * as THREE from 'three';
import {
  ARKIT_BLENDSHAPE_NAMES,
  type FaceTrackingData,
  type HandFramePacket,
  type ModelStatus,
  type ModelTier,
  type Point3D,
  type RoiBox2D,
  type TrackedHand,
  type TrackedPose,
} from '../types/tracking';

const WASM_CDN_URL =
  'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm';
const HOLISTIC_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/holistic_landmarker/holistic_landmarker/float16/1/holistic_landmarker.task';
const FACE_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';
const HAND_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';
const POSE_LITE_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task';
const POSE_FULL_MODEL_URL =
  'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task';

const ROI_CANVAS_SIZE = 256;
const CORE_POSE_INDICES = [0, 11, 12, 23, 24] as const;

const BLENDSHAPE_INDEX_BY_NAME = new Map<string, number>();
ARKIT_BLENDSHAPE_NAMES.forEach((name, idx) => {
  BLENDSHAPE_INDEX_BY_NAME.set(name, idx);
});

export type HolisticEngineKind = 'HOLISTIC_UNIFIED' | 'DYNAMIC_ROI_FALLBACK';

export interface HolisticDetectionOutput {
  packet: HandFramePacket;
  latencyMs: number;
  engine: HolisticEngineKind;
}

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function mapBlendshapeCategories(
  categories: readonly Category[] | undefined
): number[] {
  const out = new Array<number>(ARKIT_BLENDSHAPE_NAMES.length).fill(0);
  if (!categories) return out;
  for (let i = 0; i < categories.length; i++) {
    const cat = categories[i];
    const idx = BLENDSHAPE_INDEX_BY_NAME.get(cat.categoryName);
    if (idx !== undefined) {
      out[idx] = clamp01(cat.score);
    }
  }
  return out;
}

const _headMat = new THREE.Matrix4();
const _headPos = new THREE.Vector3();
const _headQuat = new THREE.Quaternion();
const _headScale = new THREE.Vector3();
const _xAxis = new THREE.Vector3();
const _yAxis = new THREE.Vector3();
const _zAxis = new THREE.Vector3();

/**
 * Derives headPose (`position` + `quaternion`) from MediaPipe `facialTransformationMatrixes`
 * when available, or directly from stable facial anchors (#1 nose, #33/#263 outer eye corners,
 * #10 forehead, #152 chin).
 */
export function deriveHeadPose(
  landmarks: readonly Point3D[],
  transformMatrixData?: Float32Array | number[] | null
): {
  position: [number, number, number];
  quaternion: [number, number, number, number];
} {
  if (transformMatrixData && transformMatrixData.length >= 16) {
    _headMat.fromArray(transformMatrixData as number[]);
    _headMat.decompose(_headPos, _headQuat, _headScale);
    _headQuat.normalize();
    // Convert MediaPipe meters (~cm scale in some exports) safely to reasonable world range
    const px = Number.isFinite(_headPos.x) ? _headPos.x : 0;
    const py = Number.isFinite(_headPos.y) ? _headPos.y : 0;
    const pz = Number.isFinite(_headPos.z) ? _headPos.z : 0;
    const mag = Math.hypot(px, py, pz);
    const scale = mag > 3.5 ? 0.01 : 1.0;
    return {
      position: [px * scale, py * scale, pz * scale],
      quaternion: [_headQuat.x, _headQuat.y, _headQuat.z, _headQuat.w],
    };
  }

  if (landmarks.length < 264) {
    return {
      position: [0, 0, 0],
      quaternion: [0, 0, 0, 1],
    };
  }

  const nose = landmarks[1];
  const leftEyeOuter = landmarks[33];
  const rightEyeOuter = landmarks[263];
  const forehead = landmarks[10];
  const chin = landmarks[152];

  // Orthonormal head frame in right-handed Three.js coordinates (+X right, +Y up, +Z toward viewer)
  _xAxis.set(
    rightEyeOuter.x - leftEyeOuter.x,
    -(rightEyeOuter.y - leftEyeOuter.y),
    -(rightEyeOuter.z - leftEyeOuter.z)
  );
  _yAxis.set(
    forehead.x - chin.x,
    -(forehead.y - chin.y),
    -(forehead.z - chin.z)
  );

  if (_xAxis.lengthSq() > 1e-6 && _yAxis.lengthSq() > 1e-6) {
    _xAxis.normalize();
    _yAxis.normalize();
    _zAxis.crossVectors(_xAxis, _yAxis).normalize();
    _yAxis.crossVectors(_zAxis, _xAxis).normalize();
    _headMat.makeBasis(_xAxis, _yAxis, _zAxis);
    _headQuat.setFromRotationMatrix(_headMat).normalize();
  } else {
    _headQuat.identity();
  }

  return {
    position: [
      (nose.x - 0.5) * 1.2,
      (0.5 - nose.y) * 0.9,
      -nose.z * 0.8,
    ],
    quaternion: [_headQuat.x, _headQuat.y, _headQuat.z, _headQuat.w],
  };
}

function mapPoseLandmarks(
  normList: ReadonlyArray<{ x: number; y: number; z: number; visibility?: number }> | undefined,
  worldList: ReadonlyArray<{ x: number; y: number; z: number }> | undefined
): TrackedPose | undefined {
  if (!normList || !worldList || normList.length < 33 || worldList.length < 33) {
    return undefined;
  }
  let visSum = 0;
  for (const idx of CORE_POSE_INDICES) {
    visSum += normList[idx]?.visibility ?? 0;
  }
  const score = clamp01(visSum / CORE_POSE_INDICES.length);
  if (score < 0.2) return undefined;

  return {
    score,
    landmarks: normList.slice(0, 33).map((pt) => ({
      x: pt.x,
      y: pt.y,
      z: pt.z,
      visibility: typeof pt.visibility === 'number' ? pt.visibility : 1,
    })),
    worldLandmarks: worldList.slice(0, 33).map((pt) => ({
      x: pt.x,
      y: pt.y,
      z: pt.z,
    })),
  };
}

function buildSquareRoi(
  cx: number,
  cy: number,
  halfSizeNorm: number,
  label: RoiBox2D['label'],
  videoWidth: number,
  videoHeight: number
): RoiBox2D {
  // Clamp square ROI in pixel space to preserve aspect ratio on the 256x256 crop canvas
  const sidePx = Math.max(
    64,
    Math.min(
      Math.min(videoWidth, videoHeight),
      Math.round(halfSizeNorm * 2 * Math.max(videoWidth, videoHeight))
    )
  );
  const cxPx = cx * videoWidth;
  const cyPx = cy * videoHeight;
  const leftPx = Math.max(0, Math.min(videoWidth - sidePx, cxPx - sidePx * 0.5));
  const topPx = Math.max(0, Math.min(videoHeight - sidePx, cyPx - sidePx * 0.5));

  return {
    label,
    x: leftPx / videoWidth,
    y: topPx / videoHeight,
    w: sidePx / videoWidth,
    h: sidePx / videoHeight,
  };
}

function computeBoundingRoiFromLandmarks(
  landmarks: readonly Point3D[],
  label: RoiBox2D['label'],
  padRatio = 1.25
): RoiBox2D | null {
  if (landmarks.length === 0) return null;
  let minX = 1;
  let maxX = 0;
  let minY = 1;
  let maxY = 0;
  for (let i = 0; i < landmarks.length; i++) {
    const p = landmarks[i];
    if (p.x < minX) minX = p.x;
    if (p.x > maxX) maxX = p.x;
    if (p.y < minY) minY = p.y;
    if (p.y > maxY) maxY = p.y;
  }
  const cx = (minX + maxX) * 0.5;
  const cy = (minY + maxY) * 0.5;
  const w = Math.max(0.08, (maxX - minX) * padRatio);
  const h = Math.max(0.08, (maxY - minY) * padRatio);
  const x = clamp01(cx - w * 0.5);
  const y = clamp01(cy - h * 0.5);
  return {
    label,
    x,
    y,
    w: Math.min(1 - x, w),
    h: Math.min(1 - y, h),
  };
}

/**
 * Unified MediaPipe Holistic (543 landmarks + 52 ARKit blendshapes) Tracker.
 * Automatically falls back to a Pose-Guided Dynamic ROI Pipeline (`PoseLandmarker`
 * + `HandLandmarker` + `FaceLandmarker` on a reusable 256x256 offscreen canvas)
 * whenever `HolisticLandmarker` is unavailable or fails to initialize.
 */
export class HolisticTracker {
  private holistic: HolisticLandmarker | null = null;
  private poseFallback: PoseLandmarker | null = null;
  private handFallback: HandLandmarker | null = null;
  private faceFallback: FaceLandmarker | null = null;

  private engine: HolisticEngineKind = 'HOLISTIC_UNIFIED';
  private modelTier: ModelTier = 'LITE';
  private initPromise: Promise<void> | null = null;
  private closed = false;
  private lastTimestampMs = -1;
  private roiCanvas: HTMLCanvasElement | null = null;
  private roiCtx: CanvasRenderingContext2D | null = null;

  private lastPoseFallback: TrackedPose | undefined = undefined;
  private lastFaceFallback: FaceTrackingData | undefined = undefined;
  private frameCounter = 0;
  private consecutiveErrors = 0;
  private disabledAfterErrors = false;

  async init(
    tier: ModelTier = 'LITE',
    onStatus?: (
      status: ModelStatus,
      error: string | null,
      engine: HolisticEngineKind
    ) => void
  ): Promise<void> {
    if (this.closed) return;
    if (this.isReady() && this.modelTier === tier) return;
    if (this.initPromise) return this.initPromise;

    this.modelTier = tier;
    this.disposeModels();

    this.initPromise = (async () => {
      onStatus?.('loading', null, this.engine);
      try {
        const vision = await FilesetResolver.forVisionTasks(WASM_CDN_URL);
        if (this.closed) return;

        // 1. Primary path: unified HolisticLandmarker (543 landmarks + 52 blendshapes)
        const hasHolisticExport =
          typeof HolisticLandmarker === 'function' &&
          typeof HolisticLandmarker.createFromOptions === 'function';

        if (hasHolisticExport) {
          let delegate: 'GPU' | 'CPU' = 'GPU';
          try {
            const inst = await this.createHolisticInstance(vision, 'GPU');
            if (this.closed) {
              inst.close();
              return;
            }
            this.holistic = inst;
            this.engine = 'HOLISTIC_UNIFIED';
            onStatus?.('ready-gpu', null, this.engine);
            return;
          } catch (gpuErr) {
            console.warn(
              '[HolisticTracker] Holistic GPU failed, trying CPU:',
              gpuErr
            );
            delegate = 'CPU';
            try {
              const inst = await this.createHolisticInstance(vision, delegate);
              if (this.closed) {
                inst.close();
                return;
              }
              this.holistic = inst;
              this.engine = 'HOLISTIC_UNIFIED';
              onStatus?.('ready-cpu', null, this.engine);
              return;
            } catch (cpuErr) {
              console.warn(
                '[HolisticTracker] HolisticLandmarker unavailable; switching to Dynamic ROI fallback:',
                cpuErr
              );
            }
          }
        }

        // 2. Fallback path: Pose-Guided Dynamic ROI Pipeline (Pose + Hand + Face on 256x256 crop)
        await this.initDynamicRoiFallback(vision, tier, onStatus);
      } catch (err) {
        if (this.closed) return;
        const msg =
          err instanceof Error
            ? err.message
            : 'Failed to initialize Holistic tracker';
        onStatus?.('error', msg, this.engine);
      } finally {
        this.initPromise = null;
      }
    })();

    return this.initPromise;
  }

  private async createHolisticInstance(
    vision: Awaited<ReturnType<typeof FilesetResolver.forVisionTasks>>,
    delegate: 'GPU' | 'CPU'
  ): Promise<HolisticLandmarker> {
    return HolisticLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath: HOLISTIC_MODEL_URL,
        delegate,
      },
      runningMode: 'VIDEO',
      outputFaceBlendshapes: true,
      outputFaceTransformationMatrixes: true,
      minFaceDetectionConfidence: 0.45,
      minFacePresenceConfidence: 0.45,
      minPoseDetectionConfidence: 0.45,
      minPosePresenceConfidence: 0.45,
      minHandLandmarksConfidence: 0.45,
    } as Parameters<typeof HolisticLandmarker.createFromOptions>[1]);
  }

  private async initDynamicRoiFallback(
    vision: Awaited<ReturnType<typeof FilesetResolver.forVisionTasks>>,
    tier: ModelTier,
    onStatus?: (
      status: ModelStatus,
      error: string | null,
      engine: HolisticEngineKind
    ) => void
  ): Promise<void> {
    const poseModelUrl =
      tier === 'FULL' ? POSE_FULL_MODEL_URL : POSE_LITE_MODEL_URL;

    let delegate: 'GPU' | 'CPU' = 'GPU';
    const createTriplet = async (del: 'GPU' | 'CPU') => {
      const [pose, hand, face] = await Promise.all([
        PoseLandmarker.createFromOptions(vision, {
          baseOptions: { modelAssetPath: poseModelUrl, delegate: del },
          runningMode: 'VIDEO',
          numPoses: 1,
          minPoseDetectionConfidence: 0.45,
          minPosePresenceConfidence: 0.45,
          minTrackingConfidence: 0.45,
        }),
        HandLandmarker.createFromOptions(vision, {
          baseOptions: { modelAssetPath: HAND_MODEL_URL, delegate: del },
          runningMode: 'VIDEO',
          numHands: 2,
          minHandDetectionConfidence: 0.45,
          minHandPresenceConfidence: 0.45,
          minTrackingConfidence: 0.45,
        }),
        FaceLandmarker.createFromOptions(vision, {
          baseOptions: { modelAssetPath: FACE_MODEL_URL, delegate: del },
          runningMode: 'VIDEO',
          numFaces: 1,
          outputFaceBlendshapes: true,
          outputFacialTransformationMatrixes: true,
          minFaceDetectionConfidence: 0.45,
          minFacePresenceConfidence: 0.45,
          minTrackingConfidence: 0.45,
        }),
      ]);
      return { pose, hand, face };
    };

    try {
      const set = await createTriplet('GPU');
      if (this.closed) {
        set.pose.close();
        set.hand.close();
        set.face.close();
        return;
      }
      this.poseFallback = set.pose;
      this.handFallback = set.hand;
      this.faceFallback = set.face;
    } catch {
      delegate = 'CPU';
      const set = await createTriplet('CPU');
      if (this.closed) {
        set.pose.close();
        set.hand.close();
        set.face.close();
        return;
      }
      this.poseFallback = set.pose;
      this.handFallback = set.hand;
      this.faceFallback = set.face;
    }

    this.engine = 'DYNAMIC_ROI_FALLBACK';
    this.ensureRoiCanvas();
    onStatus?.(
      delegate === 'GPU' ? 'ready-gpu' : 'ready-cpu',
      null,
      this.engine
    );
  }

  private ensureRoiCanvas(): CanvasRenderingContext2D | null {
    if (typeof document === 'undefined') return null;
    if (!this.roiCanvas) {
      this.roiCanvas = document.createElement('canvas');
      this.roiCanvas.width = ROI_CANVAS_SIZE;
      this.roiCanvas.height = ROI_CANVAS_SIZE;
      this.roiCtx = this.roiCanvas.getContext('2d', {
        willReadFrequently: false,
      });
    }
    return this.roiCtx;
  }

  getEngineKind(): HolisticEngineKind {
    return this.engine;
  }

  getModelTier(): ModelTier {
    return this.modelTier;
  }

  isReady(): boolean {
    if (this.closed || this.disabledAfterErrors) return false;
    return (
      this.holistic !== null ||
      (this.poseFallback !== null &&
        this.handFallback !== null &&
        this.faceFallback !== null)
    );
  }

  detect(
    video: HTMLVideoElement,
    timestampMs: number,
    cameraId: string
  ): HolisticDetectionOutput | null {
    if (!this.isReady()) return null;
    if (
      video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA ||
      video.videoWidth === 0 ||
      video.videoHeight === 0
    ) {
      return null;
    }

    const monotonicTs =
      timestampMs <= this.lastTimestampMs
        ? this.lastTimestampMs + 0.001
        : timestampMs;
    this.lastTimestampMs = monotonicTs;
    this.frameCounter += 1;

    try {
      const result = this.holistic
        ? this.detectUnifiedHolistic(video, monotonicTs, timestampMs, cameraId)
        : this.detectDynamicRoiFallback(
            video,
            monotonicTs,
            timestampMs,
            cameraId
          );
      this.consecutiveErrors = 0;
      return result;
    } catch (err) {
      this.consecutiveErrors += 1;
      console.warn(
        `[HolisticTracker] Detection error (${this.consecutiveErrors}/3):`,
        err
      );
      if (this.consecutiveErrors >= 3) {
        this.disabledAfterErrors = true;
      }
      return null;
    }
  }

  private detectUnifiedHolistic(
    video: HTMLVideoElement,
    monotonicTs: number,
    timestampMs: number,
    cameraId: string
  ): HolisticDetectionOutput {
    const start = performance.now();
    const res: HolisticLandmarkerResult = this.holistic!.detectForVideo(
      video,
      monotonicTs
    );
    const latencyMs = performance.now() - start;

    const roiBoxes: RoiBox2D[] = [];
    const hands: TrackedHand[] = [];

    const pushHolisticHand = (
      handedness: 'Left' | 'Right',
      lms: ReadonlyArray<{ x: number; y: number; z: number }> | undefined,
      wlms: ReadonlyArray<{ x: number; y: number; z: number }> | undefined
    ) => {
      if (!lms || lms.length < 21 || !wlms || wlms.length < 21) return;
      const mappedNorm = lms.slice(0, 21).map((p) => ({ x: p.x, y: p.y, z: p.z }));
      hands.push({
        handedness,
        score: 0.92,
        landmarks: mappedNorm,
        worldLandmarks: wlms.slice(0, 21).map((p) => ({ x: p.x, y: p.y, z: p.z })),
      });
      const box = computeBoundingRoiFromLandmarks(
        mappedNorm,
        handedness === 'Left' ? 'LEFT_HAND' : 'RIGHT_HAND',
        1.3
      );
      if (box) roiBoxes.push(box);
    };

    pushHolisticHand(
      'Left',
      res.leftHandLandmarks?.[0],
      res.leftHandWorldLandmarks?.[0]
    );
    pushHolisticHand(
      'Right',
      res.rightHandLandmarks?.[0],
      res.rightHandWorldLandmarks?.[0]
    );

    const pose = mapPoseLandmarks(
      res.poseLandmarks?.[0],
      res.poseWorldLandmarks?.[0]
    );

    let face: FaceTrackingData | undefined = undefined;
    const rawFaceLms = res.faceLandmarks?.[0];
    if (rawFaceLms && rawFaceLms.length >= 468) {
      // Pad 468 -> 478 safely if iris points omitted in a particular model revision
      const faceLandmarks: Point3D[] = new Array(478);
      for (let i = 0; i < 478; i++) {
        const src = rawFaceLms[i] ?? rawFaceLms[1] ?? rawFaceLms[0];
        faceLandmarks[i] = { x: src.x, y: src.y, z: src.z };
      }

      const blendshapes = mapBlendshapeCategories(
        res.faceBlendshapes?.[0]?.categories
      );
      const rawMat = (
        res as unknown as {
          facialTransformationMatrixes?: Array<{ data?: Float32Array }>;
          faceTransformationMatrixes?: Array<{ data?: Float32Array }>;
        }
      );
      const matData =
        rawMat.facialTransformationMatrixes?.[0]?.data ??
        rawMat.faceTransformationMatrixes?.[0]?.data ??
        null;

      face = {
        score: 0.92,
        headPose: deriveHeadPose(faceLandmarks, matData),
        blendshapes,
        landmarks: faceLandmarks,
      };

      const fBox = computeBoundingRoiFromLandmarks(faceLandmarks, 'FACE', 1.18);
      if (fBox) roiBoxes.push(fBox);
    }

    return {
      packet: {
        timestamp: timestampMs,
        cameraId,
        hands,
        ...(pose ? { pose } : {}),
        ...(face ? { face } : {}),
        roiBoxes,
      },
      latencyMs,
      engine: 'HOLISTIC_UNIFIED',
    };
  }

  private detectDynamicRoiFallback(
    video: HTMLVideoElement,
    monotonicTs: number,
    timestampMs: number,
    cameraId: string
  ): HolisticDetectionOutput {
    const start = performance.now();
    const vw = video.videoWidth;
    const vh = video.videoHeight;
    const roiBoxes: RoiBox2D[] = [];
    const hands: TrackedHand[] = [];

    // 1. Run Pose every 2nd frame (or on first frame) to guide tight dynamic ROIs
    if (this.frameCounter % 2 === 1 || !this.lastPoseFallback) {
      const pRes: PoseLandmarkerResult = this.poseFallback!.detectForVideo(
        video,
        monotonicTs
      );
      this.lastPoseFallback = mapPoseLandmarks(
        pRes.landmarks?.[0],
        pRes.worldLandmarks?.[0]
      );
    }
    const pose = this.lastPoseFallback;
    const ctx = this.ensureRoiCanvas();

    const projectCropLandmarks = (
      cropLms: ReadonlyArray<{ x: number; y: number; z: number }>,
      roi: RoiBox2D
    ): Point3D[] => {
      const scaleZ = Math.max(roi.w, roi.h);
      return cropLms.map((p) => ({
        x: roi.x + p.x * roi.w,
        y: roi.y + p.y * roi.h,
        z: p.z * scaleZ,
      }));
    };

    // 2. Dynamic Hand ROI crops guided by Pose wrists (#15/#16) + elbows (#13/#14)
    if (pose && ctx && this.roiCanvas) {
      const wristConfigs: Array<{
        wristIdx: number;
        elbowIdx: number;
        label: 'LEFT_HAND' | 'RIGHT_HAND';
        handedness: 'Left' | 'Right';
      }> = [
        { wristIdx: 15, elbowIdx: 13, label: 'LEFT_HAND', handedness: 'Left' },
        {
          wristIdx: 16,
          elbowIdx: 14,
          label: 'RIGHT_HAND',
          handedness: 'Right',
        },
      ];

      let tsOffset = 0.0001;
      for (const cfg of wristConfigs) {
        const wPt = pose.landmarks[cfg.wristIdx];
        const ePt = pose.landmarks[cfg.elbowIdx];
        if (!wPt || wPt.visibility < 0.35) continue;

        const armDx = wPt.x - (ePt?.x ?? wPt.x);
        const armDy = wPt.y - (ePt?.y ?? wPt.y);
        const armLen = Math.hypot(armDx, armDy);
        const cx = wPt.x + armDx * 0.35;
        const cy = wPt.y + armDy * 0.35;
        const halfSize = Math.max(0.11, Math.min(0.28, armLen * 0.85));

        const roi = buildSquareRoi(cx, cy, halfSize, cfg.label, vw, vh);
        roiBoxes.push(roi);

        ctx.drawImage(
          video,
          roi.x * vw,
          roi.y * vh,
          roi.w * vw,
          roi.h * vh,
          0,
          0,
          ROI_CANVAS_SIZE,
          ROI_CANVAS_SIZE
        );

        const hRes: HandLandmarkerResult = this.handFallback!.detectForVideo(
          this.roiCanvas,
          monotonicTs + tsOffset
        );
        tsOffset += 0.0001;

        if (hRes.landmarks?.[0] && hRes.worldLandmarks?.[0]) {
          hands.push({
            handedness: cfg.handedness,
            score: hRes.handedness?.[0]?.[0]?.score ?? 0.85,
            landmarks: projectCropLandmarks(hRes.landmarks[0], roi),
            worldLandmarks: hRes.worldLandmarks[0].map((p) => ({
              x: p.x,
              y: p.y,
              z: p.z,
            })),
          });
        }
      }
    }

    // If no Pose wrists detected, fall back to full-frame HandLandmarker
    if (hands.length === 0) {
      const hRes = this.handFallback!.detectForVideo(
        video,
        monotonicTs + 0.0003
      );
      if (hRes.landmarks) {
        for (let i = 0; i < Math.min(2, hRes.landmarks.length); i++) {
          const cat = hRes.handedness?.[i]?.[0];
          const handedness: 'Left' | 'Right' =
            cat?.categoryName === 'Left' ? 'Left' : 'Right';
          const wlms = hRes.worldLandmarks?.[i];
          if (!wlms || wlms.length < 21) continue;
          hands.push({
            handedness,
            score: cat?.score ?? 0.85,
            landmarks: hRes.landmarks[i].map((p) => ({ x: p.x, y: p.y, z: p.z })),
            worldLandmarks: wlms.map((p) => ({ x: p.x, y: p.y, z: p.z })),
          });
        }
      }
    }

    // 3. Dynamic Face ROI guided by Pose head (#0, #7, #8)
    let face: FaceTrackingData | undefined = this.lastFaceFallback;
    if (this.frameCounter % 2 === 1 || !this.lastFaceFallback) {
      let fRes: FaceLandmarkerResult | null = null;
      let activeFaceRoi: RoiBox2D | null = null;

      if (pose && ctx && this.roiCanvas && pose.landmarks[0].visibility > 0.35) {
        const nose = pose.landmarks[0];
        const earL = pose.landmarks[7];
        const earR = pose.landmarks[8];
        const earSpan = Math.hypot(
          (earR?.x ?? nose.x + 0.08) - (earL?.x ?? nose.x - 0.08),
          (earR?.y ?? nose.y) - (earL?.y ?? nose.y)
        );
        activeFaceRoi = buildSquareRoi(
          nose.x,
          nose.y,
          Math.max(0.14, Math.min(0.32, earSpan * 1.45)),
          'FACE',
          vw,
          vh
        );
        roiBoxes.push(activeFaceRoi);

        ctx.drawImage(
          video,
          activeFaceRoi.x * vw,
          activeFaceRoi.y * vh,
          activeFaceRoi.w * vw,
          activeFaceRoi.h * vh,
          0,
          0,
          ROI_CANVAS_SIZE,
          ROI_CANVAS_SIZE
        );
        fRes = this.faceFallback!.detectForVideo(
          this.roiCanvas,
          monotonicTs + 0.0005
        );
      }

      if (!fRes || !fRes.faceLandmarks?.[0]) {
        activeFaceRoi = null;
        fRes = this.faceFallback!.detectForVideo(video, monotonicTs + 0.0006);
      }

      const rawFaceLms = fRes.faceLandmarks?.[0];
      if (rawFaceLms && rawFaceLms.length >= 468) {
        const projected = activeFaceRoi
          ? projectCropLandmarks(rawFaceLms, activeFaceRoi)
          : rawFaceLms.map((p) => ({ x: p.x, y: p.y, z: p.z }));

        const faceLandmarks: Point3D[] = new Array(478);
        for (let i = 0; i < 478; i++) {
          faceLandmarks[i] = projected[i] ?? projected[1] ?? projected[0];
        }

        const matData =
          fRes.facialTransformationMatrixes?.[0]?.data ?? null;
        face = {
          score: 0.88,
          headPose: deriveHeadPose(faceLandmarks, matData),
          blendshapes: mapBlendshapeCategories(
            fRes.faceBlendshapes?.[0]?.categories
          ),
          landmarks: faceLandmarks,
        };
      } else {
        face = undefined;
      }
      this.lastFaceFallback = face;
    }

    const latencyMs = performance.now() - start;
    return {
      packet: {
        timestamp: timestampMs,
        cameraId,
        hands,
        ...(pose ? { pose } : {}),
        ...(face ? { face } : {}),
        roiBoxes,
      },
      latencyMs,
      engine: 'DYNAMIC_ROI_FALLBACK',
    };
  }

  private disposeModels(): void {
    this.holistic?.close();
    this.holistic = null;
    this.poseFallback?.close();
    this.poseFallback = null;
    this.handFallback?.close();
    this.handFallback = null;
    this.faceFallback?.close();
    this.faceFallback = null;
    this.lastPoseFallback = undefined;
    this.lastFaceFallback = undefined;
  }

  close(): void {
    this.closed = true;
    this.disposeModels();
    this.lastTimestampMs = -1;
  }
}

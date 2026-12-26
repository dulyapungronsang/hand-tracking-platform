import {
  FilesetResolver,
  PoseLandmarker,
  type PoseLandmarkerResult,
} from '@mediapipe/tasks-vision';
import type { ModelStatus, TrackedPose } from '../types/tracking';

const WASM_CDN_URL =
  'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm';
const POSE_LITE_MODEL_CDN_URL =
  'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task';

const CORE_POSE_INDICES = [0, 11, 12, 23, 24] as const;
const CACHED_POSE_MAX_AGE_MS = 260;

export interface PoseDetectionOutput {
  pose: TrackedPose | undefined;
  latencyMs: number;
  ranInference: boolean;
}

/**
 * Lightweight full-body PoseLandmarker wrapper (`pose_landmarker_lite.task`).
 * Supports lazy initialization and half-cadence (every 2nd video frame) inference
 * so mobile Detector devices maintain smooth frame rates.
 */
export class PoseTracker {
  private landmarker: PoseLandmarker | null = null;
  private initPromise: Promise<void> | null = null;
  private lastTimestampMs = -1;
  private closed = false;
  private frameParity = 0;
  private cachedPose: TrackedPose | undefined = undefined;
  private cachedAtMs = -Infinity;

  async init(
    onStatus?: (status: ModelStatus, error: string | null) => void
  ): Promise<void> {
    if (this.landmarker || this.closed) return;
    if (this.initPromise) return this.initPromise;

    this.initPromise = (async () => {
      onStatus?.('loading', null);
      try {
        const vision = await FilesetResolver.forVisionTasks(WASM_CDN_URL);
        if (this.closed) return;

        let instance: PoseLandmarker | null = null;
        let delegate: 'GPU' | 'CPU' = 'GPU';

        try {
          instance = await PoseLandmarker.createFromOptions(vision, {
            baseOptions: {
              modelAssetPath: POSE_LITE_MODEL_CDN_URL,
              delegate: 'GPU',
            },
            runningMode: 'VIDEO',
            numPoses: 1,
            minPoseDetectionConfidence: 0.5,
            minPosePresenceConfidence: 0.5,
            minTrackingConfidence: 0.5,
          });
        } catch (gpuErr) {
          console.warn(
            '[PoseTracker] GPU delegate unavailable, falling back to CPU:',
            gpuErr
          );
          delegate = 'CPU';
          instance = await PoseLandmarker.createFromOptions(vision, {
            baseOptions: {
              modelAssetPath: POSE_LITE_MODEL_CDN_URL,
              delegate: 'CPU',
            },
            runningMode: 'VIDEO',
            numPoses: 1,
            minPoseDetectionConfidence: 0.5,
            minPosePresenceConfidence: 0.5,
            minTrackingConfidence: 0.5,
          });
        }

        if (this.closed) {
          instance.close();
          return;
        }

        this.landmarker = instance;
        onStatus?.(delegate === 'GPU' ? 'ready-gpu' : 'ready-cpu', null);
      } catch (err) {
        if (this.closed) return;
        const msg =
          err instanceof Error
            ? err.message
            : 'Failed to load PoseLandmarker model';
        onStatus?.('error', msg);
      } finally {
        this.initPromise = null;
      }
    })();

    return this.initPromise;
  }

  isReady(): boolean {
    return this.landmarker !== null && !this.closed;
  }

  clearCache(): void {
    this.cachedPose = undefined;
    this.cachedAtMs = -Infinity;
    this.frameParity = 0;
  }

  /**
   * Runs PoseLandmarker on every 2nd video frame and returns the latest cached pose
   * on alternate frames so total per-frame latency stays bounded on phones.
   */
  detectHalfCadence(
    video: HTMLVideoElement,
    timestampMs: number
  ): PoseDetectionOutput {
    if (!this.landmarker || this.closed) {
      return { pose: undefined, latencyMs: 0, ranInference: false };
    }
    if (
      video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA ||
      video.videoWidth === 0 ||
      video.videoHeight === 0
    ) {
      return { pose: undefined, latencyMs: 0, ranInference: false };
    }

    this.frameParity = (this.frameParity + 1) % 2;
    if (this.frameParity === 1) {
      const freshCached =
        timestampMs - this.cachedAtMs <= CACHED_POSE_MAX_AGE_MS
          ? this.cachedPose
          : undefined;
      return {
        pose: freshCached,
        latencyMs: 0,
        ranInference: false,
      };
    }

    const monotonicTs =
      timestampMs <= this.lastTimestampMs
        ? this.lastTimestampMs + 0.001
        : timestampMs;
    this.lastTimestampMs = monotonicTs;

    const start = performance.now();
    const result: PoseLandmarkerResult = this.landmarker.detectForVideo(
      video,
      monotonicTs
    );
    const latencyMs = performance.now() - start;

    const mapped = mapPoseResult(result);
    this.cachedPose = mapped;
    this.cachedAtMs = timestampMs;

    return {
      pose: mapped,
      latencyMs,
      ranInference: true,
    };
  }

  close(): void {
    this.closed = true;
    this.clearCache();
    if (this.landmarker) {
      this.landmarker.close();
      this.landmarker = null;
    }
    this.lastTimestampMs = -1;
  }
}

function mapPoseResult(result: PoseLandmarkerResult): TrackedPose | undefined {
  const normList = result.landmarks?.[0];
  const worldList = result.worldLandmarks?.[0];
  if (!normList || !worldList || normList.length < 33 || worldList.length < 33) {
    return undefined;
  }

  let visSum = 0;
  for (const idx of CORE_POSE_INDICES) {
    visSum += normList[idx]?.visibility ?? 0;
  }
  const score = Math.min(1, Math.max(0, visSum / CORE_POSE_INDICES.length));
  if (score < 0.2) {
    return undefined;
  }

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

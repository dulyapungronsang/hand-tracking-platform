import {
  FilesetResolver,
  HandLandmarker,
  type HandLandmarkerResult,
} from '@mediapipe/tasks-vision';
import type {
  Handedness,
  HandFrameListener,
  HandFramePacket,
  HandFrameStream,
  ModelStatus,
} from '../types/tracking';

const WASM_CDN_URL =
  'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm';
const HAND_MODEL_CDN_URL =
  'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';

export function createHandFrameStream(): HandFrameStream {
  const listeners = new Set<HandFrameListener>();
  const latestRef: { current: HandFramePacket | null } = { current: null };

  return {
    latestRef,
    subscribe(listener: HandFrameListener): () => void {
      listeners.add(listener);
      return () => {
        listeners.delete(listener);
      };
    },
    emit(packet: HandFramePacket): void {
      latestRef.current = packet;
      listeners.forEach((listener) => {
        listener(packet);
      });
    },
    clear(): void {
      latestRef.current = null;
    },
    getSubscriberCount(): number {
      return listeners.size;
    },
  };
}

/**
 * Shared decoupled frame stream for Phase 2 (3D rig) & Phase 4 (network transport).
 * External consumers can subscribe via `handFrameStream.subscribe(fn)` or read
 * `handFrameStream.latestRef.current` directly without coupling to React UI state.
 */
export const handFrameStream = createHandFrameStream();

export interface DetectionOutput {
  packet: HandFramePacket;
  latencyMs: number;
}

export class HandTracker {
  private landmarker: HandLandmarker | null = null;
  private lastTimestampMs = -1;
  private closed = false;
  private activeDelegate: 'GPU' | 'CPU' | null = null;

  async init(
    onStatus?: (status: ModelStatus, error: string | null) => void
  ): Promise<void> {
    this.closed = false;
    onStatus?.('loading', null);

    try {
      const vision = await FilesetResolver.forVisionTasks(WASM_CDN_URL);
      if (this.closed) return;

      let instance: HandLandmarker | null = null;
      let delegate: 'GPU' | 'CPU' = 'GPU';

      try {
        instance = await HandLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: HAND_MODEL_CDN_URL,
            delegate: 'GPU',
          },
          runningMode: 'VIDEO',
          numHands: 2,
          minHandDetectionConfidence: 0.5,
          minHandPresenceConfidence: 0.5,
          minTrackingConfidence: 0.5,
        });
      } catch (gpuError) {
        console.warn(
          '[HandTracker] GPU delegate unavailable, falling back to CPU:',
          gpuError
        );
        delegate = 'CPU';
        instance = await HandLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: HAND_MODEL_CDN_URL,
            delegate: 'CPU',
          },
          runningMode: 'VIDEO',
          numHands: 2,
          minHandDetectionConfidence: 0.5,
          minHandPresenceConfidence: 0.5,
          minTrackingConfidence: 0.5,
        });
      }

      if (this.closed) {
        instance.close();
        return;
      }

      this.landmarker = instance;
      this.activeDelegate = delegate;
      onStatus?.(delegate === 'GPU' ? 'ready-gpu' : 'ready-cpu', null);
    } catch (err) {
      if (this.closed) return;
      const message =
        err instanceof Error ? err.message : 'Failed to load HandLandmarker model';
      onStatus?.('error', message);
    }
  }

  isReady(): boolean {
    return this.landmarker !== null && !this.closed;
  }

  getDelegate(): 'GPU' | 'CPU' | null {
    return this.activeDelegate;
  }

  detect(
    video: HTMLVideoElement,
    timestampMs: number,
    cameraId: string
  ): DetectionOutput | null {
    if (!this.landmarker || this.closed) return null;
    if (
      video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA ||
      video.videoWidth === 0 ||
      video.videoHeight === 0
    ) {
      return null;
    }

    // MediaPipe VIDEO mode strictly requires monotonically increasing timestamps
    const monotonicTs =
      timestampMs <= this.lastTimestampMs
        ? this.lastTimestampMs + 0.001
        : timestampMs;
    this.lastTimestampMs = monotonicTs;

    const start = performance.now();
    const result: HandLandmarkerResult = this.landmarker.detectForVideo(
      video,
      monotonicTs
    );
    const latencyMs = performance.now() - start;

    const packet = mapResultToPacket(result, monotonicTs, cameraId);
    return { packet, latencyMs };
  }

  close(): void {
    this.closed = true;
    if (this.landmarker) {
      this.landmarker.close();
      this.landmarker = null;
    }
    this.activeDelegate = null;
    this.lastTimestampMs = -1;
  }
}

function normalizeHandedness(raw: string | undefined): Handedness {
  return raw?.toLowerCase() === 'left' ? 'Left' : 'Right';
}

function mapResultToPacket(
  result: HandLandmarkerResult,
  timestamp: number,
  cameraId: string
): HandFramePacket {
  const count = result.landmarks.length;
  const handednessList = result.handedness ?? result.handednesses ?? [];
  const hands: HandFramePacket['hands'] = [];

  for (let i = 0; i < count; i++) {
    const rawLandmarks = result.landmarks[i] ?? [];
    const rawWorldLandmarks = result.worldLandmarks[i] ?? [];
    const category = handednessList[i]?.[0];

    hands.push({
      handedness: normalizeHandedness(
        category?.categoryName || category?.displayName
      ),
      score: category?.score ?? 0,
      landmarks: rawLandmarks.map((pt) => ({
        x: pt.x,
        y: pt.y,
        z: pt.z,
      })),
      worldLandmarks: rawWorldLandmarks.map((pt) => ({
        x: pt.x,
        y: pt.y,
        z: pt.z,
      })),
    });
  }

  return {
    timestamp,
    cameraId,
    hands,
  };
}

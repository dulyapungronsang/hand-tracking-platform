import type { DetectedObject2D } from '../types/tracking';

export type ObjectExecutionProvider = 'webgpu' | 'wasm' | 'none';
export type ObjectInputSize = 320 | 640;

export const DEFAULT_YOLO_MODEL_URL = './models/yolo11n.onnx';
export const COCO_80_CLASSES: readonly string[] = [
  'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck',
  'boat', 'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench',
  'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra',
  'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
  'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove',
  'skateboard', 'surfboard', 'tennis racket', 'bottle', 'wine glass', 'cup',
  'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange',
  'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
  'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse',
  'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
  'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear',
  'hair drier', 'toothbrush',
];

export function getObjectClassName(
  classId: number,
  customClasses?: readonly string[]
): string {
  const list = customClasses && customClasses.length > 0 ? customClasses : COCO_80_CLASSES;
  return list[classId] ?? `cls_${classId}`;
}

export interface ObjectTrackerStatus {
  state: 'idle' | 'loading' | 'ready' | 'missing-model' | 'error';
  provider: ObjectExecutionProvider;
  message: string | null;
  lastInferenceMs: number;
}

interface OrtLikeSession {
  inputNames: readonly string[];
  outputNames: readonly string[];
  run: (feeds: Record<string, unknown>) => Promise<Record<string, { data: Float32Array; dims: readonly number[] }>>;
  release?: () => Promise<void>;
}

interface OrtModule {
  env: {
    wasm: {
      wasmPaths?: string;
      numThreads?: number;
    };
  };
  Tensor: new (type: 'float32', data: Float32Array, dims: number[]) => unknown;
  InferenceSession: {
    create: (
      source: string | ArrayBuffer | Uint8Array,
      options: { executionProviders: string[] }
    ) => Promise<OrtLikeSession>;
  };
}

function computeIoU(a: DetectedObject2D, b: DetectedObject2D): number {
  const ax0 = a.cx - a.w * 0.5;
  const ay0 = a.cy - a.h * 0.5;
  const ax1 = a.cx + a.w * 0.5;
  const ay1 = a.cy + a.h * 0.5;
  const bx0 = b.cx - b.w * 0.5;
  const by0 = b.cy - b.h * 0.5;
  const bx1 = b.cx + b.w * 0.5;
  const by1 = b.cy + b.h * 0.5;

  const ix = Math.max(0, Math.min(ax1, bx1) - Math.max(ax0, bx0));
  const iy = Math.max(0, Math.min(ay1, by1) - Math.max(ay0, by0));
  const inter = ix * iy;
  if (inter <= 0) return 0;
  const union = a.w * a.h + b.w * b.h - inter;
  return union > 1e-6 ? inter / union : 0;
}

/**
 * Decodes anchor-free YOLO11 output tensor `[1, 4 + numClasses, N]`, un-letterboxes
 * boxes to raw normalized `[0..1]` video coordinates, and applies greedy NMS.
 */
export function decodeYolo11Output(
  data: Float32Array,
  dims: readonly number[],
  inputSize: number,
  padX: number,
  padY: number,
  scale: number,
  videoW: number,
  videoH: number,
  scoreThreshold = 0.4,
  iouThreshold = 0.45,
  maxDetections = 8
): DetectedObject2D[] {
  if (dims.length !== 3 || dims[0] !== 1) return [];
  const channels = dims[1];
  const anchors = dims[2];
  const numClasses = channels - 4;
  if (numClasses <= 0 || anchors <= 0) return [];

  const candidates: DetectedObject2D[] = [];

  for (let i = 0; i < anchors; i++) {
    let bestScore = scoreThreshold;
    let bestClass = -1;
    for (let c = 0; c < numClasses; c++) {
      const s = data[(4 + c) * anchors + i];
      if (s > bestScore) {
        bestScore = s;
        bestClass = c;
      }
    }
    if (bestClass < 0) continue;

    const rawCx = data[i];
    const rawCy = data[anchors + i];
    const rawW = data[2 * anchors + i];
    const rawH = data[3 * anchors + i];

    // If model emits normalized [0..1] boxes, scale up to inputSize
    const isNorm = rawW <= 2 && rawH <= 2 && rawCx <= 2 && rawCy <= 2;
    const cxIn = isNorm ? rawCx * inputSize : rawCx;
    const cyIn = isNorm ? rawCy * inputSize : rawCy;
    const wIn = isNorm ? rawW * inputSize : rawW;
    const hIn = isNorm ? rawH * inputSize : rawH;

    // Un-letterbox back to original unmirrored normalized [0..1] coords
    const cx = Math.max(0, Math.min(1, (cxIn - padX) / (scale * videoW)));
    const cy = Math.max(0, Math.min(1, (cyIn - padY) / (scale * videoH)));
    const w = Math.max(0, Math.min(1, wIn / (scale * videoW)));
    const h = Math.max(0, Math.min(1, hIn / (scale * videoH)));
    if (w < 0.015 || h < 0.015) continue;

    candidates.push({ classId: bestClass, score: bestScore, cx, cy, w, h });
  }

  candidates.sort((a, b) => b.score - a.score);
  const kept: DetectedObject2D[] = [];
  for (let i = 0; i < candidates.length && kept.length < maxDetections; i++) {
    const c = candidates[i];
    let suppressed = false;
    for (let k = 0; k < kept.length; k++) {
      if (kept[k].classId === c.classId && computeIoU(c, kept[k]) > iouThreshold) {
        suppressed = true;
        break;
      }
    }
    if (!suppressed) kept.push(c);
  }
  return kept;
}

/**
 * Lazy-loaded ONNX Runtime Web (WebGPU -> WASM fallback) YOLO11n Object Detector
 * with reusable letterbox preprocessing and optional Auto-Lighting gamma boost.
 */
export class YoloObjectTracker {
  private ort: OrtModule | null = null;
  private session: OrtLikeSession | null = null;
  private customClassNames: string[] = [...COCO_80_CLASSES];

  private canvas: HTMLCanvasElement | null = null;
  private ctx: CanvasRenderingContext2D | null = null;
  private nchwBuffer: Float32Array = new Float32Array(3 * 320 * 320);
  private currentSize: ObjectInputSize = 320;
  private gammaLut = new Uint8Array(256);

  private inFlight = false;
  private lastTriggerMs = -Infinity;
  private lastObjects: DetectedObject2D[] = [];
  private status: ObjectTrackerStatus = {
    state: 'idle',
    provider: 'none',
    message: null,
    lastInferenceMs: 0,
  };

  public getStatus(): ObjectTrackerStatus {
    return this.status;
  }

  public getLatestObjects(): DetectedObject2D[] {
    return this.lastObjects;
  }

  public setCustomClasses(names: string[]): void {
    const cleaned = names.map((s) => s.trim()).filter(Boolean);
    this.customClassNames = cleaned.length > 0 ? cleaned : [...COCO_80_CLASSES];
  }

  public getClassNames(): readonly string[] {
    return this.customClassNames;
  }

  public setInputSize(size: ObjectInputSize): void {
    if (size === this.currentSize) return;
    this.currentSize = size;
    this.nchwBuffer = new Float32Array(3 * size * size);
    if (this.canvas) {
      this.canvas.width = size;
      this.canvas.height = size;
    }
  }

  private async ensureOrt(): Promise<OrtModule> {
    if (this.ort) return this.ort;
    const mod = (await import('onnxruntime-web')) as unknown as OrtModule;
    // Configure WASM runtime path safely via CDN matching installed package version
    if (mod.env?.wasm) {
      mod.env.wasm.wasmPaths =
        'https://cdn.jsdelivr.net/npm/onnxruntime-web/dist/';
      mod.env.wasm.numThreads = 1;
    }
    this.ort = mod;
    return mod;
  }

  public async initFromUrl(url = DEFAULT_YOLO_MODEL_URL): Promise<ObjectTrackerStatus> {
    this.status = {
      state: 'loading',
      provider: 'none',
      message: 'Checking model file...',
      lastInferenceMs: 0,
    };
    try {
      const resp = await fetch(url);
      if (!resp.ok) {
        this.status = {
          state: 'missing-model',
          provider: 'none',
          message:
            'No /models/yolo11n.onnx found. Select a local .onnx file below.',
          lastInferenceMs: 0,
        };
        return this.status;
      }
      const bytes = await resp.arrayBuffer();
      return await this.initFromBuffer(bytes);
    } catch {
      this.status = {
        state: 'missing-model',
        provider: 'none',
        message:
          'Unable to fetch /models/yolo11n.onnx. Select a local .onnx file below.',
        lastInferenceMs: 0,
      };
      return this.status;
    }
  }

  public async initFromBuffer(buffer: ArrayBuffer): Promise<ObjectTrackerStatus> {
    this.status = {
      state: 'loading',
      provider: 'none',
      message: 'Initializing ONNX Runtime Web...',
      lastInferenceMs: 0,
    };

    try {
      const ort = await this.ensureOrt();
      await this.session?.release?.();
      this.session = null;

      const bytes = new Uint8Array(buffer);
      let loadedProvider: ObjectExecutionProvider = 'wasm';
      try {
        this.session = await ort.InferenceSession.create(bytes, {
          executionProviders: ['webgpu', 'wasm'],
        });
        loadedProvider =
          typeof navigator !== 'undefined' && 'gpu' in navigator
            ? 'webgpu'
            : 'wasm';
      } catch {
        this.session = await ort.InferenceSession.create(bytes, {
          executionProviders: ['wasm'],
        });
        loadedProvider = 'wasm';
      }

      if (!this.canvas && typeof document !== 'undefined') {
        this.canvas = document.createElement('canvas');
        this.canvas.width = this.currentSize;
        this.canvas.height = this.currentSize;
        this.ctx = this.canvas.getContext('2d', { willReadFrequently: true });
      }

      this.status = {
        state: 'ready',
        provider: loadedProvider,
        message: `YOLO11 ready (${loadedProvider.toUpperCase()})`,
        lastInferenceMs: 0,
      };
      return this.status;
    } catch (err) {
      this.status = {
        state: 'error',
        provider: 'none',
        message: err instanceof Error ? err.message : 'Failed to load ONNX model',
        lastInferenceMs: 0,
      };
      return this.status;
    }
  }

  public isReady(): boolean {
    return this.status.state === 'ready' && this.session !== null;
  }

  /**
   * Non-blocking throttled inference trigger (~6–10 Hz).
   * Skips firing while a previous inference promise is still in flight.
   */
  public triggerAsync(
    video: HTMLVideoElement,
    nowMs: number,
    autoLighting: boolean,
    targetHz = 8
  ): void {
    if (!this.isReady() || !this.session || !this.ort || this.inFlight) return;
    if (video.videoWidth === 0 || video.videoHeight === 0) return;
    const minIntervalMs = 1000 / Math.max(1, targetHz);
    if (nowMs - this.lastTriggerMs < minIntervalMs) return;
    this.lastTriggerMs = nowMs;

    if (!this.canvas || !this.ctx) return;
    const S = this.currentSize;
    const vw = video.videoWidth;
    const vh = video.videoHeight;
    const scale = Math.min(S / vw, S / vh);
    const drawW = Math.round(vw * scale);
    const drawH = Math.round(vh * scale);
    const padX = Math.floor((S - drawW) * 0.5);
    const padY = Math.floor((S - drawH) * 0.5);

    this.ctx.fillStyle = '#727272';
    this.ctx.fillRect(0, 0, S, S);
    this.ctx.drawImage(video, padX, padY, drawW, drawH);

    const imgData = this.ctx.getImageData(0, 0, S, S).data;
    const area = S * S;

    let useLut = false;
    if (autoLighting) {
      // Sample every 16th pixel for ultra-fast luminance check
      let lumSum = 0;
      let lumCount = 0;
      for (let p = 0; p < area * 4; p += 64) {
        lumSum += 0.299 * imgData[p] + 0.587 * imgData[p + 1] + 0.114 * imgData[p + 2];
        lumCount += 1;
      }
      const meanLum = lumCount > 0 ? lumSum / lumCount : 128;
      if (meanLum < 98 || meanLum > 195) {
        useLut = true;
        const gamma = meanLum < 98 ? 0.68 : 1.32;
        for (let i = 0; i < 256; i++) {
          this.gammaLut[i] = Math.min(
            255,
            Math.max(0, Math.round(Math.pow(i / 255, gamma) * 255))
          );
        }
      }
    }

    const rOff = 0;
    const gOff = area;
    const bOff = area * 2;
    const inv255 = 1 / 255;

    if (useLut) {
      for (let i = 0; i < area; i++) {
        const p = i * 4;
        this.nchwBuffer[rOff + i] = this.gammaLut[imgData[p]] * inv255;
        this.nchwBuffer[gOff + i] = this.gammaLut[imgData[p + 1]] * inv255;
        this.nchwBuffer[bOff + i] = this.gammaLut[imgData[p + 2]] * inv255;
      }
    } else {
      for (let i = 0; i < area; i++) {
        const p = i * 4;
        this.nchwBuffer[rOff + i] = imgData[p] * inv255;
        this.nchwBuffer[gOff + i] = imgData[p + 1] * inv255;
        this.nchwBuffer[bOff + i] = imgData[p + 2] * inv255;
      }
    }

    this.inFlight = true;
    const t0 = performance.now();
    const inputName = this.session.inputNames[0];
    const outputName = this.session.outputNames[0];
    const tensor = new this.ort.Tensor('float32', this.nchwBuffer, [1, 3, S, S]);

    void this.session
      .run({ [inputName]: tensor })
      .then((results) => {
        const out = results[outputName];
        if (out && out.data && out.dims) {
          this.lastObjects = decodeYolo11Output(
            out.data,
            out.dims,
            S,
            padX,
            padY,
            scale,
            vw,
            vh
          );
        }
        const elapsed = performance.now() - t0;
        this.status = {
          ...this.status,
          lastInferenceMs: Number(elapsed.toFixed(1)),
        };
      })
      .catch(() => {
        // Silently swallow transient inference error
      })
      .finally(() => {
        this.inFlight = false;
      });
  }

  public clear(): void {
    this.lastObjects = [];
  }

  public dispose(): void {
    void this.session?.release?.();
    this.session = null;
    this.lastObjects = [];
    this.status = {
      state: 'idle',
      provider: 'none',
      message: null,
      lastInferenceMs: 0,
    };
  }
}

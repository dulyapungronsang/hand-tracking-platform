export type Handedness = 'Left' | 'Right';
export type TrackingMode = 'HANDS_ONLY' | 'HANDS_AND_POSE';

export interface Point3D {
  x: number;
  y: number;
  z: number;
}

export interface PoseLandmark2D {
  x: number;
  y: number;
  z: number;
  visibility: number;
}

export interface TrackedPose {
  score: number;
  landmarks: PoseLandmark2D[]; // 33 normalized points with visibility
  worldLandmarks: Point3D[];   // 33 metric 3D points
}

export interface TrackedHand {
  handedness: Handedness;
  score: number;
  landmarks: Array<{ x: number; y: number; z: number }>;      // 21 normalized points
  worldLandmarks: Array<{ x: number; y: number; z: number }>; // 21 metric 3D points
}

export interface HandFramePacket {
  timestamp: number;
  cameraId: string;
  hands: Array<{
    handedness: 'Left' | 'Right';
    score: number;
    landmarks: Array<{ x: number; y: number; z: number }>;      // 21 normalized points
    worldLandmarks: Array<{ x: number; y: number; z: number }>; // 21 metric 3D points
  }>;
  pose?: TrackedPose;
}

export type HandFrameListener = (packet: HandFramePacket) => void;

export interface HandFrameStream {
  readonly latestRef: { current: HandFramePacket | null };
  subscribe: (listener: HandFrameListener) => () => void;
  emit: (packet: HandFramePacket) => void;
  clear: () => void;
  getSubscriberCount: () => number;
}

export type ResolutionPresetId = '640x480' | '1280x720';

export interface ResolutionPreset {
  id: ResolutionPresetId;
  label: string;
  width: number;
  height: number;
}

export const RESOLUTION_PRESETS: Record<ResolutionPresetId, ResolutionPreset> = {
  '640x480': { id: '640x480', label: '640 × 480 (VGA)', width: 640, height: 480 },
  '1280x720': { id: '1280x720', label: '1280 × 720 (HD)', width: 1280, height: 720 },
};

export interface CameraDevice {
  deviceId: string;
  label: string;
}

export type ModelStatus = 'loading' | 'ready-gpu' | 'ready-cpu' | 'error';

export interface HudMetrics {
  fps: number;
  latencyMs: number;
  handCount: number;
  modelStatus: ModelStatus;
  modelError: string | null;
}

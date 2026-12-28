export type Handedness = 'Left' | 'Right';
export type TrackingMode = 'HANDS_ONLY' | 'HANDS_AND_POSE' | 'HOLISTIC_543';
export type ModelTier = 'LITE' | 'FULL';
export type FaceMode = 'OFF' | 'HEAD' | 'MESH_478' | 'BOTH';

/**
 * Canonical 52 ARKit / MediaPipe Face Blendshape names mapped strictly by index 0..51.
 * Never transmit string names over the network.
 */
export const ARKIT_BLENDSHAPE_NAMES = [
  'browDownLeft',
  'browDownRight',
  'browInnerUp',
  'browOuterUpLeft',
  'browOuterUpRight',
  'cheekPuff',
  'cheekSquintLeft',
  'cheekSquintRight',
  'eyeBlinkLeft',
  'eyeBlinkRight',
  'eyeLookDownLeft',
  'eyeLookDownRight',
  'eyeLookInLeft',
  'eyeLookInRight',
  'eyeLookOutLeft',
  'eyeLookOutRight',
  'eyeLookUpLeft',
  'eyeLookUpRight',
  'eyeSquintLeft',
  'eyeSquintRight',
  'eyeWideLeft',
  'eyeWideRight',
  'jawForward',
  'jawLeft',
  'jawOpen',
  'jawRight',
  'mouthClose',
  'mouthDimpleLeft',
  'mouthDimpleRight',
  'mouthFrownLeft',
  'mouthFrownRight',
  'mouthFunnel',
  'mouthLeft',
  'mouthLowerDownLeft',
  'mouthLowerDownRight',
  'mouthPressLeft',
  'mouthPressRight',
  'mouthPucker',
  'mouthRight',
  'mouthRollLower',
  'mouthRollUpper',
  'mouthShrugLower',
  'mouthShrugUpper',
  'mouthSmileLeft',
  'mouthSmileRight',
  'mouthStretchLeft',
  'mouthStretchRight',
  'mouthUpperUpLeft',
  'mouthUpperUpRight',
  'noseSneerLeft',
  'noseSneerRight',
  'tongueOut',
] as const;

export type ArkitBlendshapeName = (typeof ARKIT_BLENDSHAPE_NAMES)[number];

export interface FaceTrackingData {
  score: number;
  headPose: {
    position: [number, number, number];
    quaternion: [number, number, number, number];
  };
  blendshapes: number[]; // length 52, values [0..1] ordered by ARKIT_BLENDSHAPE_NAMES
  landmarks?: Array<{ x: number; y: number; z: number }>; // optional 478 normalized points
}

export interface RoiBox2D {
  label: 'FACE' | 'LEFT_HAND' | 'RIGHT_HAND';
  x: number; // normalized [0..1] left
  y: number; // normalized [0..1] top
  w: number; // normalized [0..1] width
  h: number; // normalized [0..1] height
}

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

export interface DetectedObject2D {
  classId: number;
  score: number;
  cx: number; // normalized [0..1]
  cy: number; // normalized [0..1]
  w: number;  // normalized [0..1]
  h: number;  // normalized [0..1]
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
  face?: FaceTrackingData;
  roiBoxes?: RoiBox2D[];
  objects?: DetectedObject2D[];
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

export type InteractionMode = 'INTERACT' | 'DRAW' | 'HYBRID';

export type SandboxObjectKind = 'CUBE' | 'SPHERE' | 'BLOCK';

export type HandGesture =
  | 'NONE'
  | 'PINCH'
  | 'POINT'
  | 'FIST'
  | 'PEACE'
  | 'OPEN_PALM';

export interface SandboxObjectSnapshot {
  id: string;
  kind: SandboxObjectKind;
  position: [number, number, number];
  quaternion: [number, number, number, number];
  scale: number;
  color: string;
}

export interface AirStrokeSnapshot {
  id: string;
  color: string;
  radius: number;
  points: Array<[number, number, number]>;
}

export interface SandboxSceneSnapshot {
  timestamp: number;
  gravityEnabled: boolean;
  objects: SandboxObjectSnapshot[];
  strokes: AirStrokeSnapshot[];
}

export const AIR_BRUSH_COLORS = [
  '#38bdf8', // Sky Cyan
  '#34d399', // Emerald
  '#f472b6', // Pink
  '#fbbf24', // Amber
  '#a78bfa', // Violet
] as const;

export const MIN_BRUSH_RADIUS = 0.008;
export const MAX_BRUSH_RADIUS = 0.024;
export const DEFAULT_BRUSH_RADIUS = 0.013;

export interface SandboxHudTelemetry {
  leftGesture: HandGesture;
  rightGesture: HandGesture;
  holdCommandLabel: string | null;
  holdProgress: number; // 0..1
  activeTwoHandScale: number | null;
  objectCount: number;
  strokeCount: number;
  gravityEnabled: boolean;
}

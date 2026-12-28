export type ReflexPhase = 'NORMAL' | 'WITHDRAWING' | 'RECOVERING';
export type ReflexTrigger =
  | 'NONE'
  | 'IMPACT'
  | 'OVERLOAD'
  | 'THERMAL'
  | 'SELF_COLLISION';
export type GazeMode = 'USER_GAZE' | 'TRACK_OBJECT' | 'TRACK_HAND';
export type CoContractionMode = 'AUTO' | 'MANUAL';

export interface MuscleThermalState {
  id: string;
  fatigue: number; // 0..1
  tempC: number; // 36.5..70.0
  capacityFactor: number; // 0.35..1.0
  overheated: boolean; // >= 58°C
}

export interface ReflexSideState {
  side: 'L' | 'R';
  phase: ReflexPhase;
  trigger: ReflexTrigger;
  timerMs: number;
  peakImpactN: number;
}

export interface NeuromotorSettings {
  coContractionMode: CoContractionMode;
  manualCoContraction: number; // 0..1
  fatigueEnabled: boolean;
  fatigueRate: 1 | 5; // 1x Real / 5x Demo
  thermalViewEnabled: boolean;
  reflexEnabled: boolean;
  gazeMode: GazeMode;
}

export interface NeuromotorTelemetry {
  coContractionLevel: number;
  effectiveStiffnessScale: number;
  maxTempC: number;
  hottestMuscleId: string;
  avgFatigue: number;
  tremorRms: number;
  leftReflex: ReflexSideState;
  rightReflex: ReflexSideState;
  gazeYawRad: number;
  gazePitchRad: number;
  gazeMode: GazeMode;
  safetyCutActive: boolean;
}

export interface NeuromotorSnapshot extends NeuromotorTelemetry {
  timestamp: number;
}

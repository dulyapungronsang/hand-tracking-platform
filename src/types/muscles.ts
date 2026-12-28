export type MuscleDriveMode = 'TENDON_MUSCLE' | 'IDEAL_PD';
export type MuscleSide = 'C' | 'L' | 'R';
export type MuscleGroup =
  | 'NECK'
  | 'TORSO'
  | 'SHOULDER'
  | 'ELBOW'
  | 'FOREARM'
  | 'WRIST';

export interface TendonWaypoint {
  linkName: string;
  localOffset: [number, number, number];
  isPulley?: boolean;
}

export interface MuscleSpec {
  id: string;
  label: string;
  side: MuscleSide;
  group: MuscleGroup;
  maxForceN: number;
  optimalLengthM: number;
  slackLengthM: number;
  maxVelocityMps: number;
  bellySegmentIndex: number;
  waypoints: TendonWaypoint[];
  spannedJointIds: string[];
}

export interface MuscleState {
  id: string;
  lengthM: number;
  velocityMps: number;
  activation: number;
  tensionN: number;
  maxAvailableForceN: number;
  passiveForceN: number;
  loadRatio: number;
  residualLimited: boolean;
}

export interface MuscleTelemetryTopItem {
  id: string;
  label: string;
  loadRatio: number;
  tensionN: number;
}

export interface MuscleControlSettings {
  driveMode: MuscleDriveMode;
  strengthScale: number; // 0.3 .. 2.0
  forceVelocityEnabled: boolean;
  showMuscles: boolean;
  showPulleys: boolean;
  xrayChassis: boolean;
}

export interface MusculoskeletalTelemetry {
  driveMode: MuscleDriveMode;
  totalTensionN: number;
  peakMuscleId: string;
  peakLoadRatio: number;
  torqueResidualRmsNm: number;
  topMuscles: MuscleTelemetryTopItem[];
}

export interface MusculoskeletalSnapshot {
  timestamp: number;
  driveMode: MuscleDriveMode;
  muscles: Record<string, MuscleState>;
  totalTensionN: number;
  peakMuscleId: string;
  peakLoadRatio: number;
  torqueResidualRmsNm: number;
}

export type FingerId = 'THUMB' | 'INDEX' | 'MIDDLE' | 'RING' | 'PINKY';
export type TaxelSide = 'L' | 'R';
export type ComplianceMode = 'RAW' | 'ADAPTIVE_COMPLIANCE';
export type GraspObjectKind = 'RIGID_BLOCK' | 'SOFT_BALL' | 'FRAGILE_CUP';

export type TaxelId =
  | 'L_THUMB' | 'L_INDEX' | 'L_MIDDLE' | 'L_RING' | 'L_PINKY' | 'L_PALM'
  | 'R_THUMB' | 'R_INDEX' | 'R_MIDDLE' | 'R_RING' | 'R_PINKY' | 'R_PALM';

export const TAXEL_IDS: readonly TaxelId[] = [
  'L_THUMB', 'L_INDEX', 'L_MIDDLE', 'L_RING', 'L_PINKY', 'L_PALM',
  'R_THUMB', 'R_INDEX', 'R_MIDDLE', 'R_RING', 'R_PINKY', 'R_PALM',
];

export interface TaxelReading {
  id: TaxelId;
  side: TaxelSide;
  worldPos: [number, number, number];
  normalForceN: number;
  shearForceN: number;
  slipSpeedMps: number;
  slipping: boolean;
  loadRatio: number;
  contactObjectId: string | null;
}

export interface FingerTendonState {
  id: string;
  side: TaxelSide;
  finger: FingerId;
  role: 'FLEXOR' | 'EXTENSOR';
  lengthM: number;
  tensionN: number;
  maxForceN: number;
  loadRatio: number;
}

export interface GraspObjectSpec {
  id: string;
  kind: GraspObjectKind;
  label: string;
  massKg: number;
  stiffnessNpm: number;
  frictionMu: number;
  crushThresholdN: number | null;
  initialPos: [number, number, number];
  halfExtents: [number, number, number]; // box half-size, or [r, r, r] sphere, or [r, halfH, r] cylinder
}

export interface GraspObjectState {
  id: string;
  kind: GraspObjectKind;
  position: [number, number, number];
  quaternion: [number, number, number, number];
  crushed: boolean;
  squashAmount: number; // 0..1
  lifted: boolean;
  contactCount: number;
  totalNormalForceN: number;
}

export interface TactileControlSettings {
  complianceMode: ComplianceMode;
  frictionMuScale: number; // 0.4 .. 1.4
  complianceSoftness: number; // 0.2 .. 1.5
  showFingerTendons: boolean;
  showContactForces: boolean;
  syncRealProp: boolean;
}

export interface TactileGraspTelemetry {
  totalGripForceN: number;
  activeSlipCount: number;
  complianceMode: ComplianceMode;
  fragileCupCrushed: boolean;
  taxels: TaxelReading[];
  objects: GraspObjectState[];
}

export interface TactileGraspSnapshot {
  timestamp: number;
  taxels: Record<string, TaxelReading>;
  fingerTendons: Record<string, FingerTendonState>;
  objects: GraspObjectState[];
  totalGripForceN: number;
  activeSlipCount: number;
  complianceMode: ComplianceMode;
}

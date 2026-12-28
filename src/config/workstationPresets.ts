import type { MuscleDriveMode } from '../types/muscles';
import type { CoContractionMode, GazeMode } from '../types/neuromotor';
import type { RobotViewMode } from '../types/robot';
import type { InteractionMode } from '../types/sandbox';
import type { FilterMode } from '../types/stream';
import type { ComplianceMode } from '../types/tactile';
import type { ModelTier, TrackingMode } from '../types/tracking';

export type PresetId =
  | 'QUICK_DEMO'
  | 'PRECISION_MOCAP'
  | 'ROBOT_TWIN_LAB'
  | 'LOW_POWER';

export type GroundingMode = 'OFF' | 'FOOT_LOCK';

export interface WorkstationPresetConfig {
  viewMode: RobotViewMode;
  sandboxMode: InteractionMode;
  trackingMode: TrackingMode;
  modelTier: ModelTier;
  streamFaceMesh478: boolean;
  undistortEnabled: boolean;
  temporalSyncEnabled: boolean;
  epipolarEnabled: boolean;
  filterMode: FilterMode;
  handIKEnabled: boolean;
  wholeBodyIKEnabled: boolean;
  groundingMode: GroundingMode;
  objectTrackingEnabled: boolean;
  driveMode: MuscleDriveMode;
  complianceMode: ComplianceMode;
  coContractionMode: CoContractionMode;
  fatigueEnabled: boolean;
  fatigueRate: 1 | 5;
  reflexEnabled: boolean;
  gazeMode: GazeMode;
}

export interface WorkstationPresetDefinition {
  id: PresetId;
  label: string;
  badge: string;
  summary: string;
  recommendedCams: string;
  config: WorkstationPresetConfig;
}

export const PRESET_STORAGE_KEY = 'workstation:preset:v1';
export const WIZARD_DISMISSED_KEY = 'workstation:wizardDismissed:v1';

export const WORKSTATION_PRESETS: ReadonlyArray<WorkstationPresetDefinition> = [
  {
    id: 'QUICK_DEMO',
    label: 'Quick Demo',
    badge: 'FAST START',
    summary: 'Balanced 3D sandbox with Holistic Lite, 1€ filter, and Hand IK.',
    recommendedCams: '1+ cam',
    config: {
      viewMode: 'SANDBOX',
      sandboxMode: 'HYBRID',
      trackingMode: 'HOLISTIC_543',
      modelTier: 'LITE',
      streamFaceMesh478: false,
      undistortEnabled: true,
      temporalSyncEnabled: true,
      epipolarEnabled: false,
      filterMode: 'ONE_EURO',
      handIKEnabled: true,
      wholeBodyIKEnabled: false,
      groundingMode: 'OFF',
      objectTrackingEnabled: false,
      driveMode: 'TENDON_MUSCLE',
      complianceMode: 'ADAPTIVE_COMPLIANCE',
      coContractionMode: 'AUTO',
      fatigueEnabled: false,
      fatigueRate: 1,
      reflexEnabled: true,
      gazeMode: 'USER_GAZE',
    },
  },
  {
    id: 'PRECISION_MOCAP',
    label: 'Precision MoCap',
    badge: 'MAX ACCURACY',
    summary: 'Full Holistic, 478 face mesh, Epipolar + Kalman 3D, Whole-Body IK & Foot Lock.',
    recommendedCams: '2+ cams',
    config: {
      viewMode: 'SANDBOX',
      sandboxMode: 'INTERACT',
      trackingMode: 'HOLISTIC_543',
      modelTier: 'FULL',
      streamFaceMesh478: true,
      undistortEnabled: true,
      temporalSyncEnabled: true,
      epipolarEnabled: true,
      filterMode: 'KALMAN_3D',
      handIKEnabled: true,
      wholeBodyIKEnabled: true,
      groundingMode: 'FOOT_LOCK',
      objectTrackingEnabled: false,
      driveMode: 'TENDON_MUSCLE',
      complianceMode: 'ADAPTIVE_COMPLIANCE',
      coContractionMode: 'AUTO',
      fatigueEnabled: false,
      fatigueRate: 1,
      reflexEnabled: true,
      gazeMode: 'USER_GAZE',
    },
  },
  {
    id: 'ROBOT_TWIN_LAB',
    label: 'Robot Twin Lab',
    badge: 'BIOMECHANICS',
    summary: '44-DOF twin with 32 tendons, adaptive compliance, co-contraction, fatigue & reflexes.',
    recommendedCams: '1–4 cams',
    config: {
      viewMode: 'ROBOT_TWIN',
      sandboxMode: 'INTERACT',
      trackingMode: 'HOLISTIC_543',
      modelTier: 'FULL',
      streamFaceMesh478: false,
      undistortEnabled: true,
      temporalSyncEnabled: true,
      epipolarEnabled: true,
      filterMode: 'KALMAN_3D',
      handIKEnabled: true,
      wholeBodyIKEnabled: true,
      groundingMode: 'FOOT_LOCK',
      objectTrackingEnabled: false,
      driveMode: 'TENDON_MUSCLE',
      complianceMode: 'ADAPTIVE_COMPLIANCE',
      coContractionMode: 'AUTO',
      fatigueEnabled: true,
      fatigueRate: 5,
      reflexEnabled: true,
      gazeMode: 'USER_GAZE',
    },
  },
  {
    id: 'LOW_POWER',
    label: 'Low Power',
    badge: 'THERMAL SAFE',
    summary: 'Hands-only Lite, 1€ filter, Ideal PD, and heavy post-filters disabled.',
    recommendedCams: 'Laptop / old PC',
    config: {
      viewMode: 'SANDBOX',
      sandboxMode: 'INTERACT',
      trackingMode: 'HANDS_ONLY',
      modelTier: 'LITE',
      streamFaceMesh478: false,
      undistortEnabled: false,
      temporalSyncEnabled: false,
      epipolarEnabled: false,
      filterMode: 'ONE_EURO',
      handIKEnabled: true,
      wholeBodyIKEnabled: false,
      groundingMode: 'OFF',
      objectTrackingEnabled: false,
      driveMode: 'IDEAL_PD',
      complianceMode: 'ADAPTIVE_COMPLIANCE',
      coContractionMode: 'AUTO',
      fatigueEnabled: false,
      fatigueRate: 1,
      reflexEnabled: false,
      gazeMode: 'USER_GAZE',
    },
  },
];

export const PRESET_BY_ID: Record<PresetId, WorkstationPresetDefinition> = {
  QUICK_DEMO: WORKSTATION_PRESETS[0],
  PRECISION_MOCAP: WORKSTATION_PRESETS[1],
  ROBOT_TWIN_LAB: WORKSTATION_PRESETS[2],
  LOW_POWER: WORKSTATION_PRESETS[3],
};

const DIFF_KEYS: ReadonlyArray<keyof WorkstationPresetConfig> = [
  'viewMode',
  'sandboxMode',
  'trackingMode',
  'modelTier',
  'streamFaceMesh478',
  'undistortEnabled',
  'temporalSyncEnabled',
  'epipolarEnabled',
  'filterMode',
  'handIKEnabled',
  'wholeBodyIKEnabled',
  'groundingMode',
  'objectTrackingEnabled',
  'driveMode',
  'complianceMode',
  'coContractionMode',
  'fatigueEnabled',
  'fatigueRate',
  'reflexEnabled',
  'gazeMode',
];

export function evaluatePresetDiff(
  current: WorkstationPresetConfig,
  presetId: PresetId
): { isCustom: boolean; diffCount: number; diffKeys: string[] } {
  const target = PRESET_BY_ID[presetId].config;
  const diffKeys: string[] = [];
  for (const key of DIFF_KEYS) {
    if (current[key] !== target[key]) {
      diffKeys.push(key);
    }
  }
  return {
    isCustom: diffKeys.length > 0,
    diffCount: diffKeys.length,
    diffKeys,
  };
}

export function loadSavedPresetId(): PresetId {
  try {
    const raw = window.localStorage.getItem(PRESET_STORAGE_KEY);
    if (
      raw === 'QUICK_DEMO' ||
      raw === 'PRECISION_MOCAP' ||
      raw === 'ROBOT_TWIN_LAB' ||
      raw === 'LOW_POWER'
    ) {
      return raw;
    }
  } catch {
    // Storage unavailable
  }
  return 'QUICK_DEMO';
}

export function savePresetId(id: PresetId): void {
  try {
    window.localStorage.setItem(PRESET_STORAGE_KEY, id);
  } catch {
    // Storage unavailable
  }
}

export function isWizardDismissed(): boolean {
  try {
    return window.localStorage.getItem(WIZARD_DISMISSED_KEY) === '1';
  } catch {
    return false;
  }
}

export function setWizardDismissed(dismissed: boolean): void {
  try {
    if (dismissed) window.localStorage.setItem(WIZARD_DISMISSED_KEY, '1');
    else window.localStorage.removeItem(WIZARD_DISMISSED_KEY);
  } catch {
    // Storage unavailable
  }
}

/**
 * Concise 1-line plain-language technical micro-hints (attached via native `title`).
 */
export const WORKSTATION_HINTS = {
  kpKd: 'Stiffness (Kp) pulls toward target; damping (Kd) absorbs bounce & oscillation.',
  lensUndistort: 'Removes fisheye/wide-angle lens bow before 2D-to-3D triangulation.',
  temporalSync: 'Aligns multi-camera timestamps using NTP-lite clock offset interpolation.',
  epipolarFilter: 'Rejects stray ghost landmarks that disagree with stereo camera geometry.',
  kalman3D: 'Adaptive 3D Kalman filter smooths fast motion while gating depth spikes.',
  wholeBodyIK: 'Enforces locked T-Pose bone lengths with analytical 2-bone arm/leg IK.',
  footGrounding: 'Pins planted feet to calibrated floor Y to prevent skating.',
  tendonVsPd: 'Switches between 32 Hill-type antagonistic muscles and ideal PD joint torques.',
  adaptiveCompliance: 'Limits grip squeeze force automatically on soft or fragile objects.',
  coContraction: 'Stiffens joints by co-activating opposing muscles without drifting position.',
  thermalView: 'Colors muscles by simulated temperature (36.5–70°C) with overheat glow.',
  protectiveReflex: 'Triggers rapid arm withdrawal on impact, overload, or critical heat.',
} as const;

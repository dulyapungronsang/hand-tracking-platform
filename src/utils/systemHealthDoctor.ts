import type { RobotViewMode } from '../types/robot';
import type { FilterMode } from '../types/stream';

export type HealthSeverity = 'OK' | 'WARN' | 'ERROR';

export type HealthCategory =
  | 'NETWORK'
  | 'CALIBRATION'
  | 'TRACKING'
  | 'COMPUTE'
  | 'ROBOT';

export type HealthFixActionId =
  | 'RETRY_P2P'
  | 'ENABLE_TEMPORAL_SYNC'
  | 'OPEN_CALIBRATION_STEP'
  | 'SWITCH_KALMAN_3D'
  | 'APPLY_LOW_POWER'
  | 'DISABLE_478_MESH'
  | 'COOL_ALL_MUSCLES'
  | 'CLEAR_ESTOP'
  | 'START_TPOSE'
  | 'ENABLE_LOCAL_CAM';

export interface HealthDiagnostic {
  id: string;
  severity: HealthSeverity;
  category: HealthCategory;
  title: string;
  cause: string;
  fixActionId?: HealthFixActionId;
  fixLabel?: string;
}

export interface HealthTelemetryInput {
  cameraCount: number;
  hasRelayRemote: boolean;
  maxRttMs: number;
  calibratedCount: number;
  epipolarErrorPx: number;
  jitterRmsMm: number;
  filterMode: FilterMode;
  displayFps: number;
  anyThrottled: boolean;
  yoloSlowWasm: boolean;
  viewMode: RobotViewMode;
  hilConnected: boolean;
  estopLatched: boolean;
  maxMuscleTempC: number;
  tPoseCalibrated: boolean;
}

export interface HealthReport {
  overallStatus: HealthSeverity;
  warnCount: number;
  errorCount: number;
  diagnostics: HealthDiagnostic[];
  categoryStatus: Record<HealthCategory, HealthSeverity>;
}

/**
 * Pure 1 Hz System Health Doctor evaluator across 5 real-world failure domains.
 * Returns diagnostics sorted ERROR-first, then WARN, with actionable 1-click fixes.
 */
export function evaluateSystemHealth(input: HealthTelemetryInput): HealthReport {
  const diagnostics: HealthDiagnostic[] = [];
  const categoryStatus: Record<HealthCategory, HealthSeverity> = {
    NETWORK: 'OK',
    CALIBRATION: 'OK',
    TRACKING: 'OK',
    COMPUTE: 'OK',
    ROBOT: 'OK',
  };

  const push = (d: HealthDiagnostic) => {
    diagnostics.push(d);
    const cur = categoryStatus[d.category];
    if (d.severity === 'ERROR' || (d.severity === 'WARN' && cur === 'OK')) {
      categoryStatus[d.category] = d.severity;
    }
  };

  // 1. Network / Transport
  if (input.cameraCount === 0) {
    push({
      id: 'net-no-cams',
      severity: 'ERROR',
      category: 'NETWORK',
      title: 'No Active Camera Streams',
      cause: 'Neither local camera nor remote phone detectors are streaming.',
      fixActionId: 'ENABLE_LOCAL_CAM',
      fixLabel: 'Enable Local Cam',
    });
  } else if (input.hasRelayRemote) {
    push({
      id: 'net-relay',
      severity: 'WARN',
      category: 'NETWORK',
      title: 'Remote Camera on Relay',
      cause: 'A phone detector fell back to Socket.IO Relay (higher latency).',
      fixActionId: 'RETRY_P2P',
      fixLabel: 'Retry P2P',
    });
  } else if (input.maxRttMs > 60) {
    push({
      id: 'net-high-rtt',
      severity: 'WARN',
      category: 'NETWORK',
      title: `High Network RTT (${Math.round(input.maxRttMs)} ms)`,
      cause: 'Frame arrival jitter may cause depth spikes across cameras.',
      fixActionId: 'ENABLE_TEMPORAL_SYNC',
      fixLabel: 'Enable Sync',
    });
  }

  // 2. Calibration Quality
  if (input.cameraCount >= 2 && input.calibratedCount < input.cameraCount) {
    push({
      id: 'cal-missing',
      severity: 'WARN',
      category: 'CALIBRATION',
      title: 'Uncalibrated Multi-Camera Rig',
      cause: `${input.calibratedCount}/${input.cameraCount} active cameras have extrinsic calibration.`,
      fixActionId: 'OPEN_CALIBRATION_STEP',
      fixLabel: 'Open Calibration',
    });
  } else if (input.epipolarErrorPx > 18) {
    push({
      id: 'cal-epipolar',
      severity: 'WARN',
      category: 'CALIBRATION',
      title: `High Epipolar Error (${input.epipolarErrorPx.toFixed(1)} px)`,
      cause: 'A camera may have shifted slightly on its tripod since calibration.',
      fixActionId: 'OPEN_CALIBRATION_STEP',
      fixLabel: 'Recalibrate',
    });
  }

  // 3. Tracking Stability
  if (input.jitterRmsMm > 5.0 && input.filterMode === 'ONE_EURO') {
    push({
      id: 'trk-jitter',
      severity: 'WARN',
      category: 'TRACKING',
      title: `Elevated Landmark Jitter (${input.jitterRmsMm.toFixed(1)} mm)`,
      cause: '1€ filter is active; Adaptive Kalman 3D rejects depth spikes better.',
      fixActionId: 'SWITCH_KALMAN_3D',
      fixLabel: 'Use Kalman 3D',
    });
  }

  // 4. Compute & Thermal
  if (input.displayFps > 0 && input.displayFps < 35) {
    push({
      id: 'cmp-low-fps',
      severity: 'WARN',
      category: 'COMPUTE',
      title: `Low Viewport Frame Rate (${Math.round(input.displayFps)} FPS)`,
      cause: 'GPU/CPU load is limiting smooth 3D physics rendering.',
      fixActionId: 'APPLY_LOW_POWER',
      fixLabel: 'Apply Low-Power',
    });
  } else if (input.anyThrottled || input.yoloSlowWasm) {
    push({
      id: 'cmp-throttled',
      severity: 'WARN',
      category: 'COMPUTE',
      title: input.yoloSlowWasm
        ? 'Object Detector Slow (WASM)'
        : 'Detector Auto-Throttled',
      cause: 'Disabling 478-point face mesh streaming frees frame budget.',
      fixActionId: 'DISABLE_478_MESH',
      fixLabel: 'Disable 478 Mesh',
    });
  }

  // 5. Robot Safety & Thermal (only in Robot modes or when HIL connected)
  if (input.viewMode !== 'SANDBOX' || input.hilConnected) {
    if (input.estopLatched) {
      push({
        id: 'rob-estop',
        severity: 'ERROR',
        category: 'ROBOT',
        title: 'Hardware E-STOP Latched',
        cause: 'Motor outputs are cut and latched until explicitly cleared.',
        fixActionId: 'CLEAR_ESTOP',
        fixLabel: 'Clear E-Stop',
      });
    }
    if (input.maxMuscleTempC >= 58) {
      push({
        id: 'rob-overheat',
        severity: 'WARN',
        category: 'ROBOT',
        title: `Muscle Thermal Warning (${input.maxMuscleTempC.toFixed(1)}°C)`,
        cause: 'Sustained high load triggered thermal derating & physiological tremor.',
        fixActionId: 'COOL_ALL_MUSCLES',
        fixLabel: 'Cool / Rest All',
      });
    }
    if (!input.tPoseCalibrated) {
      push({
        id: 'rob-tpose',
        severity: 'WARN',
        category: 'ROBOT',
        title: 'T-Pose Proportions Uncalibrated',
        cause: 'Using generic adult bone lengths and default floor plane.',
        fixActionId: 'START_TPOSE',
        fixLabel: 'Calibrate T-Pose',
      });
    }
  }

  diagnostics.sort((a, b) => {
    const rank = (s: HealthSeverity) => (s === 'ERROR' ? 0 : s === 'WARN' ? 1 : 2);
    return rank(a.severity) - rank(b.severity);
  });

  const errorCount = diagnostics.filter((d) => d.severity === 'ERROR').length;
  const warnCount = diagnostics.filter((d) => d.severity === 'WARN').length;
  const overallStatus: HealthSeverity =
    errorCount > 0 ? 'ERROR' : warnCount > 0 ? 'WARN' : 'OK';

  return {
    overallStatus,
    warnCount,
    errorCount,
    diagnostics,
    categoryStatus,
  };
}

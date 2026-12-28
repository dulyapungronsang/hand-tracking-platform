export type HardwareTransportMode = 'VIRTUAL_HIL' | 'WEBSERIAL' | 'ROS2_WS';

export type HardwareState =
  | 'DISCONNECTED'
  | 'CONNECTED_DISARMED'
  | 'SOFT_START'
  | 'ARMED'
  | 'ESTOP';

export type SpeedScalePreset = 0.2 | 0.5 | 1.0;

export interface TendonChannelMapping {
  channelIndex: number;
  muscleId: string;
  spoolRadiusMm: number;
  gearRatio: number;
  zeroLengthM: number;
  maxTensionN: number;
  invertDir: boolean;
}

export interface ActuatorCommandPacket {
  seq: number;
  timestampMs: number;
  armed: boolean;
  estop: boolean;
  spoolTargetDeg: number[];
  tensionLimitN: number[];
  jointTargetRad: number[];
}

export interface HardwareFeedbackPacket {
  seq: number;
  timestampMs: number;
  encoderRad: number[];
  loadCellN: number[];
  busVoltageV: number;
  totalCurrentA: number;
  mcuTempC: number;
  hardwareFault: boolean;
}

export interface HardwareBridgeSnapshot {
  state: HardwareState;
  transport: HardwareTransportMode;
  txHz: number;
  rxHz: number;
  rttMs: number;
  packetsDropped: number;
  estopLatched: boolean;
  estopReason: string | null;
  simVsRealRmsDeg: number;
  simVsRealTensionRmsN: number;
  busVoltageV: number;
  electricalPowerW: number;
  lastFeedback: HardwareFeedbackPacket | null;
}

export interface HardwareBridgeSettings {
  transport: HardwareTransportMode;
  baudRate: 115200 | 921600;
  ros2Url: string;
  txRateHz: 50 | 75 | 100;
  maxSpeedScale: SpeedScalePreset;
  maxTensionLimitN: number;
  hilOverlayEnabled: boolean;
}

export interface TelemetryHistorySample {
  timestampMs: number;
  peakTendonTensionN: number;
  peakJointTorqueNm: number;
  mechanicalPowerW: number;
  electricalPowerW: number;
  simVsRealRmsDeg: number;
}

export const DEFAULT_HARDWARE_SETTINGS: HardwareBridgeSettings = {
  transport: 'VIRTUAL_HIL',
  baudRate: 115200,
  ros2Url: 'ws://localhost:9090',
  txRateHz: 50,
  maxSpeedScale: 0.2,
  maxTensionLimitN: 220,
  hilOverlayEnabled: true,
};

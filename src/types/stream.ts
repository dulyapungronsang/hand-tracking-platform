import type { HandFramePacket } from './tracking';

export type StreamRateHz = 12 | 15 | 20 | 30;
export type TransportCodec = 'BINARY' | 'JSON';
export type CameraStreamStatus = 'ONLINE' | 'STALE';
export type StreamTransport = 'LOCAL' | 'P2P' | 'RELAY';
export type DetectorTransportState = 'P2P' | 'CONNECTING' | 'RELAY';

export interface RelayedHandFramePacket extends HandFramePacket {
  senderAccountId?: string;
  senderUsername?: string;
  clientLatencyMs?: number;
  isMirrored?: boolean;
}

export interface CameraStreamEntry {
  cameraId: string;
  label: string;
  isLocal: boolean;
  transport: StreamTransport;
  status: CameraStreamStatus;
  fps: number;
  latencyMs: number;
  clockOffsetMs?: number;
  handCount: number;
  avgConfidence: number;
  lastReceivedAt: number;
  lastPacket: RelayedHandFramePacket | null;
}

export type SourceSelection =
  | { mode: 'FUSED' }
  | { mode: 'AUTO' }
  | { mode: 'MANUAL'; cameraId: string };

export interface DetectorTransmitMetrics {
  txFps: number;
  latencyMs: number;
  relayLatencyMs: number;
  p2pLatencyMs: number | null;
  transportState: DetectorTransportState;
  p2pRetriesExhausted: boolean;
  rateCapHz: number;
  isIdleHeartbeat: boolean;
  bytesPerFrame: number;
  bandwidthKBps: number;
}

export interface DisplayReceiveTelemetry {
  bytesPerFrame: number;
  bandwidthKBps: number;
}

export type FilterMode = 'KALMAN_3D' | 'ONE_EURO';

export interface SyncTelemetrySnapshot {
  syncSpreadMs: number;
  epipolarRejectedCount: number;
  handednessSwapsFixed: number;
  meanEpipolarErrorPx: number;
  kalmanGatedCount: number;
}

export interface Phase13SyncSettings {
  temporalSyncEnabled: boolean;
  epipolarFilterEnabled: boolean;
  filterMode: FilterMode;
  syncDelayMode: 'AUTO' | 'MANUAL';
  syncDelayManualMs: number; // 15..80ms
  epipolarThresholdPx: number; // 8..30px
}

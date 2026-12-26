import type { HandFramePacket } from './tracking';

export type StreamRateHz = 12 | 15 | 20 | 30;
export type TransportCodec = 'BINARY' | 'JSON';
export type CameraStreamStatus = 'ONLINE' | 'STALE';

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
  status: CameraStreamStatus;
  fps: number;
  latencyMs: number;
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
  rateCapHz: number;
  isIdleHeartbeat: boolean;
  bytesPerFrame: number;
  bandwidthKBps: number;
}

export interface DisplayReceiveTelemetry {
  bytesPerFrame: number;
  bandwidthKBps: number;
}

import { io, type Socket } from 'socket.io-client';
import type { GroupState } from '../types/group';
import type { RelayedHandFramePacket } from '../types/stream';
import { getServerBaseUrl } from './groupApi';

export interface BinaryFrameEnvelope {
  senderAccountId: string;
  senderUsername: string;
  cameraId: string;
  bin: ArrayBuffer | Uint8Array;
}

export interface WebRtcOfferEnvelope {
  fromSocketId: string;
  senderAccountId: string;
  senderUsername: string;
  cameraId: string;
  sdp: RTCSessionDescriptionInit;
}

export interface WebRtcAnswerEnvelope {
  fromSocketId: string;
  sdp: RTCSessionDescriptionInit;
}

export interface WebRtcIceEnvelope {
  fromSocketId: string;
  candidate: RTCIceCandidateInit | null;
}

export interface WebRtcSignalingHandlers {
  onOffer?: (envelope: WebRtcOfferEnvelope) => void;
  onAnswer?: (envelope: WebRtcAnswerEnvelope) => void;
  onIce?: (envelope: WebRtcIceEnvelope) => void;
  onDisplayReady?: (payload: { displaySocketId: string }) => void;
}

export interface CameraIntrinsicsPayload {
  fx: number;
  fy: number;
  cx: number;
  cy: number;
  width: number;
  height: number;
}

export interface MarkerCalibrationRequest {
  markerSizeMeters: number;
  durationMs: number;
}

export interface MarkerCalibrationPosePayload {
  cameraId: string;
  senderAccountId?: string;
  senderUsername?: string;
  extrinsicElements: number[];
  intrinsics: CameraIntrinsicsPayload;
  reprojectionErrorPx: number;
  markerSizeMeters: number;
}

export interface MarkerCalibrationHandlers {
  onStartMarkerScan?: (req: MarkerCalibrationRequest) => void;
  onMarkerPose?: (pose: MarkerCalibrationPosePayload) => void;
}

export interface CharucoBaStartRequest {
  squareSizeMeters: number;
  markerSizeMeters: number;
  durationMs: number;
}

export interface CharucoObsPayload {
  cameraId: string;
  senderAccountId?: string;
  senderUsername?: string;
  timestamp: number;
  lensProfile: {
    width: number;
    height: number;
    fx: number;
    fy: number;
    cx: number;
    cy: number;
    k1: number;
    k2: number;
    p1: number;
    p2: number;
    rmsErrorPx: number;
    calibratedAt: number;
  } | null;
  corners: Array<{ id: number; u: number; v: number }>;
}

export interface CharucoCalibrationHandlers {
  onStartCharucoBa?: (req: CharucoBaStartRequest) => void;
  onCharucoObs?: (obs: CharucoObsPayload) => void;
}

export interface ClockSyncPingPayload {
  displaySocketId: string;
  t1Disp: number;
}

export interface ClockSyncPongPayload {
  t1Disp: number;
  t2Det: number;
  cameraId: string;
  fromSocketId?: string;
}

export interface ClockSyncHandlers {
  onClockPing?: (payload: ClockSyncPingPayload) => void;
  onClockPong?: (payload: ClockSyncPongPayload) => void;
}

export interface TrackingEventHandlers {
  onFrame?: (packet: RelayedHandFramePacket) => void;
  onBinaryFrame?: (envelope: BinaryFrameEnvelope) => void;
  onCameraOffline?: (payload: {
    cameraId: string;
    senderAccountId?: string;
    fromSocketId?: string;
  }) => void;
}

export interface GroupSocketCallbacks {
  onGroupState: (state: GroupState) => void;
  onConnectionChange?: (connected: boolean) => void;
  onAuthOrMembershipError?: (reason: string) => void;
}

export interface GroupSocketConnection {
  rawSocket: Socket;
  claimDisplay: () => Promise<{ ok: boolean; code?: string }>;
  releaseDisplay: () => Promise<{ ok: boolean }>;
  leaveGroup: () => Promise<void>;
  sendTrackingFrame: (packet: RelayedHandFramePacket) => void;
  sendBinaryTrackingFrame: (cameraId: string, bin: ArrayBuffer) => void;
  sendWebRtcOffer: (cameraId: string, sdp: RTCSessionDescriptionInit) => void;
  sendWebRtcAnswer: (
    targetSocketId: string,
    sdp: RTCSessionDescriptionInit
  ) => void;
  sendWebRtcIce: (
    candidate: RTCIceCandidateInit | null,
    targetSocketId?: string
  ) => void;
  subscribeWebRtcSignaling: (handlers: WebRtcSignalingHandlers) => () => void;
  requestMarkerCalibration: (req: MarkerCalibrationRequest) => void;
  sendMarkerCalibrationPose: (pose: MarkerCalibrationPosePayload) => void;
  subscribeMarkerCalibration: (
    handlers: MarkerCalibrationHandlers
  ) => () => void;
  requestCharucoBaScan: (req: CharucoBaStartRequest) => void;
  sendCharucoObservation: (obs: CharucoObsPayload) => void;
  subscribeCharucoCalibration: (
    handlers: CharucoCalibrationHandlers
  ) => () => void;
  sendClockSyncPing: (targetSocketId: string, t1Disp: number) => void;
  sendClockSyncPong: (
    t1Disp: number,
    t2Det: number,
    cameraId: string
  ) => void;
  subscribeClockSync: (handlers: ClockSyncHandlers) => () => void;
  pingLatency: () => Promise<number | null>;
  subscribeTrackingEvents: (handlers: TrackingEventHandlers) => () => void;
  isConnected: () => boolean;
  disconnect: () => void;
}

export function connectGroupSocket(
  token: string,
  groupCode: string,
  callbacks: GroupSocketCallbacks
): GroupSocketConnection {
  const socket: Socket = io(getServerBaseUrl(), {
    auth: {
      token,
      groupCode: groupCode.trim().toUpperCase(),
    },
    transports: ['websocket', 'polling'],
    reconnection: true,
    reconnectionDelay: 500,
    reconnectionDelayMax: 3000,
  });

  socket.on('connect', () => {
    callbacks.onConnectionChange?.(true);
  });

  socket.on('disconnect', () => {
    callbacks.onConnectionChange?.(false);
  });

  socket.on('group:state', (state: GroupState) => {
    callbacks.onGroupState(state);
  });

  socket.on('connect_error', (err: Error) => {
    callbacks.onConnectionChange?.(false);
    if (
      err.message === 'UNAUTHORIZED' ||
      err.message === 'NOT_GROUP_MEMBER' ||
      err.message === 'MISSING_GROUP_CODE'
    ) {
      callbacks.onAuthOrMembershipError?.(err.message);
    }
  });

  const trackingListeners = new Set<TrackingEventHandlers>();
  const webrtcListeners = new Set<WebRtcSignalingHandlers>();
  const calibrationListeners = new Set<MarkerCalibrationHandlers>();
  const charucoListeners = new Set<CharucoCalibrationHandlers>();
  const clockSyncListeners = new Set<ClockSyncHandlers>();

  socket.on('tracking:frame', (packet: RelayedHandFramePacket) => {
    trackingListeners.forEach((h) => h.onFrame?.(packet));
  });

  socket.on('tracking:frame-bin', (envelope: BinaryFrameEnvelope) => {
    trackingListeners.forEach((h) => h.onBinaryFrame?.(envelope));
  });

  socket.on(
    'tracking:camera-offline',
    (payload: {
      cameraId: string;
      senderAccountId?: string;
      fromSocketId?: string;
    }) => {
      trackingListeners.forEach((h) => h.onCameraOffline?.(payload));
    }
  );

  socket.on('webrtc:offer', (envelope: WebRtcOfferEnvelope) => {
    webrtcListeners.forEach((h) => h.onOffer?.(envelope));
  });

  socket.on('webrtc:answer', (envelope: WebRtcAnswerEnvelope) => {
    webrtcListeners.forEach((h) => h.onAnswer?.(envelope));
  });

  socket.on('webrtc:ice', (envelope: WebRtcIceEnvelope) => {
    webrtcListeners.forEach((h) => h.onIce?.(envelope));
  });

  socket.on('sync:clock-ping', (payload: ClockSyncPingPayload) => {
    clockSyncListeners.forEach((h) => h.onClockPing?.(payload));
  });

  socket.on('sync:clock-pong', (payload: ClockSyncPongPayload) => {
    clockSyncListeners.forEach((h) => h.onClockPong?.(payload));
  });

  socket.on(
    'webrtc:display-ready',
    (payload: { displaySocketId: string }) => {
      webrtcListeners.forEach((h) => h.onDisplayReady?.(payload));
    }
  );

  socket.on(
    'calibration:start-marker',
    (req: MarkerCalibrationRequest) => {
      calibrationListeners.forEach((h) => h.onStartMarkerScan?.(req));
    }
  );

  socket.on(
    'calibration:marker-pose',
    (pose: MarkerCalibrationPosePayload) => {
      calibrationListeners.forEach((h) => h.onMarkerPose?.(pose));
    }
  );

  socket.on('calibration:start-charuco-ba', (req: CharucoBaStartRequest) => {
    charucoListeners.forEach((h) => h.onStartCharucoBa?.(req));
  });

  socket.on('calibration:charuco-obs', (obs: CharucoObsPayload) => {
    charucoListeners.forEach((h) => h.onCharucoObs?.(obs));
  });

  return {
    rawSocket: socket,
    claimDisplay(): Promise<{ ok: boolean; code?: string }> {
      return new Promise((resolve) => {
        if (!socket.connected) {
          resolve({ ok: false, code: 'SOCKET_OFFLINE' });
          return;
        }
        socket.emit(
          'group:claim-display',
          (res: { ok: boolean; code?: string; state?: GroupState | null }) => {
            if (res?.state) {
              callbacks.onGroupState(res.state);
            }
            resolve({ ok: Boolean(res?.ok), code: res?.code });
          }
        );
      });
    },

    releaseDisplay(): Promise<{ ok: boolean }> {
      return new Promise((resolve) => {
        if (!socket.connected) {
          resolve({ ok: false });
          return;
        }
        socket.emit(
          'group:release-display',
          (res: { ok: boolean; state?: GroupState | null }) => {
            if (res?.state) {
              callbacks.onGroupState(res.state);
            }
            resolve({ ok: Boolean(res?.ok) });
          }
        );
      });
    },

    leaveGroup(): Promise<void> {
      return new Promise((resolve) => {
        if (!socket.connected) {
          socket.disconnect();
          resolve();
          return;
        }
        socket.emit('group:leave', () => {
          socket.disconnect();
          resolve();
        });
      });
    },

    sendTrackingFrame(packet: RelayedHandFramePacket): void {
      if (!socket.connected) return;
      socket.volatile.emit('tracking:frame', packet);
    },

    sendBinaryTrackingFrame(cameraId: string, bin: ArrayBuffer): void {
      if (!socket.connected) return;
      socket.volatile.emit('tracking:frame-bin', { cameraId, bin });
    },

    sendWebRtcOffer(cameraId: string, sdp: RTCSessionDescriptionInit): void {
      if (!socket.connected) return;
      socket.emit('webrtc:offer', { cameraId, sdp });
    },

    sendWebRtcAnswer(
      targetSocketId: string,
      sdp: RTCSessionDescriptionInit
    ): void {
      if (!socket.connected) return;
      socket.emit('webrtc:answer', { targetSocketId, sdp });
    },

    sendWebRtcIce(
      candidate: RTCIceCandidateInit | null,
      targetSocketId?: string
    ): void {
      if (!socket.connected) return;
      socket.emit('webrtc:ice', { targetSocketId, candidate });
    },

    subscribeWebRtcSignaling(handlers: WebRtcSignalingHandlers): () => void {
      webrtcListeners.add(handlers);
      return () => {
        webrtcListeners.delete(handlers);
      };
    },

    requestMarkerCalibration(req: MarkerCalibrationRequest): void {
      if (!socket.connected) return;
      socket.emit('calibration:start-marker', req);
    },

    sendMarkerCalibrationPose(pose: MarkerCalibrationPosePayload): void {
      if (!socket.connected) return;
      socket.emit('calibration:marker-pose', pose);
    },

    subscribeMarkerCalibration(
      handlers: MarkerCalibrationHandlers
    ): () => void {
      calibrationListeners.add(handlers);
      return () => {
        calibrationListeners.delete(handlers);
      };
    },

    requestCharucoBaScan(req: CharucoBaStartRequest): void {
      if (!socket.connected) return;
      socket.emit('calibration:start-charuco-ba', req);
    },

    sendCharucoObservation(obs: CharucoObsPayload): void {
      if (!socket.connected) return;
      socket.emit('calibration:charuco-obs', obs);
    },

    subscribeCharucoCalibration(
      handlers: CharucoCalibrationHandlers
    ): () => void {
      charucoListeners.add(handlers);
      return () => {
        charucoListeners.delete(handlers);
      };
    },

    sendClockSyncPing(targetSocketId: string, t1Disp: number): void {
      if (!socket.connected) return;
      socket.volatile.emit('sync:clock-ping', { targetSocketId, t1Disp });
    },

    sendClockSyncPong(t1Disp: number, t2Det: number, cameraId: string): void {
      if (!socket.connected) return;
      socket.volatile.emit('sync:clock-pong', { t1Disp, t2Det, cameraId });
    },

    subscribeClockSync(handlers: ClockSyncHandlers): () => void {
      clockSyncListeners.add(handlers);
      return () => {
        clockSyncListeners.delete(handlers);
      };
    },

    pingLatency(): Promise<number | null> {
      return new Promise((resolve) => {
        if (!socket.connected) {
          resolve(null);
          return;
        }

        let settled = false;
        const startMs = performance.now();
        const timeoutId = window.setTimeout(() => {
          if (!settled) {
            settled = true;
            resolve(null);
          }
        }, 2000);

        socket.emit('tracking:ping', () => {
          if (settled) return;
          settled = true;
          window.clearTimeout(timeoutId);
          const halfRttMs = (performance.now() - startMs) * 0.5;
          resolve(halfRttMs);
        });
      });
    },

    subscribeTrackingEvents(handlers: TrackingEventHandlers): () => void {
      trackingListeners.add(handlers);
      return () => {
        trackingListeners.delete(handlers);
      };
    },

    isConnected(): boolean {
      return socket.connected;
    },

    disconnect(): void {
      trackingListeners.clear();
      webrtcListeners.clear();
      calibrationListeners.clear();
      charucoListeners.clear();
      clockSyncListeners.clear();
      socket.removeAllListeners();
      socket.disconnect();
    },
  };
}

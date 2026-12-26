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

export interface TrackingEventHandlers {
  onFrame?: (packet: RelayedHandFramePacket) => void;
  onBinaryFrame?: (envelope: BinaryFrameEnvelope) => void;
  onCameraOffline?: (payload: {
    cameraId: string;
    senderAccountId?: string;
  }) => void;
}

export interface GroupSocketCallbacks {
  onGroupState: (state: GroupState) => void;
  onConnectionChange?: (connected: boolean) => void;
  onAuthOrMembershipError?: (reason: string) => void;
}

export interface GroupSocketConnection {
  claimDisplay: () => Promise<{ ok: boolean; code?: string }>;
  releaseDisplay: () => Promise<{ ok: boolean }>;
  leaveGroup: () => Promise<void>;
  sendTrackingFrame: (packet: RelayedHandFramePacket) => void;
  sendBinaryTrackingFrame: (cameraId: string, bin: ArrayBuffer) => void;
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

  socket.on('tracking:frame', (packet: RelayedHandFramePacket) => {
    trackingListeners.forEach((h) => h.onFrame?.(packet));
  });

  socket.on('tracking:frame-bin', (envelope: BinaryFrameEnvelope) => {
    trackingListeners.forEach((h) => h.onBinaryFrame?.(envelope));
  });

  socket.on(
    'tracking:camera-offline',
    (payload: { cameraId: string; senderAccountId?: string }) => {
      trackingListeners.forEach((h) => h.onCameraOffline?.(payload));
    }
  );

  return {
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
      socket.removeAllListeners();
      socket.disconnect();
    },
  };
}

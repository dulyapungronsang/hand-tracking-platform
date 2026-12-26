import type { Server as HttpServer } from 'node:http';
import { Server as SocketIOServer, type Socket } from 'socket.io';
import { verifyAuthToken, type AuthAccount } from './auth.js';
import type { GroupStateSnapshot, GroupStore } from './groupStore.js';

const DISPLAY_DISCONNECT_GRACE_MS = 10_000;
const MAX_FRAME_PAYLOAD_BYTES = 16 * 1024; // 16 KB hard limit (JSON fallback)
const MAX_BIN_FRAME_BYTES = 4096; // 4 KB strict limit (Binary codec)
const MAX_HANDS_PER_FRAME = 2;
const LANDMARKS_PER_HAND = 21;
const POSE_LANDMARKS_COUNT = 33;

interface SanitizedPoint3D {
  x: number;
  y: number;
  z: number;
}

interface SanitizedTrackedHand {
  handedness: 'Left' | 'Right';
  score: number;
  landmarks: SanitizedPoint3D[];
  worldLandmarks: SanitizedPoint3D[];
}

interface SanitizedPoseLandmark2D extends SanitizedPoint3D {
  visibility: number;
}

interface SanitizedPose {
  score: number;
  landmarks: SanitizedPoseLandmark2D[];
  worldLandmarks: SanitizedPoint3D[];
}

interface RelayedTrackingFrame {
  timestamp: number;
  cameraId: string;
  hands: SanitizedTrackedHand[];
  pose?: SanitizedPose;
  senderAccountId: string;
  senderUsername: string;
  clientLatencyMs?: number;
  isMirrored?: boolean;
}

function sanitizePointsN(
  raw: unknown,
  expectedLen: number
): SanitizedPoint3D[] | null {
  if (!Array.isArray(raw) || raw.length !== expectedLen) return null;
  const out: SanitizedPoint3D[] = new Array(expectedLen);
  for (let i = 0; i < expectedLen; i++) {
    const item = raw[i];
    if (typeof item !== 'object' || item === null) return null;
    const { x, y, z } = item as Record<string, unknown>;
    if (
      typeof x !== 'number' ||
      typeof y !== 'number' ||
      typeof z !== 'number' ||
      !Number.isFinite(x) ||
      !Number.isFinite(y) ||
      !Number.isFinite(z)
    ) {
      return null;
    }
    out[i] = { x, y, z };
  }
  return out;
}

function sanitizePoints21(raw: unknown): SanitizedPoint3D[] | null {
  return sanitizePointsN(raw, LANDMARKS_PER_HAND);
}

function sanitizeOptionalPose(raw: unknown): SanitizedPose | null {
  if (typeof raw !== 'object' || raw === null) return null;
  const rec = raw as Record<string, unknown>;
  const score =
    typeof rec.score === 'number' && Number.isFinite(rec.score)
      ? Math.min(1, Math.max(0, rec.score))
      : 0;
  if (!Array.isArray(rec.landmarks) || rec.landmarks.length !== POSE_LANDMARKS_COUNT) {
    return null;
  }
  const landmarks: SanitizedPoseLandmark2D[] = new Array(POSE_LANDMARKS_COUNT);
  for (let i = 0; i < POSE_LANDMARKS_COUNT; i++) {
    const item = rec.landmarks[i];
    if (typeof item !== 'object' || item === null) return null;
    const { x, y, z, visibility } = item as Record<string, unknown>;
    if (
      typeof x !== 'number' ||
      typeof y !== 'number' ||
      typeof z !== 'number' ||
      !Number.isFinite(x) ||
      !Number.isFinite(y) ||
      !Number.isFinite(z)
    ) {
      return null;
    }
    const vis =
      typeof visibility === 'number' && Number.isFinite(visibility)
        ? Math.min(1, Math.max(0, visibility))
        : 1;
    landmarks[i] = { x, y, z, visibility: vis };
  }

  const worldLandmarks = sanitizePointsN(rec.worldLandmarks, POSE_LANDMARKS_COUNT);
  if (!worldLandmarks) return null;

  return { score, landmarks, worldLandmarks };
}

/**
 * Validates that incoming payload is <= 16 KB and strips everything except
 * verified landmark coordinates, handedness/score, and scalar telemetry.
 */
function sanitizeTrackingFrame(
  raw: unknown,
  sender: AuthAccount
): { packet: RelayedTrackingFrame; scopedCameraId: string } | null {
  if (typeof raw !== 'object' || raw === null) return null;
  const rec = raw as Record<string, unknown>;

  if (!Array.isArray(rec.hands) || rec.hands.length > MAX_HANDS_PER_FRAME) {
    return null;
  }

  let serializedLength = 0;
  try {
    serializedLength = Buffer.byteLength(JSON.stringify(raw), 'utf8');
  } catch {
    return null;
  }
  if (serializedLength > MAX_FRAME_PAYLOAD_BYTES) {
    return null;
  }

  const timestamp = rec.timestamp;
  if (typeof timestamp !== 'number' || !Number.isFinite(timestamp)) {
    return null;
  }

  const rawCam =
    typeof rec.cameraId === 'string' && rec.cameraId.trim().length > 0
      ? rec.cameraId.trim().slice(0, 48)
      : 'default';

  const prefix = `${sender.accountId}:`;
  const scopedCameraId = rawCam.startsWith(prefix)
    ? rawCam
    : `${prefix}${rawCam}`;

  const hands: SanitizedTrackedHand[] = [];
  for (let i = 0; i < rec.hands.length; i++) {
    const h = rec.hands[i];
    if (typeof h !== 'object' || h === null) return null;
    const hRec = h as Record<string, unknown>;

    const handedness =
      hRec.handedness === 'Left'
        ? 'Left'
        : hRec.handedness === 'Right'
          ? 'Right'
          : null;
    if (!handedness) return null;

    const score =
      typeof hRec.score === 'number' && Number.isFinite(hRec.score)
        ? Math.min(1, Math.max(0, hRec.score))
        : 0;

    const landmarks = sanitizePoints21(hRec.landmarks);
    const worldLandmarks = sanitizePoints21(hRec.worldLandmarks);
    if (!landmarks || !worldLandmarks) return null;

    hands.push({
      handedness,
      score,
      landmarks,
      worldLandmarks,
    });
  }

  const packet: RelayedTrackingFrame = {
    timestamp,
    cameraId: scopedCameraId,
    hands,
    senderAccountId: sender.accountId,
    senderUsername: sender.username,
  };

  if (
    typeof rec.clientLatencyMs === 'number' &&
    Number.isFinite(rec.clientLatencyMs) &&
    rec.clientLatencyMs >= 0
  ) {
    packet.clientLatencyMs = rec.clientLatencyMs;
  }

  if (typeof rec.isMirrored === 'boolean') {
    packet.isMirrored = rec.isMirrored;
  }

  if (rec.pose !== undefined && rec.pose !== null) {
    const sanitizedPose = sanitizeOptionalPose(rec.pose);
    if (!sanitizedPose) return null;
    packet.pose = sanitizedPose;
  }

  return { packet, scopedCameraId };
}

function extractRawBinaryBytes(
  bin: unknown
): Buffer | Uint8Array | ArrayBuffer | null {
  if (Buffer.isBuffer(bin)) {
    return bin.byteLength >= 16 && bin.byteLength <= MAX_BIN_FRAME_BYTES
      ? bin
      : null;
  }
  if (bin instanceof Uint8Array) {
    return bin.byteLength >= 16 && bin.byteLength <= MAX_BIN_FRAME_BYTES
      ? bin
      : null;
  }
  if (bin instanceof ArrayBuffer) {
    return bin.byteLength >= 16 && bin.byteLength <= MAX_BIN_FRAME_BYTES
      ? bin
      : null;
  }
  return null;
}

interface SocketData {
  auth: AuthAccount;
  groupCode: string;
}

export interface GroupSocketHub {
  io: SocketIOServer;
  broadcastGroupState: (state: GroupStateSnapshot) => void;
}

function roomName(groupCode: string): string {
  return `group:${groupCode}`;
}

function memberKey(groupCode: string, accountId: string): string {
  return `${groupCode}:${accountId}`;
}

export function attachGroupSocketServer(
  httpServer: HttpServer,
  groupStore: GroupStore,
  corsOrigin: boolean | string[] = true
): GroupSocketHub {
  const io = new SocketIOServer(httpServer, {
    maxHttpBufferSize: 64 * 1024,
    cors: {
      origin: corsOrigin,
      credentials: true,
    },
  });

  // Active socket per (groupCode, accountId) for clean stale-socket replacement
  const activeSockets = new Map<string, Socket>();
  // Pending 10-second Display lock release timers keyed by (groupCode, accountId)
  const displayGraceTimers = new Map<string, NodeJS.Timeout>();

  const cancelGraceTimer = (key: string): void => {
    const timer = displayGraceTimers.get(key);
    if (timer) {
      clearTimeout(timer);
      displayGraceTimers.delete(key);
    }
  };

  const broadcastGroupState = (state: GroupStateSnapshot): void => {
    io.to(roomName(state.groupCode)).emit('group:state', state);
  };

  // JWT & group membership authentication handshake
  io.use(async (socket, next) => {
    const rawToken = socket.handshake.auth?.token;
    const rawGroupCode = socket.handshake.auth?.groupCode;

    if (typeof rawToken !== 'string' || !rawToken) {
      next(new Error('UNAUTHORIZED'));
      return;
    }

    const auth = verifyAuthToken(rawToken);
    if (!auth) {
      next(new Error('UNAUTHORIZED'));
      return;
    }

    const groupCode =
      typeof rawGroupCode === 'string'
        ? rawGroupCode.trim().toUpperCase()
        : '';
    if (!groupCode) {
      next(new Error('MISSING_GROUP_CODE'));
      return;
    }

    const existingMembership = await groupStore.getGroupForMember(
      groupCode,
      auth.accountId
    );
    if (!existingMembership) {
      next(new Error('NOT_GROUP_MEMBER'));
      return;
    }

    (socket.data as SocketData) = { auth, groupCode };
    next();
  });

  io.on('connection', async (socket) => {
    const { auth, groupCode } = socket.data as SocketData;
    const key = memberKey(groupCode, auth.accountId);
    const room = roomName(groupCode);
    const streamedCameraIds = new Set<string>();

    const notifyDisplayCamerasOffline = (
      displayAccountId: string | null
    ): void => {
      if (
        !displayAccountId ||
        displayAccountId === auth.accountId ||
        streamedCameraIds.size === 0
      ) {
        streamedCameraIds.clear();
        return;
      }

      const displaySocket = activeSockets.get(
        memberKey(groupCode, displayAccountId)
      );
      if (displaySocket && displaySocket.connected) {
        for (const cameraId of streamedCameraIds) {
          displaySocket.emit('tracking:camera-offline', {
            cameraId,
            senderAccountId: auth.accountId,
          });
        }
      }
      streamedCameraIds.clear();
    };

    // 1. Cancel any pending 10s Display disconnect grace timer (e.g., browser refresh)
    cancelGraceTimer(key);

    // 2. Replace stale socket for the same account in this group without triggering offline race
    const previousSocket = activeSockets.get(key);
    activeSockets.set(key, socket);
    if (previousSocket && previousSocket.id !== socket.id) {
      previousSocket.leave(room);
      previousSocket.disconnect(true);
    }

    // 3. Join room and broadcast live online presence
    await socket.join(room);
    const updatedState = await groupStore.setMemberOnline(
      groupCode,
      auth.accountId,
      true
    );
    if (updatedState) {
      broadcastGroupState(updatedState);
    }

    // Claim Display role dynamically while inside the group (only succeeds if displayAccountId === null)
    socket.on(
      'group:claim-display',
      async (
        ack?: (res: {
          ok: boolean;
          code?: string;
          state: GroupStateSnapshot | null;
        }) => void
      ) => {
        cancelGraceTimer(key);
        const result = await groupStore.claimDisplay(
          groupCode,
          auth.accountId
        );
        if (result.ok && result.state) {
          broadcastGroupState(result.state);
        }
        ack?.(result);
      }
    );

    // Voluntarily release Display lock back to DETECTOR without leaving the group
    socket.on(
      'group:release-display',
      async (
        ack?: (res: { ok: boolean; state: GroupStateSnapshot | null }) => void
      ) => {
        cancelGraceTimer(key);
        const nextState = await groupStore.releaseDisplay(
          groupCode,
          auth.accountId
        );
        if (nextState) {
          broadcastGroupState(nextState);
        }
        ack?.({ ok: true, state: nextState });
      }
    );

    // Lightweight clock-skew-free RTT probe
    socket.on(
      'tracking:ping',
      (ack?: (res: { serverTime: number }) => void) => {
        if (typeof ack === 'function') {
          ack({ serverTime: Date.now() });
        }
      }
    );

    // Phase 6: Zero-decode binary frame relay (<= 4096 bytes, untouched payload)
    socket.on('tracking:frame-bin', async (rawEnvelope: unknown) => {
      if (typeof rawEnvelope !== 'object' || rawEnvelope === null) return;
      const env = rawEnvelope as Record<string, unknown>;
      const bin = extractRawBinaryBytes(env.bin);
      if (!bin) return;

      const groupState = await groupStore.getGroupForMember(
        groupCode,
        auth.accountId
      );
      if (!groupState || !groupState.displayAccountId) return;
      if (groupState.displayAccountId === auth.accountId) return;

      const rawCam =
        typeof env.cameraId === 'string' && env.cameraId.trim().length > 0
          ? env.cameraId.trim().slice(0, 48)
          : 'default';
      const prefix = `${auth.accountId}:`;
      const scopedCameraId = rawCam.startsWith(prefix)
        ? rawCam
        : `${prefix}${rawCam}`;

      if (
        streamedCameraIds.size > 0 &&
        !streamedCameraIds.has(scopedCameraId)
      ) {
        notifyDisplayCamerasOffline(groupState.displayAccountId);
      }
      streamedCameraIds.add(scopedCameraId);

      const displaySocket = activeSockets.get(
        memberKey(groupCode, groupState.displayAccountId)
      );
      if (displaySocket && displaySocket.connected) {
        displaySocket.volatile.emit('tracking:frame-bin', {
          senderAccountId: auth.accountId,
          senderUsername: auth.username,
          cameraId: scopedCameraId,
          bin,
        });
      }
    });

    // Phase 4: Unicast volatile HandFramePacket JSON fallback relay
    socket.on('tracking:frame', async (rawFrame: unknown) => {
      const sanitized = sanitizeTrackingFrame(rawFrame, auth);
      if (!sanitized) return;

      const groupState = await groupStore.getGroupForMember(
        groupCode,
        auth.accountId
      );
      if (!groupState || !groupState.displayAccountId) return;

      // Display device handles its own local camera directly in-memory
      if (groupState.displayAccountId === auth.accountId) return;

      // If this Detector switched camera devices, retire its previous cameraId on Display
      if (
        streamedCameraIds.size > 0 &&
        !streamedCameraIds.has(sanitized.scopedCameraId)
      ) {
        notifyDisplayCamerasOffline(groupState.displayAccountId);
      }
      streamedCameraIds.add(sanitized.scopedCameraId);

      const displaySocket = activeSockets.get(
        memberKey(groupCode, groupState.displayAccountId)
      );
      if (displaySocket && displaySocket.connected) {
        displaySocket.volatile.emit('tracking:frame', sanitized.packet);
      }
    });

    // Explicit group leave: release Display lock immediately (no grace wait)
    socket.on('group:leave', async (ack?: (res: { ok: boolean }) => void) => {
      cancelGraceTimer(key);
      if (activeSockets.get(key)?.id === socket.id) {
        activeSockets.delete(key);
      }
      await socket.leave(room);
      const nextState = await groupStore.leaveGroup(groupCode, auth.accountId);
      if (nextState) {
        notifyDisplayCamerasOffline(nextState.displayAccountId);
        broadcastGroupState(nextState);
      }
      ack?.({ ok: true });
      socket.disconnect(true);
    });

    // Unexpected disconnect: mark offline & hold Display lock for 10s grace period
    socket.on('disconnect', async () => {
      if (activeSockets.get(key)?.id !== socket.id) {
        // Superseded by a newer reconnected socket or explicit group:leave
        return;
      }

      activeSockets.delete(key);
      const offlineState = await groupStore.setMemberOnline(
        groupCode,
        auth.accountId,
        false
      );
      if (!offlineState) return;

      notifyDisplayCamerasOffline(offlineState.displayAccountId);
      broadcastGroupState(offlineState);

      if (offlineState.displayAccountId === auth.accountId) {
        cancelGraceTimer(key);
        const timer = setTimeout(async () => {
          displayGraceTimers.delete(key);
          const releasedState = await groupStore.releaseDisplayIfOffline(
            groupCode,
            auth.accountId
          );
          if (releasedState) {
            broadcastGroupState(releasedState);
          }
        }, DISPLAY_DISCONNECT_GRACE_MS);

        displayGraceTimers.set(key, timer);
      }
    });
  });

  return {
    io,
    broadcastGroupState,
  };
}

import type { Server as HttpServer } from 'node:http';
import { Server as SocketIOServer, type Socket } from 'socket.io';
import { verifyAuthToken, type AuthAccount } from './auth.js';
import type { GroupStateSnapshot, GroupStore } from './groupStore.js';
import {
  SharedRoomError,
  SharedRoomStore,
  type SharedRoomStateSnapshot,
} from './sharedRoomStore.js';

const DISPLAY_DISCONNECT_GRACE_MS = 10_000;
const MAX_FRAME_PAYLOAD_BYTES = 16 * 1024; // 16 KB hard limit (JSON fallback)
const MAX_BIN_FRAME_BYTES = 8192; // 8 KB strict limit (Binary Codec v2 w/ Holistic 478 mesh)
const MAX_SHARED_HAND_BYTES = 4096; // 4 KB strict limit (Shared 3D Room hand pose)
const MAX_SDP_LENGTH = 32 * 1024; // 32 KB SDP guard
const MAX_ICE_CANDIDATE_BYTES = 4096; // 4 KB ICE candidate guard

function sharedRoomChannel(roomCode: string): string {
  return `shared:${roomCode}`;
}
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
  sharedRoomStore: SharedRoomStore;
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
  corsOrigin: boolean | string[] = true,
  sharedRoomStore: SharedRoomStore = new SharedRoomStore()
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

    const isActiveDisplayRole = async (): Promise<boolean> => {
      const gs = await groupStore.getGroupForMember(groupCode, auth.accountId);
      return Boolean(gs && gs.displayAccountId === auth.accountId);
    };

    const leaveCurrentSharedRoom = async (
      expectedSocketId?: string
    ): Promise<void> => {
      const leaveRes = sharedRoomStore.leaveRoomByAccount(
        auth.accountId,
        expectedSocketId
      );
      if (!leaveRes) return;

      const sChannel = sharedRoomChannel(leaveRes.roomCode);
      await socket.leave(sChannel);

      if (leaveRes.state) {
        for (const objId of leaveRes.releasedObjectIds) {
          io.to(sChannel).emit('shared:grab-lock', {
            objectId: objId,
            ownerAccountId: null,
          });
        }
        io.to(sChannel).emit('shared:room-state', leaveRes.state);
      }
    };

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
            fromSocketId: socket.id,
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
      if (updatedState.displayAccountId === auth.accountId) {
        io.to(room).emit('webrtc:display-ready', {
          displaySocketId: socket.id,
        });
      }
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
          io.to(room).emit('webrtc:display-ready', {
            displaySocketId: socket.id,
          });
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
        await leaveCurrentSharedRoom();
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

    // Phase 7: Authenticated WebRTC Signaling Relay (Star Topology: Detectors <-> Single Display)
    socket.on('webrtc:offer', async (rawPayload: unknown) => {
      if (typeof rawPayload !== 'object' || rawPayload === null) return;
      const rec = rawPayload as Record<string, unknown>;
      const sdp = rec.sdp as Record<string, unknown> | undefined;
      if (
        !sdp ||
        typeof sdp !== 'object' ||
        sdp.type !== 'offer' ||
        typeof sdp.sdp !== 'string' ||
        sdp.sdp.length === 0 ||
        sdp.sdp.length > MAX_SDP_LENGTH
      ) {
        return;
      }

      const groupState = await groupStore.getGroupForMember(
        groupCode,
        auth.accountId
      );
      if (!groupState || !groupState.displayAccountId) return;
      if (groupState.displayAccountId === auth.accountId) return;

      const rawCam =
        typeof rec.cameraId === 'string' && rec.cameraId.trim().length > 0
          ? rec.cameraId.trim().slice(0, 48)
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
        displaySocket.emit('webrtc:offer', {
          fromSocketId: socket.id,
          senderAccountId: auth.accountId,
          senderUsername: auth.username,
          cameraId: scopedCameraId,
          sdp: { type: 'offer', sdp: sdp.sdp },
        });
      }
    });

    socket.on('webrtc:answer', async (rawPayload: unknown) => {
      if (typeof rawPayload !== 'object' || rawPayload === null) return;
      const rec = rawPayload as Record<string, unknown>;
      const targetSocketId =
        typeof rec.targetSocketId === 'string' ? rec.targetSocketId : '';
      const sdp = rec.sdp as Record<string, unknown> | undefined;
      if (
        !targetSocketId ||
        !sdp ||
        typeof sdp !== 'object' ||
        sdp.type !== 'answer' ||
        typeof sdp.sdp !== 'string' ||
        sdp.sdp.length === 0 ||
        sdp.sdp.length > MAX_SDP_LENGTH
      ) {
        return;
      }

      const groupState = await groupStore.getGroupForMember(
        groupCode,
        auth.accountId
      );
      if (!groupState || groupState.displayAccountId !== auth.accountId) {
        return;
      }

      const targetSocket = io.sockets.sockets.get(targetSocketId);
      const targetData = targetSocket?.data as SocketData | undefined;
      if (
        !targetSocket ||
        !targetSocket.connected ||
        targetData?.groupCode !== groupCode
      ) {
        return;
      }

      targetSocket.emit('webrtc:answer', {
        fromSocketId: socket.id,
        sdp: { type: 'answer', sdp: sdp.sdp },
      });
    });

    socket.on('webrtc:ice', async (rawPayload: unknown) => {
      if (typeof rawPayload !== 'object' || rawPayload === null) return;
      const rec = rawPayload as Record<string, unknown>;
      const candidate = rec.candidate;
      if (candidate === undefined) return;

      try {
        const serializedLen = Buffer.byteLength(
          JSON.stringify(candidate),
          'utf8'
        );
        if (serializedLen > MAX_ICE_CANDIDATE_BYTES) return;
      } catch {
        return;
      }

      const groupState = await groupStore.getGroupForMember(
        groupCode,
        auth.accountId
      );
      if (!groupState) return;

      const targetSocketId =
        typeof rec.targetSocketId === 'string' && rec.targetSocketId.length > 0
          ? rec.targetSocketId
          : null;

      if (targetSocketId) {
        const targetSocket = io.sockets.sockets.get(targetSocketId);
        const targetData = targetSocket?.data as SocketData | undefined;
        if (
          targetSocket &&
          targetSocket.connected &&
          targetData?.groupCode === groupCode
        ) {
          targetSocket.emit('webrtc:ice', {
            fromSocketId: socket.id,
            candidate,
          });
        }
        return;
      }

      // Detector omitted targetSocketId -> route strictly to group's active Display socket
      if (
        !groupState.displayAccountId ||
        groupState.displayAccountId === auth.accountId
      ) {
        return;
      }

      const displaySocket = activeSockets.get(
        memberKey(groupCode, groupState.displayAccountId)
      );
      if (displaySocket && displaySocket.connected) {
        displaySocket.emit('webrtc:ice', {
          fromSocketId: socket.id,
          candidate,
        });
      }
    });

    // Phase 8: Table ArUco Marker Calibration Signaling (zero video streaming)
    socket.on('calibration:start-marker', async (rawPayload: unknown) => {
      if (typeof rawPayload !== 'object' || rawPayload === null) return;
      const rec = rawPayload as Record<string, unknown>;
      const markerSizeMeters =
        typeof rec.markerSizeMeters === 'number' &&
        Number.isFinite(rec.markerSizeMeters) &&
        rec.markerSizeMeters >= 0.02 &&
        rec.markerSizeMeters <= 1.0
          ? rec.markerSizeMeters
          : 0.1;
      const durationMs =
        typeof rec.durationMs === 'number' &&
        Number.isFinite(rec.durationMs) &&
        rec.durationMs >= 500 &&
        rec.durationMs <= 10_000
          ? Math.round(rec.durationMs)
          : 2000;

      const groupState = await groupStore.getGroupForMember(
        groupCode,
        auth.accountId
      );
      if (!groupState || groupState.displayAccountId !== auth.accountId) {
        return;
      }

      // Broadcast scan request to all remote DETECTOR sockets in this group
      socket.to(room).emit('calibration:start-marker', {
        markerSizeMeters,
        durationMs,
      });
    });

    socket.on('calibration:marker-pose', async (rawPayload: unknown) => {
      if (typeof rawPayload !== 'object' || rawPayload === null) return;
      const rec = rawPayload as Record<string, unknown>;

      if (
        !Array.isArray(rec.extrinsicElements) ||
        rec.extrinsicElements.length !== 16 ||
        !rec.extrinsicElements.every(
          (v) => typeof v === 'number' && Number.isFinite(v)
        )
      ) {
        return;
      }

      const intr = rec.intrinsics as Record<string, unknown> | undefined;
      if (!intr || typeof intr !== 'object') return;
      const { fx, fy, cx, cy, width, height } = intr;
      if (
        typeof fx !== 'number' ||
        typeof fy !== 'number' ||
        typeof cx !== 'number' ||
        typeof cy !== 'number' ||
        typeof width !== 'number' ||
        typeof height !== 'number' ||
        !Number.isFinite(fx) ||
        !Number.isFinite(fy) ||
        !Number.isFinite(cx) ||
        !Number.isFinite(cy) ||
        fx <= 0 ||
        fy <= 0 ||
        width <= 0 ||
        height <= 0
      ) {
        return;
      }

      const reprojectionErrorPx =
        typeof rec.reprojectionErrorPx === 'number' &&
        Number.isFinite(rec.reprojectionErrorPx) &&
        rec.reprojectionErrorPx >= 0
          ? rec.reprojectionErrorPx
          : 0;
      const markerSizeMeters =
        typeof rec.markerSizeMeters === 'number' &&
        Number.isFinite(rec.markerSizeMeters) &&
        rec.markerSizeMeters >= 0.02 &&
        rec.markerSizeMeters <= 1.0
          ? rec.markerSizeMeters
          : 0.1;

      const groupState = await groupStore.getGroupForMember(
        groupCode,
        auth.accountId
      );
      if (!groupState || !groupState.displayAccountId) return;
      if (groupState.displayAccountId === auth.accountId) return;

      const rawCam =
        typeof rec.cameraId === 'string' && rec.cameraId.trim().length > 0
          ? rec.cameraId.trim().slice(0, 48)
          : 'default';
      const prefix = `${auth.accountId}:`;
      const scopedCameraId = rawCam.startsWith(prefix)
        ? rawCam
        : `${prefix}${rawCam}`;

      const displaySocket = activeSockets.get(
        memberKey(groupCode, groupState.displayAccountId)
      );
      if (displaySocket && displaySocket.connected) {
        displaySocket.emit('calibration:marker-pose', {
          cameraId: scopedCameraId,
          senderAccountId: auth.accountId,
          senderUsername: auth.username,
          extrinsicElements: rec.extrinsicElements as number[],
          intrinsics: { fx, fy, cx, cy, width, height },
          reprojectionErrorPx,
          markerSizeMeters,
        });
      }
    });

    // Phase 12: Multi-Camera ChArUco Bundle Adjustment Signaling (zero video streaming)
    socket.on('calibration:start-charuco-ba', async (rawPayload: unknown) => {
      if (typeof rawPayload !== 'object' || rawPayload === null) return;
      const rec = rawPayload as Record<string, unknown>;
      const squareSizeMeters =
        typeof rec.squareSizeMeters === 'number' &&
        Number.isFinite(rec.squareSizeMeters) &&
        rec.squareSizeMeters >= 0.01 &&
        rec.squareSizeMeters <= 0.25
          ? rec.squareSizeMeters
          : 0.035;
      const markerSizeMeters =
        typeof rec.markerSizeMeters === 'number' &&
        Number.isFinite(rec.markerSizeMeters) &&
        rec.markerSizeMeters >= 0.005 &&
        rec.markerSizeMeters <= 0.2
          ? rec.markerSizeMeters
          : 0.026;
      const durationMs =
        typeof rec.durationMs === 'number' &&
        Number.isFinite(rec.durationMs) &&
        rec.durationMs >= 1000 &&
        rec.durationMs <= 12_000
          ? Math.round(rec.durationMs)
          : 4000;

      const groupState = await groupStore.getGroupForMember(
        groupCode,
        auth.accountId
      );
      if (!groupState || groupState.displayAccountId !== auth.accountId) {
        return;
      }

      socket.to(room).emit('calibration:start-charuco-ba', {
        squareSizeMeters,
        markerSizeMeters,
        durationMs,
      });
    });

    socket.on('calibration:charuco-obs', async (rawPayload: unknown) => {
      if (typeof rawPayload !== 'object' || rawPayload === null) return;
      try {
        if (Buffer.byteLength(JSON.stringify(rawPayload), 'utf8') > 8192) {
          return;
        }
      } catch {
        return;
      }

      const rec = rawPayload as Record<string, unknown>;
      if (!Array.isArray(rec.corners) || rec.corners.length < 4 || rec.corners.length > 24) {
        return;
      }

      const groupState = await groupStore.getGroupForMember(
        groupCode,
        auth.accountId
      );
      if (!groupState || !groupState.displayAccountId) return;
      if (groupState.displayAccountId === auth.accountId) return;

      const rawCam =
        typeof rec.cameraId === 'string' && rec.cameraId.trim().length > 0
          ? rec.cameraId.trim().slice(0, 48)
          : 'default';
      const prefix = `${auth.accountId}:`;
      const scopedCameraId = rawCam.startsWith(prefix)
        ? rawCam
        : `${prefix}${rawCam}`;

      const displaySocket = activeSockets.get(
        memberKey(groupCode, groupState.displayAccountId)
      );
      if (displaySocket && displaySocket.connected) {
        displaySocket.emit('calibration:charuco-obs', {
          cameraId: scopedCameraId,
          senderAccountId: auth.accountId,
          senderUsername: auth.username,
          timestamp:
            typeof rec.timestamp === 'number' ? rec.timestamp : Date.now(),
          lensProfile: rec.lensProfile ?? null,
          corners: rec.corners,
        });
      }
    });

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

    // Phase 13: NTP-lite clock offset relay for RELAY-mode Detectors
    socket.on('sync:clock-ping', async (rawPayload: unknown) => {
      if (typeof rawPayload !== 'object' || rawPayload === null) return;
      const rec = rawPayload as Record<string, unknown>;
      const targetSocketId =
        typeof rec.targetSocketId === 'string' ? rec.targetSocketId : '';
      const t1Disp =
        typeof rec.t1Disp === 'number' && Number.isFinite(rec.t1Disp)
          ? rec.t1Disp
          : null;
      if (!targetSocketId || t1Disp === null) return;

      const groupState = await groupStore.getGroupForMember(
        groupCode,
        auth.accountId
      );
      if (!groupState || groupState.displayAccountId !== auth.accountId) return;

      const targetSock = io.sockets.sockets.get(targetSocketId);
      if (!targetSock || !targetSock.connected || !targetSock.rooms.has(room)) {
        return;
      }

      targetSock.volatile.emit('sync:clock-ping', {
        displaySocketId: socket.id,
        t1Disp,
      });
    });

    socket.on('sync:clock-pong', async (rawPayload: unknown) => {
      if (typeof rawPayload !== 'object' || rawPayload === null) return;
      const rec = rawPayload as Record<string, unknown>;
      const t1Disp =
        typeof rec.t1Disp === 'number' && Number.isFinite(rec.t1Disp)
          ? rec.t1Disp
          : null;
      const t2Det =
        typeof rec.t2Det === 'number' && Number.isFinite(rec.t2Det)
          ? rec.t2Det
          : null;
      if (t1Disp === null || t2Det === null) return;

      const groupState = await groupStore.getGroupForMember(
        groupCode,
        auth.accountId
      );
      if (!groupState || !groupState.displayAccountId) return;
      if (groupState.displayAccountId === auth.accountId) return;

      const displaySocket = activeSockets.get(
        memberKey(groupCode, groupState.displayAccountId)
      );
      if (!displaySocket || !displaySocket.connected) return;

      const rawCam =
        typeof rec.cameraId === 'string' && rec.cameraId.trim().length > 0
          ? rec.cameraId.trim().slice(0, 48)
          : 'default';

      displaySocket.volatile.emit('sync:clock-pong', {
        t1Disp,
        t2Det,
        cameraId: `${auth.accountId}:${rawCam}`,
        fromSocketId: socket.id,
      });
    });

    // =========================================================================
    // Phase 10: Multi-User Shared 3D Room (`shared:{roomCode}` — DISPLAY ONLY)
    // Strictly isolated from each user's personal `group:{groupCode}` cameras.
    // =========================================================================

    socket.on(
      'shared:create',
      async (
        rawPayload: unknown,
        ack?: (res: {
          ok: boolean;
          roomState?: SharedRoomStateSnapshot;
          code?: string;
          error?: string;
        }) => void
      ) => {
        if (!(await isActiveDisplayRole())) {
          ack?.({
            ok: false,
            code: 'DISPLAY_ROLE_REQUIRED',
            error: 'Only active DISPLAY clients may create a Shared 3D Room.',
          });
          return;
        }

        await leaveCurrentSharedRoom();

        const rec =
          typeof rawPayload === 'object' && rawPayload !== null
            ? (rawPayload as Record<string, unknown>)
            : {};
        const password =
          typeof rec.password === 'string' ? rec.password.slice(0, 64) : '';

        const roomState = sharedRoomStore.createRoom({
          creator: auth,
          socketId: socket.id,
          password,
        });

        await socket.join(sharedRoomChannel(roomState.roomCode));
        ack?.({ ok: true, roomState });
      }
    );

    socket.on(
      'shared:join',
      async (
        rawPayload: unknown,
        ack?: (res: {
          ok: boolean;
          roomState?: SharedRoomStateSnapshot;
          code?: string;
          error?: string;
        }) => void
      ) => {
        if (!(await isActiveDisplayRole())) {
          ack?.({
            ok: false,
            code: 'DISPLAY_ROLE_REQUIRED',
            error: 'Only active DISPLAY clients may join a Shared 3D Room.',
          });
          return;
        }

        const rec =
          typeof rawPayload === 'object' && rawPayload !== null
            ? (rawPayload as Record<string, unknown>)
            : {};
        const roomCode =
          typeof rec.roomCode === 'string'
            ? rec.roomCode.trim().toUpperCase().slice(0, 12)
            : '';
        const password =
          typeof rec.password === 'string' ? rec.password.slice(0, 64) : '';

        const prevCode = sharedRoomStore.getRoomCodeForAccount(auth.accountId);
        if (prevCode && prevCode !== roomCode) {
          await leaveCurrentSharedRoom();
        }

        try {
          const { state, hostSocketId } = sharedRoomStore.joinRoom({
            roomCode,
            password,
            user: auth,
            socketId: socket.id,
          });

          const sChannel = sharedRoomChannel(state.roomCode);
          await socket.join(sChannel);
          io.to(sChannel).emit('shared:room-state', state);

          // Request authoritative late-joiner scene hydration from Host
          if (hostSocketId && hostSocketId !== socket.id) {
            io.to(hostSocketId).emit('shared:request-snapshot', {
              targetSocketId: socket.id,
            });
          }

          ack?.({ ok: true, roomState: state });
        } catch (err) {
          if (err instanceof SharedRoomError) {
            ack?.({ ok: false, code: err.code, error: err.message });
          } else {
            ack?.({
              ok: false,
              code: 'JOIN_FAILED',
              error: 'Unable to join shared room.',
            });
          }
        }
      }
    );

    socket.on('shared:leave', async (ack?: (res: { ok: boolean }) => void) => {
      await leaveCurrentSharedRoom();
      ack?.({ ok: true });
    });

    socket.on('shared:full-snapshot', async (rawPayload: unknown) => {
      if (!(await isActiveDisplayRole())) return;
      const sCode = sharedRoomStore.getRoomCodeForAccount(auth.accountId);
      if (!sCode || !sharedRoomStore.isRoomHost(sCode, auth.accountId)) return;

      if (typeof rawPayload !== 'object' || rawPayload === null) return;
      const rec = rawPayload as Record<string, unknown>;
      const targetSocketId =
        typeof rec.targetSocketId === 'string' ? rec.targetSocketId : '';
      if (
        !targetSocketId ||
        !sharedRoomStore.isParticipantSocketInRoom(sCode, targetSocketId)
      ) {
        return;
      }

      if (!Array.isArray(rec.objects) || !Array.isArray(rec.strokes)) return;
      const snap = sharedRoomStore.getRoomSnapshot(sCode);

      io.to(targetSocketId).emit('shared:full-snapshot', {
        objects: rec.objects.slice(0, 16),
        strokes: rec.strokes.slice(0, 30),
        gravityEnabled: Boolean(rec.gravityEnabled),
        objectLocks: snap?.objectLocks ?? {},
      });
    });

    socket.on('shared:hand-pose', async (rawPayload: unknown) => {
      if (!(await isActiveDisplayRole())) return;
      const sCode = sharedRoomStore.getRoomCodeForAccount(auth.accountId);
      if (!sCode) return;

      if (typeof rawPayload !== 'object' || rawPayload === null) return;
      const byteSize = Buffer.byteLength(JSON.stringify(rawPayload), 'utf8');
      if (byteSize > MAX_SHARED_HAND_BYTES) return;

      const rec = rawPayload as Record<string, unknown>;
      if (!Array.isArray(rec.hands) || rec.hands.length > 2) return;

      const sanitizedHands: Array<{
        handedness: 'Left' | 'Right';
        flatPoints: number[];
      }> = [];

      for (const h of rec.hands) {
        if (typeof h !== 'object' || h === null) return;
        const hRec = h as Record<string, unknown>;
        if (hRec.handedness !== 'Left' && hRec.handedness !== 'Right') return;
        if (
          !Array.isArray(hRec.flatPoints) ||
          hRec.flatPoints.length !== 63 ||
          !hRec.flatPoints.every(
            (n) => typeof n === 'number' && Number.isFinite(n)
          )
        ) {
          return;
        }
        sanitizedHands.push({
          handedness: hRec.handedness,
          flatPoints: hRec.flatPoints as number[],
        });
      }

      socket.to(sharedRoomChannel(sCode)).volatile.emit('shared:hand-pose', {
        accountId: auth.accountId,
        hands: sanitizedHands,
      });
    });

    socket.on('shared:objects-state', async (rawPayload: unknown) => {
      if (!(await isActiveDisplayRole())) return;
      const sCode = sharedRoomStore.getRoomCodeForAccount(auth.accountId);
      if (!sCode || !sharedRoomStore.isRoomHost(sCode, auth.accountId)) return;

      if (typeof rawPayload !== 'object' || rawPayload === null) return;
      const rec = rawPayload as Record<string, unknown>;
      if (!Array.isArray(rec.objects) || rec.objects.length > 16) return;

      socket
        .to(sharedRoomChannel(sCode))
        .volatile.emit('shared:objects-state', {
          objects: rec.objects,
          gravityEnabled: Boolean(rec.gravityEnabled),
        });
    });

    socket.on(
      'shared:grab-claim',
      async (
        rawPayload: unknown,
        ack?: (res: {
          granted: boolean;
          ownerAccountId: string | null;
        }) => void
      ) => {
        if (!(await isActiveDisplayRole())) {
          ack?.({ granted: false, ownerAccountId: null });
          return;
        }
        const sCode = sharedRoomStore.getRoomCodeForAccount(auth.accountId);
        if (!sCode) {
          ack?.({ granted: false, ownerAccountId: null });
          return;
        }

        const rec =
          typeof rawPayload === 'object' && rawPayload !== null
            ? (rawPayload as Record<string, unknown>)
            : {};
        const objectId =
          typeof rec.objectId === 'string'
            ? rec.objectId.trim().slice(0, 64)
            : '';
        if (!objectId) {
          ack?.({ granted: false, ownerAccountId: null });
          return;
        }

        const claim = sharedRoomStore.claimObjectLock(
          sCode,
          auth.accountId,
          objectId
        );
        if (claim.granted) {
          io.to(sharedRoomChannel(sCode)).emit('shared:grab-lock', {
            objectId,
            ownerAccountId: auth.accountId,
          });
        }
        ack?.(claim);
      }
    );

    socket.on('shared:object-move', async (rawPayload: unknown) => {
      if (!(await isActiveDisplayRole())) return;
      const sCode = sharedRoomStore.getRoomCodeForAccount(auth.accountId);
      if (!sCode) return;

      if (typeof rawPayload !== 'object' || rawPayload === null) return;
      const rec = rawPayload as Record<string, unknown>;
      const objectId =
        typeof rec.objectId === 'string'
          ? rec.objectId.trim().slice(0, 64)
          : '';
      if (
        !objectId ||
        !sharedRoomStore.isLockOwner(sCode, auth.accountId, objectId)
      ) {
        return;
      }

      if (
        !Array.isArray(rec.position) ||
        rec.position.length !== 3 ||
        !Array.isArray(rec.quaternion) ||
        rec.quaternion.length !== 4 ||
        typeof rec.scale !== 'number' ||
        !Number.isFinite(rec.scale)
      ) {
        return;
      }

      socket.to(sharedRoomChannel(sCode)).volatile.emit('shared:object-move', {
        objectId,
        ownerAccountId: auth.accountId,
        position: rec.position,
        quaternion: rec.quaternion,
        scale: rec.scale,
      });
    });

    socket.on('shared:grab-release', async (rawPayload: unknown) => {
      if (!(await isActiveDisplayRole())) return;
      const sCode = sharedRoomStore.getRoomCodeForAccount(auth.accountId);
      if (!sCode) return;

      if (typeof rawPayload !== 'object' || rawPayload === null) return;
      const rec = rawPayload as Record<string, unknown>;
      const objectId =
        typeof rec.objectId === 'string'
          ? rec.objectId.trim().slice(0, 64)
          : '';
      if (!objectId) return;

      const wasOwner = sharedRoomStore.releaseObjectLock(
        sCode,
        auth.accountId,
        objectId
      );
      if (!wasOwner) return;

      const sChannel = sharedRoomChannel(sCode);
      io.to(sChannel).emit('shared:grab-lock', {
        objectId,
        ownerAccountId: null,
      });

      socket.to(sChannel).emit('shared:grab-release', {
        objectId,
        ownerAccountId: auth.accountId,
        position: Array.isArray(rec.position) ? rec.position : [0, 0.3, 0],
        quaternion: Array.isArray(rec.quaternion)
          ? rec.quaternion
          : [0, 0, 0, 1],
        scale:
          typeof rec.scale === 'number' && Number.isFinite(rec.scale)
            ? rec.scale
            : 1,
        velocity: Array.isArray(rec.velocity) ? rec.velocity : [0, 0, 0],
      });
    });

    socket.on('shared:action', async (rawPayload: unknown) => {
      if (!(await isActiveDisplayRole())) return;
      const sCode = sharedRoomStore.getRoomCodeForAccount(auth.accountId);
      if (!sCode) return;

      if (typeof rawPayload !== 'object' || rawPayload === null) return;
      const rec = rawPayload as Record<string, unknown>;
      const type = rec.type;
      if (
        type !== 'SPAWN_OBJECT' &&
        type !== 'TOGGLE_GRAVITY' &&
        type !== 'RESET_SCENE'
      ) {
        return;
      }

      const sChannel = sharedRoomChannel(sCode);
      if (type === 'RESET_SCENE') {
        const cleared = sharedRoomStore.clearAllObjectLocks(sCode);
        for (const objId of cleared) {
          io.to(sChannel).emit('shared:grab-lock', {
            objectId: objId,
            ownerAccountId: null,
          });
        }
      }

      io.to(sChannel).emit('shared:action', {
        senderAccountId: auth.accountId,
        type,
        payload: rec.payload ?? null,
      });
    });

    socket.on('shared:stroke-event', async (rawPayload: unknown) => {
      if (!(await isActiveDisplayRole())) return;
      const sCode = sharedRoomStore.getRoomCodeForAccount(auth.accountId);
      if (!sCode) return;

      if (typeof rawPayload !== 'object' || rawPayload === null) return;
      const rec = rawPayload as Record<string, unknown>;
      const type = rec.type;
      if (
        type !== 'START' &&
        type !== 'POINTS' &&
        type !== 'END' &&
        type !== 'UNDO' &&
        type !== 'CLEAR'
      ) {
        return;
      }

      const points = Array.isArray(rec.points)
        ? rec.points.slice(0, 120)
        : undefined;

      socket.to(sharedRoomChannel(sCode)).emit('shared:stroke-event', {
        senderAccountId: auth.accountId,
        type,
        strokeId:
          typeof rec.strokeId === 'string'
            ? rec.strokeId.slice(0, 64)
            : undefined,
        color:
          typeof rec.color === 'string' ? rec.color.slice(0, 16) : undefined,
        radius:
          typeof rec.radius === 'number' && Number.isFinite(rec.radius)
            ? rec.radius
            : undefined,
        points,
      });
    });

    // Explicit group leave: release Display lock immediately (no grace wait)
    socket.on('group:leave', async (ack?: (res: { ok: boolean }) => void) => {
      cancelGraceTimer(key);
      await leaveCurrentSharedRoom();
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
      await leaveCurrentSharedRoom(socket.id);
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
    sharedRoomStore,
  };
}

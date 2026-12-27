import { randomBytes, scryptSync, timingSafeEqual } from 'node:crypto';
import type { AuthAccount } from './auth.js';

const ROOM_CODE_ALPHABET = 'ABCDEFGHJKLMNPQRSTUVWXYZ23456789';
const ROOM_CODE_LENGTH = 6;
const SCRYPT_KEYLEN = 64;
export const MAX_SHARED_ROOM_PARTICIPANTS = 6;

export const PARTICIPANT_COLOR_PALETTE = [
  '#38bdf8', // Sky Cyan
  '#f472b6', // Pink
  '#34d399', // Emerald
  '#fbbf24', // Amber
  '#a78bfa', // Violet
  '#fb7185', // Rose
] as const;

export type SharedRoomErrorCode =
  | 'ROOM_NOT_FOUND'
  | 'INVALID_ROOM_PASSWORD'
  | 'ROOM_FULL'
  | 'INVALID_INPUT';

export class SharedRoomError extends Error {
  readonly code: SharedRoomErrorCode;

  constructor(code: SharedRoomErrorCode, message: string) {
    super(message);
    this.name = 'SharedRoomError';
    this.code = code;
  }
}

export interface SharedParticipantRecord {
  accountId: string;
  username: string;
  socketId: string;
  color: string;
}

export interface SharedRoomStateSnapshot {
  roomCode: string;
  hasPassword: boolean;
  hostAccountId: string;
  maxParticipants: number;
  participants: Array<{
    accountId: string;
    username: string;
    color: string;
    isHost: boolean;
  }>;
  objectLocks: Record<string, string>; // objectId -> ownerAccountId
}

interface InternalSharedRoom {
  roomCode: string;
  passwordHash: string | null;
  hostAccountId: string;
  maxParticipants: number;
  participants: Map<string, SharedParticipantRecord>;
  objectLocks: Map<string, string>;
  createdAt: number;
}

function hashOptionalPassword(password?: string): string | null {
  if (typeof password !== 'string') return null;
  const trimmed = password.trim();
  if (trimmed.length === 0) return null;
  const salt = randomBytes(16).toString('hex');
  const derived = scryptSync(trimmed, salt, SCRYPT_KEYLEN).toString('hex');
  return `${salt}:${derived}`;
}

function verifyOptionalPassword(
  password: string | undefined,
  storedHash: string | null
): boolean {
  if (!storedHash) return true;
  const candidate = typeof password === 'string' ? password.trim() : '';
  if (!candidate) return false;

  const [salt, expectedHex] = storedHash.split(':');
  if (!salt || !expectedHex) return false;
  const expectedBuf = Buffer.from(expectedHex, 'hex');
  const actualBuf = scryptSync(candidate, salt, SCRYPT_KEYLEN);
  if (expectedBuf.length !== actualBuf.length) return false;
  return timingSafeEqual(expectedBuf, actualBuf);
}

export interface SharedRoomLeaveResult {
  roomCode: string;
  state: SharedRoomStateSnapshot | null;
  releasedObjectIds: string[];
  previousHostAccountId: string;
  newHostAccountId: string | null;
}

export class SharedRoomStore {
  private readonly rooms = new Map<string, InternalSharedRoom>();
  private readonly roomCodeByAccountId = new Map<string, string>();

  private generateUniqueRoomCode(): string {
    for (let attempt = 0; attempt < 64; attempt++) {
      const bytes = randomBytes(ROOM_CODE_LENGTH);
      let code = '';
      for (let i = 0; i < ROOM_CODE_LENGTH; i++) {
        code += ROOM_CODE_ALPHABET[bytes[i] % ROOM_CODE_ALPHABET.length];
      }
      if (!this.rooms.has(code)) {
        return code;
      }
    }
    throw new Error('Failed to generate unique shared room code');
  }

  private pickDistinctColor(room: InternalSharedRoom): string {
    const used = new Set<string>();
    room.participants.forEach((p) => used.add(p.color));
    for (const color of PARTICIPANT_COLOR_PALETTE) {
      if (!used.has(color)) return color;
    }
    return PARTICIPANT_COLOR_PALETTE[
      room.participants.size % PARTICIPANT_COLOR_PALETTE.length
    ];
  }

  private toSnapshot(room: InternalSharedRoom): SharedRoomStateSnapshot {
    const objectLocks: Record<string, string> = {};
    room.objectLocks.forEach((ownerId, objId) => {
      objectLocks[objId] = ownerId;
    });

    return {
      roomCode: room.roomCode,
      hasPassword: room.passwordHash !== null,
      hostAccountId: room.hostAccountId,
      maxParticipants: room.maxParticipants,
      participants: Array.from(room.participants.values()).map((p) => ({
        accountId: p.accountId,
        username: p.username,
        color: p.color,
        isHost: p.accountId === room.hostAccountId,
      })),
      objectLocks,
    };
  }

  createRoom(input: {
    creator: AuthAccount;
    socketId: string;
    password?: string;
  }): SharedRoomStateSnapshot {
    const roomCode = this.generateUniqueRoomCode();
    const passwordHash = hashOptionalPassword(input.password);

    const room: InternalSharedRoom = {
      roomCode,
      passwordHash,
      hostAccountId: input.creator.accountId,
      maxParticipants: MAX_SHARED_ROOM_PARTICIPANTS,
      participants: new Map(),
      objectLocks: new Map(),
      createdAt: Date.now(),
    };

    room.participants.set(input.creator.accountId, {
      accountId: input.creator.accountId,
      username: input.creator.username,
      socketId: input.socketId,
      color: PARTICIPANT_COLOR_PALETTE[0],
    });

    this.rooms.set(roomCode, room);
    this.roomCodeByAccountId.set(input.creator.accountId, roomCode);

    return this.toSnapshot(room);
  }

  joinRoom(input: {
    roomCode: string;
    password?: string;
    user: AuthAccount;
    socketId: string;
  }): {
    state: SharedRoomStateSnapshot;
    hostSocketId: string | null;
  } {
    const normalizedCode = input.roomCode.trim().toUpperCase();
    if (!normalizedCode) {
      throw new SharedRoomError('INVALID_INPUT', 'Room code is required.');
    }

    const room = this.rooms.get(normalizedCode);
    if (!room) {
      throw new SharedRoomError(
        'ROOM_NOT_FOUND',
        `Shared room "${normalizedCode}" was not found.`
      );
    }

    if (!verifyOptionalPassword(input.password, room.passwordHash)) {
      throw new SharedRoomError(
        'INVALID_ROOM_PASSWORD',
        'Incorrect shared room password.'
      );
    }

    const existingParticipant = room.participants.get(input.user.accountId);
    if (
      !existingParticipant &&
      room.participants.size >= room.maxParticipants
    ) {
      throw new SharedRoomError(
        'ROOM_FULL',
        `Shared room is full (max ${room.maxParticipants} Display users).`
      );
    }

    const color = existingParticipant
      ? existingParticipant.color
      : this.pickDistinctColor(room);

    room.participants.set(input.user.accountId, {
      accountId: input.user.accountId,
      username: input.user.username,
      socketId: input.socketId,
      color,
    });
    this.roomCodeByAccountId.set(input.user.accountId, normalizedCode);

    const hostRecord = room.participants.get(room.hostAccountId);
    return {
      state: this.toSnapshot(room),
      hostSocketId: hostRecord?.socketId ?? null,
    };
  }

  leaveRoomByAccount(
    accountId: string,
    expectedSocketId?: string
  ): SharedRoomLeaveResult | null {
    const roomCode = this.roomCodeByAccountId.get(accountId);
    if (!roomCode) return null;

    const room = this.rooms.get(roomCode);
    if (!room) {
      this.roomCodeByAccountId.delete(accountId);
      return null;
    }

    const participant = room.participants.get(accountId);
    if (!participant) {
      this.roomCodeByAccountId.delete(accountId);
      return null;
    }

    // Ignore stale socket disconnect if user already reconnected on a newer socketId
    if (expectedSocketId && participant.socketId !== expectedSocketId) {
      return null;
    }

    room.participants.delete(accountId);
    this.roomCodeByAccountId.delete(accountId);

    // Release all object locks held by departing user
    const releasedObjectIds: string[] = [];
    room.objectLocks.forEach((ownerId, objId) => {
      if (ownerId === accountId) {
        releasedObjectIds.push(objId);
      }
    });
    for (const objId of releasedObjectIds) {
      room.objectLocks.delete(objId);
    }

    const previousHostAccountId = room.hostAccountId;

    // Delete room immediately when empty
    if (room.participants.size === 0) {
      this.rooms.delete(roomCode);
      return {
        roomCode,
        state: null,
        releasedObjectIds,
        previousHostAccountId,
        newHostAccountId: null,
      };
    }

    // Automatic Host Failover to the next online participant
    if (room.hostAccountId === accountId) {
      const nextHost = room.participants.keys().next().value as
        | string
        | undefined;
      if (nextHost) {
        room.hostAccountId = nextHost;
      }
    }

    return {
      roomCode,
      state: this.toSnapshot(room),
      releasedObjectIds,
      previousHostAccountId,
      newHostAccountId: room.hostAccountId,
    };
  }

  getRoomCodeForAccount(accountId: string): string | null {
    return this.roomCodeByAccountId.get(accountId) ?? null;
  }

  getRoomSnapshot(roomCode: string): SharedRoomStateSnapshot | null {
    const room = this.rooms.get(roomCode.trim().toUpperCase());
    return room ? this.toSnapshot(room) : null;
  }

  isRoomHost(roomCode: string, accountId: string): boolean {
    const room = this.rooms.get(roomCode);
    return Boolean(room && room.hostAccountId === accountId);
  }

  isParticipantSocketInRoom(roomCode: string, socketId: string): boolean {
    const room = this.rooms.get(roomCode);
    if (!room) return false;
    for (const p of room.participants.values()) {
      if (p.socketId === socketId) return true;
    }
    return false;
  }

  claimObjectLock(
    roomCode: string,
    accountId: string,
    objectId: string
  ): { granted: boolean; ownerAccountId: string | null } {
    const room = this.rooms.get(roomCode);
    if (!room || !room.participants.has(accountId)) {
      return { granted: false, ownerAccountId: null };
    }

    const existingOwner = room.objectLocks.get(objectId) ?? null;
    if (existingOwner !== null && existingOwner !== accountId) {
      return { granted: false, ownerAccountId: existingOwner };
    }

    if (existingOwner === null && room.objectLocks.size >= 32) {
      return { granted: false, ownerAccountId: null };
    }

    room.objectLocks.set(objectId, accountId);
    return { granted: true, ownerAccountId: accountId };
  }

  isLockOwner(roomCode: string, accountId: string, objectId: string): boolean {
    const room = this.rooms.get(roomCode);
    if (!room) return false;
    return room.objectLocks.get(objectId) === accountId;
  }

  releaseObjectLock(
    roomCode: string,
    accountId: string,
    objectId: string
  ): boolean {
    const room = this.rooms.get(roomCode);
    if (!room) return false;
    if (room.objectLocks.get(objectId) !== accountId) {
      return false;
    }
    room.objectLocks.delete(objectId);
    return true;
  }

  clearAllObjectLocks(roomCode: string): string[] {
    const room = this.rooms.get(roomCode);
    if (!room) return [];
    const ids = Array.from(room.objectLocks.keys());
    room.objectLocks.clear();
    return ids;
  }
}

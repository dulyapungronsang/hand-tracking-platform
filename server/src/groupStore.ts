import { randomInt } from 'node:crypto';
import { Router, type Response } from 'express';
import {
  createIpRateLimiter,
  hashSecret,
  requireAuth,
  verifySecret,
  type AuthAccount,
  type AuthenticatedRequest,
} from './auth.js';

export type GroupRole = 'DISPLAY' | 'DETECTOR';

export interface GroupMember {
  accountId: string;
  username: string;
  role: GroupRole;
  online: boolean;
}

export interface GroupStateSnapshot {
  groupCode: string;
  name: string;
  displayAccountId: string | null;
  members: GroupMember[];
}

export class GroupServiceError extends Error {
  readonly status: number;
  readonly code: string;

  constructor(status: number, code: string, message: string) {
    super(message);
    this.status = status;
    this.code = code;
  }
}

export interface CreateGroupInput {
  name: string;
  password: string;
  creator: AuthAccount;
  role: GroupRole;
}

export interface JoinGroupInput {
  groupCode: string;
  password: string;
  user: AuthAccount;
  role: GroupRole;
}

export interface ClaimDisplayResult {
  ok: boolean;
  code?: 'DISPLAY_SLOT_TAKEN' | 'GROUP_NOT_FOUND' | 'NOT_A_MEMBER';
  state: GroupStateSnapshot | null;
}

/**
 * Storage-agnostic group persistence & atomic Display-lock contract.
 * Can be backed by Redis/Lua or SQL transactions in future deployments without changing callers.
 */
export interface GroupStore {
  createGroup(input: CreateGroupInput): Promise<GroupStateSnapshot>;
  joinGroup(input: JoinGroupInput): Promise<GroupStateSnapshot>;
  getGroupForMember(
    groupCode: string,
    accountId: string
  ): Promise<GroupStateSnapshot | null>;
  setMemberOnline(
    groupCode: string,
    accountId: string,
    online: boolean
  ): Promise<GroupStateSnapshot | null>;
  claimDisplay(
    groupCode: string,
    accountId: string
  ): Promise<ClaimDisplayResult>;
  releaseDisplay(
    groupCode: string,
    accountId: string
  ): Promise<GroupStateSnapshot | null>;
  releaseDisplayIfOffline(
    groupCode: string,
    accountId: string
  ): Promise<GroupStateSnapshot | null>;
  leaveGroup(
    groupCode: string,
    accountId: string
  ): Promise<GroupStateSnapshot | null>;
}

interface InternalGroupRecord {
  groupCode: string;
  name: string;
  passwordHash: string;
  displayAccountId: string | null;
  members: Map<string, GroupMember>;
  createdAt: number;
}

const CODE_ALPHABET = 'ABCDEFGHJKLMNPQRSTUVWXYZ23456789';
const GROUP_CODE_LENGTH = 6;

function generateCode(): string {
  let code = '';
  for (let i = 0; i < GROUP_CODE_LENGTH; i++) {
    code += CODE_ALPHABET[randomInt(0, CODE_ALPHABET.length)];
  }
  return code;
}

function toSnapshot(record: InternalGroupRecord): GroupStateSnapshot {
  return {
    groupCode: record.groupCode,
    name: record.name,
    displayAccountId: record.displayAccountId,
    members: Array.from(record.members.values()).map((m) => ({ ...m })),
  };
}

export class InMemoryGroupStore implements GroupStore {
  private readonly groups = new Map<string, InternalGroupRecord>();

  private allocateUniqueGroupCode(): string {
    for (let attempt = 0; attempt < 64; attempt++) {
      const candidate = generateCode();
      if (!this.groups.has(candidate)) {
        return candidate;
      }
    }
    throw new Error('Failed to generate unique group code');
  }

  async createGroup(input: CreateGroupInput): Promise<GroupStateSnapshot> {
    const groupCode = this.allocateUniqueGroupCode();
    const passwordHash = hashSecret(input.password);
    const members = new Map<string, GroupMember>();

    members.set(input.creator.accountId, {
      accountId: input.creator.accountId,
      username: input.creator.username,
      role: input.role,
      online: false,
    });

    const record: InternalGroupRecord = {
      groupCode,
      name: input.name,
      passwordHash,
      displayAccountId:
        input.role === 'DISPLAY' ? input.creator.accountId : null,
      members,
      createdAt: Date.now(),
    };

    this.groups.set(groupCode, record);
    return toSnapshot(record);
  }

  async joinGroup(input: JoinGroupInput): Promise<GroupStateSnapshot> {
    const normalizedCode = input.groupCode.trim().toUpperCase();
    const group = this.groups.get(normalizedCode);
    if (!group) {
      throw new GroupServiceError(
        404,
        'GROUP_NOT_FOUND',
        `No group found with code "${normalizedCode}".`
      );
    }

    if (!verifySecret(input.password, group.passwordHash)) {
      throw new GroupServiceError(
        401,
        'INVALID_GROUP_PASSWORD',
        'Incorrect group password.'
      );
    }

    // Atomic Display Lock check & assignment (synchronous single-turn execution)
    if (input.role === 'DISPLAY') {
      if (
        group.displayAccountId !== null &&
        group.displayAccountId !== input.user.accountId
      ) {
        throw new GroupServiceError(
          409,
          'DISPLAY_SLOT_TAKEN',
          'Display slot is already locked by another member in this group.'
        );
      }
      group.displayAccountId = input.user.accountId;
    } else if (group.displayAccountId === input.user.accountId) {
      // Same account explicitly switched role from DISPLAY -> DETECTOR on rejoin
      group.displayAccountId = null;
    }

    const existing = group.members.get(input.user.accountId);
    group.members.set(input.user.accountId, {
      accountId: input.user.accountId,
      username: input.user.username,
      role: input.role,
      online: existing?.online ?? false,
    });

    return toSnapshot(group);
  }

  async getGroupForMember(
    groupCode: string,
    accountId: string
  ): Promise<GroupStateSnapshot | null> {
    const group = this.groups.get(groupCode.trim().toUpperCase());
    if (!group || !group.members.has(accountId)) return null;
    return toSnapshot(group);
  }

  async setMemberOnline(
    groupCode: string,
    accountId: string,
    online: boolean
  ): Promise<GroupStateSnapshot | null> {
    const group = this.groups.get(groupCode.trim().toUpperCase());
    if (!group) return null;
    const member = group.members.get(accountId);
    if (!member) return null;

    member.online = online;
    return toSnapshot(group);
  }

  async claimDisplay(
    groupCode: string,
    accountId: string
  ): Promise<ClaimDisplayResult> {
    const group = this.groups.get(groupCode.trim().toUpperCase());
    if (!group) {
      return { ok: false, code: 'GROUP_NOT_FOUND', state: null };
    }
    const member = group.members.get(accountId);
    if (!member) {
      return { ok: false, code: 'NOT_A_MEMBER', state: toSnapshot(group) };
    }

    if (
      group.displayAccountId !== null &&
      group.displayAccountId !== accountId
    ) {
      return {
        ok: false,
        code: 'DISPLAY_SLOT_TAKEN',
        state: toSnapshot(group),
      };
    }

    group.displayAccountId = accountId;
    member.role = 'DISPLAY';
    return { ok: true, state: toSnapshot(group) };
  }

  async releaseDisplay(
    groupCode: string,
    accountId: string
  ): Promise<GroupStateSnapshot | null> {
    const group = this.groups.get(groupCode.trim().toUpperCase());
    if (!group) return null;

    if (group.displayAccountId === accountId) {
      group.displayAccountId = null;
      const member = group.members.get(accountId);
      if (member) {
        member.role = 'DETECTOR';
      }
    }
    return toSnapshot(group);
  }

  async releaseDisplayIfOffline(
    groupCode: string,
    accountId: string
  ): Promise<GroupStateSnapshot | null> {
    const group = this.groups.get(groupCode.trim().toUpperCase());
    if (!group) return null;

    const member = group.members.get(accountId);
    if (group.displayAccountId !== accountId || member?.online) {
      return null;
    }

    group.displayAccountId = null;
    if (member) {
      member.role = 'DETECTOR';
    }
    return toSnapshot(group);
  }

  async leaveGroup(
    groupCode: string,
    accountId: string
  ): Promise<GroupStateSnapshot | null> {
    const normalized = groupCode.trim().toUpperCase();
    const group = this.groups.get(normalized);
    if (!group) return null;

    group.members.delete(accountId);
    if (group.displayAccountId === accountId) {
      group.displayAccountId = null;
    }

    return toSnapshot(group);
  }
}

/**
 * Rolling 60-second in-memory rate limiter for `/api/groups/join` failed attempts.
 */
class JoinRateLimiter {
  private readonly maxFailures: number;
  private readonly windowMs: number;
  private readonly buckets = new Map<string, number[]>();

  constructor(maxFailures = 10, windowMs = 60_000) {
    this.maxFailures = maxFailures;
    this.windowMs = windowMs;
  }

  checkBlocked(key: string): { blocked: boolean; retryAfterSec: number } {
    const now = Date.now();
    const recent = this.pruneKey(key, now);
    if (recent.length < this.maxFailures) {
      return { blocked: false, retryAfterSec: 0 };
    }
    const oldest = recent[0] ?? now;
    const retryAfterSec = Math.max(
      1,
      Math.ceil((oldest + this.windowMs - now) / 1000)
    );
    return { blocked: true, retryAfterSec };
  }

  recordFailure(key: string): void {
    const now = Date.now();
    const recent = this.pruneKey(key, now);
    recent.push(now);
    this.buckets.set(key, recent);
  }

  clear(key: string): void {
    this.buckets.delete(key);
  }

  private pruneKey(key: string, now: number): number[] {
    const list = this.buckets.get(key);
    if (!list) return [];
    const cutoff = now - this.windowMs;
    const filtered = list.filter((ts) => ts > cutoff);
    if (filtered.length === 0) {
      this.buckets.delete(key);
    } else {
      this.buckets.set(key, filtered);
    }
    return filtered;
  }
}

function parseRole(raw: unknown): GroupRole | null {
  if (raw === 'DISPLAY' || raw === 'DETECTOR') return raw;
  return null;
}

export function createGroupRouter(
  groupStore: GroupStore,
  onStateBroadcast?: (state: GroupStateSnapshot) => void
): Router {
  const router = Router();
  const createGroupLimiter = createIpRateLimiter(15, 60_000, 'group creation');
  const joinLimiter = new JoinRateLimiter(10, 60_000);

  router.post(
    '/',
    requireAuth,
    createGroupLimiter,
    async (req: AuthenticatedRequest, res: Response) => {
      const auth = req.auth!;
      const body = (req.body ?? {}) as Record<string, unknown>;

      const name = typeof body.name === 'string' ? body.name.trim() : '';
      const password =
        typeof body.password === 'string' ? body.password : '';
      const role = parseRole(body.role);

      if (name.length === 0 || name.length > 48) {
        res.status(400).json({
          code: 'VALIDATION_ERROR',
          error: 'Group name must be between 1 and 48 characters.',
        });
        return;
      }
      if (password.trim().length === 0 || password.length > 128) {
        res.status(400).json({
          code: 'VALIDATION_ERROR',
          error: 'Group password cannot be empty.',
        });
        return;
      }
      if (!role) {
        res.status(400).json({
          code: 'VALIDATION_ERROR',
          error: 'Role must be either "DISPLAY" or "DETECTOR".',
        });
        return;
      }

      const state = await groupStore.createGroup({
        name,
        password,
        creator: auth,
        role,
      });

      res.status(201).json({ group: state });
    }
  );

  router.post(
    '/join',
    requireAuth,
    async (req: AuthenticatedRequest, res: Response) => {
      const auth = req.auth!;
      const body = (req.body ?? {}) as Record<string, unknown>;

      const groupCode =
        typeof body.groupCode === 'string'
          ? body.groupCode.trim().toUpperCase()
          : '';
      const password =
        typeof body.password === 'string' ? body.password : '';
      const role = parseRole(body.role);

      if (groupCode.length === 0 || groupCode.length > 12) {
        res.status(400).json({
          code: 'VALIDATION_ERROR',
          error: 'Valid 6-character group code is required.',
        });
        return;
      }
      if (password.length === 0) {
        res.status(400).json({
          code: 'VALIDATION_ERROR',
          error: 'Group password is required.',
        });
        return;
      }
      if (!role) {
        res.status(400).json({
          code: 'VALIDATION_ERROR',
          error: 'Role must be either "DISPLAY" or "DETECTOR".',
        });
        return;
      }

      const clientIp = req.ip || req.socket.remoteAddress || 'unknown';
      const limitKey = `${clientIp}:${groupCode}`;
      const ipWideKey = `${clientIp}:*`;

      const groupCheck = joinLimiter.checkBlocked(limitKey);
      const ipCheck = joinLimiter.checkBlocked(ipWideKey);
      if (groupCheck.blocked || ipCheck.blocked) {
        const retryAfter = Math.max(
          groupCheck.retryAfterSec,
          ipCheck.retryAfterSec
        );
        res.status(429).json({
          code: 'RATE_LIMITED',
          error: `Too many failed join attempts. Try again in ${retryAfter}s.`,
        });
        return;
      }

      try {
        const state = await groupStore.joinGroup({
          groupCode,
          password,
          user: auth,
          role,
        });
        joinLimiter.clear(limitKey);
        onStateBroadcast?.(state);
        res.json({ group: state });
      } catch (err) {
        if (err instanceof GroupServiceError) {
          if (
            err.code === 'INVALID_GROUP_PASSWORD' ||
            err.code === 'GROUP_NOT_FOUND'
          ) {
            joinLimiter.recordFailure(limitKey);
            joinLimiter.recordFailure(ipWideKey);
          } else if (err.code === 'DISPLAY_SLOT_TAKEN') {
            // Password succeeded; do not penalize 1-click switch to DETECTOR
            joinLimiter.clear(limitKey);
          }

          res.status(err.status).json({
            code: err.code,
            error: err.message,
          });
          return;
        }

        res.status(500).json({
          code: 'INTERNAL_ERROR',
          error: 'Unexpected failure while joining group.',
        });
      }
    }
  );

  router.get(
    '/:groupCode',
    requireAuth,
    async (req: AuthenticatedRequest, res: Response) => {
      const auth = req.auth!;
      const groupCode = String(req.params.groupCode || '')
        .trim()
        .toUpperCase();
      const state = await groupStore.getGroupForMember(
        groupCode,
        auth.accountId
      );
      if (!state) {
        res.status(404).json({
          code: 'GROUP_NOT_FOUND',
          error: 'Group session not found or membership expired.',
        });
        return;
      }
      res.json({ group: state });
    }
  );

  return router;
}

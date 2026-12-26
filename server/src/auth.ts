import {
  randomBytes,
  randomUUID,
  scryptSync,
  timingSafeEqual,
} from 'node:crypto';
import {
  Router,
  type NextFunction,
  type Request,
  type Response,
} from 'express';
import jwt from 'jsonwebtoken';

const DEV_FALLBACK_JWT_SECRET =
  'hand-tracking-phase3-dev-secret-override-in-prod';
const JWT_EXPIRES_IN = '24h';
const SCRYPT_KEYLEN = 64;

export function assertProductionAuthConfig(): void {
  if (
    process.env.NODE_ENV === 'production' &&
    (!process.env.JWT_SECRET || process.env.JWT_SECRET.trim().length === 0)
  ) {
    throw new Error(
      '[FATAL] JWT_SECRET environment variable must be set when NODE_ENV=production.'
    );
  }
}

function getJwtSecret(): string {
  assertProductionAuthConfig();
  return process.env.JWT_SECRET?.trim() || DEV_FALLBACK_JWT_SECRET;
}

/**
 * Lightweight zero-dependency sliding-window IP rate limiter middleware.
 */
export function createIpRateLimiter(
  maxRequests: number,
  windowMs: number,
  actionLabel: string
) {
  const buckets = new Map<string, number[]>();
  let opsSinceSweep = 0;

  return (req: Request, res: Response, next: NextFunction): void => {
    const now = Date.now();
    const ip = req.ip || req.socket.remoteAddress || 'unknown';
    const cutoff = now - windowMs;

    // Periodic sweep so inactive IPs do not accumulate over long uptimes
    opsSinceSweep += 1;
    if (opsSinceSweep >= 250) {
      opsSinceSweep = 0;
      buckets.forEach((timestamps, key) => {
        const active = timestamps.filter((ts) => ts > cutoff);
        if (active.length === 0) {
          buckets.delete(key);
        } else {
          buckets.set(key, active);
        }
      });
    }

    const existing = buckets.get(ip);
    const active = existing ? existing.filter((ts) => ts > cutoff) : [];

    if (active.length >= maxRequests) {
      const oldest = active[0] ?? now;
      const retryAfterSec = Math.max(
        1,
        Math.ceil((oldest + windowMs - now) / 1000)
      );
      res.status(429).json({
        code: 'RATE_LIMITED',
        error: `Too many ${actionLabel} requests. Try again in ${retryAfterSec}s.`,
      });
      return;
    }

    active.push(now);
    buckets.set(ip, active);
    next();
  };
}

export interface AuthAccount {
  accountId: string;
  username: string;
}

export interface StoredAccount extends AuthAccount {
  passwordHash: string;
  createdAt: number;
}

export interface AccountStore {
  createAccount(username: string, passwordHash: string): Promise<StoredAccount>;
  findByUsername(username: string): Promise<StoredAccount | null>;
  findById(accountId: string): Promise<StoredAccount | null>;
}

export class InMemoryAccountStore implements AccountStore {
  private readonly byId = new Map<string, StoredAccount>();
  private readonly idByLowerUsername = new Map<string, string>();

  async createAccount(
    username: string,
    passwordHash: string
  ): Promise<StoredAccount> {
    const key = username.toLowerCase();
    if (this.idByLowerUsername.has(key)) {
      throw new Error('USERNAME_TAKEN');
    }

    const account: StoredAccount = {
      accountId: randomUUID(),
      username,
      passwordHash,
      createdAt: Date.now(),
    };

    this.byId.set(account.accountId, account);
    this.idByLowerUsername.set(key, account.accountId);
    return account;
  }

  async findByUsername(username: string): Promise<StoredAccount | null> {
    const id = this.idByLowerUsername.get(username.toLowerCase());
    if (!id) return null;
    return this.byId.get(id) ?? null;
  }

  async findById(accountId: string): Promise<StoredAccount | null> {
    return this.byId.get(accountId) ?? null;
  }
}

/**
 * Hashes a secret using built-in `node:crypto` scryptSync with a unique 16-byte random salt.
 */
export function hashSecret(plain: string): string {
  const salt = randomBytes(16).toString('hex');
  const derived = scryptSync(plain, salt, SCRYPT_KEYLEN);
  return `${salt}:${derived.toString('hex')}`;
}

/**
 * Constant-time verification of a plain secret against a `salt:hexHash` record.
 */
export function verifySecret(plain: string, stored: string): boolean {
  const parts = stored.split(':');
  if (parts.length !== 2) return false;
  const [salt, hexHash] = parts;
  if (!salt || !hexHash) return false;

  const expected = Buffer.from(hexHash, 'hex');
  if (expected.length !== SCRYPT_KEYLEN) return false;

  const derived = scryptSync(plain, salt, SCRYPT_KEYLEN);
  return derived.length === expected.length && timingSafeEqual(derived, expected);
}

export function signAuthToken(account: AuthAccount): string {
  return jwt.sign(
    { accountId: account.accountId, username: account.username },
    getJwtSecret(),
    { expiresIn: JWT_EXPIRES_IN }
  );
}

export function verifyAuthToken(token: string): AuthAccount | null {
  try {
    const decoded = jwt.verify(token, getJwtSecret());
    if (
      typeof decoded === 'object' &&
      decoded !== null &&
      typeof decoded.accountId === 'string' &&
      typeof decoded.username === 'string'
    ) {
      return {
        accountId: decoded.accountId,
        username: decoded.username,
      };
    }
    return null;
  } catch {
    return null;
  }
}

export interface AuthenticatedRequest extends Request {
  auth?: AuthAccount;
}

export function requireAuth(
  req: AuthenticatedRequest,
  res: Response,
  next: NextFunction
): void {
  const header = req.headers.authorization;
  if (!header || !header.startsWith('Bearer ')) {
    res.status(401).json({
      code: 'UNAUTHORIZED',
      error: 'Missing or malformed Authorization Bearer token.',
    });
    return;
  }

  const token = header.slice('Bearer '.length).trim();
  const payload = verifyAuthToken(token);
  if (!payload) {
    res.status(401).json({
      code: 'UNAUTHORIZED',
      error: 'Invalid or expired authentication token.',
    });
    return;
  }

  req.auth = payload;
  next();
}

function validateCredentials(
  body: unknown
): { username: string; password: string } | { error: string } {
  if (typeof body !== 'object' || body === null) {
    return { error: 'Request body must be a JSON object.' };
  }

  const rawUsername = (body as Record<string, unknown>).username;
  const rawPassword = (body as Record<string, unknown>).password;

  if (typeof rawUsername !== 'string' || typeof rawPassword !== 'string') {
    return { error: 'Username and password are required.' };
  }

  const username = rawUsername.trim();
  if (username.length === 0 || username.length > 32) {
    return { error: 'Username must be between 1 and 32 characters.' };
  }
  if (rawPassword.trim().length === 0 || rawPassword.length > 128) {
    return { error: 'Password cannot be empty.' };
  }

  return { username, password: rawPassword };
}

export function createAuthRouter(accountStore: AccountStore): Router {
  const router = Router();
  const registerLimiter = createIpRateLimiter(12, 60_000, 'registration');
  const loginLimiter = createIpRateLimiter(15, 60_000, 'login');

  router.post('/register', registerLimiter, async (req, res) => {
    const parsed = validateCredentials(req.body);
    if ('error' in parsed) {
      res.status(400).json({ code: 'VALIDATION_ERROR', error: parsed.error });
      return;
    }

    const existing = await accountStore.findByUsername(parsed.username);
    if (existing) {
      res.status(409).json({
        code: 'USERNAME_TAKEN',
        error: `Username "${parsed.username}" is already registered.`,
      });
      return;
    }

    try {
      const passwordHash = hashSecret(parsed.password);
      const created = await accountStore.createAccount(
        parsed.username,
        passwordHash
      );
      const account: AuthAccount = {
        accountId: created.accountId,
        username: created.username,
      };
      const token = signAuthToken(account);
      res.status(201).json({ token, account });
    } catch {
      res.status(409).json({
        code: 'USERNAME_TAKEN',
        error: 'Username is already registered.',
      });
    }
  });

  router.post('/login', loginLimiter, async (req, res) => {
    const parsed = validateCredentials(req.body);
    if ('error' in parsed) {
      res.status(400).json({ code: 'VALIDATION_ERROR', error: parsed.error });
      return;
    }

    const stored = await accountStore.findByUsername(parsed.username);
    if (!stored || !verifySecret(parsed.password, stored.passwordHash)) {
      res.status(401).json({
        code: 'INVALID_CREDENTIALS',
        error: 'Invalid username or password.',
      });
      return;
    }

    const account: AuthAccount = {
      accountId: stored.accountId,
      username: stored.username,
    };
    const token = signAuthToken(account);
    res.json({ token, account });
  });

  return router;
}

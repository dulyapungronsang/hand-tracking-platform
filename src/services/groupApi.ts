import type { AuthSession, GroupRole, GroupState } from '../types/group';

const SERVER_URL_STORAGE_KEY = 'ht_custom_server_url';

function normalizeUrl(raw: string): string {
  return raw.trim().replace(/\/+$/, '');
}

function initServerUrlFromQuery(): void {
  if (typeof window === 'undefined') return;
  try {
    const params = new URLSearchParams(window.location.search);
    const fromQuery = params.get('server');
    if (fromQuery && /^https?:\/\//i.test(fromQuery.trim())) {
      window.localStorage.setItem(
        SERVER_URL_STORAGE_KEY,
        normalizeUrl(fromQuery)
      );
    }
  } catch {
    // Ignore storage errors in private browsing
  }
}

initServerUrlFromQuery();

export function isStaticOnlyHost(): boolean {
  if (typeof window === 'undefined') return false;
  return window.location.hostname.endsWith('.github.io');
}

export function getCustomServerUrl(): string {
  if (typeof window === 'undefined') return '';
  try {
    return window.localStorage.getItem(SERVER_URL_STORAGE_KEY) ?? '';
  } catch {
    return '';
  }
}

export function setCustomServerUrl(url: string): void {
  if (typeof window === 'undefined') return;
  try {
    const cleaned = normalizeUrl(url);
    if (!cleaned) {
      window.localStorage.removeItem(SERVER_URL_STORAGE_KEY);
    } else {
      window.localStorage.setItem(SERVER_URL_STORAGE_KEY, cleaned);
    }
  } catch {
    // Ignore storage errors
  }
}

export function getServerBaseUrl(): string {
  const custom = getCustomServerUrl();
  if (custom) return custom;

  const envUrl =
    (import.meta.env.VITE_API_URL as string | undefined) ||
    (import.meta.env.VITE_SERVER_URL as string | undefined);
  if (envUrl && envUrl.trim().length > 0) {
    return normalizeUrl(envUrl);
  }

  if (import.meta.env.PROD) {
    // GitHub Pages hosts static frontend only; require custom backend URL for multi-device rooms
    if (isStaticOnlyHost()) {
      return '';
    }
    return window.location.origin;
  }

  return `http://${window.location.hostname || 'localhost'}:3001`;
}

export class GroupApiError extends Error {
  readonly status: number;
  readonly code: string;

  constructor(status: number, code: string, message: string) {
    super(message);
    this.status = status;
    this.code = code;
  }
}

async function requestJson<T>(
  path: string,
  options: RequestInit = {},
  token?: string
): Promise<T> {
  const baseUrl = getServerBaseUrl();
  if (!baseUrl) {
    throw new GroupApiError(
      0,
      'MISSING_SERVER_URL',
      'Static host detected (GitHub Pages). Enter your Render / Cloudflare Tunnel Backend URL above for Multi-Device Groups, or click "SOLO 3D MODE" to run on this device without a server.'
    );
  }

  const headers: Record<string, string> = {
    'Content-Type': 'application/json',
    ...((options.headers as Record<string, string> | undefined) ?? {}),
  };

  if (token) {
    headers.Authorization = `Bearer ${token}`;
  }

  let response: Response;
  try {
    response = await fetch(`${baseUrl}${path}`, {
      ...options,
      headers,
    });
  } catch {
    throw new GroupApiError(
      0,
      'NETWORK_ERROR',
      `Cannot reach backend server at ${baseUrl}. Check the Backend Server URL (or wait ~45s if Render Free Tier is waking up).`
    );
  }

  let payload: Record<string, unknown> = {};
  try {
    payload = (await response.json()) as Record<string, unknown>;
  } catch {
    // Non-JSON error body
  }

  if (!response.ok) {
    const code =
      typeof payload.code === 'string' ? payload.code : 'REQUEST_FAILED';
    const message =
      typeof payload.error === 'string'
        ? payload.error
        : `Request failed (${response.status})`;
    throw new GroupApiError(response.status, code, message);
  }

  return payload as T;
}

export async function registerAccount(
  username: string,
  password: string
): Promise<AuthSession> {
  return requestJson<AuthSession>('/api/auth/register', {
    method: 'POST',
    body: JSON.stringify({ username, password }),
  });
}

export async function loginAccount(
  username: string,
  password: string
): Promise<AuthSession> {
  return requestJson<AuthSession>('/api/auth/login', {
    method: 'POST',
    body: JSON.stringify({ username, password }),
  });
}

export async function createGroup(
  token: string,
  params: { name: string; password: string; role: GroupRole }
): Promise<GroupState> {
  const res = await requestJson<{ group: GroupState }>(
    '/api/groups',
    {
      method: 'POST',
      body: JSON.stringify(params),
    },
    token
  );
  return res.group;
}

export async function joinGroup(
  token: string,
  params: { groupCode: string; password: string; role: GroupRole }
): Promise<GroupState> {
  const res = await requestJson<{ group: GroupState }>(
    '/api/groups/join',
    {
      method: 'POST',
      body: JSON.stringify({
        ...params,
        groupCode: params.groupCode.trim().toUpperCase(),
      }),
    },
    token
  );
  return res.group;
}

export async function fetchGroupSession(
  token: string,
  groupCode: string
): Promise<GroupState> {
  const res = await requestJson<{ group: GroupState }>(
    `/api/groups/${encodeURIComponent(groupCode.trim().toUpperCase())}`,
    { method: 'GET' },
    token
  );
  return res.group;
}

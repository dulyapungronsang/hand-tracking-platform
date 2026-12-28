import { useState, type FormEvent } from 'react';
import {
  createGroup,
  getCustomServerUrl,
  getServerBaseUrl,
  GroupApiError,
  isStaticOnlyHost,
  joinGroup,
  loginAccount,
  registerAccount,
  setCustomServerUrl,
} from '../services/groupApi';
import type { AuthSession, GroupRole, GroupState } from '../types/group';
import {
  parseAndClearJoinHash,
  type JoinHashPayload,
} from '../utils/qrSvg';
import { useI18n } from '../i18n/I18nContext';

export interface GroupLobbyProps {
  authSession: AuthSession | null;
  onAuthenticated: (session: AuthSession) => void;
  onSignOut: () => void;
  onEnteredGroup: (group: GroupState) => void;
  onStartSoloMode: () => void;
}

function getInviteCodeFromUrl(): string {
  if (typeof window === 'undefined') return '';
  try {
    const params = new URLSearchParams(window.location.search);
    const code = params.get('group') || params.get('code') || '';
    return code.trim().toUpperCase().slice(0, 6);
  } catch {
    return '';
  }
}

export default function GroupLobby({
  authSession,
  onAuthenticated,
  onSignOut,
  onEnteredGroup,
  onStartSoloMode,
}: GroupLobbyProps) {
  const { locale, setLocale, t } = useI18n();
  const [qrJoinPayload] = useState<JoinHashPayload | null>(() =>
    parseAndClearJoinHash()
  );
  const initialInviteCode =
    qrJoinPayload?.groupCode ?? getInviteCodeFromUrl();

  // Backend Server URL config (supports GitHub Pages + remote Render / Cloudflare Tunnel)
  const [serverUrlInput, setServerUrlInput] = useState<string>(() =>
    getCustomServerUrl()
  );
  const [showServerConfig, setShowServerConfig] = useState<boolean>(() =>
    Boolean(isStaticOnlyHost() && !getCustomServerUrl())
  );
  const [serverSavedMsg, setServerSavedMsg] = useState<string | null>(null);

  // Auth state
  const [authMode, setAuthMode] = useState<'login' | 'register'>(() =>
    initialInviteCode ? 'register' : 'login'
  );
  const [username, setUsername] = useState('');
  const [password, setPassword] = useState('');
  const [authBusy, setAuthBusy] = useState(false);
  const [authError, setAuthError] = useState<string | null>(null);

  // Group create/join state
  const [groupTab, setGroupTab] = useState<'join' | 'create'>('join');
  const [groupName, setGroupName] = useState('');
  const [groupCode, setGroupCode] = useState(initialInviteCode);
  const [groupPassword, setGroupPassword] = useState(
    () => qrJoinPayload?.password ?? ''
  );
  const [role, setRole] = useState<GroupRole>(() =>
    initialInviteCode ? 'DETECTOR' : 'DISPLAY'
  );
  const [groupBusy, setGroupBusy] = useState(false);
  const [groupError, setGroupError] = useState<string | null>(null);
  const [displaySlotTaken, setDisplaySlotTaken] = useState(false);

  const effectiveBackendUrl = getServerBaseUrl();

  const handleSaveServerUrl = () => {
    setCustomServerUrl(serverUrlInput);
    setAuthError(null);
    setGroupError(null);
    setServerSavedMsg(
      serverUrlInput.trim()
        ? 'Saved custom Backend Server URL.'
        : 'Reset to default server origin.'
    );
    window.setTimeout(() => setServerSavedMsg(null), 2000);
  };

  const handleAuthSubmit = async (e: FormEvent) => {
    e.preventDefault();
    if (serverUrlInput.trim() !== getCustomServerUrl()) {
      setCustomServerUrl(serverUrlInput);
    }
    setAuthError(null);
    setAuthBusy(true);

    try {
      const session =
        authMode === 'register'
          ? await registerAccount(username, password)
          : await loginAccount(username, password);
      setPassword('');
      onAuthenticated(session);
    } catch (err) {
      if (
        err instanceof GroupApiError &&
        err.code === 'MISSING_SERVER_URL'
      ) {
        setShowServerConfig(true);
      }
      setAuthError(
        err instanceof Error ? err.message : 'Authentication failed.'
      );
    } finally {
      setAuthBusy(false);
    }
  };

  const executeGroupJoin = async (overrideRole?: GroupRole) => {
    if (!authSession) return;
    const requestedRole = overrideRole ?? role;
    setGroupError(null);
    setDisplaySlotTaken(false);
    setGroupBusy(true);

    try {
      const state = await joinGroup(authSession.token, {
        groupCode,
        password: groupPassword,
        role: requestedRole,
      });
      onEnteredGroup(state);
    } catch (err) {
      if (err instanceof GroupApiError && err.code === 'DISPLAY_SLOT_TAKEN') {
        setDisplaySlotTaken(true);
        setGroupError(err.message);
      } else {
        setGroupError(
          err instanceof Error ? err.message : 'Unable to join group.'
        );
      }
    } finally {
      setGroupBusy(false);
    }
  };

  const handleGroupSubmit = async (e: FormEvent) => {
    e.preventDefault();
    if (!authSession) return;

    if (groupTab === 'join') {
      await executeGroupJoin();
      return;
    }

    setGroupError(null);
    setDisplaySlotTaken(false);
    setGroupBusy(true);

    try {
      const state = await createGroup(authSession.token, {
        name: groupName,
        password: groupPassword,
        role,
      });
      onEnteredGroup(state);
    } catch (err) {
      setGroupError(
        err instanceof Error ? err.message : 'Unable to create group.'
      );
    } finally {
      setGroupBusy(false);
    }
  };

  const handleQuickSwitchDetector = () => {
    setRole('DETECTOR');
    void executeGroupJoin('DETECTOR');
  };

  return (
    <div className="flex-1 bg-zinc-950 text-zinc-100 flex flex-col">
      {/* Utility Header */}
      <header className="border-b border-zinc-800 bg-zinc-900/70 px-4 py-3">
        <div className="mx-auto max-w-5xl flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5 font-mono text-xs font-semibold tracking-wider text-zinc-200">
            <span className="inline-block h-2 w-2 rounded-full bg-emerald-400" />
            <span>DulyaIndustry // MULTI-DEVICE_PLATFORM</span>
          </div>

          <div className="flex flex-wrap items-center gap-2 font-mono text-xs">
            <div className="flex overflow-hidden rounded border border-zinc-700 bg-zinc-950 text-[10px] font-semibold">
              {(['th', 'en'] as const).map((lng) => (
                <button
                  key={lng}
                  type="button"
                  onClick={() => setLocale(lng)}
                  className={`px-2 py-1 uppercase ${
                    locale === lng
                      ? 'bg-cyan-500/20 text-cyan-300'
                      : 'text-zinc-400 hover:text-zinc-200'
                  }`}
                >
                  {lng}
                </button>
              ))}
            </div>
            <button
              type="button"
              onClick={() => setShowServerConfig((prev) => !prev)}
              className="rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1 text-[11px] text-zinc-300 hover:border-zinc-500 hover:text-zinc-100"
            >
              SERVER:{' '}
              <span
                className={
                  effectiveBackendUrl ? 'text-emerald-400' : 'text-amber-300'
                }
              >
                {effectiveBackendUrl ? 'CONFIGURED' : 'NOT SET'}
              </span>
            </button>

            {authSession && (
              <>
                <span className="text-zinc-400">
                  USER:{' '}
                  <strong className="text-zinc-100">
                    {authSession.account.username}
                  </strong>
                </span>
                <button
                  type="button"
                  onClick={onSignOut}
                  className="rounded border border-zinc-700 bg-zinc-900 px-2.5 py-1 text-[11px] text-zinc-300 hover:border-zinc-500 hover:text-zinc-100"
                >
                  SIGN OUT
                </button>
              </>
            )}
          </div>
        </div>
      </header>

      <main className="flex-1 flex flex-col items-center justify-center gap-4 p-4">
        {/* Phase 23: QR Instant Pairing Ready Banner */}
        {qrJoinPayload && (
          <section className="w-full max-w-md rounded border border-cyan-500/50 bg-cyan-950/25 p-3 font-mono">
            <div className="flex items-center justify-between gap-2">
              <div>
                <div className="text-[11px] font-semibold text-cyan-300">
                  {t('lobby.qrReady', { code: qrJoinPayload.groupCode })}
                </div>
                <div className="mt-0.5 text-[10px] text-zinc-400">
                  {authSession ? t('lobby.qrHintAuth') : t('lobby.qrHintLogin')}
                </div>
              </div>
              {authSession && (
                <button
                  type="button"
                  disabled={groupBusy}
                  onClick={() => void executeGroupJoin('DETECTOR')}
                  className="shrink-0 rounded border border-cyan-400/60 bg-cyan-500/20 px-3 py-2 text-[10px] font-bold text-cyan-200 hover:bg-cyan-500/30 disabled:opacity-50"
                >
                  {t('lobby.tapJoinCam')}
                </button>
              )}
            </div>
          </section>
        )}

        {/* Instant Solo 3D Workspace Card (Works 100% client-side on GitHub Pages without any server) */}
        <section className="w-full max-w-md rounded border border-emerald-500/35 bg-emerald-950/15 p-4 font-mono">
          <div className="flex items-center justify-between gap-3">
            <div>
              <div className="text-xs font-semibold text-emerald-300">
                SOLO 3D MODE (SINGLE DEVICE)
              </div>
              <div className="mt-0.5 text-[11px] text-zinc-400">
                Run 2D/3D Hand + Body Pose + Cube Physics directly in this
                browser — no server required.
              </div>
            </div>
            <button
              type="button"
              onClick={onStartSoloMode}
              className="shrink-0 rounded border border-emerald-500/60 bg-emerald-500/20 px-3 py-2 text-xs font-semibold text-emerald-200 transition-colors hover:bg-emerald-500/30"
            >
              LAUNCH 3D →
            </button>
          </div>
        </section>

        {/* Optional Backend Server URL Configuration (for GitHub Pages -> Render / Cloudflare Tunnel) */}
        {showServerConfig && (
          <section className="w-full max-w-md rounded border border-zinc-800 bg-zinc-900/70 p-4 font-mono text-xs space-y-2.5">
            <div className="flex items-center justify-between">
              <span className="text-[11px] font-semibold uppercase tracking-wider text-zinc-300">
                Multi-Device Backend Server URL
              </span>
              {!isStaticOnlyHost() && (
                <button
                  type="button"
                  onClick={() => setShowServerConfig(false)}
                  className="text-[10px] text-zinc-500 hover:text-zinc-300"
                >
                  CLOSE
                </button>
              )}
            </div>
            <p className="text-[11px] text-zinc-400 leading-relaxed">
              For multi-device rooms (1 Display + multiple Detector phones),
              enter your HTTPS Backend URL (Render Web Service or Cloudflare
              Tunnel):
            </p>
            <div className="flex gap-2">
              <input
                type="url"
                value={serverUrlInput}
                onChange={(e) => setServerUrlInput(e.target.value)}
                placeholder="https://hand-tracking-platform.onrender.com"
                className="flex-1 rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-xs text-zinc-100 placeholder:text-zinc-600 focus:border-emerald-500 focus:outline-none"
              />
              <button
                type="button"
                onClick={handleSaveServerUrl}
                className="rounded border border-cyan-500/50 bg-cyan-500/15 px-3 py-1.5 text-[11px] font-semibold text-cyan-300 hover:bg-cyan-500/25"
              >
                SAVE
              </button>
            </div>
            {serverSavedMsg && (
              <div className="text-[11px] text-emerald-400">
                {serverSavedMsg}
              </div>
            )}
          </section>
        )}

        {!authSession ? (
          /* Step 1: Account Login / Register for Multi-Device Rooms */
          <section className="w-full max-w-md rounded border border-zinc-800 bg-zinc-900/60 p-5">
            <div className="mb-3 font-mono text-[11px] font-semibold uppercase tracking-wider text-zinc-400">
              Multi-Device Group Sync {initialInviteCode ? `(Code: ${initialInviteCode})` : ''}
            </div>

            <div className="mb-4 grid grid-cols-2 gap-1 rounded border border-zinc-800 bg-zinc-950 p-1 font-mono text-xs">
              <button
                type="button"
                onClick={() => {
                  setAuthMode('login');
                  setAuthError(null);
                }}
                className={`rounded py-1.5 font-semibold transition-colors ${
                  authMode === 'login'
                    ? 'bg-zinc-800 text-zinc-100'
                    : 'text-zinc-400 hover:text-zinc-200'
                }`}
              >
                SIGN IN
              </button>
              <button
                type="button"
                onClick={() => {
                  setAuthMode('register');
                  setAuthError(null);
                }}
                className={`rounded py-1.5 font-semibold transition-colors ${
                  authMode === 'register'
                    ? 'bg-zinc-800 text-zinc-100'
                    : 'text-zinc-400 hover:text-zinc-200'
                }`}
              >
                REGISTER
              </button>
            </div>

            <form
              onSubmit={(e) => void handleAuthSubmit(e)}
              className="space-y-3.5"
            >
              <div>
                <label
                  htmlFor="auth-username"
                  className="mb-1 block font-mono text-[11px] uppercase tracking-wider text-zinc-400"
                >
                  Username
                </label>
                <input
                  id="auth-username"
                  type="text"
                  autoComplete="username"
                  required
                  maxLength={32}
                  value={username}
                  onChange={(e) => setUsername(e.target.value)}
                  placeholder="operator_01"
                  className="w-full rounded border border-zinc-700 bg-zinc-950 px-3 py-2 font-mono text-xs text-zinc-100 placeholder:text-zinc-600 focus:border-emerald-500 focus:outline-none"
                />
              </div>

              <div>
                <label
                  htmlFor="auth-password"
                  className="mb-1 block font-mono text-[11px] uppercase tracking-wider text-zinc-400"
                >
                  Password
                </label>
                <input
                  id="auth-password"
                  type="password"
                  autoComplete={
                    authMode === 'register'
                      ? 'new-password'
                      : 'current-password'
                  }
                  required
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder="••••••••"
                  className="w-full rounded border border-zinc-700 bg-zinc-950 px-3 py-2 font-mono text-xs text-zinc-100 placeholder:text-zinc-600 focus:border-emerald-500 focus:outline-none"
                />
              </div>

              {authError && (
                <div className="rounded border border-rose-500/40 bg-rose-950/40 px-3 py-2 font-mono text-xs text-rose-300">
                  {authError}
                </div>
              )}

              <button
                type="submit"
                disabled={authBusy}
                className="w-full rounded border border-emerald-500/50 bg-emerald-500/15 py-2 font-mono text-xs font-semibold text-emerald-300 transition-colors hover:bg-emerald-500/25 disabled:opacity-50"
              >
                {authBusy
                  ? 'AUTHENTICATING...'
                  : authMode === 'register'
                    ? 'CREATE ACCOUNT & CONTINUE'
                    : 'SIGN IN'}
              </button>
            </form>
          </section>
        ) : (
          /* Step 2: Create or Join Password-Protected Group */
          <section className="w-full max-w-md rounded border border-zinc-800 bg-zinc-900/60 p-5">
            <div className="mb-4 grid grid-cols-2 gap-1 rounded border border-zinc-800 bg-zinc-950 p-1 font-mono text-xs">
              <button
                type="button"
                onClick={() => {
                  setGroupTab('join');
                  setGroupError(null);
                  setDisplaySlotTaken(false);
                }}
                className={`rounded py-1.5 font-semibold transition-colors ${
                  groupTab === 'join'
                    ? 'bg-zinc-800 text-zinc-100'
                    : 'text-zinc-400 hover:text-zinc-200'
                }`}
              >
                JOIN GROUP
              </button>
              <button
                type="button"
                onClick={() => {
                  setGroupTab('create');
                  setGroupError(null);
                  setDisplaySlotTaken(false);
                }}
                className={`rounded py-1.5 font-semibold transition-colors ${
                  groupTab === 'create'
                    ? 'bg-zinc-800 text-zinc-100'
                    : 'text-zinc-400 hover:text-zinc-200'
                }`}
              >
                CREATE GROUP
              </button>
            </div>

            <form
              onSubmit={(e) => void handleGroupSubmit(e)}
              className="space-y-3.5"
            >
              {groupTab === 'create' ? (
                <div>
                  <label
                    htmlFor="group-name"
                    className="mb-1 block font-mono text-[11px] uppercase tracking-wider text-zinc-400"
                  >
                    Group Name
                  </label>
                  <input
                    id="group-name"
                    type="text"
                    required
                    maxLength={48}
                    value={groupName}
                    onChange={(e) => setGroupName(e.target.value)}
                    placeholder="Lab Rig Alpha"
                    className="w-full rounded border border-zinc-700 bg-zinc-950 px-3 py-2 font-mono text-xs text-zinc-100 placeholder:text-zinc-600 focus:border-emerald-500 focus:outline-none"
                  />
                </div>
              ) : (
                <div>
                  <label
                    htmlFor="group-code"
                    className="mb-1 block font-mono text-[11px] uppercase tracking-wider text-zinc-400"
                  >
                    Group Code (6 Chars)
                  </label>
                  <input
                    id="group-code"
                    type="text"
                    required
                    maxLength={6}
                    value={groupCode}
                    onChange={(e) =>
                      setGroupCode(e.target.value.toUpperCase().trim())
                    }
                    placeholder="ABC123"
                    className="w-full rounded border border-zinc-700 bg-zinc-950 px-3 py-2 font-mono text-sm font-semibold tracking-widest text-zinc-100 uppercase placeholder:text-zinc-600 focus:border-emerald-500 focus:outline-none"
                  />
                </div>
              )}

              <div>
                <label
                  htmlFor="group-password"
                  className="mb-1 block font-mono text-[11px] uppercase tracking-wider text-zinc-400"
                >
                  Group Password
                </label>
                <input
                  id="group-password"
                  type="password"
                  required
                  value={groupPassword}
                  onChange={(e) => setGroupPassword(e.target.value)}
                  placeholder="••••••••"
                  className="w-full rounded border border-zinc-700 bg-zinc-950 px-3 py-2 font-mono text-xs text-zinc-100 placeholder:text-zinc-600 focus:border-emerald-500 focus:outline-none"
                />
              </div>

              {/* Role Toggle: DISPLAY (Max 1) vs DETECTOR (Unlimited) */}
              <div>
                <span className="mb-1 block font-mono text-[11px] uppercase tracking-wider text-zinc-400">
                  Requested Role
                </span>
                <div className="grid grid-cols-2 gap-2 font-mono text-xs">
                  <button
                    type="button"
                    onClick={() => {
                      setRole('DISPLAY');
                      setDisplaySlotTaken(false);
                    }}
                    className={`rounded border px-3 py-2 text-left transition-colors ${
                      role === 'DISPLAY'
                        ? 'border-amber-500/50 bg-amber-500/15 text-amber-300'
                        : 'border-zinc-800 bg-zinc-950 text-zinc-400 hover:border-zinc-700'
                    }`}
                  >
                    <div className="font-semibold">DISPLAY</div>
                    <div className="mt-0.5 text-[10px] opacity-80">
                      Max 1 locked slot
                    </div>
                  </button>

                  <button
                    type="button"
                    onClick={() => {
                      setRole('DETECTOR');
                      setDisplaySlotTaken(false);
                      setGroupError(null);
                    }}
                    className={`rounded border px-3 py-2 text-left transition-colors ${
                      role === 'DETECTOR'
                        ? 'border-cyan-500/50 bg-cyan-500/15 text-cyan-300'
                        : 'border-zinc-800 bg-zinc-950 text-zinc-400 hover:border-zinc-700'
                    }`}
                  >
                    <div className="font-semibold">DETECTOR</div>
                    <div className="mt-0.5 text-[10px] opacity-80">
                      Unlimited nodes
                    </div>
                  </button>
                </div>
              </div>

              {/* Error & DISPLAY_SLOT_TAKEN 1-Click Fallback */}
              {groupError && (
                <div className="space-y-2 rounded border border-rose-500/40 bg-rose-950/40 p-3 font-mono text-xs text-rose-300">
                  <div>
                    <span className="font-semibold text-rose-200">
                      {displaySlotTaken ? 'DISPLAY_SLOT_TAKEN: ' : 'ERROR: '}
                    </span>
                    {groupError}
                  </div>

                  {displaySlotTaken && groupTab === 'join' && (
                    <button
                      type="button"
                      disabled={groupBusy}
                      onClick={handleQuickSwitchDetector}
                      className="w-full rounded border border-cyan-500/50 bg-cyan-500/20 px-3 py-1.5 font-mono text-xs font-semibold text-cyan-200 transition-colors hover:bg-cyan-500/30 disabled:opacity-50"
                    >
                      SWITCH & JOIN AS DETECTOR INSTEAD →
                    </button>
                  )}
                </div>
              )}

              <button
                type="submit"
                disabled={groupBusy}
                className="w-full rounded border border-emerald-500/50 bg-emerald-500/15 py-2 font-mono text-xs font-semibold text-emerald-300 transition-colors hover:bg-emerald-500/25 disabled:opacity-50"
              >
                {groupBusy
                  ? 'CONNECTING...'
                  : groupTab === 'create'
                    ? `CREATE GROUP AS ${role}`
                    : `JOIN GROUP AS ${role}`}
              </button>
            </form>
          </section>
        )}
      </main>
    </div>
  );
}

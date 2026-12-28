import { useState } from 'react';
import type { SharedRoomState } from '../types/sharedRoom';
import { useI18n } from '../i18n/I18nContext';

export interface SharedRoomPanelProps {
  canConnectSharedRoom: boolean;
  roomState: SharedRoomState | null;
  inSharedRoom: boolean;
  isHost: boolean;
  myAccountId: string | null;
  busy: boolean;
  error: string | null;
  onClearError: () => void;
  onCreateRoom: (password?: string) => Promise<boolean>;
  onJoinRoom: (roomCode: string, password?: string) => Promise<boolean>;
  onLeaveRoom: () => Promise<void>;
  embedded?: boolean;
}

export default function SharedRoomPanel({
  canConnectSharedRoom,
  roomState,
  inSharedRoom,
  isHost,
  myAccountId,
  busy,
  error,
  onClearError,
  onCreateRoom,
  onJoinRoom,
  onLeaveRoom,
  embedded = false,
}: SharedRoomPanelProps) {
  const { t } = useI18n();
  const [expanded, setExpanded] = useState(true);
  const [tab, setTab] = useState<'CREATE' | 'JOIN'>('JOIN');
  const [joinCode, setJoinCode] = useState('');
  const [password, setPassword] = useState('');
  const [copied, setCopied] = useState(false);

  const handleCopyRoomCode = async () => {
    if (!roomState) return;
    try {
      await navigator.clipboard.writeText(roomState.roomCode);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1200);
    } catch {
      // Clipboard blocked
    }
  };

  const handleSubmitCreate = async (e: React.FormEvent) => {
    e.preventDefault();
    const ok = await onCreateRoom(password);
    if (ok) setPassword('');
  };

  const handleSubmitJoin = async (e: React.FormEvent) => {
    e.preventDefault();
    const ok = await onJoinRoom(joinCode, password);
    if (ok) {
      setJoinCode('');
      setPassword('');
    }
  };

  return (
    <section
      className={
        embedded
          ? 'border-t border-zinc-800/80 pt-2 font-mono'
          : 'rounded border border-zinc-800 bg-zinc-900/50 font-mono'
      }
    >
      {/* Collapsible Header */}
      <div className="flex items-center justify-between border-b border-zinc-800 px-3.5 py-2.5">
        <button
          type="button"
          onClick={() => setExpanded((prev) => !prev)}
          aria-expanded={expanded}
          className="flex items-center gap-2 text-[11px] font-semibold uppercase tracking-wider text-zinc-300 hover:text-zinc-100"
        >
          <span className="text-zinc-500">{expanded ? '▼' : '▶'}</span>
          <span>{t('sharedRoom.title')}</span>
        </button>

        {inSharedRoom && roomState ? (
          <span
            className={`rounded border px-2 py-0.5 text-[10px] font-semibold ${
              isHost
                ? 'border-amber-500/50 bg-amber-500/15 text-amber-300'
                : 'border-cyan-500/50 bg-cyan-500/15 text-cyan-300'
            }`}
          >
            {isHost ? 'HOST · 20 Hz' : 'GUEST · 20 Hz'}
          </span>
        ) : (
          <span className="rounded border border-zinc-800 bg-zinc-950 px-2 py-0.5 text-[10px] text-zinc-500">
            SOLO
          </span>
        )}
      </div>

      {expanded && (
        <div className="space-y-3 p-3.5 text-xs">
          {!canConnectSharedRoom ? (
            <div className="rounded border border-zinc-800 bg-zinc-950 px-2.5 py-2 text-[10px] leading-relaxed text-zinc-400">
              Sign in via Multi-Device Group Lobby as <strong>DISPLAY</strong>{' '}
              to connect multiple Display users into a Shared 3D Sandbox.
            </div>
          ) : inSharedRoom && roomState ? (
            <>
              {/* Active Shared Room Header & Copy Code */}
              <div className="flex items-center justify-between rounded border border-zinc-800 bg-zinc-950 px-2.5 py-2">
                <div>
                  <div className="text-[9px] text-zinc-500">
                    SHARED ROOM CODE ({roomState.participants.length}/
                    {roomState.maxParticipants})
                  </div>
                  <div className="mt-0.5 text-sm font-bold tracking-widest text-emerald-300">
                    {roomState.roomCode}
                  </div>
                </div>

                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => void handleCopyRoomCode()}
                    className="rounded border border-zinc-700 bg-zinc-900 px-2 py-1 text-[10px] text-zinc-200 hover:border-zinc-500"
                  >
                    {copied ? 'COPIED' : 'COPY'}
                  </button>
                  <button
                    type="button"
                    onClick={() => void onLeaveRoom()}
                    className="rounded border border-rose-500/40 bg-rose-500/10 px-2 py-1 text-[10px] font-semibold text-rose-300 hover:bg-rose-500/20"
                  >
                    LEAVE
                  </button>
                </div>
              </div>

              {/* Live Participant List */}
              <div className="space-y-1.5">
                <div className="flex items-center justify-between text-[10px] text-zinc-500">
                  <span>CONNECTED DISPLAYS</span>
                  <span className="text-emerald-400">● SYNC 20 Hz</span>
                </div>

                <div className="space-y-1">
                  {roomState.participants.map((p) => {
                    const isMe = p.accountId === myAccountId;
                    return (
                      <div
                        key={p.accountId}
                        className="flex items-center justify-between rounded border border-zinc-800/90 bg-zinc-950 px-2.5 py-1.5 text-[11px]"
                      >
                        <div className="flex min-w-0 items-center gap-2">
                          <span
                            style={{ backgroundColor: p.color }}
                            className="inline-block h-2.5 w-2.5 shrink-0 rounded-full"
                          />
                          <span className="truncate font-semibold text-zinc-200">
                            {p.username}
                            {isMe ? ' (You)' : ''}
                          </span>
                        </div>

                        {p.isHost && (
                          <span className="rounded border border-amber-500/40 bg-amber-500/15 px-1.5 py-0.5 text-[9px] font-semibold text-amber-300">
                            HOST
                          </span>
                        )}
                      </div>
                    );
                  })}
                </div>
              </div>
            </>
          ) : (
            <>
              {/* Solo State: Create or Join Shared 3D Room */}
              <div className="grid grid-cols-2 gap-1 rounded border border-zinc-800 bg-zinc-950 p-1 text-[10px]">
                <button
                  type="button"
                  onClick={() => {
                    setTab('JOIN');
                    onClearError();
                  }}
                  className={`rounded py-1 font-semibold transition-colors ${
                    tab === 'JOIN'
                      ? 'bg-cyan-500/20 text-cyan-300'
                      : 'text-zinc-400 hover:text-zinc-200'
                  }`}
                >
                  JOIN ROOM
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setTab('CREATE');
                    onClearError();
                  }}
                  className={`rounded py-1 font-semibold transition-colors ${
                    tab === 'CREATE'
                      ? 'bg-emerald-500/20 text-emerald-300'
                      : 'text-zinc-400 hover:text-zinc-200'
                  }`}
                >
                  CREATE ROOM
                </button>
              </div>

              {tab === 'JOIN' ? (
                <form onSubmit={(e) => void handleSubmitJoin(e)} className="space-y-2">
                  <div>
                    <label
                      htmlFor="shared-join-code"
                      className="mb-1 block text-[10px] text-zinc-500"
                    >
                      6-CHAR ROOM CODE
                    </label>
                    <input
                      id="shared-join-code"
                      type="text"
                      maxLength={6}
                      placeholder="ABC234"
                      value={joinCode}
                      onChange={(e) => {
                        setJoinCode(e.target.value.toUpperCase());
                        if (error) onClearError();
                      }}
                      className="h-8 w-full rounded border border-zinc-700 bg-zinc-950 px-2.5 text-xs uppercase tracking-widest text-zinc-100 focus:border-cyan-500 focus:outline-none"
                    />
                  </div>

                  <div>
                    <label
                      htmlFor="shared-join-pass"
                      className="mb-1 block text-[10px] text-zinc-500"
                    >
                      PASSWORD (OPTIONAL)
                    </label>
                    <input
                      id="shared-join-pass"
                      type="password"
                      placeholder="Leave blank if open"
                      value={password}
                      onChange={(e) => {
                        setPassword(e.target.value);
                        if (error) onClearError();
                      }}
                      className="h-8 w-full rounded border border-zinc-700 bg-zinc-950 px-2.5 text-xs text-zinc-100 focus:border-cyan-500 focus:outline-none"
                    />
                  </div>

                  <button
                    type="submit"
                    disabled={busy || joinCode.trim().length < 4}
                    className="w-full rounded border border-cyan-500/50 bg-cyan-500/15 py-1.5 text-[11px] font-semibold text-cyan-300 transition-colors hover:bg-cyan-500/25 disabled:opacity-45"
                  >
                    {busy ? 'JOINING...' : 'JOIN SHARED 3D ROOM'}
                  </button>
                </form>
              ) : (
                <form
                  onSubmit={(e) => void handleSubmitCreate(e)}
                  className="space-y-2"
                >
                  <div>
                    <label
                      htmlFor="shared-create-pass"
                      className="mb-1 block text-[10px] text-zinc-500"
                    >
                      ROOM PASSWORD (OPTIONAL)
                    </label>
                    <input
                      id="shared-create-pass"
                      type="password"
                      placeholder="Optional room password"
                      value={password}
                      onChange={(e) => {
                        setPassword(e.target.value);
                        if (error) onClearError();
                      }}
                      className="h-8 w-full rounded border border-zinc-700 bg-zinc-950 px-2.5 text-xs text-zinc-100 focus:border-emerald-500 focus:outline-none"
                    />
                  </div>

                  <button
                    type="submit"
                    disabled={busy}
                    className="w-full rounded border border-emerald-500/50 bg-emerald-500/15 py-1.5 text-[11px] font-semibold text-emerald-300 transition-colors hover:bg-emerald-500/25 disabled:opacity-45"
                  >
                    {busy ? 'CREATING...' : 'CREATE SHARED 3D ROOM'}
                  </button>
                </form>
              )}

              {error && (
                <div className="rounded border border-rose-500/40 bg-rose-950/30 px-2.5 py-1.5 text-[10px] text-rose-300">
                  {error}
                </div>
              )}
            </>
          )}
        </div>
      )}
    </section>
  );
}

import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { Socket } from 'socket.io-client';
import type { MappedHand3D } from '../scene/handMapping';
import type { SandboxObjectManager } from '../scene/sandboxObjects';
import type {
  SandboxObjectKind,
  SandboxSceneSnapshot,
} from '../types/sandbox';
import type {
  RemoteHandPacket,
  RemoteSerializedHand,
  RemoteStrokeEvent,
  SandboxAuthority,
  SharedFullSnapshotPacket,
  SharedGrabReleaseEvent,
  SharedObjectMoveEvent,
  SharedObjectsStatePacket,
  SharedParticipant,
  SharedRoomState,
  SharedSandboxActionEvent,
  SharedSandboxActionType,
} from '../types/sharedRoom';

const HAND_POSE_INTERVAL_MS = 45; // ~22 Hz outgoing fused hand stream
const HOST_OBJECTS_INTERVAL_MS = 50; // 20 Hz authoritative Host physics snapshots
const HOST_IDLE_KEEPALIVE_MS = 1000; // 1 Hz keepalive when all bodies are resting
const OBJECT_MOVE_INTERVAL_MS = 40; // ~25 Hz grabbed object transform updates
const STROKE_BATCH_FLUSH_MS = 50; // 50ms batched air-drawing points

export interface SharedSceneHandlers {
  getFullSnapshot: () => SandboxSceneSnapshot;
  onHydrateFullSnapshot: (snapshot: SharedFullSnapshotPacket) => void;
  onRemoteObjectMove: (event: SharedObjectMoveEvent) => void;
  onRemoteGrabRelease: (event: SharedGrabReleaseEvent) => void;
  onGrabLockChanged: (
    objectId: string,
    ownerAccountId: string | null,
    ownerColor: string | null
  ) => void;
  onSharedAction: (
    event: SharedSandboxActionEvent,
    authority: SandboxAuthority
  ) => void;
  onRemoteStrokeEvent: (event: RemoteStrokeEvent) => void;
  onAuthorityChanged?: (
    nextAuthority: SandboxAuthority,
    prevAuthority: SandboxAuthority
  ) => void;
}

export interface SharedRoomBridge {
  authorityRef: React.MutableRefObject<SandboxAuthority>;
  myAccountIdRef: React.MutableRefObject<string | null>;
  participantsRef: React.MutableRefObject<Map<string, SharedParticipant>>;
  remoteHandsRef: React.MutableRefObject<Map<string, RemoteHandPacket>>;
  hostObjectsStateRef: React.MutableRefObject<SharedObjectsStatePacket | null>;
  objectLocksRef: React.MutableRefObject<Map<string, string>>;
  registerSceneHandlers: (handlers: SharedSceneHandlers) => () => void;
  publishLocalHands: (hands: readonly MappedHand3D[], nowMs: number) => void;
  publishHostObjectsState: (
    sandbox: SandboxObjectManager,
    nowMs: number,
    force?: boolean
  ) => void;
  canGrabObject: (objectId: string) => boolean;
  claimObjectGrab: (objectId: string, onRejected: () => void) => void;
  publishGrabbedObjectMove: (
    objectId: string,
    position: [number, number, number],
    quaternion: [number, number, number, number],
    scale: number,
    nowMs: number
  ) => void;
  publishObjectGrabRelease: (
    objectId: string,
    position: [number, number, number],
    quaternion: [number, number, number, number],
    scale: number,
    velocity: [number, number, number]
  ) => void;
  requestSharedAction: (
    type: SharedSandboxActionType,
    payload?: { kind?: SandboxObjectKind }
  ) => boolean;
  notifyLocalStrokeStart: (
    strokeId: string,
    color: string,
    radius: number,
    firstPoint: [number, number, number]
  ) => void;
  queueLocalStrokePoint: (
    strokeId: string,
    point: [number, number, number]
  ) => void;
  notifyLocalStrokeEnd: (strokeId: string) => void;
  notifyLocalStrokeUndo: (strokeId?: string) => void;
  notifyLocalStrokesClear: () => void;
}

export interface UseSharedRoomResult {
  roomState: SharedRoomState | null;
  inSharedRoom: boolean;
  isHost: boolean;
  busy: boolean;
  error: string | null;
  clearError: () => void;
  createRoom: (password?: string) => Promise<boolean>;
  joinRoom: (roomCode: string, password?: string) => Promise<boolean>;
  leaveRoom: () => Promise<void>;
  sharedBridge: SharedRoomBridge;
}

function round3(v: number): number {
  return Math.round(v * 1000) / 1000;
}

export function useSharedRoom(
  socket: Socket | null,
  isDisplay: boolean,
  myAccountId: string | null
): UseSharedRoomResult {
  const [roomState, setRoomState] = useState<SharedRoomState | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const inSharedRoom = Boolean(roomState && isDisplay);
  const isHost = Boolean(
    inSharedRoom &&
      roomState &&
      myAccountId &&
      roomState.hostAccountId === myAccountId
  );
  const authority: SandboxAuthority = !inSharedRoom
    ? 'SOLO'
    : isHost
      ? 'HOST'
      : 'GUEST';

  // Live refs for zero-rerender 60fps Scene3D access
  const socketRef = useRef<Socket | null>(socket);
  const isDisplayRef = useRef(isDisplay);
  const myAccountIdRef = useRef<string | null>(myAccountId);
  const authorityRef = useRef<SandboxAuthority>(authority);
  const prevAuthorityRef = useRef<SandboxAuthority>(authority);

  const participantsRef = useRef<Map<string, SharedParticipant>>(new Map());
  const remoteHandsRef = useRef<Map<string, RemoteHandPacket>>(new Map());
  const hostObjectsStateRef = useRef<SharedObjectsStatePacket | null>(null);
  const objectLocksRef = useRef<Map<string, string>>(new Map());
  const sceneHandlersRef = useRef<SharedSceneHandlers | null>(null);

  // Throttling & batching refs
  const lastHandTxMsRef = useRef(-Infinity);
  const hadHandsLastTxRef = useRef(false);
  const lastHostObjectsTxMsRef = useRef(-Infinity);
  const lastHostSignatureRef = useRef<string>('');
  const lastObjectMoveTxByObjRef = useRef<Map<string, number>>(new Map());
  const pendingStrokePointsRef = useRef<
    Map<string, Array<[number, number, number]>>
  >(new Map());

  socketRef.current = socket;
  isDisplayRef.current = isDisplay;
  myAccountIdRef.current = myAccountId;
  authorityRef.current = authority;

  // Notify Scene3D imperatively when authority switches (e.g., GUEST -> HOST failover!)
  useEffect(() => {
    if (prevAuthorityRef.current !== authority) {
      const prev = prevAuthorityRef.current;
      prevAuthorityRef.current = authority;
      sceneHandlersRef.current?.onAuthorityChanged?.(authority, prev);
    }
  }, [authority]);

  const syncParticipantsAndLocks = useCallback(
    (nextState: SharedRoomState | null) => {
      participantsRef.current.clear();
      objectLocksRef.current.clear();

      if (!nextState) {
        remoteHandsRef.current.clear();
        hostObjectsStateRef.current = null;
        pendingStrokePointsRef.current.clear();
        lastObjectMoveTxByObjRef.current.clear();
        return;
      }

      const activeAccountIds = new Set<string>();
      for (const p of nextState.participants) {
        participantsRef.current.set(p.accountId, p);
        activeAccountIds.add(p.accountId);
      }

      // Prune remote hands for departed participants
      Array.from(remoteHandsRef.current.keys()).forEach((accId) => {
        if (!activeAccountIds.has(accId)) {
          remoteHandsRef.current.delete(accId);
        }
      });

      Object.entries(nextState.objectLocks ?? {}).forEach(
        ([objId, ownerId]) => {
          objectLocksRef.current.set(objId, ownerId);
        }
      );
    },
    []
  );

  const flushQueuedStrokePoints = useCallback((onlyStrokeId?: string) => {
    const sock = socketRef.current;
    const queueMap = pendingStrokePointsRef.current;
    if (!sock || !sock.connected || authorityRef.current === 'SOLO') {
      queueMap.clear();
      return;
    }

    if (onlyStrokeId) {
      const pts = queueMap.get(onlyStrokeId);
      if (pts && pts.length > 0) {
        sock.emit('shared:stroke-event', {
          type: 'POINTS',
          strokeId: onlyStrokeId,
          points: pts,
        });
      }
      queueMap.delete(onlyStrokeId);
      return;
    }

    queueMap.forEach((pts, strokeId) => {
      if (pts.length > 0) {
        sock.emit('shared:stroke-event', {
          type: 'POINTS',
          strokeId,
          points: pts,
        });
      }
    });
    queueMap.clear();
  }, []);

  // Periodic 50ms flush for batched outgoing air-drawing points
  useEffect(() => {
    if (!inSharedRoom) return;
    const timer = window.setInterval(() => {
      flushQueuedStrokePoints();
    }, STROKE_BATCH_FLUSH_MS);
    return () => window.clearInterval(timer);
  }, [flushQueuedStrokePoints, inSharedRoom]);

  // If user drops out of DISPLAY role or socket disconnects, reset local room state cleanly
  useEffect(() => {
    if (!isDisplay || !socket) {
      setRoomState(null);
      syncParticipantsAndLocks(null);
    }
  }, [isDisplay, socket, syncParticipantsAndLocks]);

  // Subscribe to Socket.IO `shared:*` events strictly when acting as DISPLAY
  useEffect(() => {
    if (!socket || !isDisplay) return;

    const handleRoomState = (nextState: SharedRoomState) => {
      syncParticipantsAndLocks(nextState);
      setRoomState(nextState);
    };

    const handleRequestSnapshot = (payload: { targetSocketId: string }) => {
      if (
        authorityRef.current !== 'HOST' ||
        !payload?.targetSocketId ||
        !sceneHandlersRef.current
      ) {
        return;
      }
      const snap = sceneHandlersRef.current.getFullSnapshot();
      socket.emit('shared:full-snapshot', {
        targetSocketId: payload.targetSocketId,
        objects: snap.objects,
        strokes: snap.strokes,
        gravityEnabled: snap.gravityEnabled,
      });
    };

    const handleFullSnapshot = (packet: SharedFullSnapshotPacket) => {
      if (packet.objectLocks) {
        objectLocksRef.current.clear();
        Object.entries(packet.objectLocks).forEach(([objId, ownerId]) => {
          objectLocksRef.current.set(objId, ownerId);
        });
      }
      hostObjectsStateRef.current = {
        objects: packet.objects,
        gravityEnabled: packet.gravityEnabled,
        receivedAtMs: performance.now(),
      };
      sceneHandlersRef.current?.onHydrateFullSnapshot(packet);
    };

    const handleHandPose = (packet: RemoteHandPacket) => {
      if (!packet?.accountId || packet.accountId === myAccountIdRef.current) {
        return;
      }
      remoteHandsRef.current.set(packet.accountId, {
        accountId: packet.accountId,
        hands: packet.hands ?? [],
        receivedAtMs: performance.now(),
      });
    };

    const handleObjectsState = (packet: SharedObjectsStatePacket) => {
      if (authorityRef.current !== 'GUEST') return;
      hostObjectsStateRef.current = {
        objects: packet.objects,
        gravityEnabled: packet.gravityEnabled,
        receivedAtMs: performance.now(),
      };
    };

    const handleGrabLock = (payload: {
      objectId: string;
      ownerAccountId: string | null;
    }) => {
      if (!payload?.objectId) return;
      if (payload.ownerAccountId) {
        objectLocksRef.current.set(payload.objectId, payload.ownerAccountId);
      } else {
        objectLocksRef.current.delete(payload.objectId);
      }
      const ownerColor = payload.ownerAccountId
        ? participantsRef.current.get(payload.ownerAccountId)?.color ?? null
        : null;
      sceneHandlersRef.current?.onGrabLockChanged(
        payload.objectId,
        payload.ownerAccountId,
        ownerColor
      );
    };

    const handleObjectMove = (event: SharedObjectMoveEvent) => {
      if (!event?.objectId || event.ownerAccountId === myAccountIdRef.current) {
        return;
      }
      sceneHandlersRef.current?.onRemoteObjectMove(event);
    };

    const handleGrabRelease = (event: SharedGrabReleaseEvent) => {
      if (!event?.objectId || event.ownerAccountId === myAccountIdRef.current) {
        return;
      }
      objectLocksRef.current.delete(event.objectId);
      sceneHandlersRef.current?.onRemoteGrabRelease(event);
    };

    const handleSharedAction = (event: SharedSandboxActionEvent) => {
      sceneHandlersRef.current?.onSharedAction(event, authorityRef.current);
    };

    const handleStrokeEvent = (event: RemoteStrokeEvent) => {
      if (event.senderAccountId === myAccountIdRef.current) return;
      sceneHandlersRef.current?.onRemoteStrokeEvent(event);
    };

    const handleDisconnect = () => {
      setRoomState(null);
      syncParticipantsAndLocks(null);
    };

    socket.on('shared:room-state', handleRoomState);
    socket.on('shared:request-snapshot', handleRequestSnapshot);
    socket.on('shared:full-snapshot', handleFullSnapshot);
    socket.on('shared:hand-pose', handleHandPose);
    socket.on('shared:objects-state', handleObjectsState);
    socket.on('shared:grab-lock', handleGrabLock);
    socket.on('shared:object-move', handleObjectMove);
    socket.on('shared:grab-release', handleGrabRelease);
    socket.on('shared:action', handleSharedAction);
    socket.on('shared:stroke-event', handleStrokeEvent);
    socket.on('disconnect', handleDisconnect);

    return () => {
      socket.off('shared:room-state', handleRoomState);
      socket.off('shared:request-snapshot', handleRequestSnapshot);
      socket.off('shared:full-snapshot', handleFullSnapshot);
      socket.off('shared:hand-pose', handleHandPose);
      socket.off('shared:objects-state', handleObjectsState);
      socket.off('shared:grab-lock', handleGrabLock);
      socket.off('shared:object-move', handleObjectMove);
      socket.off('shared:grab-release', handleGrabRelease);
      socket.off('shared:action', handleSharedAction);
      socket.off('shared:stroke-event', handleStrokeEvent);
      socket.off('disconnect', handleDisconnect);
    };
  }, [isDisplay, socket, syncParticipantsAndLocks]);

  const createRoom = useCallback(
    (password?: string): Promise<boolean> => {
      return new Promise((resolve) => {
        const sock = socketRef.current;
        if (!sock || !sock.connected || !isDisplayRef.current) {
          setError('Connect to a group as DISPLAY first.');
          resolve(false);
          return;
        }

        setBusy(true);
        setError(null);
        sock.emit(
          'shared:create',
          { password: password?.trim() || '' },
          (res: {
            ok: boolean;
            roomState?: SharedRoomState;
            error?: string;
          }) => {
            setBusy(false);
            if (res?.ok && res.roomState) {
              syncParticipantsAndLocks(res.roomState);
              setRoomState(res.roomState);
              resolve(true);
            } else {
              setError(res?.error || 'Failed to create shared room.');
              resolve(false);
            }
          }
        );
      });
    },
    [syncParticipantsAndLocks]
  );

  const joinRoom = useCallback(
    (roomCode: string, password?: string): Promise<boolean> => {
      return new Promise((resolve) => {
        const sock = socketRef.current;
        if (!sock || !sock.connected || !isDisplayRef.current) {
          setError('Connect to a group as DISPLAY first.');
          resolve(false);
          return;
        }

        const cleanCode = roomCode.trim().toUpperCase();
        if (!cleanCode) {
          setError('Enter a 6-character room code.');
          resolve(false);
          return;
        }

        setBusy(true);
        setError(null);
        sock.emit(
          'shared:join',
          { roomCode: cleanCode, password: password?.trim() || '' },
          (res: {
            ok: boolean;
            roomState?: SharedRoomState;
            error?: string;
          }) => {
            setBusy(false);
            if (res?.ok && res.roomState) {
              syncParticipantsAndLocks(res.roomState);
              setRoomState(res.roomState);
              resolve(true);
            } else {
              setError(res?.error || 'Failed to join shared room.');
              resolve(false);
            }
          }
        );
      });
    },
    [syncParticipantsAndLocks]
  );

  const leaveRoom = useCallback((): Promise<void> => {
    return new Promise((resolve) => {
      flushQueuedStrokePoints();
      const sock = socketRef.current;
      setRoomState(null);
      syncParticipantsAndLocks(null);
      setError(null);

      if (!sock || !sock.connected) {
        resolve();
        return;
      }

      sock.emit('shared:leave', () => {
        resolve();
      });
    });
  }, [flushQueuedStrokePoints, syncParticipantsAndLocks]);

  const sharedBridge = useMemo<SharedRoomBridge>(
    () => ({
      authorityRef,
      myAccountIdRef,
      participantsRef,
      remoteHandsRef,
      hostObjectsStateRef,
      objectLocksRef,

      registerSceneHandlers(handlers: SharedSceneHandlers): () => void {
        sceneHandlersRef.current = handlers;
        return () => {
          if (sceneHandlersRef.current === handlers) {
            sceneHandlersRef.current = null;
          }
        };
      },

      publishLocalHands(hands: readonly MappedHand3D[], nowMs: number): void {
        const sock = socketRef.current;
        if (!sock || !sock.connected || authorityRef.current === 'SOLO') {
          return;
        }

        if (hands.length === 0) {
          if (hadHandsLastTxRef.current) {
            hadHandsLastTxRef.current = false;
            lastHandTxMsRef.current = nowMs;
            sock.volatile.emit('shared:hand-pose', { hands: [] });
          }
          return;
        }

        if (nowMs - lastHandTxMsRef.current < HAND_POSE_INTERVAL_MS) {
          return;
        }

        lastHandTxMsRef.current = nowMs;
        hadHandsLastTxRef.current = true;

        const serialized: RemoteSerializedHand[] = [];
        for (let h = 0; h < Math.min(2, hands.length); h++) {
          const hand = hands[h];
          if (hand.joints.length < 21) continue;
          const flatPoints = new Array<number>(63);
          for (let j = 0; j < 21; j++) {
            const pt = hand.joints[j];
            const base = j * 3;
            flatPoints[base] = round3(pt.x);
            flatPoints[base + 1] = round3(pt.y);
            flatPoints[base + 2] = round3(pt.z);
          }
          serialized.push({
            handedness: hand.handedness,
            flatPoints,
          });
        }

        sock.volatile.emit('shared:hand-pose', { hands: serialized });
      },

      publishHostObjectsState(
        sandbox: SandboxObjectManager,
        nowMs: number,
        force = false
      ): void {
        const sock = socketRef.current;
        if (
          !sock ||
          !sock.connected ||
          authorityRef.current !== 'HOST'
        ) {
          return;
        }

        const elapsed = nowMs - lastHostObjectsTxMsRef.current;
        if (!force && elapsed < HOST_OBJECTS_INTERVAL_MS) {
          return;
        }

        // Skip redundant frames when all dynamic bodies are motionless (except 1 Hz keepalive)
        if (!force && elapsed < HOST_IDLE_KEEPALIVE_MS) {
          let anyActiveMotion = false;
          for (const obj of sandbox.getObjects()) {
            const v = obj.body.velocity;
            const w = obj.body.angularVelocity;
            if (
              obj.grabbedBy.size > 0 ||
              objectLocksRef.current.has(obj.id) ||
              v.lengthSquared() > 1e-4 ||
              w.lengthSquared() > 1e-4
            ) {
              anyActiveMotion = true;
              break;
            }
          }

          const quickSig = `${sandbox.isGravityEnabled() ? 1 : 0}:${sandbox.getObjects().length}`;
          if (!anyActiveMotion && quickSig === lastHostSignatureRef.current) {
            return;
          }
          lastHostSignatureRef.current = quickSig;
        }

        lastHostObjectsTxMsRef.current = nowMs;
        sock.volatile.emit('shared:objects-state', {
          objects: sandbox.getSnapshots(),
          gravityEnabled: sandbox.isGravityEnabled(),
        });
      },

      canGrabObject(objectId: string): boolean {
        if (authorityRef.current === 'SOLO') return true;
        const owner = objectLocksRef.current.get(objectId);
        return !owner || owner === myAccountIdRef.current;
      },

      claimObjectGrab(objectId: string, onRejected: () => void): void {
        const sock = socketRef.current;
        const myId = myAccountIdRef.current;
        if (!sock || !sock.connected || authorityRef.current === 'SOLO' || !myId) {
          return;
        }

        // Optimistically lock locally while server confirms atomic lock
        objectLocksRef.current.set(objectId, myId);
        sock.emit(
          'shared:grab-claim',
          { objectId },
          (res: { granted: boolean; ownerAccountId: string | null }) => {
            if (!res?.granted) {
              if (res?.ownerAccountId) {
                objectLocksRef.current.set(objectId, res.ownerAccountId);
              } else {
                objectLocksRef.current.delete(objectId);
              }
              onRejected();
            }
          }
        );
      },

      publishGrabbedObjectMove(
        objectId: string,
        position: [number, number, number],
        quaternion: [number, number, number, number],
        scale: number,
        nowMs: number
      ): void {
        const sock = socketRef.current;
        if (!sock || !sock.connected || authorityRef.current === 'SOLO') {
          return;
        }
        if (objectLocksRef.current.get(objectId) !== myAccountIdRef.current) {
          return;
        }

        const lastMs = lastObjectMoveTxByObjRef.current.get(objectId) ?? -Infinity;
        if (nowMs - lastMs < OBJECT_MOVE_INTERVAL_MS) {
          return;
        }
        lastObjectMoveTxByObjRef.current.set(objectId, nowMs);

        sock.volatile.emit('shared:object-move', {
          objectId,
          position,
          quaternion,
          scale,
        });
      },

      publishObjectGrabRelease(
        objectId: string,
        position: [number, number, number],
        quaternion: [number, number, number, number],
        scale: number,
        velocity: [number, number, number]
      ): void {
        const sock = socketRef.current;
        lastObjectMoveTxByObjRef.current.delete(objectId);
        if (objectLocksRef.current.get(objectId) === myAccountIdRef.current) {
          objectLocksRef.current.delete(objectId);
        }
        if (!sock || !sock.connected || authorityRef.current === 'SOLO') {
          return;
        }

        sock.emit('shared:grab-release', {
          objectId,
          position,
          quaternion,
          scale,
          velocity,
        });
      },

      requestSharedAction(
        type: SharedSandboxActionType,
        payload?: { kind?: SandboxObjectKind }
      ): boolean {
        const sock = socketRef.current;
        if (!sock || !sock.connected || authorityRef.current === 'SOLO') {
          return false;
        }
        sock.emit('shared:action', { type, payload });
        return true;
      },

      notifyLocalStrokeStart(
        strokeId: string,
        color: string,
        radius: number,
        firstPoint: [number, number, number]
      ): void {
        const sock = socketRef.current;
        if (!sock || !sock.connected || authorityRef.current === 'SOLO') {
          return;
        }
        pendingStrokePointsRef.current.set(strokeId, []);
        sock.emit('shared:stroke-event', {
          type: 'START',
          strokeId,
          color,
          radius,
          points: [firstPoint],
        });
      },

      queueLocalStrokePoint(
        strokeId: string,
        point: [number, number, number]
      ): void {
        if (authorityRef.current === 'SOLO') return;
        let bucket = pendingStrokePointsRef.current.get(strokeId);
        if (!bucket) {
          bucket = [];
          pendingStrokePointsRef.current.set(strokeId, bucket);
        }
        bucket.push(point);
      },

      notifyLocalStrokeEnd(strokeId: string): void {
        const sock = socketRef.current;
        if (!sock || !sock.connected || authorityRef.current === 'SOLO') {
          pendingStrokePointsRef.current.delete(strokeId);
          return;
        }
        flushQueuedStrokePoints(strokeId);
        sock.emit('shared:stroke-event', {
          type: 'END',
          strokeId,
        });
      },

      notifyLocalStrokeUndo(strokeId?: string): void {
        const sock = socketRef.current;
        if (!sock || !sock.connected || authorityRef.current === 'SOLO') {
          return;
        }
        flushQueuedStrokePoints();
        sock.emit('shared:stroke-event', {
          type: 'UNDO',
          strokeId,
        });
      },

      notifyLocalStrokesClear(): void {
        const sock = socketRef.current;
        pendingStrokePointsRef.current.clear();
        if (!sock || !sock.connected || authorityRef.current === 'SOLO') {
          return;
        }
        sock.emit('shared:stroke-event', {
          type: 'CLEAR',
        });
      },
    }),
    [flushQueuedStrokePoints]
  );

  return {
    roomState,
    inSharedRoom,
    isHost,
    busy,
    error,
    clearError: () => setError(null),
    createRoom,
    joinRoom,
    leaveRoom,
    sharedBridge,
  };
}

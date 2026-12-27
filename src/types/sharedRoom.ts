import type {
  AirStrokeSnapshot,
  SandboxObjectKind,
  SandboxObjectSnapshot,
} from './sandbox';
import type { Handedness } from './tracking';

export type SandboxAuthority = 'SOLO' | 'HOST' | 'GUEST';

export interface SharedParticipant {
  accountId: string;
  username: string;
  color: string;
  isHost: boolean;
}

export interface SharedRoomState {
  roomCode: string;
  hasPassword: boolean;
  hostAccountId: string;
  maxParticipants: number;
  participants: SharedParticipant[];
  objectLocks: Record<string, string>; // objectId -> ownerAccountId
}

export interface RemoteSerializedHand {
  handedness: Handedness;
  /** Flattened 21 * 3 = 63 World-Space coordinates [x0, y0, z0, ...] */
  flatPoints: number[];
}

export interface RemoteHandPacket {
  accountId: string;
  hands: RemoteSerializedHand[];
  receivedAtMs?: number;
}

export type SharedStrokeEventType =
  | 'START'
  | 'POINTS'
  | 'END'
  | 'UNDO'
  | 'CLEAR';

export interface RemoteStrokeEvent {
  senderAccountId?: string;
  type: SharedStrokeEventType;
  strokeId?: string;
  color?: string;
  radius?: number;
  points?: Array<[number, number, number]>;
}

export type SharedSandboxActionType =
  | 'SPAWN_OBJECT'
  | 'TOGGLE_GRAVITY'
  | 'RESET_SCENE';

export interface SharedSandboxActionEvent {
  senderAccountId?: string;
  type: SharedSandboxActionType;
  payload?: {
    kind?: SandboxObjectKind;
  } | null;
}

export interface SharedObjectsStatePacket {
  objects: SandboxObjectSnapshot[];
  gravityEnabled: boolean;
  receivedAtMs?: number;
}

export interface SharedFullSnapshotPacket {
  objects: SandboxObjectSnapshot[];
  strokes: AirStrokeSnapshot[];
  gravityEnabled: boolean;
  objectLocks?: Record<string, string>;
}

export interface SharedObjectMoveEvent {
  objectId: string;
  ownerAccountId: string;
  position: [number, number, number];
  quaternion: [number, number, number, number];
  scale: number;
}

export interface SharedGrabReleaseEvent {
  objectId: string;
  ownerAccountId: string;
  position: [number, number, number];
  quaternion: [number, number, number, number];
  scale: number;
  velocity: [number, number, number];
}

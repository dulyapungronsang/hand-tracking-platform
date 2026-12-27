import * as THREE from 'three';
import type {
  RemoteHandPacket,
  SharedParticipant,
} from '../types/sharedRoom';
import type { Handedness } from '../types/tracking';
import { HAND_CONNECTIONS } from '../vision/drawOverlay';

const REMOTE_HAND_TIMEOUT_MS = 1500;
const FINGERTIP_INDICES = new Set([4, 8, 12, 16, 20]);
const UP_AXIS = new THREE.Vector3(0, 1, 0);

interface RemoteSingleHandRig {
  group: THREE.Group;
  joints: THREE.Mesh[];
  bones: THREE.Mesh[];
  targetPoints: THREE.Vector3[];
  currentPoints: THREE.Vector3[];
  active: boolean;
  wasVisible: boolean;
}

interface RemoteParticipantRig {
  accountId: string;
  username: string;
  color: string;
  root: THREE.Group;
  hands: Record<Handedness, RemoteSingleHandRig>;
  jointMat: THREE.MeshStandardMaterial;
  tipMat: THREE.MeshStandardMaterial;
  boneMat: THREE.MeshStandardMaterial;
  badgeSprite: THREE.Sprite | null;
  badgeMat: THREE.SpriteMaterial | null;
  badgeTex: THREE.CanvasTexture | null;
  lastAppliedPacketAt: number;
}

function createUsernameBadgeTexture(
  username: string,
  accentColor: string
): THREE.CanvasTexture | null {
  if (typeof document === 'undefined') return null;
  const canvas = document.createElement('canvas');
  canvas.width = 256;
  canvas.height = 64;
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;

  ctx.clearRect(0, 0, canvas.width, canvas.height);

  // Rounded dark pill background
  ctx.fillStyle = 'rgba(9, 9, 11, 0.86)';
  ctx.strokeStyle = accentColor;
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.roundRect(6, 10, canvas.width - 12, canvas.height - 20, 14);
  ctx.fill();
  ctx.stroke();

  // Accent dot
  ctx.fillStyle = accentColor;
  ctx.beginPath();
  ctx.arc(28, canvas.height * 0.5, 7, 0, Math.PI * 2);
  ctx.fill();

  // Username text
  const label =
    username.length > 14 ? `${username.slice(0, 13)}…` : username;
  ctx.fillStyle = '#f4f4f5';
  ctx.font = 'bold 21px monospace';
  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';
  ctx.fillText(label, 46, canvas.height * 0.52);

  const tex = new THREE.CanvasTexture(canvas);
  tex.needsUpdate = true;
  return tex;
}

/**
 * Renders smooth 60 FPS interpolated 3D hands + floating username badges
 * for all remote Display participants in a Shared 3D Room.
 */
export class RemoteHandsManager {
  private readonly rootGroup: THREE.Group;
  private readonly unitSphereGeo: THREE.SphereGeometry;
  private readonly unitCylinderGeo: THREE.CylinderGeometry;
  private readonly rigs = new Map<string, RemoteParticipantRig>();

  private readonly tmpDir = new THREE.Vector3();
  private readonly tmpMid = new THREE.Vector3();

  constructor(scene: THREE.Scene) {
    this.rootGroup = new THREE.Group();
    scene.add(this.rootGroup);

    this.unitSphereGeo = new THREE.SphereGeometry(1, 12, 10);
    this.unitCylinderGeo = new THREE.CylinderGeometry(1, 1, 1, 8);
  }

  update(
    remotePackets: Map<string, RemoteHandPacket>,
    participants: Map<string, SharedParticipant>,
    myAccountId: string | null,
    nowMs: number,
    dtSec: number
  ): void {
    // 1. Dispose rigs for participants who left the Shared Room
    Array.from(this.rigs.keys()).forEach((accId) => {
      if (!participants.has(accId) || accId === myAccountId) {
        const rig = this.rigs.get(accId);
        if (rig) {
          this.disposeParticipantRig(rig);
          this.rigs.delete(accId);
        }
      }
    });

    // Smooth 60 FPS interpolation factor tuned for ~20-22 Hz network packets
    const lerpAlpha = 1 - Math.exp(-18 * Math.max(0.001, dtSec));

    // 2. Ingest latest packets and advance 60 FPS joint/bone interpolation
    remotePackets.forEach((packet, accId) => {
      if (accId === myAccountId) return;
      const participant = participants.get(accId);
      if (!participant) return;

      const ageMs = nowMs - (packet.receivedAtMs ?? nowMs);
      if (ageMs > REMOTE_HAND_TIMEOUT_MS) {
        const staleRig = this.rigs.get(accId);
        if (staleRig) {
          staleRig.root.visible = false;
          staleRig.hands.Left.wasVisible = false;
          staleRig.hands.Right.wasVisible = false;
        }
        return;
      }

      let rig = this.rigs.get(accId);
      if (!rig) {
        rig = this.createParticipantRig(participant);
        this.rigs.set(accId, rig);
      } else if (rig.color !== participant.color) {
        this.recolorParticipantRig(rig, participant);
      }

      // Unpack flat 63-float arrays only when a new packet arrived
      const pktStamp = packet.receivedAtMs ?? 0;
      if (pktStamp !== rig.lastAppliedPacketAt) {
        rig.lastAppliedPacketAt = pktStamp;
        rig.hands.Left.active = false;
        rig.hands.Right.active = false;

        for (const h of packet.hands) {
          if (h.flatPoints.length < 63) continue;
          const handRig = rig.hands[h.handedness];
          handRig.active = true;

          for (let j = 0; j < 21; j++) {
            const base = j * 3;
            const tx = h.flatPoints[base];
            const ty = h.flatPoints[base + 1];
            const tz = h.flatPoints[base + 2];
            handRig.targetPoints[j].set(tx, ty, tz);

            // Snap on initial appearance so remote hands never fly in from (0,0,0)
            if (!handRig.wasVisible) {
              handRig.currentPoints[j].set(tx, ty, tz);
            }
          }
        }
      }

      let anyVisible = false;
      let badgeAnchorWrist: THREE.Vector3 | null = null;

      for (const side of ['Left', 'Right'] as const) {
        const handRig = rig.hands[side];
        if (!handRig.active) {
          handRig.group.visible = false;
          handRig.wasVisible = false;
          continue;
        }

        handRig.group.visible = true;
        handRig.wasVisible = true;
        anyVisible = true;

        for (let j = 0; j < 21; j++) {
          handRig.currentPoints[j].lerp(handRig.targetPoints[j], lerpAlpha);
          handRig.joints[j].position.copy(handRig.currentPoints[j]);
        }

        for (let b = 0; b < HAND_CONNECTIONS.length; b++) {
          const [aIdx, bIdx] = HAND_CONNECTIONS[b];
          const pA = handRig.currentPoints[aIdx];
          const pB = handRig.currentPoints[bIdx];
          const boneMesh = handRig.bones[b];

          this.tmpDir.subVectors(pB, pA);
          const len = this.tmpDir.length();
          if (len < 1e-4) {
            boneMesh.visible = false;
            continue;
          }

          boneMesh.visible = true;
          this.tmpMid.addVectors(pA, pB).multiplyScalar(0.5);
          boneMesh.position.copy(this.tmpMid);
          boneMesh.scale.set(0.0055, len, 0.0055);
          this.tmpDir.divideScalar(len);
          boneMesh.quaternion.setFromUnitVectors(UP_AXIS, this.tmpDir);
        }

        if (!badgeAnchorWrist || side === 'Right') {
          badgeAnchorWrist = handRig.currentPoints[0];
        }
      }

      rig.root.visible = anyVisible;
      if (rig.badgeSprite && badgeAnchorWrist && anyVisible) {
        rig.badgeSprite.visible = true;
        rig.badgeSprite.position.set(
          badgeAnchorWrist.x,
          badgeAnchorWrist.y + 0.11,
          badgeAnchorWrist.z
        );
      } else if (rig.badgeSprite) {
        rig.badgeSprite.visible = false;
      }
    });
  }

  private createParticipantRig(
    participant: SharedParticipant
  ): RemoteParticipantRig {
    const root = new THREE.Group();
    this.rootGroup.add(root);

    const jointMat = new THREE.MeshStandardMaterial({
      color: participant.color,
      emissive: participant.color,
      emissiveIntensity: 0.35,
      roughness: 0.35,
      transparent: true,
      opacity: 0.78,
    });

    const tipMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      emissive: participant.color,
      emissiveIntensity: 0.75,
      roughness: 0.25,
      transparent: true,
      opacity: 0.88,
    });

    const boneMat = new THREE.MeshStandardMaterial({
      color: participant.color,
      emissive: participant.color,
      emissiveIntensity: 0.2,
      roughness: 0.45,
      transparent: true,
      opacity: 0.6,
    });

    const createHandSide = (): RemoteSingleHandRig => {
      const group = new THREE.Group();
      group.visible = false;
      root.add(group);

      const joints: THREE.Mesh[] = [];
      for (let j = 0; j < 21; j++) {
        const isTip = FINGERTIP_INDICES.has(j);
        const radius = j === 0 ? 0.011 : isTip ? 0.0085 : 0.0072;
        const m = new THREE.Mesh(
          this.unitSphereGeo,
          isTip ? tipMat : jointMat
        );
        m.scale.setScalar(radius);
        group.add(m);
        joints.push(m);
      }

      const bones: THREE.Mesh[] = [];
      for (let b = 0; b < HAND_CONNECTIONS.length; b++) {
        const m = new THREE.Mesh(this.unitCylinderGeo, boneMat);
        group.add(m);
        bones.push(m);
      }

      return {
        group,
        joints,
        bones,
        targetPoints: Array.from({ length: 21 }, () => new THREE.Vector3()),
        currentPoints: Array.from({ length: 21 }, () => new THREE.Vector3()),
        active: false,
        wasVisible: false,
      };
    };

    const badgeTex = createUsernameBadgeTexture(
      participant.username,
      participant.color
    );
    let badgeMat: THREE.SpriteMaterial | null = null;
    let badgeSprite: THREE.Sprite | null = null;

    if (badgeTex) {
      badgeMat = new THREE.SpriteMaterial({
        map: badgeTex,
        transparent: true,
        depthTest: false,
      });
      badgeSprite = new THREE.Sprite(badgeMat);
      badgeSprite.scale.set(0.22, 0.055, 1);
      badgeSprite.visible = false;
      root.add(badgeSprite);
    }

    return {
      accountId: participant.accountId,
      username: participant.username,
      color: participant.color,
      root,
      hands: {
        Left: createHandSide(),
        Right: createHandSide(),
      },
      jointMat,
      tipMat,
      boneMat,
      badgeSprite,
      badgeMat,
      badgeTex,
      lastAppliedPacketAt: -1,
    };
  }

  private recolorParticipantRig(
    rig: RemoteParticipantRig,
    participant: SharedParticipant
  ): void {
    rig.color = participant.color;
    rig.jointMat.color.set(participant.color);
    rig.jointMat.emissive.set(participant.color);
    rig.tipMat.emissive.set(participant.color);
    rig.boneMat.color.set(participant.color);
    rig.boneMat.emissive.set(participant.color);
  }

  private disposeParticipantRig(rig: RemoteParticipantRig): void {
    rig.root.removeFromParent();
    rig.jointMat.dispose();
    rig.tipMat.dispose();
    rig.boneMat.dispose();
    rig.badgeMat?.dispose();
    rig.badgeTex?.dispose();
  }

  dispose(): void {
    this.rigs.forEach((rig) => this.disposeParticipantRig(rig));
    this.rigs.clear();
    this.unitSphereGeo.dispose();
    this.unitCylinderGeo.dispose();
    this.rootGroup.removeFromParent();
  }
}

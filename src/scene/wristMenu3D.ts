import * as THREE from 'three';
import type { RobotViewMode } from '../types/robot';
import type { FusedHandFrame } from '../vision/multiCameraFusion';

export type WristMenuTileId =
  | 'MODE'
  | 'RESET'
  | 'TPOSE'
  | 'RECORD'
  | 'TOGGLE_ZX'
  | 'SAFE_STOP';

export interface WristMenuStateInput {
  enabled: boolean;
  anchorHand: 'Left' | 'Right';
  viewMode: RobotViewMode;
  isAnchorHandGrabbing: boolean;
  recordingActive: boolean;
  zeroGActive: boolean;
  xrayActive: boolean;
  hardwareConnected: boolean;
  hardwareArmed: boolean;
}

export interface WristMenuTileMeta {
  id: WristMenuTileId;
  label: string;
  sublabel: string;
  accent: string;
  active: boolean;
  danger: boolean;
}

const TILE_W = 0.044;
const TILE_H = 0.030;
const TILE_GAP = 0.005;
const OPEN_DOT_THRESHOLD = 0.65;
const OPEN_HOLD_SEC = 0.35;
const CLOSE_GRACE_SEC = 0.4;
const DWELL_TRIGGER_SEC = 0.18;
const COOLDOWN_SEC = 0.9;
const INTERACT_RADIUS_M = 0.08;
const POKE_Z_TOLERANCE_M = 0.024;
const FLASH_SEC = 0.35;

interface TileSlot {
  id: WristMenuTileId;
  group: THREE.Group;
  canvas: HTMLCanvasElement;
  ctx: CanvasRenderingContext2D;
  texture: THREE.CanvasTexture;
  barMesh: THREE.Mesh;
  barMat: THREE.MeshBasicMaterial;
  localX: number;
  localY: number;
  lastKey: string;
}

/**
 * Phase 24: Zero-GC Diegetic 3D Spatial Wrist Menu (2x3 tile grid).
 * Pre-allocates all geometries, materials, and offscreen CanvasTextures once.
 * Redraws tile canvases strictly on dirty state changes.
 */
export class WristMenu3D {
  public readonly root = new THREE.Group();
  public isInteracting = false;
  public isVisible = false;

  private readonly tiles: TileSlot[] = [];
  private readonly disposables: Array<{ dispose: () => void }> = [];

  private palmHoldSec = 0;
  private awaySec = 0;
  private opacity = 0;
  private hoveredIndex = -1;
  private dwellSec = 0;
  private cooldownSec = 0;
  private flashIndex = -1;
  private flashSec = 0;
  private anchorValid = false;

  // Reusable zero-GC scratch math pool
  private readonly wristPos = new THREE.Vector3();
  private readonly idxMcpPos = new THREE.Vector3();
  private readonly pinkyMcpPos = new THREE.Vector3();
  private readonly pokePos = new THREE.Vector3();
  private readonly edgeA = new THREE.Vector3();
  private readonly edgeB = new THREE.Vector3();
  private readonly palmNormal = new THREE.Vector3();
  private readonly toCam = new THREE.Vector3();
  private readonly targetPos = new THREE.Vector3();
  private readonly targetQuat = new THREE.Quaternion();
  private readonly lookMat = new THREE.Matrix4();
  private readonly upVec = new THREE.Vector3(0, 1, 0);
  private readonly localPoke = new THREE.Vector3();
  private readonly panelMatInv = new THREE.Matrix4();
  private readonly tileBgMat: THREE.MeshBasicMaterial[] = [];

  constructor(scene: THREE.Scene) {
    this.root.visible = false;
    scene.add(this.root);

    const tileGeo = new THREE.PlaneGeometry(TILE_W, TILE_H);
    const barGeo = new THREE.PlaneGeometry(TILE_W - 0.004, 0.003);
    const bgGeo = new THREE.PlaneGeometry(TILE_W * 3 + TILE_GAP * 4, TILE_H * 2 + TILE_GAP * 3);
    const bgMat = new THREE.MeshBasicMaterial({
      color: 0x090a0c,
      transparent: true,
      opacity: 0.85,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    const bgMesh = new THREE.Mesh(bgGeo, bgMat);
    bgMesh.position.set(0, 0, -0.001);
    this.root.add(bgMesh);
    this.disposables.push(tileGeo, barGeo, bgGeo, bgMat);

    const order: WristMenuTileId[] = [
      'MODE',
      'RESET',
      'TPOSE',
      'RECORD',
      'TOGGLE_ZX',
      'SAFE_STOP',
    ];

    for (let i = 0; i < 6; i++) {
      const col = i % 3;
      const row = Math.floor(i / 3);
      const localX = (col - 1) * (TILE_W + TILE_GAP);
      const localY = (0.5 - row) * (TILE_H + TILE_GAP);

      const canvas = document.createElement('canvas');
      canvas.width = 176;
      canvas.height = 120;
      const ctx = canvas.getContext('2d')!;
      const texture = new THREE.CanvasTexture(canvas);
      texture.minFilter = THREE.LinearFilter;
      texture.magFilter = THREE.LinearFilter;

      const mat = new THREE.MeshBasicMaterial({
        map: texture,
        transparent: true,
        opacity: 1,
        side: THREE.DoubleSide,
        depthWrite: false,
      });
      this.tileBgMat.push(mat);

      const tileGroup = new THREE.Group();
      tileGroup.position.set(localX, localY, 0);

      const plane = new THREE.Mesh(tileGeo, mat);
      tileGroup.add(plane);

      const barMat = new THREE.MeshBasicMaterial({
        color: 0x22d3ee,
        transparent: true,
        opacity: 0.95,
        side: THREE.DoubleSide,
      });
      const barMesh = new THREE.Mesh(barGeo, barMat);
      barMesh.position.set(0, -TILE_H * 0.5 + 0.003, 0.001);
      barMesh.scale.x = 0;
      barMesh.visible = false;
      tileGroup.add(barMesh);

      this.root.add(tileGroup);
      this.disposables.push(texture, mat, barMat);

      this.tiles.push({
        id: order[i],
        group: tileGroup,
        canvas,
        ctx,
        texture,
        barMesh,
        barMat,
        localX,
        localY,
        lastKey: '',
      });
    }
  }

  public update(
    dtSec: number,
    camera: THREE.Camera,
    frame: FusedHandFrame | null,
    linkWorldMatrices: Record<string, THREE.Matrix4> | null,
    input: WristMenuStateInput,
    onAction: (id: WristMenuTileId) => void
  ): void {
    const dt = Math.min(0.05, Math.max(0.001, dtSec));
    if (this.cooldownSec > 0) this.cooldownSec = Math.max(0, this.cooldownSec - dt);
    if (this.flashSec > 0) {
      this.flashSec = Math.max(0, this.flashSec - dt);
      if (this.flashSec === 0) this.flashIndex = -1;
    }

    if (!input.enabled) {
      this.root.visible = false;
      this.isVisible = false;
      this.isInteracting = false;
      return;
    }

    const useRobotAnchor = input.viewMode === 'ROBOT_TWIN' && linkWorldMatrices !== null;
    const anchorSide = input.anchorHand;
    const pokeSide = anchorSide === 'Left' ? 'Right' : 'Left';
    let hasAnchor = false;
    let hasPoke = false;

    if (useRobotAnchor) {
      const aPrefix = anchorSide === 'Left' ? 'l' : 'r';
      const pPrefix = pokeSide === 'Left' ? 'l' : 'r';
      const wMat = linkWorldMatrices[`${aPrefix}_wrist_link`];
      const tipMat = linkWorldMatrices[`${pPrefix}_index_mid`];
      if (wMat) {
        this.wristPos.set(wMat.elements[12], wMat.elements[13], wMat.elements[14]);
        // Derive palm normal from robot wrist local Z axis
        this.palmNormal.set(wMat.elements[8], wMat.elements[9], wMat.elements[10]).normalize();
        if (anchorSide === 'Right') this.palmNormal.negate();
        hasAnchor = true;
      }
      if (tipMat) {
        this.pokePos.set(tipMat.elements[12], tipMat.elements[13], tipMat.elements[14]);
        hasPoke = true;
      }
    } else if (frame?.hands?.length) {
      const aHand = frame.hands.find((h) => h.handedness === anchorSide);
      const pHand = frame.hands.find((h) => h.handedness === pokeSide);
      if (aHand && aHand.landmarks3D.length >= 18) {
        const lm = aHand.landmarks3D;
        this.wristPos.set(lm[0].x, lm[0].y, lm[0].z);
        this.idxMcpPos.set(lm[5].x, lm[5].y, lm[5].z);
        this.pinkyMcpPos.set(lm[17].x, lm[17].y, lm[17].z);
        this.edgeA.subVectors(this.idxMcpPos, this.wristPos);
        this.edgeB.subVectors(this.pinkyMcpPos, this.wristPos);
        this.palmNormal.crossVectors(this.edgeA, this.edgeB).normalize();
        // Flip by handedness so normal always points out of the INNER palm
        if (anchorSide === 'Left') this.palmNormal.negate();
        hasAnchor = true;
      }
      if (pHand && pHand.landmarks3D.length >= 9) {
        const tip = pHand.landmarks3D[8];
        this.pokePos.set(tip.x, tip.y, tip.z);
        hasPoke = true;
      }
    }

    // Intentional activation with hysteresis
    let wantsOpen = false;
    if (hasAnchor && !input.isAnchorHandGrabbing) {
      this.toCam.subVectors(camera.position, this.wristPos).normalize();
      if (this.palmNormal.dot(this.toCam) > OPEN_DOT_THRESHOLD) {
        wantsOpen = true;
      }
    }

    if (wantsOpen) {
      this.awaySec = 0;
      this.palmHoldSec += dt;
    } else {
      this.palmHoldSec = 0;
      this.awaySec += dt;
    }

    if (this.palmHoldSec >= OPEN_HOLD_SEC) {
      this.opacity = Math.min(1, this.opacity + dt * 5.0);
    } else if (this.awaySec >= CLOSE_GRACE_SEC) {
      this.opacity = Math.max(0, this.opacity - dt * 3.5);
    }

    this.isVisible = this.opacity > 0.04;
    this.root.visible = this.isVisible;
    if (!this.isVisible) {
      this.isInteracting = false;
      this.hoveredIndex = -1;
      this.dwellSec = 0;
      this.anchorValid = false;
      return;
    }

    if (hasAnchor) {
      this.targetPos
        .copy(this.wristPos)
        .addScaledVector(this.palmNormal, 0.075);
      this.lookMat.lookAt(camera.position, this.targetPos, this.upVec);
      this.targetQuat.setFromRotationMatrix(this.lookMat);

      if (!this.anchorValid) {
        this.root.position.copy(this.targetPos);
        this.root.quaternion.copy(this.targetQuat);
        this.anchorValid = true;
      } else {
        const damp = 1 - Math.exp(-dt * 12);
        this.root.position.lerp(this.targetPos, damp);
        this.root.quaternion.slerp(this.targetQuat, damp);
      }
    }

    // Dwell poke detection in menu local space
    this.root.updateMatrixWorld();
    this.isInteracting = false;
    let newHover = -1;

    if (hasPoke) {
      const distToPanel = this.pokePos.distanceTo(this.root.position);
      if (distToPanel < INTERACT_RADIUS_M + 0.03) {
        this.isInteracting = true;
      }
      this.panelMatInv.copy(this.root.matrixWorld).invert();
      this.localPoke.copy(this.pokePos).applyMatrix4(this.panelMatInv);

      if (Math.abs(this.localPoke.z) < POKE_Z_TOLERANCE_M) {
        for (let i = 0; i < this.tiles.length; i++) {
          const t = this.tiles[i];
          if (
            Math.abs(this.localPoke.x - t.localX) <= TILE_W * 0.5 &&
            Math.abs(this.localPoke.y - t.localY) <= TILE_H * 0.5
          ) {
            newHover = i;
            break;
          }
        }
      }
    }

    if (newHover !== this.hoveredIndex) {
      this.hoveredIndex = newHover;
      this.dwellSec = 0;
    } else if (newHover >= 0 && this.cooldownSec <= 0) {
      this.dwellSec += dt;
      if (this.dwellSec >= DWELL_TRIGGER_SEC) {
        const tile = this.tiles[newHover];
        this.dwellSec = 0;
        this.cooldownSec = COOLDOWN_SEC;
        this.flashIndex = newHover;
        this.flashSec = FLASH_SEC;
        onAction(tile.id);
      }
    }

    // Redraw dirty tiles only + update dwell progress bars
    const metas = this.buildTileMetas(input);
    for (let i = 0; i < this.tiles.length; i++) {
      const slot = this.tiles[i];
      const meta = metas[i];
      const isHover = i === this.hoveredIndex;
      const isFlash = i === this.flashIndex;
      const dirtyKey = `${meta.label}|${meta.sublabel}|${meta.active ? 1 : 0}|${isHover ? 1 : 0}|${isFlash ? 1 : 0}|${meta.danger ? 1 : 0}`;
      if (dirtyKey !== slot.lastKey) {
        slot.lastKey = dirtyKey;
        this.drawTile(slot, meta, isHover, isFlash);
      }
      this.tileBgMat[i].opacity = this.opacity;

      if (isHover && this.cooldownSec <= 0 && this.dwellSec > 0) {
        const pct = Math.min(1, this.dwellSec / DWELL_TRIGGER_SEC);
        slot.barMesh.visible = true;
        slot.barMesh.scale.x = Math.max(0.01, pct);
        slot.barMesh.position.x = -((1 - pct) * (TILE_W - 0.004)) * 0.5;
      } else {
        slot.barMesh.visible = false;
      }
    }
  }

  private buildTileMetas(input: WristMenuStateInput): WristMenuTileMeta[] {
    const isSandbox = input.viewMode === 'SANDBOX';
    return [
      {
        id: 'MODE',
        label: 'MODE',
        sublabel:
          input.viewMode === 'ROBOT_TWIN'
            ? 'ROBOT'
            : input.viewMode === 'SIDE_BY_SIDE'
              ? 'SPLIT'
              : 'SANDBOX',
        accent: '#22D3EE',
        active: false,
        danger: false,
      },
      {
        id: 'RESET',
        label: 'RESET',
        sublabel: isSandbox ? 'SCENE' : 'TABLE',
        accent: '#F59E0B',
        active: false,
        danger: false,
      },
      {
        id: 'TPOSE',
        label: 'T-POSE',
        sublabel: 'CALIB 5S',
        accent: '#22D3EE',
        active: false,
        danger: false,
      },
      {
        id: 'RECORD',
        label: input.recordingActive ? '● REC' : 'RECORD',
        sublabel: input.recordingActive ? 'ACTIVE' : 'BENCH',
        accent: '#EF4444',
        active: input.recordingActive,
        danger: input.recordingActive,
      },
      {
        id: 'TOGGLE_ZX',
        label: isSandbox ? 'ZERO-G' : 'X-RAY',
        sublabel: isSandbox
          ? input.zeroGActive
            ? 'ON'
            : 'OFF'
          : input.xrayActive
            ? 'ON'
            : 'OFF',
        accent: '#22D3EE',
        active: isSandbox ? input.zeroGActive : input.xrayActive,
        danger: false,
      },
      {
        id: 'SAFE_STOP',
        label: input.hardwareArmed || input.hardwareConnected ? 'E-STOP' : 'UNDO',
        sublabel: input.hardwareArmed
          ? 'ARMED!'
          : input.hardwareConnected
            ? 'DISARM'
            : 'STROKE',
        accent: '#EF4444',
        active: input.hardwareArmed,
        danger: input.hardwareArmed || input.hardwareConnected,
      },
    ];
  }

  private drawTile(
    slot: TileSlot,
    meta: WristMenuTileMeta,
    isHover: boolean,
    isFlash: boolean
  ): void {
    const { ctx, canvas } = slot;
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    ctx.fillStyle = isFlash ? '#064e3b' : isHover ? '#1b2230' : '#0F1115';
    ctx.fillRect(0, 0, w, h);

    ctx.lineWidth = isHover || isFlash ? 5 : 3;
    ctx.strokeStyle = isFlash
      ? '#10B981'
      : isHover
        ? '#22D3EE'
        : meta.danger
          ? '#EF4444'
          : meta.active
            ? '#22D3EE'
            : '#2F3644';
    ctx.strokeRect(2, 2, w - 4, h - 4);

    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.font = 'bold 26px ui-monospace, Menlo, Consolas, monospace';
    ctx.fillStyle = isFlash
      ? '#6ee7b7'
      : meta.danger
        ? '#f87171'
        : meta.active || isHover
          ? '#22D3EE'
          : '#E6EAF0';
    ctx.fillText(meta.label, w / 2, h * 0.42);

    ctx.font = '600 18px ui-monospace, Menlo, Consolas, monospace';
    ctx.fillStyle = '#98A2B3';
    ctx.fillText(meta.sublabel, w / 2, h * 0.72);

    slot.texture.needsUpdate = true;
  }

  public dispose(): void {
    for (const d of this.disposables) d.dispose();
    this.disposables.length = 0;
    this.root.removeFromParent();
  }
}

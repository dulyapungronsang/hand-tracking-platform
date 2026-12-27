import * as CANNON from 'cannon-es';
import * as THREE from 'three';
import type {
  SandboxObjectKind,
  SandboxObjectSnapshot,
} from '../types/sandbox';
import type { SandboxAuthority } from '../types/sharedRoom';
import type { MappedHand3D } from './handMapping';
import type { CubeHighlightState, PhysicsWorld } from './physicsWorld';

export const MAX_SANDBOX_OBJECTS = 16;
export const MIN_OBJECT_SCALE = 0.5;
export const MAX_OBJECT_SCALE = 2.5;
export const COLLIDER_REBUILD_SCALE_DELTA = 0.08;

const CUBE_BASE_SIZE = 0.16;
const SPHERE_BASE_RADIUS = 0.088;
const BLOCK_BASE_DIMS: readonly [number, number, number] = [0.30, 0.10, 0.12];

const NORMAL_LINEAR_DAMPING = 0.08;
const NORMAL_ANGULAR_DAMPING = 0.14;
const ZERO_G_LINEAR_DAMPING = 0.38;
const ZERO_G_ANGULAR_DAMPING = 0.44;

const DESK_CONTROLS_COOLDOWN_MS = 800;
const SPAWN_BUTTON_POS = new THREE.Vector3(-0.36, 0, -0.36);
const ZEROG_SWITCH_POS = new THREE.Vector3(0.36, 0, -0.36);
const BUTTON_REST_Y = 0.056;
const BUTTON_TRIGGER_Y = 0.043;
const BUTTON_MIN_Y = 0.033;
const CONTROL_HIT_RADIUS = 0.088;

const OBJECT_PALETTES: Record<
  SandboxObjectKind,
  ReadonlyArray<{ fill: number; edge: string }>
> = {
  CUBE: [
    { fill: 0x1e293b, edge: '#38bdf8' },
    { fill: 0x1e1b4b, edge: '#818cf8' },
    { fill: 0x172554, edge: '#60a5fa' },
  ],
  SPHERE: [
    { fill: 0x064e3b, edge: '#34d399' },
    { fill: 0x134e4a, edge: '#2dd4bf' },
    { fill: 0x14532d, edge: '#4ade80' },
  ],
  BLOCK: [
    { fill: 0x451a03, edge: '#fbbf24' },
    { fill: 0x3b0764, edge: '#c084fc' },
    { fill: 0x4c0519, edge: '#fb7185' },
  ],
};

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

function buildCannonShape(
  kind: SandboxObjectKind,
  scale: number
): CANNON.Shape {
  switch (kind) {
    case 'CUBE': {
      const h = CUBE_BASE_SIZE * 0.5 * scale;
      return new CANNON.Box(new CANNON.Vec3(h, h, h));
    }
    case 'SPHERE': {
      return new CANNON.Sphere(SPHERE_BASE_RADIUS * scale);
    }
    case 'BLOCK': {
      return new CANNON.Box(
        new CANNON.Vec3(
          BLOCK_BASE_DIMS[0] * 0.5 * scale,
          BLOCK_BASE_DIMS[1] * 0.5 * scale,
          BLOCK_BASE_DIMS[2] * 0.5 * scale
        )
      );
    }
  }
}

function getBaseMass(kind: SandboxObjectKind): number {
  switch (kind) {
    case 'CUBE':
      return 0.35;
    case 'SPHERE':
      return 0.32;
    case 'BLOCK':
      return 0.46;
  }
}

export function getObjectBaseRadius(kind: SandboxObjectKind): number {
  switch (kind) {
    case 'CUBE':
      return CUBE_BASE_SIZE * 0.55;
    case 'SPHERE':
      return SPHERE_BASE_RADIUS;
    case 'BLOCK':
      return BLOCK_BASE_DIMS[0] * 0.5;
  }
}

export function getObjectMinFloorHalfHeight(kind: SandboxObjectKind): number {
  switch (kind) {
    case 'CUBE':
      return CUBE_BASE_SIZE * 0.5;
    case 'SPHERE':
      return SPHERE_BASE_RADIUS;
    case 'BLOCK':
      return BLOCK_BASE_DIMS[1] * 0.5;
  }
}

function createDeskLabelTexture(
  title: string,
  accentColor: string
): THREE.CanvasTexture | null {
  if (typeof document === 'undefined') return null;
  const canvas = document.createElement('canvas');
  canvas.width = 256;
  canvas.height = 64;
  const ctx = canvas.getContext('2d');
  if (!ctx) return null;

  ctx.fillStyle = '#09090b';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.strokeStyle = accentColor;
  ctx.lineWidth = 3;
  ctx.strokeRect(3, 3, canvas.width - 6, canvas.height - 6);

  ctx.fillStyle = '#e4e4e7';
  ctx.font = 'bold 22px monospace';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(title, canvas.width * 0.5, canvas.height * 0.52);

  const tex = new THREE.CanvasTexture(canvas);
  tex.needsUpdate = true;
  return tex;
}

export interface SandboxObjectRecord {
  id: string;
  kind: SandboxObjectKind;
  color: string;
  baseFillHex: number;
  baseEdgeHex: number;
  baseMass: number;
  scale: number;
  colliderScale: number;
  grabbedBy: Set<'Left' | 'Right'>;
  remoteLockedBy: string | null;
  remoteLockColor: string | null;
  remoteOwnedActive: boolean;
  guestTargetPos: THREE.Vector3 | null;
  guestTargetQuat: THREE.Quaternion | null;
  guestTargetScale: number | null;
  highlight: CubeHighlightState;
  body: CANNON.Body;
  group: THREE.Group;
  meshMat: THREE.MeshStandardMaterial;
  edgeMat: THREE.LineBasicMaterial;
  dropRingMesh: THREE.Mesh;
  dropRingMat: THREE.MeshBasicMaterial;
  disposables: Array<{ dispose: () => void }>;
}

export interface DeskControlCallbacks {
  onGravityToggled?: (enabled: boolean) => void;
  onObjectSpawned?: (obj: SandboxObjectRecord) => void;
}

export class SandboxObjectManager {
  private readonly physics: PhysicsWorld;
  private readonly objectsGroup: THREE.Group;
  private readonly controlsGroup: THREE.Group;
  private readonly objects: SandboxObjectRecord[] = [];
  private readonly objectsById = new Map<string, SandboxObjectRecord>();
  private nextSeq = 1;
  private paletteCounter = 0;

  // Shared unit/base geometries reused across spawned objects
  private readonly cubeGeo: THREE.BoxGeometry;
  private readonly cubeEdgesGeo: THREE.EdgesGeometry;
  private readonly cubeFaceMarkerGeo: THREE.PlaneGeometry;
  private readonly sphereGeo: THREE.SphereGeometry;
  private readonly sphereRingGeo: THREE.EdgesGeometry;
  private readonly blockGeo: THREE.BoxGeometry;
  private readonly blockEdgesGeo: THREE.EdgesGeometry;
  private readonly dropRingGeo: THREE.RingGeometry;
  private readonly sharedDisposables: Array<{ dispose: () => void }> = [];

  // Physical 3D Desk Controls (Spawn Block Push-Button + Zero-G Toggle Switch)
  private readonly buttonPlungerMesh: THREE.Mesh;
  private readonly buttonCapMat: THREE.MeshStandardMaterial;
  private buttonCurrentY = BUTTON_REST_Y;
  private buttonArmed = true;
  private lastButtonTriggerMs = -Infinity;

  private readonly switchLeverPivot: THREE.Group;
  private readonly switchLedMat: THREE.MeshStandardMaterial;
  private switchCurrentAngle = -0.45;
  private switchFingerInside = false;
  private lastSwitchTriggerMs = -Infinity;

  private callbacks: DeskControlCallbacks;
  private authority: SandboxAuthority = 'SOLO';

  constructor(physics: PhysicsWorld, callbacks: DeskControlCallbacks = {}) {
    this.physics = physics;
    this.callbacks = callbacks;

    this.objectsGroup = new THREE.Group();
    this.controlsGroup = new THREE.Group();
    this.physics.rootGroup.add(this.objectsGroup);
    this.physics.rootGroup.add(this.controlsGroup);

    this.cubeGeo = new THREE.BoxGeometry(
      CUBE_BASE_SIZE,
      CUBE_BASE_SIZE,
      CUBE_BASE_SIZE
    );
    this.cubeEdgesGeo = new THREE.EdgesGeometry(this.cubeGeo);
    this.cubeFaceMarkerGeo = new THREE.PlaneGeometry(
      CUBE_BASE_SIZE * 0.46,
      CUBE_BASE_SIZE * 0.46
    );

    this.sphereGeo = new THREE.SphereGeometry(SPHERE_BASE_RADIUS, 24, 18);
    const torusBand = new THREE.CylinderGeometry(
      SPHERE_BASE_RADIUS * 1.01,
      SPHERE_BASE_RADIUS * 1.01,
      0.012,
      20,
      1,
      true
    );
    this.sphereRingGeo = new THREE.EdgesGeometry(torusBand);
    torusBand.dispose();

    this.blockGeo = new THREE.BoxGeometry(
      BLOCK_BASE_DIMS[0],
      BLOCK_BASE_DIMS[1],
      BLOCK_BASE_DIMS[2]
    );
    this.blockEdgesGeo = new THREE.EdgesGeometry(this.blockGeo);
    this.dropRingGeo = new THREE.RingGeometry(0.055, 0.08, 24);

    this.sharedDisposables.push(
      this.cubeGeo,
      this.cubeEdgesGeo,
      this.cubeFaceMarkerGeo,
      this.sphereGeo,
      this.sphereRingGeo,
      this.blockGeo,
      this.blockEdgesGeo,
      this.dropRingGeo
    );

    // Build Physical 3D Desk Controls anchored near back edge (z = -0.36, y = 0)
    const { plungerMesh, capMat } = this.buildSpawnPushButton();
    this.buttonPlungerMesh = plungerMesh;
    this.buttonCapMat = capMat;

    const { leverPivot, ledMat } = this.buildZeroGToggleSwitch();
    this.switchLeverPivot = leverPivot;
    this.switchLedMat = ledMat;

    this.resetScene();
  }

  setCallbacks(callbacks: DeskControlCallbacks): void {
    this.callbacks = callbacks;
  }

  private buildSpawnPushButton(): {
    plungerMesh: THREE.Mesh;
    capMat: THREE.MeshStandardMaterial;
  } {
    const unit = new THREE.Group();
    unit.position.copy(SPAWN_BUTTON_POS);
    this.controlsGroup.add(unit);

    const baseGeo = new THREE.BoxGeometry(0.16, 0.028, 0.13);
    const baseMat = new THREE.MeshStandardMaterial({
      color: 0x18181b,
      roughness: 0.6,
      metalness: 0.35,
    });
    const baseMesh = new THREE.Mesh(baseGeo, baseMat);
    baseMesh.position.y = 0.014;
    baseMesh.receiveShadow = true;
    baseMesh.castShadow = true;
    unit.add(baseMesh);

    const bezelEdges = new THREE.EdgesGeometry(baseGeo);
    const bezelMat = new THREE.LineBasicMaterial({ color: 0x3f3f46 });
    const bezelLines = new THREE.LineSegments(bezelEdges, bezelMat);
    bezelLines.position.y = 0.014;
    unit.add(bezelLines);

    const plungerGeo = new THREE.CylinderGeometry(0.044, 0.048, 0.036, 24);
    const capMat = new THREE.MeshStandardMaterial({
      color: 0x059669,
      emissive: 0x10b981,
      emissiveIntensity: 0.45,
      roughness: 0.3,
      metalness: 0.2,
    });
    const plungerMesh = new THREE.Mesh(plungerGeo, capMat);
    plungerMesh.position.y = BUTTON_REST_Y;
    plungerMesh.castShadow = true;
    unit.add(plungerMesh);

    const labelTex = createDeskLabelTexture('PUSH: +BLOCK', '#34d399');
    if (labelTex) {
      const labelGeo = new THREE.PlaneGeometry(0.15, 0.038);
      const labelMat = new THREE.MeshBasicMaterial({
        map: labelTex,
        side: THREE.DoubleSide,
      });
      const labelMesh = new THREE.Mesh(labelGeo, labelMat);
      labelMesh.position.set(0, 0.016, 0.088);
      labelMesh.rotation.x = -Math.PI * 0.42;
      unit.add(labelMesh);
      this.sharedDisposables.push(labelTex, labelGeo, labelMat);
    }

    this.sharedDisposables.push(
      baseGeo,
      baseMat,
      bezelEdges,
      bezelMat,
      plungerGeo,
      capMat
    );

    return { plungerMesh, capMat };
  }

  private buildZeroGToggleSwitch(): {
    leverPivot: THREE.Group;
    ledMat: THREE.MeshStandardMaterial;
  } {
    const unit = new THREE.Group();
    unit.position.copy(ZEROG_SWITCH_POS);
    this.controlsGroup.add(unit);

    const baseGeo = new THREE.BoxGeometry(0.16, 0.028, 0.13);
    const baseMat = new THREE.MeshStandardMaterial({
      color: 0x18181b,
      roughness: 0.6,
      metalness: 0.35,
    });
    const baseMesh = new THREE.Mesh(baseGeo, baseMat);
    baseMesh.position.y = 0.014;
    baseMesh.receiveShadow = true;
    baseMesh.castShadow = true;
    unit.add(baseMesh);

    const bezelEdges = new THREE.EdgesGeometry(baseGeo);
    const bezelMat = new THREE.LineBasicMaterial({ color: 0x3f3f46 });
    const bezelLines = new THREE.LineSegments(bezelEdges, bezelMat);
    bezelLines.position.y = 0.014;
    unit.add(bezelLines);

    // Emissive status LED strip
    const ledGeo = new THREE.BoxGeometry(0.11, 0.008, 0.016);
    const ledMat = new THREE.MeshStandardMaterial({
      color: 0x52525b,
      emissive: 0x38bdf8,
      emissiveIntensity: 0.15,
      roughness: 0.25,
    });
    const ledMesh = new THREE.Mesh(ledGeo, ledMat);
    ledMesh.position.set(0, 0.03, -0.042);
    unit.add(ledMesh);

    // Tilting toggle lever
    const leverPivot = new THREE.Group();
    leverPivot.position.set(0, 0.028, 0.005);
    leverPivot.rotation.z = -0.45;
    unit.add(leverPivot);

    const stalkGeo = new THREE.CylinderGeometry(0.009, 0.011, 0.052, 14);
    const stalkMat = new THREE.MeshStandardMaterial({
      color: 0xd4d4d8,
      roughness: 0.25,
      metalness: 0.75,
    });
    const stalkMesh = new THREE.Mesh(stalkGeo, stalkMat);
    stalkMesh.position.y = 0.026;
    stalkMesh.castShadow = true;
    leverPivot.add(stalkMesh);

    const knobGeo = new THREE.SphereGeometry(0.017, 16, 12);
    const knobMat = new THREE.MeshStandardMaterial({
      color: 0xa78bfa,
      emissive: 0x7c3aed,
      emissiveIntensity: 0.35,
      roughness: 0.3,
    });
    const knobMesh = new THREE.Mesh(knobGeo, knobMat);
    knobMesh.position.y = 0.054;
    leverPivot.add(knobMesh);

    const labelTex = createDeskLabelTexture('FLIP: ZERO-G', '#a78bfa');
    if (labelTex) {
      const labelGeo = new THREE.PlaneGeometry(0.15, 0.038);
      const labelMat = new THREE.MeshBasicMaterial({
        map: labelTex,
        side: THREE.DoubleSide,
      });
      const labelMesh = new THREE.Mesh(labelGeo, labelMat);
      labelMesh.position.set(0, 0.016, 0.088);
      labelMesh.rotation.x = -Math.PI * 0.42;
      unit.add(labelMesh);
      this.sharedDisposables.push(labelTex, labelGeo, labelMat);
    }

    this.sharedDisposables.push(
      baseGeo,
      baseMat,
      bezelEdges,
      bezelMat,
      ledGeo,
      ledMat,
      stalkGeo,
      stalkMat,
      knobGeo,
      knobMat
    );

    return { leverPivot, ledMat };
  }

  getObjects(): readonly SandboxObjectRecord[] {
    return this.objects;
  }

  getObjectById(id: string): SandboxObjectRecord | undefined {
    return this.objectsById.get(id);
  }

  getAuthority(): SandboxAuthority {
    return this.authority;
  }

  setAuthority(next: SandboxAuthority): void {
    if (this.authority === next) return;
    this.authority = next;

    const gravityOn = this.physics.isGravityEnabled();
    for (const obj of this.objects) {
      if (next === 'GUEST') {
        // Unowned bodies become KINEMATIC in GUEST mode so local gravity never fights Host snapshots
        if (obj.grabbedBy.size === 0) {
          obj.body.type = CANNON.Body.KINEMATIC;
          obj.body.mass = 0;
          obj.body.velocity.setZero();
          obj.body.angularVelocity.setZero();
          obj.body.updateMassProperties();
        }
      } else {
        // Returning to HOST or SOLO (including Host failover!): restore DYNAMIC on unheld bodies
        obj.guestTargetPos = null;
        obj.guestTargetQuat = null;
        obj.guestTargetScale = null;
        if (obj.grabbedBy.size === 0 && !obj.remoteOwnedActive) {
          obj.body.type = CANNON.Body.DYNAMIC;
          obj.body.mass = obj.baseMass * obj.scale;
          obj.body.linearDamping = gravityOn
            ? NORMAL_LINEAR_DAMPING
            : ZERO_G_LINEAR_DAMPING;
          obj.body.angularDamping = gravityOn
            ? NORMAL_ANGULAR_DAMPING
            : ZERO_G_ANGULAR_DAMPING;
          obj.body.updateMassProperties();
          obj.body.wakeUp();
        }
      }
    }
  }

  isGravityEnabled(): boolean {
    return this.physics.isGravityEnabled();
  }

  setGravityEnabled(enabled: boolean): void {
    this.physics.setGravityEnabled(enabled);

    const linDamp = enabled ? NORMAL_LINEAR_DAMPING : ZERO_G_LINEAR_DAMPING;
    const angDamp = enabled ? NORMAL_ANGULAR_DAMPING : ZERO_G_ANGULAR_DAMPING;

    for (const obj of this.objects) {
      obj.body.linearDamping = linDamp;
      obj.body.angularDamping = angDamp;
      if (obj.body.type === CANNON.Body.DYNAMIC) {
        if (!enabled && obj.body.position.y < 0.2) {
          // Gentle zero-G lift off the floor so floating physics is immediately tactile
          obj.body.velocity.y = Math.max(obj.body.velocity.y, 0.22);
          obj.body.angularVelocity.set(
            (Math.random() - 0.5) * 0.6,
            (Math.random() - 0.5) * 0.6,
            (Math.random() - 0.5) * 0.6
          );
        }
        obj.body.wakeUp();
      }
    }

    this.syncZeroGSwitchVisuals();
  }

  private syncZeroGSwitchVisuals(): void {
    const zeroG = !this.physics.isGravityEnabled();
    if (zeroG) {
      this.switchLedMat.color.setHex(0xa78bfa);
      this.switchLedMat.emissive.setHex(0xa78bfa);
      this.switchLedMat.emissiveIntensity = 1.1;
    } else {
      this.switchLedMat.color.setHex(0x52525b);
      this.switchLedMat.emissive.setHex(0x38bdf8);
      this.switchLedMat.emissiveIntensity = 0.18;
    }
  }

  spawnObject(
    kind: SandboxObjectKind,
    position?: THREE.Vector3,
    initialScale = 1.0,
    explicitId?: string,
    explicitColor?: string
  ): SandboxObjectRecord {
    // Enforce max 16 dynamic objects by evicting oldest ungrabbed object
    if (this.objects.length >= MAX_SANDBOX_OBJECTS) {
      const evictIdx = this.objects.findIndex((o) => o.grabbedBy.size === 0);
      const targetIdx = evictIdx !== -1 ? evictIdx : 0;
      const [removed] = this.objects.splice(targetIdx, 1);
      if (removed) {
        this.disposeObjectRecord(removed);
      }
    }

    const id = explicitId ?? `obj_${kind.toLowerCase()}_${this.nextSeq++}`;
    const paletteList = OBJECT_PALETTES[kind];
    const swatch = paletteList[this.paletteCounter++ % paletteList.length];
    const edgeColorStr = explicitColor ?? swatch.edge;
    const clampedScale = clamp(initialScale, MIN_OBJECT_SCALE, MAX_OBJECT_SCALE);
    const baseMass = getBaseMass(kind);

    const jitterX = (Math.random() - 0.5) * 0.14;
    const jitterZ = (Math.random() - 0.5) * 0.12;
    const spawnPos =
      position ?? new THREE.Vector3(jitterX, 0.44, 0.04 + jitterZ);

    const gravityOn = this.physics.isGravityEnabled();
    const startKinematic = this.authority === 'GUEST';
    const body = new CANNON.Body({
      mass: startKinematic ? 0 : baseMass * clampedScale,
      type: startKinematic ? CANNON.Body.KINEMATIC : CANNON.Body.DYNAMIC,
      position: new CANNON.Vec3(spawnPos.x, spawnPos.y, spawnPos.z),
      shape: buildCannonShape(kind, clampedScale),
      material: this.physics.objectPhysMat,
      linearDamping: gravityOn ? NORMAL_LINEAR_DAMPING : ZERO_G_LINEAR_DAMPING,
      angularDamping: gravityOn
        ? NORMAL_ANGULAR_DAMPING
        : ZERO_G_ANGULAR_DAMPING,
    });
    this.physics.world.addBody(body);

    const group = new THREE.Group();
    group.scale.setScalar(clampedScale);
    this.objectsGroup.add(group);

    const baseEdgeHex = new THREE.Color(edgeColorStr).getHex();
    const meshMat = new THREE.MeshStandardMaterial({
      color: swatch.fill,
      roughness: 0.34,
      metalness: 0.24,
      emissive: 0x090d16,
      emissiveIntensity: 0.45,
    });
    const edgeMat = new THREE.LineBasicMaterial({
      color: baseEdgeHex,
    });

    const recordDisposables: Array<{ dispose: () => void }> = [
      meshMat,
      edgeMat,
    ];

    if (kind === 'CUBE') {
      const mesh = new THREE.Mesh(this.cubeGeo, meshMat);
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      group.add(mesh);

      const edges = new THREE.LineSegments(this.cubeEdgesGeo, edgeMat);
      group.add(edges);

      const topMat = new THREE.MeshStandardMaterial({
        color: 0x34d399,
        roughness: 0.4,
        polygonOffset: true,
        polygonOffsetFactor: -1,
      });
      const topMarker = new THREE.Mesh(this.cubeFaceMarkerGeo, topMat);
      topMarker.rotation.x = -Math.PI * 0.5;
      topMarker.position.y = CUBE_BASE_SIZE * 0.5 + 0.0005;
      group.add(topMarker);
      recordDisposables.push(topMat);
    } else if (kind === 'SPHERE') {
      const mesh = new THREE.Mesh(this.sphereGeo, meshMat);
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      group.add(mesh);

      const ringLines = new THREE.LineSegments(this.sphereRingGeo, edgeMat);
      group.add(ringLines);
    } else {
      const mesh = new THREE.Mesh(this.blockGeo, meshMat);
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      group.add(mesh);

      const edges = new THREE.LineSegments(this.blockEdgesGeo, edgeMat);
      group.add(edges);
    }

    const dropRingMat = new THREE.MeshBasicMaterial({
      color: baseEdgeHex,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.34,
    });
    const dropRingMesh = new THREE.Mesh(this.dropRingGeo, dropRingMat);
    dropRingMesh.rotation.x = -Math.PI * 0.5;
    dropRingMesh.position.set(spawnPos.x, 0.003, spawnPos.z);
    this.objectsGroup.add(dropRingMesh);
    recordDisposables.push(dropRingMat);

    const rec: SandboxObjectRecord = {
      id,
      kind,
      color: edgeColorStr,
      baseFillHex: swatch.fill,
      baseEdgeHex,
      baseMass,
      scale: clampedScale,
      colliderScale: clampedScale,
      grabbedBy: new Set(),
      remoteLockedBy: null,
      remoteLockColor: null,
      remoteOwnedActive: false,
      guestTargetPos: null,
      guestTargetQuat: null,
      guestTargetScale: null,
      highlight: 'idle',
      body,
      group,
      meshMat,
      edgeMat,
      dropRingMesh,
      dropRingMat,
      disposables: recordDisposables,
    };

    this.objects.push(rec);
    this.objectsById.set(id, rec);
    this.syncSingleObjectVisual(rec);
    return rec;
  }

  /**
   * Critical `cannon-es` Scaling Guard:
   * Updates Three.js `group.scale` every frame during two-handed resizing,
   * and safely rebuilds the `cannon-es` collider + bounding radius + mass properties
   * ONLY when scale changes by >= 0.08 or on final release (`forceColliderRebuild = true`).
   */
  applyObjectScale(
    obj: SandboxObjectRecord,
    newScale: number,
    forceColliderRebuild = false
  ): number {
    const clamped = clamp(newScale, MIN_OBJECT_SCALE, MAX_OBJECT_SCALE);
    obj.scale = clamped;
    obj.group.scale.setScalar(clamped);

    const delta = Math.abs(clamped - obj.colliderScale);
    if (
      (forceColliderRebuild && delta > 1e-4) ||
      delta >= COLLIDER_REBUILD_SCALE_DELTA
    ) {
      obj.body.shapes.length = 0;
      obj.body.shapeOffsets.length = 0;
      obj.body.shapeOrientations.length = 0;
      obj.body.addShape(buildCannonShape(obj.kind, clamped));
      obj.body.updateBoundingRadius();

      if (obj.body.type === CANNON.Body.DYNAMIC) {
        obj.body.mass = obj.baseMass * clamped;
      }
      obj.body.updateMassProperties();
      obj.colliderScale = clamped;
    }

    return clamped;
  }

  beginKinematicGrab(obj: SandboxObjectRecord): void {
    if (obj.body.type !== CANNON.Body.KINEMATIC) {
      obj.body.type = CANNON.Body.KINEMATIC;
      obj.body.mass = 0;
      obj.body.updateMassProperties();
    }
    obj.body.velocity.setZero();
    obj.body.angularVelocity.setZero();
    obj.body.force.setZero();
    obj.body.torque.setZero();
    obj.body.wakeUp();
  }

  setObjectKinematic(
    obj: SandboxObjectRecord,
    position: THREE.Vector3,
    quaternion: THREE.Quaternion
  ): void {
    if (obj.body.type !== CANNON.Body.KINEMATIC) {
      this.beginKinematicGrab(obj);
    }
    obj.body.position.set(position.x, position.y, position.z);
    obj.body.quaternion.set(
      quaternion.x,
      quaternion.y,
      quaternion.z,
      quaternion.w
    );
    obj.body.velocity.setZero();
    obj.body.angularVelocity.setZero();
  }

  releaseObjectDynamic(
    obj: SandboxObjectRecord,
    linearVelocity: THREE.Vector3
  ): void {
    // Sync exact final collider scale before transitioning back to DYNAMIC
    this.applyObjectScale(obj, obj.scale, true);

    if (this.authority === 'GUEST') {
      // Guest keeps unowned objects KINEMATIC until Host snapshots take over
      obj.body.type = CANNON.Body.KINEMATIC;
      obj.body.mass = 0;
      obj.body.velocity.setZero();
      obj.body.angularVelocity.setZero();
      obj.body.updateMassProperties();
      return;
    }

    obj.body.type = CANNON.Body.DYNAMIC;
    obj.body.mass = obj.baseMass * obj.scale;
    obj.body.updateMassProperties();
    obj.body.force.setZero();
    obj.body.torque.setZero();
    obj.body.velocity.set(
      linearVelocity.x,
      linearVelocity.y,
      linearVelocity.z
    );
    obj.body.angularVelocity.set(0, 0, 0);
    obj.body.wakeUp();
  }

  /**
   * Hydrates the entire local scene from a Host `SandboxObjectSnapshot[]` (late joiner or reset).
   */
  hydrateFromSnapshot(
    snapshots: readonly SandboxObjectSnapshot[],
    gravityEnabled: boolean,
    objectLocks?: Record<string, string>,
    lockColorLookup?: (accountId: string) => string | null,
    myAccountId?: string | null
  ): void {
    for (const obj of this.objects) {
      this.disposeObjectRecord(obj);
    }
    this.objects.length = 0;
    this.objectsById.clear();

    this.physics.setGravityEnabled(gravityEnabled);
    this.syncZeroGSwitchVisuals();

    for (const snap of snapshots.slice(0, MAX_SANDBOX_OBJECTS)) {
      const rec = this.spawnObject(
        snap.kind,
        new THREE.Vector3(snap.position[0], snap.position[1], snap.position[2]),
        snap.scale,
        snap.id,
        snap.color
      );
      rec.body.quaternion.set(
        snap.quaternion[0],
        snap.quaternion[1],
        snap.quaternion[2],
        snap.quaternion[3]
      );
      this.syncSingleObjectVisual(rec);

      const ownerId = objectLocks?.[rec.id];
      if (ownerId && ownerId !== myAccountId) {
        this.setRemoteLockVisual(
          rec.id,
          ownerId,
          lockColorLookup?.(ownerId) ?? '#fb7185'
        );
      }
    }
  }

  /**
   * Updates Guest interpolation targets from Host's authoritative 20 Hz snapshot.
   */
  ingestHostObjectsState(
    snapshots: readonly SandboxObjectSnapshot[],
    gravityEnabled: boolean
  ): void {
    if (this.authority !== 'GUEST') return;

    if (this.physics.isGravityEnabled() !== gravityEnabled) {
      this.physics.setGravityEnabled(gravityEnabled);
      this.syncZeroGSwitchVisuals();
    }

    const incomingIds = new Set<string>();
    for (const snap of snapshots.slice(0, MAX_SANDBOX_OBJECTS)) {
      incomingIds.add(snap.id);
      let rec = this.objectsById.get(snap.id);
      if (!rec) {
        rec = this.spawnObject(
          snap.kind,
          new THREE.Vector3(snap.position[0], snap.position[1], snap.position[2]),
          snap.scale,
          snap.id,
          snap.color
        );
        rec.body.quaternion.set(
          snap.quaternion[0],
          snap.quaternion[1],
          snap.quaternion[2],
          snap.quaternion[3]
        );
      }

      // Do not fight an object currently grabbed by the local user OR actively streamed by another lock owner
      if (rec.grabbedBy.size > 0 || rec.remoteOwnedActive) continue;

      if (!rec.guestTargetPos) {
        rec.guestTargetPos = new THREE.Vector3();
      }
      if (!rec.guestTargetQuat) {
        rec.guestTargetQuat = new THREE.Quaternion();
      }
      rec.guestTargetPos.set(
        snap.position[0],
        snap.position[1],
        snap.position[2]
      );
      rec.guestTargetQuat.set(
        snap.quaternion[0],
        snap.quaternion[1],
        snap.quaternion[2],
        snap.quaternion[3]
      );
      rec.guestTargetScale = snap.scale;
    }

    // Remove objects deleted/evicted on Host (unless currently held locally)
    for (let i = this.objects.length - 1; i >= 0; i--) {
      const obj = this.objects[i];
      if (!incomingIds.has(obj.id) && obj.grabbedBy.size === 0) {
        this.objects.splice(i, 1);
        this.disposeObjectRecord(obj);
      }
    }
  }

  /**
   * Mirrors a remote lock owner's active grab transform (`KINEMATIC`).
   */
  applyRemoteOwnedTransform(
    objectId: string,
    position: [number, number, number],
    quaternion: [number, number, number, number],
    scale: number
  ): void {
    const obj = this.objectsById.get(objectId);
    if (!obj || obj.grabbedBy.size > 0) return;

    obj.remoteOwnedActive = true;
    this.beginKinematicGrab(obj);
    this.applyObjectScale(obj, scale, false);
    if (!obj.guestTargetPos) obj.guestTargetPos = new THREE.Vector3();
    if (!obj.guestTargetQuat) obj.guestTargetQuat = new THREE.Quaternion();
    obj.guestTargetPos.set(position[0], position[1], position[2]);
    obj.guestTargetQuat.set(
      quaternion[0],
      quaternion[1],
      quaternion[2],
      quaternion[3]
    );
    obj.guestTargetScale = scale;
  }

  /**
   * Ends a remote grab: clears kinematic override and (on Host) returns body to `DYNAMIC` with release velocity.
   */
  releaseRemoteOwnedObject(
    objectId: string,
    position: [number, number, number],
    quaternion: [number, number, number, number],
    scale: number,
    velocity: [number, number, number]
  ): void {
    const obj = this.objectsById.get(objectId);
    if (!obj) return;

    obj.remoteOwnedActive = false;
    obj.remoteLockedBy = null;
    obj.remoteLockColor = null;
    this.applyObjectScale(obj, scale, true);
    obj.body.position.set(position[0], position[1], position[2]);
    obj.body.quaternion.set(
      quaternion[0],
      quaternion[1],
      quaternion[2],
      quaternion[3]
    );
    obj.guestTargetPos = null;
    obj.guestTargetQuat = null;
    obj.guestTargetScale = null;

    if (this.authority === 'HOST' || this.authority === 'SOLO') {
      const clampedVel = new THREE.Vector3(
        clamp(velocity[0] ?? 0, -4.5, 4.5),
        clamp(velocity[1] ?? 0, -4.5, 4.5),
        clamp(velocity[2] ?? 0, -4.5, 4.5)
      );
      this.releaseObjectDynamic(obj, clampedVel);
    }

    this.applyEffectiveHighlight(obj, 'idle');
  }

  setRemoteLockVisual(
    objectId: string,
    ownerAccountId: string | null,
    ownerColor: string | null
  ): void {
    const obj = this.objectsById.get(objectId);
    if (!obj) return;
    obj.remoteLockedBy = ownerAccountId;
    obj.remoteLockColor = ownerAccountId ? ownerColor ?? '#fb7185' : null;
    if (!ownerAccountId) {
      obj.remoteOwnedActive = false;
    }
    this.applyEffectiveHighlight(obj, obj.highlight);
  }

  private applyEffectiveHighlight(
    obj: SandboxObjectRecord,
    state: CubeHighlightState
  ): void {
    obj.highlight = state;
    if (obj.remoteLockedBy && obj.grabbedBy.size === 0) {
      const lockHex = new THREE.Color(obj.remoteLockColor ?? '#fb7185').getHex();
      obj.edgeMat.color.setHex(lockHex);
      obj.meshMat.emissive.setHex(lockHex);
      obj.meshMat.emissiveIntensity = 0.28;
      obj.dropRingMat.color.setHex(lockHex);
      return;
    }

    switch (state) {
      case 'grabbed':
        obj.edgeMat.color.setHex(0x34d399);
        obj.meshMat.emissive.setHex(0x065f46);
        obj.meshMat.emissiveIntensity = 0.7;
        obj.dropRingMat.color.setHex(0x34d399);
        break;
      case 'hover':
        obj.edgeMat.color.setHex(0xfbbf24);
        obj.meshMat.emissive.setHex(0x451a03);
        obj.meshMat.emissiveIntensity = 0.6;
        obj.dropRingMat.color.setHex(0xfbbf24);
        break;
      case 'idle':
        obj.edgeMat.color.setHex(obj.baseEdgeHex);
        obj.meshMat.color.setHex(obj.baseFillHex);
        obj.meshMat.emissive.setHex(0x090d16);
        obj.meshMat.emissiveIntensity = 0.45;
        obj.dropRingMat.color.setHex(obj.baseEdgeHex);
        break;
    }
  }

  setObjectHighlight(
    obj: SandboxObjectRecord,
    state: CubeHighlightState
  ): void {
    if (obj.highlight === state && !obj.remoteLockedBy) return;
    this.applyEffectiveHighlight(obj, state);
  }

  /**
   * Clears all dynamic objects and spawns the 3 starter objects: CUBE, SPHERE, and BLOCK.
   */
  resetScene(): void {
    for (const obj of this.objects) {
      this.disposeObjectRecord(obj);
    }
    this.objects.length = 0;
    this.objectsById.clear();

    this.spawnObject('CUBE', new THREE.Vector3(-0.22, 0.36, 0.04));
    this.spawnObject('SPHERE', new THREE.Vector3(0.0, 0.42, 0.08));
    this.spawnObject('BLOCK', new THREE.Vector3(0.24, 0.34, 0.02));
    this.syncZeroGSwitchVisuals();
  }

  /**
   * Evaluates physical 3D desk button (`Spawn Block`) & toggle switch (`Zero-G`)
   * against all visible index fingertips (`#8`) and syncs dynamic object visuals.
   */
  update(
    hands: readonly MappedHand3D[],
    nowMs: number,
    dtSec: number,
    suppressDeskControls = false
  ): void {
    // 1. 3D Push Button (`Spawn Block`) interaction & spring return
    let targetPlungerY = BUTTON_REST_Y;
    let fingerOverSwitch = false;

    if (!suppressDeskControls) {
      for (const hand of hands) {
        if (hand.joints.length < 9) continue;
        const tip = hand.joints[8];

        // Check Push Button proximity
        const dxBtn = tip.x - SPAWN_BUTTON_POS.x;
        const dzBtn = tip.z - SPAWN_BUTTON_POS.z;
        if (
          Math.hypot(dxBtn, dzBtn) <= CONTROL_HIT_RADIUS &&
          tip.y <= BUTTON_REST_Y + 0.025 &&
          tip.y >= -0.04
        ) {
          const pressedY = clamp(tip.y - 0.008, BUTTON_MIN_Y, BUTTON_REST_Y);
          if (pressedY < targetPlungerY) {
            targetPlungerY = pressedY;
          }
        }

        // Check Zero-G Toggle Switch proximity
        const dxSw = tip.x - ZEROG_SWITCH_POS.x;
        const dzSw = tip.z - ZEROG_SWITCH_POS.z;
        if (
          Math.hypot(dxSw, dzSw) <= CONTROL_HIT_RADIUS &&
          tip.y <= 0.085 &&
          tip.y >= -0.03
        ) {
          fingerOverSwitch = true;
        }
      }
    }

    const springAlpha = 1 - Math.exp(-26 * Math.max(dtSec, 0.001));
    this.buttonCurrentY +=
      (targetPlungerY - this.buttonCurrentY) * springAlpha;
    this.buttonPlungerMesh.position.y = this.buttonCurrentY;

    if (this.buttonCurrentY >= BUTTON_REST_Y - 0.004) {
      this.buttonArmed = true;
    }

    if (
      this.buttonArmed &&
      this.buttonCurrentY <= BUTTON_TRIGGER_Y &&
      nowMs - this.lastButtonTriggerMs >= DESK_CONTROLS_COOLDOWN_MS
    ) {
      this.buttonArmed = false;
      this.lastButtonTriggerMs = nowMs;
      if (this.authority === 'SOLO') {
        const spawned = this.spawnObject('BLOCK');
        this.callbacks.onObjectSpawned?.(spawned);
      } else {
        this.callbacks.onObjectSpawned?.(this.objects[0]);
      }
    }

    const btnGlow =
      nowMs - this.lastButtonTriggerMs < 260
        ? 1.35
        : this.buttonCurrentY < BUTTON_REST_Y - 0.004
          ? 0.8
          : 0.45;
    this.buttonCapMat.emissiveIntensity = btnGlow;

    // 2. 3D Toggle Switch (`Zero-G Mode`) flip & smooth lever tilt
    if (
      fingerOverSwitch &&
      !this.switchFingerInside &&
      nowMs - this.lastSwitchTriggerMs >= DESK_CONTROLS_COOLDOWN_MS
    ) {
      this.switchFingerInside = true;
      this.lastSwitchTriggerMs = nowMs;
      const nextGravity = !this.physics.isGravityEnabled();
      if (this.authority === 'SOLO') {
        this.setGravityEnabled(nextGravity);
      }
      this.callbacks.onGravityToggled?.(nextGravity);
    } else if (!fingerOverSwitch) {
      this.switchFingerInside = false;
    }

    const targetLeverAngle = this.physics.isGravityEnabled() ? -0.45 : 0.45;
    this.switchCurrentAngle +=
      (targetLeverAngle - this.switchCurrentAngle) * springAlpha;
    this.switchLeverPivot.rotation.z = this.switchCurrentAngle;

    // 3. Smoothly interpolate Guest / remotely-owned kinematic bodies toward target poses
    const netAlpha = 1 - Math.exp(-18 * Math.max(dtSec, 0.001));
    for (const obj of this.objects) {
      if (
        obj.grabbedBy.size === 0 &&
        (this.authority === 'GUEST' || obj.remoteOwnedActive) &&
        obj.guestTargetPos &&
        obj.guestTargetQuat
      ) {
        obj.body.position.x +=
          (obj.guestTargetPos.x - obj.body.position.x) * netAlpha;
        obj.body.position.y +=
          (obj.guestTargetPos.y - obj.body.position.y) * netAlpha;
        obj.body.position.z +=
          (obj.guestTargetPos.z - obj.body.position.z) * netAlpha;

        const curQ = new THREE.Quaternion(
          obj.body.quaternion.x,
          obj.body.quaternion.y,
          obj.body.quaternion.z,
          obj.body.quaternion.w
        );
        curQ.slerp(obj.guestTargetQuat, netAlpha);
        obj.body.quaternion.set(curQ.x, curQ.y, curQ.z, curQ.w);

        if (
          obj.guestTargetScale !== null &&
          Math.abs(obj.guestTargetScale - obj.scale) > 0.005
        ) {
          this.applyObjectScale(
            obj,
            obj.scale + (obj.guestTargetScale - obj.scale) * netAlpha,
            false
          );
        }
      }
      this.syncSingleObjectVisual(obj);
    }
  }

  private syncSingleObjectVisual(obj: SandboxObjectRecord): void {
    const p = obj.body.position;
    const q = obj.body.quaternion;
    obj.group.position.set(p.x, p.y, p.z);
    obj.group.quaternion.set(q.x, q.y, q.z, q.w);

    obj.dropRingMesh.position.x = p.x;
    obj.dropRingMesh.position.z = p.z;
    const heightFactor = Math.max(0.16, 1 - Math.min(p.y, 1.4) * 0.55);
    obj.dropRingMat.opacity = 0.4 * heightFactor;
    const ringScale =
      obj.scale * (1 + Math.min(Math.max(0, p.y), 1.4) * 0.32);
    obj.dropRingMesh.scale.set(ringScale, ringScale, 1);
  }

  getSnapshots(): SandboxObjectSnapshot[] {
    return this.objects.map((obj) => ({
      id: obj.id,
      kind: obj.kind,
      position: [
        Number(obj.body.position.x.toFixed(4)),
        Number(obj.body.position.y.toFixed(4)),
        Number(obj.body.position.z.toFixed(4)),
      ],
      quaternion: [
        Number(obj.body.quaternion.x.toFixed(4)),
        Number(obj.body.quaternion.y.toFixed(4)),
        Number(obj.body.quaternion.z.toFixed(4)),
        Number(obj.body.quaternion.w.toFixed(4)),
      ],
      scale: Number(obj.scale.toFixed(3)),
      color: obj.color,
    }));
  }

  private disposeObjectRecord(obj: SandboxObjectRecord): void {
    this.physics.world.removeBody(obj.body);
    obj.group.removeFromParent();
    obj.dropRingMesh.removeFromParent();
    for (const d of obj.disposables) {
      d.dispose();
    }
    obj.disposables.length = 0;
    this.objectsById.delete(obj.id);
  }

  dispose(): void {
    for (const obj of this.objects) {
      this.disposeObjectRecord(obj);
    }
    this.objects.length = 0;
    this.objectsById.clear();

    for (const d of this.sharedDisposables) {
      d.dispose();
    }
    this.sharedDisposables.length = 0;
    this.objectsGroup.removeFromParent();
    this.controlsGroup.removeFromParent();
  }
}

import * as CANNON from 'cannon-es';
import * as THREE from 'three';
import { WORKSPACE_BOUNDS } from './handMapping';

export const CUBE_SIZE = 0.18;
export const CUBE_HALF_EXTENT = CUBE_SIZE * 0.5;
const CUBE_MASS = 0.35;
const SPAWN_POSITION = new THREE.Vector3(0, 0.42, 0);

export type CubeHighlightState = 'idle' | 'hover' | 'grabbed';

export class PhysicsWorld {
  readonly world: CANNON.World;
  readonly cubeBody: CANNON.Body;
  readonly rootGroup: THREE.Group;

  private readonly cubeGroup: THREE.Group;
  private readonly cubeMesh: THREE.Mesh;
  private readonly cubeEdges: THREE.LineSegments;
  private readonly cubeMaterial: THREE.MeshStandardMaterial;
  private readonly edgeMaterial: THREE.LineBasicMaterial;
  private readonly dropRingMesh: THREE.Mesh;
  private readonly dropRingMaterial: THREE.MeshBasicMaterial;

  private readonly disposables: Array<{ dispose: () => void }> = [];

  constructor(scene: THREE.Scene) {
    this.rootGroup = new THREE.Group();
    scene.add(this.rootGroup);

    // 1. Cannon-es physics world
    this.world = new CANNON.World({
      gravity: new CANNON.Vec3(0, -9.82, 0),
    });
    this.world.broadphase = new CANNON.NaiveBroadphase();
    this.world.allowSleep = false;

    const worldMat = new CANNON.Material('studioSurface');
    const cubePhysMat = new CANNON.Material('grabbableCube');
    const contactMat = new CANNON.ContactMaterial(worldMat, cubePhysMat, {
      friction: 0.48,
      restitution: 0.22,
    });
    this.world.addContactMaterial(contactMat);

    // Floor plane at y = 0
    const floorBody = new CANNON.Body({
      type: CANNON.Body.STATIC,
      shape: new CANNON.Plane(),
      material: worldMat,
    });
    floorBody.quaternion.setFromEuler(-Math.PI * 0.5, 0, 0);
    this.world.addBody(floorBody);

    // Invisible perimeter walls + ceiling so the cube can never leave reachable workspace
    const wallHalfHeight = 1.1;
    const wallThickness = 0.2;
    const boundX = WORKSPACE_BOUNDS.maxX + 0.08;
    const boundZ = WORKSPACE_BOUNDS.maxZ + 0.12;

    this.addStaticWall(
      new CANNON.Vec3(wallThickness, wallHalfHeight, boundZ + wallThickness),
      new CANNON.Vec3(-boundX - wallThickness, wallHalfHeight, 0),
      worldMat
    );
    this.addStaticWall(
      new CANNON.Vec3(wallThickness, wallHalfHeight, boundZ + wallThickness),
      new CANNON.Vec3(boundX + wallThickness, wallHalfHeight, 0),
      worldMat
    );
    this.addStaticWall(
      new CANNON.Vec3(boundX + wallThickness, wallHalfHeight, wallThickness),
      new CANNON.Vec3(0, wallHalfHeight, -boundZ - wallThickness),
      worldMat
    );
    this.addStaticWall(
      new CANNON.Vec3(boundX + wallThickness, wallHalfHeight, wallThickness),
      new CANNON.Vec3(0, wallHalfHeight, boundZ + wallThickness),
      worldMat
    );
    // Ceiling
    this.addStaticWall(
      new CANNON.Vec3(boundX + 0.2, wallThickness, boundZ + 0.2),
      new CANNON.Vec3(0, 2.1 + wallThickness, 0),
      worldMat
    );

    // Grabbable 0.18m dynamic cube body
    this.cubeBody = new CANNON.Body({
      mass: CUBE_MASS,
      type: CANNON.Body.DYNAMIC,
      position: new CANNON.Vec3(
        SPAWN_POSITION.x,
        SPAWN_POSITION.y,
        SPAWN_POSITION.z
      ),
      shape: new CANNON.Box(
        new CANNON.Vec3(CUBE_HALF_EXTENT, CUBE_HALF_EXTENT, CUBE_HALF_EXTENT)
      ),
      material: cubePhysMat,
      linearDamping: 0.08,
      angularDamping: 0.14,
    });
    this.world.addBody(this.cubeBody);

    // 2. Visible studio floor, grid, reach boundary, and center pedestal decal
    const floorGeo = new THREE.PlaneGeometry(6, 6);
    const floorMat = new THREE.MeshStandardMaterial({
      color: 0x0c0c0f,
      roughness: 0.88,
      metalness: 0.08,
    });
    const floorMesh = new THREE.Mesh(floorGeo, floorMat);
    floorMesh.rotation.x = -Math.PI * 0.5;
    floorMesh.receiveShadow = true;
    this.rootGroup.add(floorMesh);
    this.disposables.push(floorGeo, floorMat);

    const grid = new THREE.GridHelper(3.2, 16, 0x27272a, 0x18181b);
    grid.position.y = 0.001;
    this.rootGroup.add(grid);
    this.disposables.push(grid.geometry);
    if (Array.isArray(grid.material)) {
      grid.material.forEach((m) => this.disposables.push(m));
    } else {
      this.disposables.push(grid.material);
    }

    // Active reachable workspace perimeter line on floor
    const wx = WORKSPACE_BOUNDS.maxX;
    const wz = WORKSPACE_BOUNDS.maxZ;
    const borderPts = [
      new THREE.Vector3(-wx, 0.002, -wz),
      new THREE.Vector3(wx, 0.002, -wz),
      new THREE.Vector3(wx, 0.002, wz),
      new THREE.Vector3(-wx, 0.002, wz),
    ];
    const borderGeo = new THREE.BufferGeometry().setFromPoints(borderPts);
    const borderMat = new THREE.LineBasicMaterial({
      color: 0x3f3f46,
      transparent: true,
      opacity: 0.7,
    });
    const borderLoop = new THREE.LineLoop(borderGeo, borderMat);
    this.rootGroup.add(borderLoop);
    this.disposables.push(borderGeo, borderMat);

    // Subtle center spawn pedestal ring on floor
    const padGeo = new THREE.RingGeometry(0.13, 0.145, 32);
    const padMat = new THREE.MeshBasicMaterial({
      color: 0x3f3f46,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.55,
    });
    const padMesh = new THREE.Mesh(padGeo, padMat);
    padMesh.rotation.x = -Math.PI * 0.5;
    padMesh.position.y = 0.002;
    this.rootGroup.add(padMesh);
    this.disposables.push(padGeo, padMat);

    // Dynamic ground projection reticle directly below cube for instant depth judgment
    const dropRingGeo = new THREE.RingGeometry(0.06, 0.085, 24);
    this.dropRingMaterial = new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.35,
    });
    this.dropRingMesh = new THREE.Mesh(dropRingGeo, this.dropRingMaterial);
    this.dropRingMesh.rotation.x = -Math.PI * 0.5;
    this.dropRingMesh.position.y = 0.003;
    this.rootGroup.add(this.dropRingMesh);
    this.disposables.push(dropRingGeo, this.dropRingMaterial);

    // 3. Interactive 0.18 cube with distinct edges & orientation face accents
    this.cubeGroup = new THREE.Group();
    this.rootGroup.add(this.cubeGroup);

    const boxGeo = new THREE.BoxGeometry(CUBE_SIZE, CUBE_SIZE, CUBE_SIZE);
    this.cubeMaterial = new THREE.MeshStandardMaterial({
      color: 0x1e293b,
      roughness: 0.35,
      metalness: 0.25,
      emissive: 0x090d16,
      emissiveIntensity: 0.5,
    });
    this.cubeMesh = new THREE.Mesh(boxGeo, this.cubeMaterial);
    this.cubeMesh.castShadow = true;
    this.cubeMesh.receiveShadow = true;
    this.cubeGroup.add(this.cubeMesh);
    this.disposables.push(boxGeo, this.cubeMaterial);

    const edgesGeo = new THREE.EdgesGeometry(boxGeo);
    this.edgeMaterial = new THREE.LineBasicMaterial({
      color: 0x38bdf8,
    });
    this.cubeEdges = new THREE.LineSegments(edgesGeo, this.edgeMaterial);
    this.cubeGroup.add(this.cubeEdges);
    this.disposables.push(edgesGeo, this.edgeMaterial);

    // Subtle inlaid face markers on +Y (top) and +Z (front) so 3D rotation is easy to judge
    const markerGeo = new THREE.PlaneGeometry(CUBE_SIZE * 0.48, CUBE_SIZE * 0.48);
    const topMarkerMat = new THREE.MeshStandardMaterial({
      color: 0x34d399,
      roughness: 0.4,
      polygonOffset: true,
      polygonOffsetFactor: -1,
    });
    const frontMarkerMat = new THREE.MeshStandardMaterial({
      color: 0x22d3ee,
      roughness: 0.4,
      polygonOffset: true,
      polygonOffsetFactor: -1,
    });

    const topMarker = new THREE.Mesh(markerGeo, topMarkerMat);
    topMarker.rotation.x = -Math.PI * 0.5;
    topMarker.position.y = CUBE_HALF_EXTENT + 0.0005;
    this.cubeGroup.add(topMarker);

    const frontMarker = new THREE.Mesh(markerGeo, frontMarkerMat);
    frontMarker.position.z = CUBE_HALF_EXTENT + 0.0005;
    this.cubeGroup.add(frontMarker);

    this.disposables.push(markerGeo, topMarkerMat, frontMarkerMat);

    this.syncVisuals();
  }

  private addStaticWall(
    halfExtents: CANNON.Vec3,
    position: CANNON.Vec3,
    material: CANNON.Material
  ): void {
    const wall = new CANNON.Body({
      type: CANNON.Body.STATIC,
      shape: new CANNON.Box(halfExtents),
      position,
      material,
    });
    this.world.addBody(wall);
  }

  beginKinematicGrab(): void {
    this.cubeBody.type = CANNON.Body.KINEMATIC;
    this.cubeBody.mass = 0;
    this.cubeBody.velocity.setZero();
    this.cubeBody.angularVelocity.setZero();
    this.cubeBody.force.setZero();
    this.cubeBody.torque.setZero();
    this.cubeBody.updateMassProperties();
    this.cubeBody.wakeUp();
  }

  setCubeKinematic(position: THREE.Vector3, quaternion: THREE.Quaternion): void {
    if (this.cubeBody.type !== CANNON.Body.KINEMATIC) {
      this.beginKinematicGrab();
    }
    this.cubeBody.position.set(position.x, position.y, position.z);
    this.cubeBody.quaternion.set(
      quaternion.x,
      quaternion.y,
      quaternion.z,
      quaternion.w
    );
    this.cubeBody.velocity.setZero();
    this.cubeBody.angularVelocity.setZero();
  }

  releaseCubeDynamic(linearVelocity: THREE.Vector3): void {
    this.cubeBody.type = CANNON.Body.DYNAMIC;
    this.cubeBody.mass = CUBE_MASS;
    this.cubeBody.updateMassProperties();
    this.cubeBody.force.setZero();
    this.cubeBody.torque.setZero();
    this.cubeBody.velocity.set(
      linearVelocity.x,
      linearVelocity.y,
      linearVelocity.z
    );
    this.cubeBody.angularVelocity.set(0, 0, 0);
    this.cubeBody.wakeUp();
  }

  resetCube(): void {
    this.cubeBody.type = CANNON.Body.DYNAMIC;
    this.cubeBody.mass = CUBE_MASS;
    this.cubeBody.updateMassProperties();
    this.cubeBody.position.set(
      SPAWN_POSITION.x,
      SPAWN_POSITION.y,
      SPAWN_POSITION.z
    );
    this.cubeBody.quaternion.set(0, 0, 0, 1);
    this.cubeBody.velocity.setZero();
    this.cubeBody.angularVelocity.setZero();
    this.cubeBody.force.setZero();
    this.cubeBody.torque.setZero();
    this.cubeBody.wakeUp();
    this.setCubeHighlight('idle');
    this.syncVisuals();
  }

  setCubeHighlight(state: CubeHighlightState): void {
    switch (state) {
      case 'grabbed':
        this.edgeMaterial.color.setHex(0x34d399);
        this.cubeMaterial.color.setHex(0x064e3b);
        this.dropRingMaterial.color.setHex(0x34d399);
        break;
      case 'hover':
        this.edgeMaterial.color.setHex(0xfbbf24);
        this.cubeMaterial.color.setHex(0x1e293b);
        this.dropRingMaterial.color.setHex(0xfbbf24);
        break;
      case 'idle':
        this.edgeMaterial.color.setHex(0x38bdf8);
        this.cubeMaterial.color.setHex(0x1e293b);
        this.dropRingMaterial.color.setHex(0x38bdf8);
        break;
    }
  }

  getCubePosition(out: THREE.Vector3): THREE.Vector3 {
    return out.set(
      this.cubeBody.position.x,
      this.cubeBody.position.y,
      this.cubeBody.position.z
    );
  }

  getCubeQuaternion(out: THREE.Quaternion): THREE.Quaternion {
    return out.set(
      this.cubeBody.quaternion.x,
      this.cubeBody.quaternion.y,
      this.cubeBody.quaternion.z,
      this.cubeBody.quaternion.w
    );
  }

  step(dtSec: number): void {
    const clampedDt = Math.min(Math.max(dtSec, 0.001), 0.05);
    this.world.step(1 / 60, clampedDt, 3);
    this.syncVisuals();
  }

  private syncVisuals(): void {
    const p = this.cubeBody.position;
    const q = this.cubeBody.quaternion;
    this.cubeGroup.position.set(p.x, p.y, p.z);
    this.cubeGroup.quaternion.set(q.x, q.y, q.z, q.w);

    // Update ground projection reticle beneath cube
    this.dropRingMesh.position.x = p.x;
    this.dropRingMesh.position.z = p.z;
    const heightFactor = Math.max(0.18, 1 - Math.min(p.y, 1.4) * 0.55);
    this.dropRingMaterial.opacity = 0.42 * heightFactor;
    const ringScale = 1 + Math.min(p.y, 1.4) * 0.35;
    this.dropRingMesh.scale.set(ringScale, ringScale, 1);
  }

  dispose(): void {
    for (const item of this.disposables) {
      item.dispose();
    }
    this.disposables.length = 0;
    this.rootGroup.removeFromParent();
  }
}

import * as CANNON from 'cannon-es';
import * as THREE from 'three';
import { WORKSPACE_BOUNDS } from './handMapping';

export const CUBE_SIZE = 0.18;
export const CUBE_HALF_EXTENT = CUBE_SIZE * 0.5;
export const EARTH_GRAVITY_Y = -9.82;

export type CubeHighlightState = 'idle' | 'hover' | 'grabbed';

export class PhysicsWorld {
  readonly world: CANNON.World;
  readonly rootGroup: THREE.Group;
  readonly worldMat: CANNON.Material;
  readonly objectPhysMat: CANNON.Material;

  private gravityEnabled = true;
  private readonly disposables: Array<{ dispose: () => void }> = [];

  constructor(scene: THREE.Scene) {
    this.rootGroup = new THREE.Group();
    scene.add(this.rootGroup);

    // 1. Cannon-es physics world
    this.world = new CANNON.World({
      gravity: new CANNON.Vec3(0, EARTH_GRAVITY_Y, 0),
    });
    this.world.broadphase = new CANNON.NaiveBroadphase();
    this.world.allowSleep = false;

    this.worldMat = new CANNON.Material('studioSurface');
    this.objectPhysMat = new CANNON.Material('sandboxObject');

    const surfaceContact = new CANNON.ContactMaterial(
      this.worldMat,
      this.objectPhysMat,
      {
        friction: 0.48,
        restitution: 0.22,
      }
    );
    const objectContact = new CANNON.ContactMaterial(
      this.objectPhysMat,
      this.objectPhysMat,
      {
        friction: 0.52,
        restitution: 0.18,
      }
    );
    this.world.addContactMaterial(surfaceContact);
    this.world.addContactMaterial(objectContact);

    // Floor plane at y = 0
    const floorBody = new CANNON.Body({
      type: CANNON.Body.STATIC,
      shape: new CANNON.Plane(),
      material: this.worldMat,
    });
    floorBody.quaternion.setFromEuler(-Math.PI * 0.5, 0, 0);
    this.world.addBody(floorBody);

    // Invisible perimeter walls + ceiling so sandbox objects remain inside reachable workspace
    const wallHalfHeight = 1.1;
    const wallThickness = 0.2;
    const boundX = WORKSPACE_BOUNDS.maxX + 0.08;
    const boundZ = WORKSPACE_BOUNDS.maxZ + 0.12;

    this.addStaticWall(
      new CANNON.Vec3(wallThickness, wallHalfHeight, boundZ + wallThickness),
      new CANNON.Vec3(-boundX - wallThickness, wallHalfHeight, 0),
      this.worldMat
    );
    this.addStaticWall(
      new CANNON.Vec3(wallThickness, wallHalfHeight, boundZ + wallThickness),
      new CANNON.Vec3(boundX + wallThickness, wallHalfHeight, 0),
      this.worldMat
    );
    this.addStaticWall(
      new CANNON.Vec3(boundX + wallThickness, wallHalfHeight, wallThickness),
      new CANNON.Vec3(0, wallHalfHeight, -boundZ - wallThickness),
      this.worldMat
    );
    this.addStaticWall(
      new CANNON.Vec3(boundX + wallThickness, wallHalfHeight, wallThickness),
      new CANNON.Vec3(0, wallHalfHeight, boundZ + wallThickness),
      this.worldMat
    );
    // Ceiling
    this.addStaticWall(
      new CANNON.Vec3(boundX + 0.2, wallThickness, boundZ + 0.2),
      new CANNON.Vec3(0, 2.1 + wallThickness, 0),
      this.worldMat
    );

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

  isGravityEnabled(): boolean {
    return this.gravityEnabled;
  }

  setGravityEnabled(enabled: boolean): void {
    this.gravityEnabled = enabled;
    this.world.gravity.set(0, enabled ? EARTH_GRAVITY_Y : 0, 0);
  }

  step(dtSec: number): void {
    const clampedDt = Math.min(Math.max(dtSec, 0.001), 0.05);
    this.world.step(1 / 60, clampedDt, 3);
  }

  dispose(): void {
    for (const item of this.disposables) {
      item.dispose();
    }
    this.disposables.length = 0;
    this.rootGroup.removeFromParent();
  }
}

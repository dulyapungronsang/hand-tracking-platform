import * as THREE from 'three';
import type { FingerTendonActuator } from './fingerTendons';
import {
  ROBOT_TABLE_CENTER_Z,
  ROBOT_TABLE_Y,
  type GraspObjectBody,
} from './graspObjects';
import type { TactileGraspSolver } from './tactileGrasp';

const UP_AXIS = new THREE.Vector3(0, 1, 0);
const C_IDLE = new THREE.Color(0x1e293b);
const C_LIGHT = new THREE.Color(0x34d399);
const C_FIRM = new THREE.Color(0xf59e0b);
const C_SLIP = new THREE.Color(0xe879f9);
const C_CUP_OK = new THREE.Color(0x38bdf8);
const C_CUP_CRUSH = new THREE.Color(0xf43f5e);
const C_TENDON_LOW = new THREE.Color(0x22d3ee);
const C_TENDON_HIGH = new THREE.Color(0xf43f5e);

/**
 * Pooled 3D Visuals for Phase 18:
 * - Workstation table + 3 distinct physics test objects (Rigid Block, Soft Ball, Fragile Cup)
 * - 12 glowing fingertip/palm taxel pads (idle -> green -> amber -> magenta on slip)
 * - Forearm-to-finger tendon filaments & optional F_n / F_t contact force arrows
 */
export class TactileVisualsManager {
  public readonly rootGroup: THREE.Group;
  private readonly tableMesh: THREE.Mesh;
  private readonly objMeshes: THREE.Mesh[] = [];
  private readonly objMats: THREE.MeshStandardMaterial[] = [];
  private readonly taxelMeshes: THREE.Mesh[] = [];
  private readonly taxelMats: THREE.MeshStandardMaterial[] = [];
  private readonly normalArrows: THREE.ArrowHelper[] = [];
  private readonly tangentArrows: THREE.ArrowHelper[] = [];
  private readonly tendonLines: THREE.Mesh[] = [];
  private readonly tendonMats: THREE.MeshBasicMaterial[] = [];
  private readonly disposables: Array<{ dispose: () => void }> = [];
  private readonly tmpA = new THREE.Vector3();
  private readonly tmpB = new THREE.Vector3();
  private readonly tmpDir = new THREE.Vector3();

  constructor(scene: THREE.Scene, solver: TactileGraspSolver) {
    this.rootGroup = new THREE.Group();
    this.rootGroup.visible = false;
    scene.add(this.rootGroup);

    // Workstation table directly in front of robot pedestal
    const tableGeo = new THREE.BoxGeometry(0.96, 0.04, 0.56);
    const tableMat = new THREE.MeshStandardMaterial({
      color: 0x11151f,
      roughness: 0.72,
      metalness: 0.35,
    });
    this.tableMesh = new THREE.Mesh(tableGeo, tableMat);
    this.tableMesh.position.set(0, ROBOT_TABLE_Y - 0.02, ROBOT_TABLE_CENTER_Z);
    this.tableMesh.receiveShadow = true;
    this.rootGroup.add(this.tableMesh);
    this.disposables.push(tableGeo, tableMat);

    // 3 Grasp Objects
    for (const obj of solver.objects) {
      let geo: THREE.BufferGeometry;
      let mat: THREE.MeshStandardMaterial;
      if (obj.spec.kind === 'RIGID_BLOCK') {
        geo = new THREE.BoxGeometry(
          obj.spec.halfExtents[0] * 2,
          obj.spec.halfExtents[1] * 2,
          obj.spec.halfExtents[2] * 2
        );
        mat = new THREE.MeshStandardMaterial({
          color: 0x64748b,
          roughness: 0.45,
          metalness: 0.6,
        });
      } else if (obj.spec.kind === 'SOFT_BALL') {
        geo = new THREE.SphereGeometry(obj.spec.halfExtents[0], 20, 16);
        mat = new THREE.MeshStandardMaterial({
          color: 0x10b981,
          roughness: 0.65,
          metalness: 0.1,
        });
      } else {
        geo = new THREE.CylinderGeometry(
          obj.spec.halfExtents[0],
          obj.spec.halfExtents[0] * 0.85,
          obj.spec.halfExtents[1] * 2,
          20
        );
        mat = new THREE.MeshStandardMaterial({
          color: 0x38bdf8,
          roughness: 0.25,
          metalness: 0.2,
          transparent: true,
          opacity: 0.78,
        });
      }
      const mesh = new THREE.Mesh(geo, mat);
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      this.rootGroup.add(mesh);
      this.objMeshes.push(mesh);
      this.objMats.push(mat);
      this.disposables.push(geo, mat);
    }

    // 12 Taxel Glow Pads + Contact Arrows
    const padGeo = new THREE.SphereGeometry(1, 10, 8);
    this.disposables.push(padGeo);
    for (const def of solver.taxelDefs) {
      const mat = new THREE.MeshStandardMaterial({
        color: 0x1e293b,
        emissive: 0x0f172a,
        emissiveIntensity: 0.6,
        roughness: 0.3,
      });
      const mesh = new THREE.Mesh(padGeo, mat);
      mesh.scale.setScalar(def.radiusM * 1.05);
      this.rootGroup.add(mesh);
      this.taxelMeshes.push(mesh);
      this.taxelMats.push(mat);
      this.disposables.push(mat);

      const nArrow = new THREE.ArrowHelper(
        new THREE.Vector3(0, 1, 0),
        new THREE.Vector3(),
        0.05,
        0x22d3ee
      );
      const tArrow = new THREE.ArrowHelper(
        new THREE.Vector3(1, 0, 0),
        new THREE.Vector3(),
        0.05,
        0xfacc15
      );
      nArrow.visible = false;
      tArrow.visible = false;
      this.rootGroup.add(nArrow, tArrow);
      this.normalArrows.push(nArrow);
      this.tangentArrows.push(tArrow);
    }

    // 20 Forearm-to-Finger tendon filaments (10 per hand)
    const filGeo = new THREE.CylinderGeometry(0.0014, 0.0014, 1, 5);
    this.disposables.push(filGeo);
    for (let i = 0; i < 20; i++) {
      const tMat = new THREE.MeshBasicMaterial({ color: 0x22d3ee });
      const tMesh = new THREE.Mesh(filGeo, tMat);
      tMesh.visible = false;
      this.rootGroup.add(tMesh);
      this.tendonLines.push(tMesh);
      this.tendonMats.push(tMat);
      this.disposables.push(tMat);
    }
  }

  public sync(
    solver: TactileGraspSolver,
    fingerTendons: FingerTendonActuator,
    visible: boolean,
    showFingerTendons: boolean,
    showContactForces: boolean,
    baseX: number,
    linkWorldMatrices: Record<string, THREE.Matrix4>,
    showTaxelPads = true
  ): void {
    this.rootGroup.visible = visible;
    if (!visible) return;

    this.tableMesh.position.x = baseX;

    // 1. Sync tabletop test objects (with squash / crush deformations)
    for (let i = 0; i < solver.objects.length; i++) {
      const obj: GraspObjectBody = solver.objects[i];
      const mesh = this.objMeshes[i];
      const mat = this.objMats[i];
      mesh.position.copy(obj.position);
      mesh.quaternion.copy(obj.quaternion);

      if (obj.spec.kind === 'SOFT_BALL') {
        const sq = obj.squashAmount;
        mesh.scale.set(1 + sq * 0.45, Math.max(0.58, 1 - sq), 1 + sq * 0.45);
      } else if (obj.spec.kind === 'FRAGILE_CUP') {
        if (obj.crushed) {
          mesh.scale.set(1.22, 0.62, 0.72);
          mat.color.copy(C_CUP_CRUSH);
        } else {
          mesh.scale.set(1, 1, 1);
          mat.color.copy(C_CUP_OK);
        }
      }
    }

    // 2. Sync 12 Taxel Pads & Contact Force Arrows
    for (let i = 0; i < solver.taxelDefs.length; i++) {
      const def = solver.taxelDefs[i];
      const read = solver.taxels[def.id];
      const mesh = this.taxelMeshes[i];
      const mat = this.taxelMats[i];
      mesh.visible = showTaxelPads;
      mesh.position.set(read.worldPos[0], read.worldPos[1], read.worldPos[2]);

      const col = read.slipping
        ? C_SLIP
        : read.loadRatio > 0.5
          ? C_FIRM
          : read.normalForceN > 0.1
            ? C_LIGHT
            : C_IDLE;
      mat.color.copy(col);
      mat.emissive.copy(col);
      mat.emissiveIntensity = read.slipping ? 1.4 : read.normalForceN > 0.1 ? 0.9 : 0.25;

      const arrow = solver.contactArrows[i];
      const nA = this.normalArrows[i];
      const tA = this.tangentArrows[i];
      if (showContactForces && arrow.active) {
        nA.visible = true;
        nA.position.copy(arrow.pos);
        nA.setDirection(arrow.normal);
        nA.setLength(Math.min(0.14, 0.025 + arrow.normalN * 0.015));

        if (arrow.shearN > 0.05) {
          tA.visible = true;
          tA.position.copy(arrow.pos);
          tA.setDirection(arrow.tangent);
          tA.setLength(Math.min(0.12, 0.02 + arrow.shearN * 0.015));
        } else {
          tA.visible = false;
        }
      } else {
        nA.visible = false;
        tA.visible = false;
      }
    }

    // 3. Sync Forearm-to-Finger Tendon Filaments
    for (let i = 0; i < this.tendonLines.length; i++) {
      const line = this.tendonLines[i];
      if (!showFingerTendons || i >= fingerTendons.channels.length) {
        line.visible = false;
        continue;
      }
      const ch = fingerTendons.channels[i];
      const s = ch.side === 'L' ? 'l' : 'r';
      const wristMat = linkWorldMatrices[`${s}_forearm_link`];
      const tipKey =
        ch.finger === 'THUMB'
          ? `${s}_thumb_dist`
          : `${s}_${ch.finger.toLowerCase()}_mid`;
      const tipMat = linkWorldMatrices[tipKey];
      if (!wristMat || !tipMat) {
        line.visible = false;
        continue;
      }

      const zOff = ch.role === 'FLEXOR' ? 0.014 : -0.014;
      this.tmpA.set(0, -0.06, zOff).applyMatrix4(wristMat);
      this.tmpB.set(0, 0.022, zOff * 0.5).applyMatrix4(tipMat);
      this.tmpDir.subVectors(this.tmpB, this.tmpA);
      const len = this.tmpDir.length();
      if (len < 1e-4) {
        line.visible = false;
        continue;
      }
      line.visible = true;
      line.position.addVectors(this.tmpA, this.tmpB).multiplyScalar(0.5);
      line.scale.set(1, len, 1);
      this.tmpDir.divideScalar(len);
      line.quaternion.setFromUnitVectors(UP_AXIS, this.tmpDir);

      const load = fingerTendons.loadRatios[i];
      this.tendonMats[i].color.copy(C_TENDON_LOW).lerp(C_TENDON_HIGH, Math.min(1, load));
    }
  }

  public dispose(): void {
    for (const d of this.disposables) {
      d.dispose();
    }
    this.disposables.length = 0;
    this.rootGroup.removeFromParent();
  }
}

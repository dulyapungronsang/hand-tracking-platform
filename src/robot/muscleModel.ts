import * as THREE from 'three';
import type { MuscleTensionSolver } from './muscleSolver';
import { UPPER_BODY_MUSCLES, type TendonRouter } from './tendonRouting';

const UP_AXIS = new THREE.Vector3(0, 1, 0);
const C_LOW = new THREE.Color(0x3b82f6);  // Steel-blue < 25%
const C_TEAL = new THREE.Color(0x14b8a6); // Teal 25-50%
const C_AMB = new THREE.Color(0xf59e0b);  // Amber 50-80%
const C_HIGH = new THREE.Color(0xf43f5e); // Crimson > 80%

interface MuscleVisualSlot {
  cables: THREE.Mesh[];
  pulleys: THREE.Mesh[];
  belly: THREE.Mesh;
  bellyMat: THREE.MeshStandardMaterial;
  bellySegIdx: number;
  baseRadius: number;
}

/**
 * Pooled 3D Musculoskeletal Renderer:
 * - Thin silver metallic tendon cables connecting consecutive waypoints
 * - Titanium pulley guide rings at via-points (`isPulley: true`)
 * - Dynamic volume-conserving muscle bellies color-mapped by live tension load
 */
export class MuscleModelManager {
  public readonly rootGroup: THREE.Group;
  private readonly slots: MuscleVisualSlot[] = [];
  private readonly disposables: Array<{ dispose: () => void }> = [];
  private readonly tmpDir = new THREE.Vector3();
  private readonly tmpMid = new THREE.Vector3();

  constructor(scene: THREE.Scene) {
    this.rootGroup = new THREE.Group();
    this.rootGroup.visible = false;
    scene.add(this.rootGroup);

    const cableGeo = new THREE.CylinderGeometry(0.0028, 0.0028, 1, 6);
    const pulleyGeo = new THREE.TorusGeometry(0.0085, 0.0022, 6, 12);
    const bellyGeo = new THREE.SphereGeometry(1, 10, 8);
    const cableMat = new THREE.MeshStandardMaterial({
      color: 0xe2e8f0,
      metalness: 0.75,
      roughness: 0.3,
    });
    const pulleyMat = new THREE.MeshStandardMaterial({
      color: 0x64748b,
      metalness: 0.85,
      roughness: 0.25,
    });
    this.disposables.push(cableGeo, pulleyGeo, bellyGeo, cableMat, pulleyMat);

    for (let m = 0; m < UPPER_BODY_MUSCLES.length; m++) {
      const spec = UPPER_BODY_MUSCLES[m];
      const cables: THREE.Mesh[] = [];
      const pulleys: THREE.Mesh[] = [];

      for (let s = 0; s < spec.waypoints.length - 1; s++) {
        const cMesh = new THREE.Mesh(cableGeo, cableMat);
        this.rootGroup.add(cMesh);
        cables.push(cMesh);
      }

      for (let w = 0; w < spec.waypoints.length; w++) {
        if (spec.waypoints[w].isPulley) {
          const pMesh = new THREE.Mesh(pulleyGeo, pulleyMat);
          this.rootGroup.add(pMesh);
          pulleys.push(pMesh);
        }
      }

      const bellyMat = new THREE.MeshStandardMaterial({
        color: 0x3b82f6,
        emissive: 0x1e3a8a,
        emissiveIntensity: 0.45,
        roughness: 0.4,
        metalness: 0.15,
      });
      this.disposables.push(bellyMat);

      const belly = new THREE.Mesh(bellyGeo, bellyMat);
      this.rootGroup.add(belly);

      const baseRadius =
        spec.group === 'TORSO'
          ? 0.022
          : spec.group === 'SHOULDER'
            ? 0.019
            : spec.group === 'ELBOW'
              ? 0.017
              : 0.012;

      this.slots.push({
        cables,
        pulleys,
        belly,
        bellyMat,
        bellySegIdx: Math.min(spec.waypoints.length - 2, spec.bellySegmentIndex),
        baseRadius,
      });
    }
  }

  public sync(
    router: TendonRouter,
    solver: MuscleTensionSolver,
    visible: boolean,
    showPulleys: boolean,
    thermalView = false,
    tempsC?: Float32Array
  ): void {
    this.rootGroup.visible = visible;
    if (!visible) return;

    for (let m = 0; m < UPPER_BODY_MUSCLES.length; m++) {
      const slot = this.slots[m];
      const wps = router.worldWaypoints[m];
      const spec = UPPER_BODY_MUSCLES[m];

      // Update tendon cables
      for (let s = 0; s < slot.cables.length; s++) {
        const a = wps[s];
        const b = wps[s + 1];
        const cMesh = slot.cables[s];
        this.tmpDir.subVectors(b, a);
        const len = this.tmpDir.length();
        if (len < 1e-4) {
          cMesh.visible = false;
          continue;
        }
        cMesh.visible = true;
        this.tmpMid.addVectors(a, b).multiplyScalar(0.5);
        cMesh.position.copy(this.tmpMid);
        cMesh.scale.set(1, len, 1);
        this.tmpDir.divideScalar(len);
        cMesh.quaternion.setFromUnitVectors(UP_AXIS, this.tmpDir);
      }

      // Update pulley rings
      let pIdx = 0;
      for (let w = 0; w < spec.waypoints.length; w++) {
        if (!spec.waypoints[w].isPulley) continue;
        const pMesh = slot.pulleys[pIdx++];
        if (!pMesh) continue;
        pMesh.visible = showPulleys;
        pMesh.position.copy(wps[w]);
      }

      // Update dynamic bulging muscle belly with volume conservation
      const ba = wps[slot.bellySegIdx];
      const bb = wps[slot.bellySegIdx + 1];
      this.tmpDir.subVectors(bb, ba);
      const segLen = this.tmpDir.length();
      if (segLen < 1e-4) {
        slot.belly.visible = false;
        continue;
      }
      slot.belly.visible = true;
      this.tmpMid.addVectors(ba, bb).multiplyScalar(0.5);
      slot.belly.position.copy(this.tmpMid);
      this.tmpDir.divideScalar(segLen);
      slot.belly.quaternion.setFromUnitVectors(UP_AXIS, this.tmpDir);

      const lNorm = solver.lNorms[m];
      const radiusScale = Math.max(
        0.75,
        Math.min(1.45, 1 / Math.sqrt(Math.max(0.5, lNorm)))
      );
      const r = slot.baseRadius * radiusScale;
      slot.belly.scale.set(r, segLen * 0.42, r);

      const ratio = solver.loadRatios[m];
      if (thermalView && tempsC) {
        const tC = tempsC[m];
        const tNorm = Math.max(0, Math.min(1, (tC - 36.5) / 28.5));
        const col = tNorm > 0.6 ? C_HIGH : tNorm > 0.35 ? C_AMB : C_LOW;
        slot.bellyMat.color.copy(col);
        slot.bellyMat.emissive.copy(col);
        slot.bellyMat.emissiveIntensity = 0.35 + tNorm * 0.9;
      } else {
        const col =
          ratio > 0.8 ? C_HIGH : ratio > 0.5 ? C_AMB : ratio > 0.25 ? C_TEAL : C_LOW;
        slot.bellyMat.color.copy(col);
        slot.bellyMat.emissive.copy(col);
        const overheatBoost = tempsC && tempsC[m] >= 58 ? 0.55 : 0;
        slot.bellyMat.emissiveIntensity =
          0.25 + Math.min(0.9, ratio * 0.75) + overheatBoost;
      }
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

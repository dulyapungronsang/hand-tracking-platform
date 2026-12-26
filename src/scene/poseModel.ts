import * as THREE from 'three';
import { POSE_CONNECTIONS } from '../vision/drawOverlay';
import type { FusedPose3D } from '../vision/multiCameraFusion';

const POSE_HIDE_TIMEOUT_MS = 320;
const MIN_JOINT_VISIBILITY = 0.35;
const UP_AXIS = new THREE.Vector3(0, 1, 0);

/**
 * Renders a semi-transparent, visually subordinate 33-landmark 3D humanoid wireframe
 * skeleton (joints + limb/torso cylinders) so full-body context complements
 * the solid 3D hand rigs and grabbable cube without occluding them.
 */
export class PoseModelManager {
  private readonly rootGroup: THREE.Group;
  private readonly joints: THREE.Mesh[] = [];
  private readonly bones: THREE.Mesh[] = [];
  private readonly headRing: THREE.Mesh;

  private readonly unitSphereGeo: THREE.SphereGeometry;
  private readonly unitCylinderGeo: THREE.CylinderGeometry;
  private readonly headRingGeo: THREE.TorusGeometry;
  private readonly jointMat: THREE.MeshStandardMaterial;
  private readonly boneMat: THREE.MeshStandardMaterial;
  private readonly disposables: Array<{ dispose: () => void }> = [];

  private lastSeenMs = -Infinity;
  private readonly tmpA = new THREE.Vector3();
  private readonly tmpB = new THREE.Vector3();
  private readonly tmpDir = new THREE.Vector3();
  private readonly tmpMid = new THREE.Vector3();

  constructor(scene: THREE.Scene) {
    this.rootGroup = new THREE.Group();
    this.rootGroup.visible = false;
    scene.add(this.rootGroup);

    this.unitSphereGeo = new THREE.SphereGeometry(1, 10, 8);
    this.unitCylinderGeo = new THREE.CylinderGeometry(1, 1, 1, 8);
    this.headRingGeo = new THREE.TorusGeometry(0.085, 0.0045, 8, 24);

    this.jointMat = new THREE.MeshStandardMaterial({
      color: 0xa78bfa,
      emissive: 0x312e81,
      emissiveIntensity: 0.45,
      roughness: 0.5,
      transparent: true,
      opacity: 0.42,
      depthWrite: false,
    });

    this.boneMat = new THREE.MeshStandardMaterial({
      color: 0x818cf8,
      emissive: 0x1e1b4b,
      emissiveIntensity: 0.35,
      roughness: 0.55,
      transparent: true,
      opacity: 0.32,
      depthWrite: false,
    });

    this.disposables.push(
      this.unitSphereGeo,
      this.unitCylinderGeo,
      this.headRingGeo,
      this.jointMat,
      this.boneMat
    );

    for (let i = 0; i < 33; i++) {
      const mesh = new THREE.Mesh(this.unitSphereGeo, this.jointMat);
      const isTorsoOrShoulder =
        i === 11 || i === 12 || i === 23 || i === 24;
      const radius = i === 0 ? 0.014 : isTorsoOrShoulder ? 0.013 : 0.0095;
      mesh.scale.setScalar(radius);
      mesh.visible = false;
      this.rootGroup.add(mesh);
      this.joints.push(mesh);
    }

    for (let i = 0; i < POSE_CONNECTIONS.length; i++) {
      const mesh = new THREE.Mesh(this.unitCylinderGeo, this.boneMat);
      mesh.visible = false;
      this.rootGroup.add(mesh);
      this.bones.push(mesh);
    }

    this.headRing = new THREE.Mesh(this.headRingGeo, this.boneMat);
    this.headRing.visible = false;
    this.rootGroup.add(this.headRing);
  }

  ingestPose(pose: FusedPose3D | undefined, timestampMs: number): void {
    if (!pose || pose.landmarks3D.length < 33) return;
    this.lastSeenMs = timestampMs;

    const pts = pose.landmarks3D;

    for (let i = 0; i < 33; i++) {
      const pt = pts[i];
      const mesh = this.joints[i];
      if (!pt || pt.visibility < MIN_JOINT_VISIBILITY) {
        mesh.visible = false;
        continue;
      }
      mesh.visible = true;
      mesh.position.set(pt.x, pt.y, pt.z);
    }

    const boneRadius = 0.0062;
    for (let b = 0; b < POSE_CONNECTIONS.length; b++) {
      const [aIdx, bIdx] = POSE_CONNECTIONS[b];
      const pa = pts[aIdx];
      const pb = pts[bIdx];
      const boneMesh = this.bones[b];

      if (
        !pa ||
        !pb ||
        pa.visibility < MIN_JOINT_VISIBILITY ||
        pb.visibility < MIN_JOINT_VISIBILITY
      ) {
        boneMesh.visible = false;
        continue;
      }

      this.tmpA.set(pa.x, pa.y, pa.z);
      this.tmpB.set(pb.x, pb.y, pb.z);
      this.tmpDir.subVectors(this.tmpB, this.tmpA);
      const len = this.tmpDir.length();
      if (len < 1e-4) {
        boneMesh.visible = false;
        continue;
      }

      boneMesh.visible = true;
      this.tmpMid.addVectors(this.tmpA, this.tmpB).multiplyScalar(0.5);
      boneMesh.position.copy(this.tmpMid);
      boneMesh.scale.set(boneRadius, len, boneRadius);
      this.tmpDir.divideScalar(len);
      boneMesh.quaternion.setFromUnitVectors(UP_AXIS, this.tmpDir);
    }

    // Subtle head halo around nose (#0) / ears (#7, #8)
    const nose = pts[0];
    const leftEar = pts[7];
    const rightEar = pts[8];
    if (
      nose &&
      leftEar &&
      rightEar &&
      nose.visibility >= MIN_JOINT_VISIBILITY
    ) {
      this.headRing.visible = true;
      this.headRing.position.set(
        (leftEar.x + rightEar.x + nose.x) / 3,
        (leftEar.y + rightEar.y + nose.y) / 3,
        (leftEar.z + rightEar.z + nose.z) / 3
      );
    } else {
      this.headRing.visible = false;
    }
  }

  updateVisibility(nowMs: number, enabled: boolean): void {
    if (!enabled || nowMs - this.lastSeenMs > POSE_HIDE_TIMEOUT_MS) {
      this.rootGroup.visible = false;
      return;
    }
    this.rootGroup.visible = true;
  }

  dispose(): void {
    for (const item of this.disposables) {
      item.dispose();
    }
    this.disposables.length = 0;
    this.rootGroup.removeFromParent();
  }
}

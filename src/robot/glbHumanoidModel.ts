import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import type { PdTorqueController } from './pdTorqueController';
import { JOINT_INDEX_BY_ID } from '../types/robot';

export type HumanoidFramingMode = 'FULL_BODY' | 'UPPER_BODY';

export interface GlbLoadStatus {
  state: 'IDLE' | 'LOADING' | 'LOADED' | 'ERROR';
  sourceName: string;
  mappedBones: number;
  totalBones: number;
  errorMessage: string | null;
}

export const THREEJS_XBOT_URL =
  'https://threejs.org/examples/models/gltf/Xbot.glb';

const TARGET_HEIGHT_M = 1.7;

interface MappedBoneEntry {
  key: string;
  bone: THREE.Bone;
  restLocalQuat: THREE.Quaternion;
  restWorldQuat: THREE.Quaternion;
  restParentWorldQuat: THREE.Quaternion;
}

function normalizeBoneName(raw: string): string {
  return raw
    .toLowerCase()
    .replace(/^(mixamorig\d*|armature|cc_base|bip01|j_bip)?[:_.\-\s]*/g, '')
    .replace(/[^a-z0-9]/g, '');
}

const BONE_PATTERNS: ReadonlyArray<{ key: string; re: RegExp }> = [
  { key: 'hips', re: /^(hips|pelvis|root)$/ },
  { key: 'spine', re: /^spine$/ },
  { key: 'chest', re: /^(spine1|spine2|chest|upperchest)$/ },
  { key: 'neck', re: /^neck$/ },
  { key: 'head', re: /^head$/ },

  // Left arm
  { key: 'l_shoulder', re: /^(leftshoulder|lshoulder|shoulderl|leftclavicle|lclavicle)$/ },
  { key: 'l_upper_arm', re: /^(leftarm|leftupperarm|larm|lupperarm|upperarml)$/ },
  { key: 'l_forearm', re: /^(leftforearm|leftlowerarm|lforearm|llowerarm|forearml)$/ },
  { key: 'l_hand', re: /^(lefthand|lhand|handl|leftwrist)$/ },

  // Right arm
  { key: 'r_shoulder', re: /^(rightshoulder|rshoulder|shoulderr|rightclavicle|rclavicle)$/ },
  { key: 'r_upper_arm', re: /^(rightarm|rightupperarm|rarm|rupperarm|upperarmr)$/ },
  { key: 'r_forearm', re: /^(rightforearm|rightlowerarm|rforearm|rlowerarm|forearmr)$/ },
  { key: 'r_hand', re: /^(righthand|rhand|handr|rightwrist)$/ },

  // Left / Right Fingers (1..3)
  ...(['l', 'r'] as const).flatMap((s) => {
    const side = s === 'l' ? '(left|l)' : '(right|r)';
    return (['thumb', 'index', 'middle', 'ring', 'pinky'] as const).flatMap(
      (finger) =>
        ([1, 2, 3] as const).map((idx) => ({
          key: `${s}_${finger}${idx}`,
          re: new RegExp(`^${side}hand${finger}${idx}$|^${side}${finger}${idx}$`),
        }))
    );
  }),
];

/**
 * Real Rigged 3D Humanoid `.glb` Loader & Bind-Pose Safe Bone Retargeter.
 * Uses world-space bind-pose delta quaternions converted into each bone's parent
 * local space so Mixamo, Xbot, RPM, and VRM-derived rigs never twist inside-out.
 */
export class GlbHumanoidModel {
  public readonly root = new THREE.Group();
  public loaded = false;
  public status: GlbLoadStatus = {
    state: 'IDLE',
    sourceName: 'Fallback Mannequin',
    mappedBones: 0,
    totalBones: 0,
    errorMessage: null,
  };

  private readonly loader = new GLTFLoader();
  private modelGroup: THREE.Group | null = null;
  private activeObjectUrl: string | null = null;
  private readonly mapped = new Map<string, MappedBoneEntry>();
  private readonly legMeshes: THREE.Object3D[] = [];
  private framingMode: HumanoidFramingMode = 'FULL_BODY';
  private hipWorldY = 0.92;
  private onStatusChange?: (status: GlbLoadStatus) => void;

  // Reusable zero-GC scratch math pool
  private readonly tmpEuler = new THREE.Euler(0, 0, 0, 'XYZ');
  private readonly tmpDeltaWorld = new THREE.Quaternion();
  private readonly tmpTargetWorld = new THREE.Quaternion();
  private readonly tmpParentWorld = new THREE.Quaternion();
  private readonly tmpParentInv = new THREE.Quaternion();
  private readonly tmpTargetLocal = new THREE.Quaternion();

  constructor(
    parentScene: THREE.Object3D,
    onStatusChange?: (status: GlbLoadStatus) => void
  ) {
    this.onStatusChange = onStatusChange;
    this.root.visible = false;
    parentScene.add(this.root);
  }

  private emitStatus(next: GlbLoadStatus): void {
    this.status = next;
    this.onStatusChange?.(next);
  }

  public async loadFromUrl(url: string, label: string): Promise<boolean> {
    this.emitStatus({
      state: 'LOADING',
      sourceName: label,
      mappedBones: 0,
      totalBones: 0,
      errorMessage: null,
    });
    return new Promise<boolean>((resolve) => {
      this.loader.load(
        url,
        (gltf) => {
          this.installLoadedScene(gltf.scene, label, null);
          resolve(true);
        },
        undefined,
        () => {
          this.emitStatus({
            state: 'ERROR',
            sourceName: label,
            mappedBones: 0,
            totalBones: 0,
            errorMessage: `Unable to load ${label}. Drop a .glb file or click Upload .GLB.`,
          });
          resolve(false);
        }
      );
    });
  }

  public async loadFromFile(file: File): Promise<boolean> {
    const objectUrl = URL.createObjectURL(file);
    this.emitStatus({
      state: 'LOADING',
      sourceName: file.name,
      mappedBones: 0,
      totalBones: 0,
      errorMessage: null,
    });
    return new Promise<boolean>((resolve) => {
      this.loader.load(
        objectUrl,
        (gltf) => {
          this.installLoadedScene(gltf.scene, file.name, objectUrl);
          resolve(true);
        },
        undefined,
        () => {
          URL.revokeObjectURL(objectUrl);
          this.emitStatus({
            state: 'ERROR',
            sourceName: file.name,
            mappedBones: 0,
            totalBones: 0,
            errorMessage: `Failed to parse ${file.name}. Ensure it is a valid rigged .glb/.gltf.`,
          });
          resolve(false);
        }
      );
    });
  }

  private installLoadedScene(
    loadedScene: THREE.Group,
    sourceName: string,
    objectUrl: string | null
  ): void {
    this.clearCurrentModel();
    this.activeObjectUrl = objectUrl;

    // Measure bounding box and uniformly scale to 1.70m standing human height
    loadedScene.updateMatrixWorld(true);
    const box = new THREE.Box3().setFromObject(loadedScene);
    const size = new THREE.Vector3();
    const center = new THREE.Vector3();
    box.getSize(size);
    box.getCenter(center);

    const scale = size.y > 0.05 ? TARGET_HEIGHT_M / size.y : 1.0;
    loadedScene.scale.setScalar(scale);
    loadedScene.position.set(
      -center.x * scale,
      -box.min.y * scale,
      -center.z * scale
    );

    // Enable shadows + ensure reasonable PBR roughness/metalness visibility
    this.legMeshes.length = 0;
    let totalBones = 0;
    this.mapped.clear();

    loadedScene.updateMatrixWorld(true);

    loadedScene.traverse((obj) => {
      if (obj instanceof THREE.Mesh) {
        obj.castShadow = true;
        obj.receiveShadow = true;
        const nameLower = obj.name.toLowerCase();
        if (
          nameLower.includes('leg') ||
          nameLower.includes('foot') ||
          nameLower.includes('shoe') ||
          nameLower.includes('pant') ||
          nameLower.includes('lower')
        ) {
          this.legMeshes.push(obj);
        }
        const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
        for (const m of mats) {
          if (m instanceof THREE.MeshStandardMaterial) {
            m.envMapIntensity = 1.0;
            if (m.metalness > 0.8 && m.roughness < 0.15) {
              m.roughness = 0.25;
            }
            m.needsUpdate = true;
          }
        }
      }

      if (obj instanceof THREE.Bone) {
        totalBones++;
        const norm = normalizeBoneName(obj.name);
        for (const pat of BONE_PATTERNS) {
          if (!this.mapped.has(pat.key) && pat.re.test(norm)) {
            const restLocalQuat = obj.quaternion.clone();
            const restWorldQuat = new THREE.Quaternion();
            const restParentWorldQuat = new THREE.Quaternion();
            obj.getWorldQuaternion(restWorldQuat);
            if (obj.parent) obj.parent.getWorldQuaternion(restParentWorldQuat);
            this.mapped.set(pat.key, {
              key: pat.key,
              bone: obj,
              restLocalQuat,
              restWorldQuat,
              restParentWorldQuat,
            });
            break;
          }
        }
      }
    });

    const hipsEntry = this.mapped.get('hips');
    if (hipsEntry) {
      const hp = new THREE.Vector3();
      hipsEntry.bone.getWorldPosition(hp);
      this.hipWorldY = hp.y;
    }

    this.modelGroup = loadedScene;
    this.root.add(loadedScene);
    this.loaded = true;
    this.setFramingMode(this.framingMode);

    this.emitStatus({
      state: 'LOADED',
      sourceName,
      mappedBones: this.mapped.size,
      totalBones,
      errorMessage: null,
    });
  }

  public setFramingMode(mode: HumanoidFramingMode): void {
    this.framingMode = mode;
    for (const lm of this.legMeshes) {
      lm.visible = mode === 'FULL_BODY';
    }
    if (this.modelGroup) {
      // Shift slightly downward in Upper-Body mode to seat waist cleanly on pedestal
      const baseOffset = mode === 'UPPER_BODY' ? -this.hipWorldY + 0.62 : 0;
      const box = new THREE.Box3().setFromObject(this.modelGroup);
      if (mode === 'FULL_BODY') {
        this.modelGroup.position.y -= box.min.y;
      } else {
        this.modelGroup.position.y = baseOffset;
      }
    }
  }

  /**
   * Bind-pose safe world-space delta retargeting from the 44-DOF PdTorqueController.
   */
  public syncFromController(controller: PdTorqueController): void {
    if (!this.loaded || !this.modelGroup) return;

    const getQ = (jointId: string): number => {
      const idx = JOINT_INDEX_BY_ID.get(jointId);
      if (idx === undefined) return 0;
      const val = controller.q[idx];
      return Number.isFinite(val) ? Math.max(-2.2, Math.min(2.2, val)) : 0;
    };

    const applyDelta = (key: string, rx: number, ry: number, rz: number) => {
      const entry = this.mapped.get(key);
      if (!entry) return;
      this.tmpEuler.set(rx, ry, rz, 'XYZ');
      this.tmpDeltaWorld.setFromEuler(this.tmpEuler);
      this.tmpTargetWorld
        .copy(this.tmpDeltaWorld)
        .multiply(entry.restWorldQuat);
      if (entry.bone.parent) {
        entry.bone.parent.getWorldQuaternion(this.tmpParentWorld);
        this.tmpParentInv.copy(this.tmpParentWorld).invert();
        this.tmpTargetLocal.copy(this.tmpParentInv).multiply(this.tmpTargetWorld);
      } else {
        this.tmpTargetLocal.copy(this.tmpTargetWorld);
      }
      if (
        Number.isFinite(this.tmpTargetLocal.x) &&
        Number.isFinite(this.tmpTargetLocal.y) &&
        Number.isFinite(this.tmpTargetLocal.z) &&
        Number.isFinite(this.tmpTargetLocal.w)
      ) {
        entry.bone.quaternion.slerp(this.tmpTargetLocal, 0.3);
      }
    };

    // Core spine & neck
    applyDelta('chest', getQ('spine_pitch') * 0.65, getQ('spine_yaw') * 0.65, getQ('spine_roll') * 0.65);
    applyDelta('head', getQ('neck_pitch'), getQ('neck_yaw'), getQ('neck_roll'));

    // Arms (L/R)
    for (const s of ['l', 'r'] as const) {
      applyDelta(
        `${s}_upper_arm`,
        getQ(`${s}_shoulder_pitch`),
        getQ(`${s}_shoulder_yaw`),
        getQ(`${s}_shoulder_roll`)
      );
      applyDelta(
        `${s}_forearm`,
        -getQ(`${s}_elbow_flex`),
        getQ(`${s}_forearm_pronation`),
        0
      );
      applyDelta(
        `${s}_hand`,
        getQ(`${s}_wrist_pitch`),
        getQ(`${s}_wrist_yaw`),
        0
      );

      // Fingers (1..3)
      const sign = s === 'l' ? 1 : -1;
      applyDelta(`${s}_thumb1`, getQ(`${s}_thumb_mcp_flex`) * 0.5, 0, sign * getQ(`${s}_thumb_cmc_abd`) * 0.5);
      applyDelta(`${s}_thumb2`, getQ(`${s}_thumb_mcp_flex`) * 0.6, 0, 0);
      applyDelta(`${s}_thumb3`, getQ(`${s}_thumb_ip_flex`), 0, 0);

      for (const f of ['index', 'middle', 'ring', 'pinky'] as const) {
        const mcp = getQ(`${s}_${f}_mcp_flex`);
        const pip = getQ(`${s}_${f}_pip_flex`);
        applyDelta(`${s}_${f}1`, mcp, 0, 0);
        applyDelta(`${s}_${f}2`, pip, 0, 0);
        applyDelta(`${s}_${f}3`, pip * 0.65, 0, 0);
      }
    }

    // CRITICAL: flush updated bone matrices so Three.js SkinnedMesh renders immediately!
    this.root.updateMatrixWorld(true);
  }

  public getMappedBoneWorldPosition(
    boneKey: string,
    outVec: THREE.Vector3
  ): boolean {
    const entry = this.mapped.get(boneKey);
    if (!entry) return false;
    entry.bone.getWorldPosition(outVec);
    return true;
  }

  public getMappedBoneWorldMatrix(
    boneKey: string,
    outMat: THREE.Matrix4
  ): boolean {
    const entry = this.mapped.get(boneKey);
    if (!entry) return false;
    entry.bone.updateWorldMatrix(true, false);
    outMat.copy(entry.bone.matrixWorld);
    return true;
  }

  private clearCurrentModel(): void {
    if (this.modelGroup) {
      this.modelGroup.traverse((obj) => {
        if (obj instanceof THREE.Mesh) {
          obj.geometry.dispose();
          const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
          for (const m of mats) {
            if (m instanceof THREE.MeshStandardMaterial) {
              m.map?.dispose();
              m.normalMap?.dispose();
              m.roughnessMap?.dispose();
              m.metalnessMap?.dispose();
            }
            m.dispose();
          }
        }
      });
      this.modelGroup.removeFromParent();
      this.modelGroup = null;
    }
    if (this.activeObjectUrl) {
      URL.revokeObjectURL(this.activeObjectUrl);
      this.activeObjectUrl = null;
    }
    this.mapped.clear();
    this.legMeshes.length = 0;
    this.loaded = false;
  }

  public dispose(): void {
    this.clearCurrentModel();
    this.root.removeFromParent();
  }
}

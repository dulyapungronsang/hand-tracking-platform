import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import type { FusedHand, FusedHandFrame } from '../vision/multiCameraFusion';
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
  restDirWorld: THREE.Vector3;
  localCurlAxis: THREE.Vector3;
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

  // Fingers (L/R x 15 phalanges)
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

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

function isFiniteQuat(q: THREE.Quaternion): boolean {
  return (
    Number.isFinite(q.x) &&
    Number.isFinite(q.y) &&
    Number.isFinite(q.z) &&
    Number.isFinite(q.w)
  );
}

/**
 * Exact Bind-Pose World-Vector Alignment (`setFromUnitVectors`) Humanoid Retargeter.
 * Measures every bone's true rest direction & finger curl axis at bind time so
 * T-Pose/A-Pose rigs (Xbot, Mixamo, RPM, VRM) track MediaPipe 3D pose naturally
 * without Euler-axis errors or inside-out elbows.
 */
export class GlbHumanoidModel {
  public readonly root = new THREE.Group();
  public loaded = false;
  public mirrorMode = true;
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

  // Optional zero-rest torso offset (captures user's relaxed posture)
  private neutralTorsoQuatInv = new THREE.Quaternion();
  private captureNeutralPending = false;

  // Zero-GC scratch math pool
  private readonly vA = new THREE.Vector3();
  private readonly vB = new THREE.Vector3();
  private readonly vC = new THREE.Vector3();
  private readonly vD = new THREE.Vector3();
  private readonly vE = new THREE.Vector3();
  private readonly vF = new THREE.Vector3();
  private readonly vG = new THREE.Vector3();
  private readonly vH = new THREE.Vector3();
  private readonly vI = new THREE.Vector3();
  private readonly vUp = new THREE.Vector3(0, 1, 0);
  private readonly qSwing = new THREE.Quaternion();
  private readonly qTwist = new THREE.Quaternion();
  private readonly qTargetWorld = new THREE.Quaternion();
  private readonly qParentWorld = new THREE.Quaternion();
  private readonly qParentInv = new THREE.Quaternion();
  private readonly qTargetLocal = new THREE.Quaternion();
  private readonly qCurl = new THREE.Quaternion();
  private readonly euler = new THREE.Euler(0, 0, 0, 'YXZ');
  private readonly matBasis = new THREE.Matrix4();
  private readonly qBasisLive = new THREE.Quaternion();

  constructor(
    parentScene: THREE.Object3D,
    onStatusChange?: (status: GlbLoadStatus) => void
  ) {
    this.loader.setCrossOrigin('anonymous');
    this.onStatusChange = onStatusChange;
    this.root.visible = false;
    parentScene.add(this.root);
  }

  private emitStatus(next: GlbLoadStatus): void {
    this.status = next;
    this.onStatusChange?.(next);
  }

  public setMirrorMode(mirror: boolean): void {
    this.mirrorMode = mirror;
  }

  public captureNeutralRestPose(): void {
    this.captureNeutralPending = true;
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
    this.neutralTorsoQuatInv.identity();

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
            if (m.metalness > 0.8 && m.roughness < 0.15) m.roughness = 0.25;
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
            obj.getWorldQuaternion(restWorldQuat);
            this.mapped.set(pat.key, {
              key: pat.key,
              bone: obj,
              restLocalQuat,
              restWorldQuat,
              restDirWorld: new THREE.Vector3(0, 1, 0),
              localCurlAxis: new THREE.Vector3(1, 0, 0),
            });
            break;
          }
        }
      }
    });

    // Auto-measure exact bind-pose bone direction vectors from child positions
    loadedScene.updateMatrixWorld(true);
    const childPairs: ReadonlyArray<[string, string]> = [
      ['spine', 'chest'],
      ['chest', 'neck'],
      ['neck', 'head'],
      ['l_upper_arm', 'l_forearm'],
      ['l_forearm', 'l_hand'],
      ['l_hand', 'l_middle1'],
      ['r_upper_arm', 'r_forearm'],
      ['r_forearm', 'r_hand'],
      ['r_hand', 'r_middle1'],
      ...(['l', 'r'] as const).flatMap((s) =>
        (['thumb', 'index', 'middle', 'ring', 'pinky'] as const).flatMap(
          (f): Array<[string, string]> => [
            [`${s}_${f}1`, `${s}_${f}2`],
            [`${s}_${f}2`, `${s}_${f}3`],
          ]
        )
      ),
    ];

    for (const [pKey, cKey] of childPairs) {
      const pEntry = this.mapped.get(pKey);
      const cEntry = this.mapped.get(cKey);
      if (!pEntry || !cEntry) continue;
      pEntry.bone.getWorldPosition(this.vA);
      cEntry.bone.getWorldPosition(this.vB);
      this.vC.subVectors(this.vB, this.vA);
      if (this.vC.lengthSq() > 1e-6) {
        pEntry.restDirWorld.copy(this.vC).normalize();
      }
    }

    // For distal tip bones (idx 3), inherit direction from sibling phalanx 2
    for (const s of ['l', 'r'] as const) {
      for (const f of ['thumb', 'index', 'middle', 'ring', 'pinky'] as const) {
        const e2 = this.mapped.get(`${s}_${f}2`);
        const e3 = this.mapped.get(`${s}_${f}3`);
        if (e2 && e3) e3.restDirWorld.copy(e2.restDirWorld);
      }
    }

    // Auto-detect exact local finger curl axis from bind palm normal
    for (const s of ['l', 'r'] as const) {
      const hand = this.mapped.get(`${s}_hand`);
      const idx1 = this.mapped.get(`${s}_index1`);
      const pnk1 = this.mapped.get(`${s}_pinky1`);
      const palmN = new THREE.Vector3(0, -1, 0);
      if (hand && idx1 && pnk1) {
        hand.bone.getWorldPosition(this.vA);
        idx1.bone.getWorldPosition(this.vB);
        pnk1.bone.getWorldPosition(this.vC);
        this.vD.subVectors(this.vB, this.vA);
        this.vE.subVectors(this.vC, this.vA);
        palmN.crossVectors(this.vD, this.vE);
        if (palmN.lengthSq() > 1e-6) {
          palmN.normalize();
          if (s === 'r') palmN.negate();
        } else {
          palmN.set(0, -1, 0);
        }
      }
      for (const f of ['thumb', 'index', 'middle', 'ring', 'pinky'] as const) {
        for (const k of [1, 2, 3] as const) {
          const entry = this.mapped.get(`${s}_${f}${k}`);
          if (!entry) continue;
          const worldAxis = this.vF
            .crossVectors(entry.restDirWorld, palmN);
          if (worldAxis.lengthSq() > 1e-6) {
            worldAxis.normalize();
            const invRest = this.qParentInv.copy(entry.restWorldQuat).invert();
            entry.localCurlAxis.copy(worldAxis).applyQuaternion(invRest).normalize();
          }
        }
      }
    }

    const hipsEntry = this.mapped.get('hips');
    if (hipsEntry) {
      hipsEntry.bone.getWorldPosition(this.vA);
      this.hipWorldY = this.vA.y;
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
      const box = new THREE.Box3().setFromObject(this.modelGroup);
      if (mode === 'FULL_BODY') {
        this.modelGroup.position.y -= box.min.y;
      } else {
        this.modelGroup.position.y = -this.hipWorldY + 0.62;
      }
    }
  }

  private alignBoneWorldDir(
    entry: MappedBoneEntry,
    liveDir: THREE.Vector3,
    alpha: number,
    twistPlaneNormal?: THREE.Vector3
  ): void {
    if (liveDir.lengthSq() < 1e-6) return;
    this.vF.copy(liveDir).normalize();
    this.qSwing.setFromUnitVectors(entry.restDirWorld, this.vF);
    this.qTargetWorld.copy(this.qSwing).multiply(entry.restWorldQuat);

    // Optional clamped elbow bend-plane twist stabilization
    if (twistPlaneNormal && twistPlaneNormal.lengthSq() > 1e-5) {
      const refAngle = Math.atan2(twistPlaneNormal.z, twistPlaneNormal.y);
      const clampedTwist = clamp(refAngle * 0.25, -0.5, 0.5);
      this.qTwist.setFromAxisAngle(this.vF, clampedTwist);
      this.qTargetWorld.premultiply(this.qTwist);
    }

    if (entry.bone.parent) {
      entry.bone.parent.getWorldQuaternion(this.qParentWorld);
      this.qParentInv.copy(this.qParentWorld).invert();
      this.qTargetLocal.copy(this.qParentInv).multiply(this.qTargetWorld);
    } else {
      this.qTargetLocal.copy(this.qTargetWorld);
    }

    if (isFiniteQuat(this.qTargetLocal)) {
      entry.bone.quaternion.slerp(this.qTargetLocal, alpha);
      entry.bone.updateWorldMatrix(false, false);
    }
  }

  /**
   * Drives `.glb` skeleton strictly top-down using bind-pose world-vector alignment.
   * Returns active drive source for the live pipeline diagnostic bar.
   */
  public syncFromController(
    controller: PdTorqueController,
    frame: FusedHandFrame | null = null,
    dtSec = 1 / 60,
    testWaveEnabled = false
  ): 'TEST_WAVE' | 'DIRECT_POSE' | 'HANDS_IK' | 'IDLE' {
    if (!this.loaded || !this.modelGroup) return 'IDLE';

    const dt = clamp(dtSec, 0.001, 0.05);
    const armAlpha = 1 - Math.exp(-15 * dt);
    const fingerAlpha = 1 - Math.exp(-22 * dt);

    if (testWaveEnabled) {
      this.syncFromPdAngles(controller, armAlpha, fingerAlpha);
      this.root.updateMatrixWorld(true);
      return 'TEST_WAVE';
    }

    const posePts = frame?.solvedBody?.landmarks3D ?? frame?.pose3D?.landmarks3D ?? null;
    const hasPose = Boolean(posePts && posePts.length >= 25);
    const hasHands = Boolean(frame?.hands && frame.hands.length > 0);
    if (!frame || (!hasPose && !hasHands)) {
      this.syncFromPdAngles(controller, armAlpha * 0.5, fingerAlpha * 0.5);
      this.root.updateMatrixWorld(true);
      return 'IDLE';
    }

    // FusedHandFrame landmarks are ALREADY in Three.js world space (+X right, +Y up, +Z toward viewer)
    // and ALREADY mirrored by the upstream camera mapper. Avoid double-negating X!
    const singleCamZScale = frame.activeCameraCount <= 1 ? 0.75 : 1.0;

    const readPosePt = (idx: number, out: THREE.Vector3) => {
      const p = posePts![idx];
      out.set(this.mirrorMode ? p.x : -p.x, p.y, p.z * singleCamZScale);
    };

    // 1. Torso & Spine (strictly right-handed orthonormal basis)
    if (hasPose) {
      readPosePt(11, this.vA);
      readPosePt(12, this.vB);
      readPosePt(23, this.vC);
      readPosePt(24, this.vD);

      const midSh = this.vE.addVectors(this.vA, this.vB).multiplyScalar(0.5);
      const midHp = this.vF.addVectors(this.vC, this.vD).multiplyScalar(0.5);
      const torsoUp = this.vG.subVectors(midSh, midHp);
      if (torsoUp.lengthSq() > 1e-4) {
        torsoUp.normalize();
        const right = this.vH.subVectors(this.vB, this.vA);
        if (right.lengthSq() > 1e-4) {
          right.normalize();
          const fwd = this.vI.crossVectors(right, torsoUp);
          if (fwd.lengthSq() > 1e-4) {
            fwd.normalize();
            right.crossVectors(torsoUp, fwd).normalize();
            this.matBasis.makeBasis(right, torsoUp, fwd);
            this.qBasisLive.setFromRotationMatrix(this.matBasis);
            if (this.captureNeutralPending) {
              this.neutralTorsoQuatInv.copy(this.qBasisLive).invert();
              this.captureNeutralPending = false;
            }
          }
        }
        const spineEntry = this.mapped.get('spine');
        if (spineEntry) {
          this.vG.applyQuaternion(this.neutralTorsoQuatInv);
          this.alignBoneWorldDir(spineEntry, this.vG, armAlpha * 0.6);
        }
      }
    }

    // 2. Neck & Head (from Face3D headPose preferred)
    const headEntry = this.mapped.get('head');
    if (headEntry && frame.face3D?.headPose?.quaternion) {
      const q = frame.face3D.headPose.quaternion;
      this.qTargetWorld.set(q[0], q[1], q[2], q[3]).normalize();
      this.euler.setFromQuaternion(this.qTargetWorld, 'YXZ');
      this.euler.set(
        clamp(this.euler.x, -0.7, 0.7),
        clamp(this.euler.y, -1.13, 1.13),
        clamp(this.euler.z, -0.52, 0.52)
      );
      this.qSwing.setFromEuler(this.euler);
      this.qTargetWorld.copy(this.qSwing).multiply(headEntry.restWorldQuat);
      if (headEntry.bone.parent) {
        headEntry.bone.parent.getWorldQuaternion(this.qParentWorld);
        this.qTargetLocal
          .copy(this.qParentWorld)
          .invert()
          .multiply(this.qTargetWorld);
      } else {
        this.qTargetLocal.copy(this.qTargetWorld);
      }
      if (isFiniteQuat(this.qTargetLocal)) {
        headEntry.bone.quaternion.slerp(this.qTargetLocal, armAlpha);
        headEntry.bone.updateWorldMatrix(false, false);
      }
    }

    // 3. Arms (UpperArm -> ForeArm top-down world vector alignment, zero GC)
    if (hasPose) {
      for (const side of ['l', 'r'] as const) {
        const shIdx = side === 'l' ? 11 : 12;
        const elIdx = side === 'l' ? 13 : 14;
        const wrIdx = side === 'l' ? 15 : 16;

        readPosePt(shIdx, this.vA);
        readPosePt(elIdx, this.vB);
        readPosePt(wrIdx, this.vC);

        this.vD.subVectors(this.vB, this.vA); // upperDir
        this.vE.subVectors(this.vC, this.vB); // foreDir
        const upperEntry = this.mapped.get(`${side}_upper_arm`);
        const foreEntry = this.mapped.get(`${side}_forearm`);

        let hasPlane = false;
        if (this.vD.lengthSq() > 1e-4 && this.vE.lengthSq() > 1e-4) {
          this.vG.copy(this.vD).normalize();
          this.vH.copy(this.vE).normalize();
          if (Math.abs(this.vG.dot(this.vH)) < 0.94) {
            this.vI.crossVectors(this.vG, this.vH).normalize();
            hasPlane = this.vI.lengthSq() > 1e-4;
          }
        }
        if (upperEntry) {
          this.alignBoneWorldDir(
            upperEntry,
            this.vD,
            armAlpha,
            hasPlane ? this.vI : undefined
          );
        }
        if (foreEntry) {
          this.alignBoneWorldDir(foreEntry, this.vE, armAlpha);
        }
      }
    }

    // 4. All 10 Fingers (orientation-invariant bend angles around bind-time curl axis)
    for (const hand of (frame.hands ?? []) as FusedHand[]) {
      if (!hand || hand.landmarks3D.length < 21) continue;
      const side = hand.handedness === 'Left' ? 'l' : 'r';
      const lm = hand.landmarks3D;

      const bendAngle = (i0: number, i1: number, i2: number): number => {
        this.vA.set(lm[i1].x - lm[i0].x, lm[i1].y - lm[i0].y, lm[i1].z - lm[i0].z);
        this.vB.set(lm[i2].x - lm[i1].x, lm[i2].y - lm[i1].y, lm[i2].z - lm[i1].z);
        if (this.vA.lengthSq() < 1e-6 || this.vB.lengthSq() < 1e-6) return 0;
        this.vA.normalize();
        this.vB.normalize();
        return clamp(Math.acos(clamp(this.vA.dot(this.vB), -1, 1)), 0, 1.55);
      };

      const applyPhalanx = (key: string, theta: number) => {
        const entry = this.mapped.get(key);
        if (!entry) return;
        this.qCurl.setFromAxisAngle(entry.localCurlAxis, theta);
        this.qTargetLocal.copy(entry.restLocalQuat).multiply(this.qCurl);
        if (isFiniteQuat(this.qTargetLocal)) {
          entry.bone.quaternion.slerp(this.qTargetLocal, fingerAlpha);
        }
      };

      applyPhalanx(`${side}_thumb1`, bendAngle(0, 1, 2) * 0.7);
      applyPhalanx(`${side}_thumb2`, bendAngle(1, 2, 3));
      applyPhalanx(`${side}_thumb3`, bendAngle(2, 3, 4));

      const defs: ReadonlyArray<[string, number, number, number, number]> = [
        ['index', 5, 6, 7, 8],
        ['middle', 9, 10, 11, 12],
        ['ring', 13, 14, 15, 16],
        ['pinky', 17, 18, 19, 20],
      ];
      for (const [fname, mcp, pip, dip, tip] of defs) {
        applyPhalanx(`${side}_${fname}1`, bendAngle(0, mcp, pip));
        applyPhalanx(`${side}_${fname}2`, bendAngle(mcp, pip, dip));
        applyPhalanx(`${side}_${fname}3`, bendAngle(pip, dip, tip));
      }

      // Hands-only arm alignment fallback when Pose is off-camera
      if (!hasPose) {
        const upperEntry = this.mapped.get(`${side}_upper_arm`);
        const foreEntry = this.mapped.get(`${side}_forearm`);
        const sign = side === 'l' ? 1 : -1;
        const w0 = lm[0];
        this.vC.set(w0.x - sign * 0.2, w0.y - 1.08, w0.z * 0.75 + 0.15);
        if (upperEntry) this.alignBoneWorldDir(upperEntry, this.vC, armAlpha);
        if (foreEntry) {
          this.vD.set(this.vC.x * 0.4, Math.max(0.1, this.vC.y + 0.35), 0.45);
          this.alignBoneWorldDir(foreEntry, this.vD, armAlpha);
        }
      }
    }

    this.root.updateMatrixWorld(true);
    return hasPose ? 'DIRECT_POSE' : 'HANDS_IK';
  }

  private syncFromPdAngles(
    controller: PdTorqueController,
    armAlpha: number,
    fingerAlpha: number
  ): void {
    const getQ = (id: string) => {
      const idx = JOINT_INDEX_BY_ID.get(id);
      if (idx === undefined) return 0;
      const v = controller.q[idx];
      return Number.isFinite(v) ? clamp(v, -2.1, 2.1) : 0;
    };

    for (const s of ['l', 'r'] as const) {
      const up = this.mapped.get(`${s}_upper_arm`);
      const fo = this.mapped.get(`${s}_forearm`);
      const sp = getQ(`${s}_shoulder_pitch`);
      const sr = getQ(`${s}_shoulder_roll`);
      const el = getQ(`${s}_elbow_flex`);
      const sign = s === 'l' ? 1 : -1;
      if (up) {
        this.vC.set(
          sign * Math.sin(Math.abs(sr) + 0.25),
          -Math.cos(sp),
          -Math.sin(sp)
        );
        this.alignBoneWorldDir(up, this.vC, armAlpha);
      }
      if (fo) {
        this.vD.set(
          sign * 0.15,
          -Math.cos(sp + el * 0.85),
          -Math.sin(sp + el * 0.85)
        );
        this.alignBoneWorldDir(fo, this.vD, armAlpha);
      }
      for (const f of ['index', 'middle', 'ring', 'pinky'] as const) {
        const mcp = getQ(`${s}_${f}_mcp_flex`);
        const pip = getQ(`${s}_${f}_pip_flex`);
        for (const [k, ang] of [[1, mcp], [2, pip], [3, pip * 0.65]] as const) {
          const entry = this.mapped.get(`${s}_${f}${k}`);
          if (!entry) continue;
          this.qCurl.setFromAxisAngle(entry.localCurlAxis, clamp(ang, 0, 1.5));
          this.qTargetLocal.copy(entry.restLocalQuat).multiply(this.qCurl);
          if (isFiniteQuat(this.qTargetLocal)) {
            entry.bone.quaternion.slerp(this.qTargetLocal, fingerAlpha);
          }
        }
      }
    }

    const head = this.mapped.get('head');
    if (head) {
      this.euler.set(getQ('neck_pitch'), getQ('neck_yaw'), getQ('neck_roll'));
      this.qSwing.setFromEuler(this.euler);
      this.qTargetWorld.copy(this.qSwing).multiply(head.restWorldQuat);
      if (head.bone.parent) {
        head.bone.parent.getWorldQuaternion(this.qParentWorld);
        this.qTargetLocal.copy(this.qParentWorld).invert().multiply(this.qTargetWorld);
      } else {
        this.qTargetLocal.copy(this.qTargetWorld);
      }
      if (isFiniteQuat(this.qTargetLocal)) {
        head.bone.quaternion.slerp(this.qTargetLocal, armAlpha);
      }
    }
    void this.vUp;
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

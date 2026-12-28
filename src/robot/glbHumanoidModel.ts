import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import type { FusedHand, FusedHandFrame } from '../vision/multiCameraFusion';
import type { PdTorqueController } from './pdTorqueController';

export type HumanoidFramingMode = 'FULL_BODY' | 'UPPER_BODY';

export type HumanoidDriveStatus =
  | 'POSE+HANDS'
  | 'HANDS_IK'
  | 'TEST_CYCLE'
  | 'STANDBY';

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
const TRACKING_TIMEOUT_MS = 400;
const MIN_POSE_VISIBILITY = 0.45;
const HIGH_CONF_POSE_VISIBILITY = 0.65;
const IN_FRAME_MIN_Y = 0.05;
const IN_FRAME_MAX_Y = 0.92;

interface MappedBoneEntry {
  key: string;
  bone: THREE.Bone;
  restLocalQuat: THREE.Quaternion;
  restWorldQuat: THREE.Quaternion;
  restDirWorld: THREE.Vector3;
  restFrontPerpWorld: THREE.Vector3;
  localCurlAxis: THREE.Vector3;
  localSplayAxis: THREE.Vector3;
}

interface HandBindBasis {
  restForwardW: THREE.Vector3;
  restPalmNormalW: THREE.Vector3;
  restSideW: THREE.Vector3;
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

  // Left arm (character anatomical left -> +X when facing +Z)
  { key: 'l_shoulder', re: /^(leftshoulder|lshoulder|shoulderl|leftclavicle|lclavicle)$/ },
  { key: 'l_upper_arm', re: /^(leftarm|leftupperarm|larm|lupperarm|upperarml)$/ },
  { key: 'l_forearm', re: /^(leftforearm|leftlowerarm|lforearm|llowerarm|forearml)$/ },
  { key: 'l_hand', re: /^(lefthand|lhand|handl|leftwrist)$/ },

  // Right arm (character anatomical right -> -X when facing +Z)
  { key: 'r_shoulder', re: /^(rightshoulder|rshoulder|shoulderr|rightclavicle|rclavicle)$/ },
  { key: 'r_upper_arm', re: /^(rightarm|rightupperarm|rarm|rupperarm|upperarmr)$/ },
  { key: 'r_forearm', re: /^(rightforearm|rightlowerarm|rforearm|rlowerarm|forearmr)$/ },
  { key: 'r_hand', re: /^(righthand|rhand|handr|rightwrist)$/ },

  // All 30 finger phalanges (Thumb/Index/Middle/Ring/Pinky 1..3)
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
 * Rig-Agnostic Bind-Pose World-Space Swing-Twist Humanoid Retargeter.
 * - Immune to 0.01 Mixamo/Xbot Armature root scaling (`getWorldQuaternion` / `getWorldPosition`)
 * - Auto-orients loaded `.glb` facing `+Z`, auto-scales to `1.70m`, grounded at `y = 0`
 * - Auto-measures bind `restDirWorld`, elbow bend-plane front vector, and anatomical inward finger curl axes
 * - Enforces all 5 physical pose invariants (Relaxed Arms, Mirror, Forward +Z Reach, Elbow Plane, Inward Finger Curl)
 * - Zero per-frame heap allocations
 */
export class GlbHumanoidModel {
  public readonly root = new THREE.Group();
  public loaded = false;
  public mirrorMode = true;
  public lastDriveStatus: HumanoidDriveStatus = 'STANDBY';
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
  private readonly handBindBasis: Record<'l' | 'r', HandBindBasis> = {
    l: {
      restForwardW: new THREE.Vector3(1, 0, 0),
      restPalmNormalW: new THREE.Vector3(0, -1, 0),
      restSideW: new THREE.Vector3(0, 0, -1),
    },
    r: {
      restForwardW: new THREE.Vector3(-1, 0, 0),
      restPalmNormalW: new THREE.Vector3(0, -1, 0),
      restSideW: new THREE.Vector3(0, 0, 1),
    },
  };
  private readonly armLengths: Record<'l' | 'r', { upper: number; fore: number }> = {
    l: { upper: 0.28, fore: 0.26 },
    r: { upper: 0.28, fore: 0.26 },
  };
  private readonly legMeshes: THREE.Object3D[] = [];
  private framingMode: HumanoidFramingMode = 'FULL_BODY';
  private hipWorldY = 0.92;
  private onStatusChange?: (status: GlbLoadStatus) => void;

  // Measured world-X arm chain ownership after facing +Z (NEVER guessed by bone name strings!)
  private viewerLeftSide: 'l' | 'r' = 'r';  // bone with worldPos.x < 0 (left side of screen)
  private viewerRightSide: 'l' | 'r' = 'l'; // bone with worldPos.x > 0 (right side of screen)

  // Neutral torso & head zero offsets + per-limb tracking timestamps
  private neutralTorsoQuatInv = new THREE.Quaternion();
  private neutralHeadPitchRad: number | null = null;
  private captureNeutralPending = false;
  private lastPoseSeenMs = -Infinity;
  private lastHandSeenMs: Record<'l' | 'r', number> = { l: -Infinity, r: -Infinity };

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
  private readonly vJ = new THREE.Vector3();
  private readonly vK = new THREE.Vector3();
  private readonly vShoulderW = new THREE.Vector3();
  private readonly vElbowW = new THREE.Vector3();
  private readonly vWristW = new THREE.Vector3();
  private readonly vPoseWristL = new THREE.Vector3();
  private readonly vPoseWristR = new THREE.Vector3();
  private readonly vPole = new THREE.Vector3();
  private readonly vPlusZ = new THREE.Vector3(0, 0, 1);
  private readonly vPlusY = new THREE.Vector3(0, 1, 0);
  private readonly qSwing = new THREE.Quaternion();
  private readonly qTwist = new THREE.Quaternion();
  private readonly qTargetWorld = new THREE.Quaternion();
  private readonly qParentWorld = new THREE.Quaternion();
  private readonly qParentInv = new THREE.Quaternion();
  private readonly qTargetLocal = new THREE.Quaternion();
  private readonly qCurl = new THREE.Quaternion();
  private readonly qSplay = new THREE.Quaternion();
  private readonly qBasisBind = new THREE.Quaternion();
  private readonly qBasisLive = new THREE.Quaternion();
  private readonly matBasisA = new THREE.Matrix4();
  private readonly matBasisB = new THREE.Matrix4();
  private readonly euler = new THREE.Euler(0, 0, 0, 'YXZ');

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
    this.neutralHeadPitchRad = null;
  }

  private sideXSign(side: 'l' | 'r'): 1 | -1 {
    return side === this.viewerRightSide ? 1 : -1;
  }

  /**
   * Prevents upper-arm direction from crossing inward through the chest/ribcage.
   */
  private clampUpperArmNoTorsoClip(side: 'l' | 'r', dir: THREE.Vector3): void {
    if (dir.lengthSq() < 1e-6) return;
    dir.normalize();
    const outSign = this.sideXSign(side); // -1 for viewerLeft (-X), +1 for viewerRight (+X)
    const inward = -dir.x * outSign;      // positive when pointing inward toward torso centerline
    const maxInward = dir.z < 0.35 ? 0.14 : 0.42;
    if (inward > maxInward) {
      dir.x = -outSign * maxInward;
      dir.normalize();
    }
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

  /**
   * Public helper also usable by unit tests to install any Three.js Group/rig.
   */
  public installLoadedScene(
    loadedScene: THREE.Group,
    sourceName: string,
    objectUrl: string | null
  ): void {
    this.clearCurrentModel();
    this.activeObjectUrl = objectUrl;
    this.neutralTorsoQuatInv.identity();
    this.neutralHeadPitchRad = null;

    // Ensure root sits at origin with identity rotation during bind-pose calibration
    const prevRootX = this.root.position.x;
    const prevRootY = this.root.position.y;
    const prevRootZ = this.root.position.z;
    this.root.position.set(0, 0, 0);
    this.root.quaternion.identity();

    // 1. Uniformly scale to 1.70m standing human height & center feet at (0, 0, 0)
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
    this.root.add(loadedScene);
    this.root.updateMatrixWorld(true);

    // 2. Discover & map bones + configure shadow/PBR material response
    this.legMeshes.length = 0;
    let totalBones = 0;
    this.mapped.clear();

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
            this.mapped.set(pat.key, {
              key: pat.key,
              bone: obj,
              restLocalQuat: obj.quaternion.clone(),
              restWorldQuat: new THREE.Quaternion(),
              restDirWorld: new THREE.Vector3(0, 1, 0),
              restFrontPerpWorld: new THREE.Vector3(0, 0, 1),
              localCurlAxis: new THREE.Vector3(1, 0, 0),
              localSplayAxis: new THREE.Vector3(0, 1, 0),
            });
            break;
          }
        }
      }
    });

    // 3. Auto-verify facing direction: character MUST face +Z (toward camera)
    const lArm0 = this.mapped.get('l_upper_arm');
    const rArm0 = this.mapped.get('r_upper_arm');
    const hips0 = this.mapped.get('hips');
    const chest0 = this.mapped.get('chest') ?? this.mapped.get('spine');
    if (lArm0 && rArm0 && hips0 && chest0) {
      lArm0.bone.getWorldPosition(this.vA);
      rArm0.bone.getWorldPosition(this.vB);
      hips0.bone.getWorldPosition(this.vC);
      chest0.bone.getWorldPosition(this.vD);
      const rightFromLeft = this.vE.subVectors(this.vB, this.vA).normalize();
      const upDir = this.vF.subVectors(this.vD, this.vC).normalize();
      const frontDir = this.vG.crossVectors(upDir, rightFromLeft);
      if (frontDir.lengthSq() > 1e-4 && frontDir.z < 0) {
        loadedScene.rotation.y += Math.PI;
        loadedScene.updateMatrixWorld(true);
        // Re-center XZ after 180° flip
        const b2 = new THREE.Box3().setFromObject(loadedScene);
        b2.getCenter(center);
        loadedScene.position.x -= center.x;
        loadedScene.position.z -= center.z;
        loadedScene.position.y -= b2.min.y;
      }
    }

    // 4. Cache FINAL scale-immune restWorldQuat & restDirWorld after facing alignment!
    this.root.updateMatrixWorld(true);

    // Strictly identify Viewer-Left (-X) vs Viewer-Right (+X) arm chains by actual world X position
    if (lArm0 && rArm0) {
      lArm0.bone.getWorldPosition(this.vA);
      rArm0.bone.getWorldPosition(this.vB);
      if (this.vA.x < this.vB.x) {
        this.viewerLeftSide = 'l';
        this.viewerRightSide = 'r';
      } else {
        this.viewerLeftSide = 'r';
        this.viewerRightSide = 'l';
      }
    } else {
      this.viewerLeftSide = 'r';
      this.viewerRightSide = 'l';
    }

    this.mapped.forEach((entry) => {
      entry.restLocalQuat.copy(entry.bone.quaternion);
      entry.bone.getWorldQuaternion(entry.restWorldQuat);
    });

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
      const dist = this.vC.length();
      if (dist > 1e-4) {
        pEntry.restDirWorld.copy(this.vC).divideScalar(dist);
        if (pKey === 'l_upper_arm') this.armLengths.l.upper = clamp(dist, 0.18, 0.42);
        else if (pKey === 'l_forearm') this.armLengths.l.fore = clamp(dist, 0.16, 0.38);
        else if (pKey === 'r_upper_arm') this.armLengths.r.upper = clamp(dist, 0.18, 0.42);
        else if (pKey === 'r_forearm') this.armLengths.r.fore = clamp(dist, 0.16, 0.38);
      }
    }

    // Inherit direction for distal phalanges (#3) from #2
    for (const s of ['l', 'r'] as const) {
      for (const f of ['thumb', 'index', 'middle', 'ring', 'pinky'] as const) {
        const e2 = this.mapped.get(`${s}_${f}2`);
        const e3 = this.mapped.get(`${s}_${f}3`);
        if (e2 && e3) e3.restDirWorld.copy(e2.restDirWorld);
      }
      // Upper arm bind-pose front perpendicular reference (+Z projected perpendicular to restDirWorld)
      const up = this.mapped.get(`${s}_upper_arm`);
      if (up) {
        const dotZ = up.restDirWorld.dot(this.vPlusZ);
        up.restFrontPerpWorld
          .copy(this.vPlusZ)
          .addScaledVector(up.restDirWorld, -dotZ);
        if (up.restFrontPerpWorld.lengthSq() > 1e-5) {
          up.restFrontPerpWorld.normalize();
        } else {
          up.restFrontPerpWorld.set(0, 1, 0);
        }
      }
    }

    // 5. Auto-detect exact anatomical outward palm normal & inward local finger curl axes
    // Universal Right-Hand Rule:
    //   Left hand:  normalize((pinky1 - hand) x (index1 - hand)) -> ALWAYS points OUT OF PALM!
    //   Right hand: normalize((index1 - hand) x (pinky1 - hand)) -> ALWAYS points OUT OF PALM!
    for (const s of ['l', 'r'] as const) {
      const hand = this.mapped.get(`${s}_hand`);
      const idx1 = this.mapped.get(`${s}_index1`);
      const mid1 = this.mapped.get(`${s}_middle1`);
      const pnk1 = this.mapped.get(`${s}_pinky1`);
      const palmN = new THREE.Vector3(0, -1, 0);
      const fwdW = new THREE.Vector3(s === 'l' ? 1 : -1, 0, 0);

      if (hand && idx1 && pnk1) {
        hand.bone.getWorldPosition(this.vA);
        idx1.bone.getWorldPosition(this.vB);
        pnk1.bone.getWorldPosition(this.vC);
        this.vD.subVectors(this.vB, this.vA); // hand -> index1
        this.vE.subVectors(this.vC, this.vA); // hand -> pinky1
        if (s === 'l') palmN.crossVectors(this.vE, this.vD);
        else palmN.crossVectors(this.vD, this.vE);

        if (palmN.lengthSq() > 1e-6) {
          palmN.normalize();
        } else {
          palmN.set(0, -1, 0);
        }

        if (mid1) {
          mid1.bone.getWorldPosition(this.vB);
          fwdW.subVectors(this.vB, this.vA);
          if (fwdW.lengthSq() > 1e-6) fwdW.normalize();
        } else if (hand.restDirWorld.lengthSq() > 1e-6) {
          fwdW.copy(hand.restDirWorld);
        }
      }

      // Orthonormalize bind hand basis
      const sideW = new THREE.Vector3().crossVectors(fwdW, palmN);
      if (sideW.lengthSq() > 1e-6) sideW.normalize();
      else sideW.set(0, 0, s === 'l' ? -1 : 1);
      palmN.crossVectors(sideW, fwdW).normalize();

      this.handBindBasis[s].restForwardW.copy(fwdW);
      this.handBindBasis[s].restPalmNormalW.copy(palmN);
      this.handBindBasis[s].restSideW.copy(sideW);

      for (const f of ['thumb', 'index', 'middle', 'ring', 'pinky'] as const) {
        for (const k of [1, 2, 3] as const) {
          const entry = this.mapped.get(`${s}_${f}${k}`);
          if (!entry) continue;
          // Positive angle around (restDirWorld x palmN) curls restDirWorld TOWARD palmN!
          this.vF.crossVectors(entry.restDirWorld, palmN);
          if (this.vF.lengthSq() > 1e-6) {
            this.vF.normalize();
            const invRest = this.qParentInv.copy(entry.restWorldQuat).invert();
            entry.localCurlAxis.copy(this.vF).applyQuaternion(invRest).normalize();
            entry.localSplayAxis.copy(palmN).applyQuaternion(invRest).normalize();
          }
        }
      }
    }

    if (hips0) {
      hips0.bone.getWorldPosition(this.vA);
      this.hipWorldY = this.vA.y;
    }

    this.modelGroup = loadedScene;
    this.loaded = true;
    this.setFramingMode(this.framingMode);
    this.root.position.set(prevRootX, prevRootY, prevRootZ);
    this.root.updateMatrixWorld(true);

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
      const prevY = this.root.position.y;
      this.root.position.y = 0;
      this.modelGroup.updateMatrixWorld(true);
      const box = new THREE.Box3().setFromObject(this.modelGroup);
      if (mode === 'FULL_BODY') {
        this.modelGroup.position.y -= box.min.y;
      } else {
        this.modelGroup.position.y = -this.hipWorldY + 0.62;
      }
      this.root.position.y = prevY;
    }
  }

  /**
   * Aligns `entry.restDirWorld` onto `liveDir` in world space with optional
   * elbow bend-plane axial twist stabilization, converting safely into parent local space.
   */
  private alignBoneWorldDir(
    entry: MappedBoneEntry,
    liveDir: THREE.Vector3,
    alpha: number,
    desiredElbowFront?: THREE.Vector3
  ): void {
    const lenSq = liveDir.lengthSq();
    if (!Number.isFinite(lenSq) || lenSq < 1e-6) return;

    this.vK.copy(liveDir).normalize();
    const dotRest = entry.restDirWorld.dot(this.vK);
    if (dotRest < -0.9995) {
      // Antiparallel guard: rotate 180° around +Z/+Y cleanly instead of arbitrary NaN flip
      const ortho = Math.abs(entry.restDirWorld.z) < 0.9 ? this.vPlusZ : this.vPlusY;
      this.vJ.crossVectors(entry.restDirWorld, ortho).normalize();
      this.qSwing.setFromAxisAngle(this.vJ, Math.PI);
    } else {
      this.qSwing.setFromUnitVectors(entry.restDirWorld, this.vK);
    }
    this.qTargetWorld.copy(this.qSwing).multiply(entry.restWorldQuat);

    // Smooth elbow bend-plane axial twist lock around liveDir (`this.vK`)
    if (desiredElbowFront && desiredElbowFront.lengthSq() > 1e-4) {
      this.vJ.copy(entry.restFrontPerpWorld).applyQuaternion(this.qSwing);
      // Project both into plane perpendicular to liveDir
      this.vJ.addScaledVector(this.vK, -this.vJ.dot(this.vK));
      this.vI.copy(desiredElbowFront).addScaledVector(this.vK, -desiredElbowFront.dot(this.vK));
      if (this.vJ.lengthSq() > 1e-4 && this.vI.lengthSq() > 1e-4) {
        this.vJ.normalize();
        this.vI.normalize();
        const cosT = clamp(this.vJ.dot(this.vI), -1, 1);
        const sinT = this.vH.crossVectors(this.vJ, this.vI).dot(this.vK);
        const twistAngle = clamp(Math.atan2(sinT, cosT), -1.35, 1.35);
        this.qTwist.setFromAxisAngle(this.vK, twistAngle);
        this.qTargetWorld.premultiply(this.qTwist);
      }
    }

    this.applyWorldQuatToBone(entry.bone, this.qTargetWorld, alpha);
  }

  private applyWorldQuatToBone(
    bone: THREE.Bone,
    targetWorldQuat: THREE.Quaternion,
    alpha: number
  ): void {
    if (bone.parent) {
      bone.parent.getWorldQuaternion(this.qParentWorld);
      this.qParentInv.copy(this.qParentWorld).invert();
      this.qTargetLocal.copy(this.qParentInv).multiply(targetWorldQuat);
    } else {
      this.qTargetLocal.copy(targetWorldQuat);
    }
    if (isFiniteQuat(this.qTargetLocal)) {
      bone.quaternion.slerp(this.qTargetLocal, alpha);
      bone.updateWorldMatrix(false, false);
    }
  }

  private applyStandbyArm(side: 'l' | 'r', alpha: number, fingerAlpha: number): void {
    const sign = this.sideXSign(side);
    const up = this.mapped.get(`${side}_upper_arm`);
    const fo = this.mapped.get(`${side}_forearm`);
    const ha = this.mapped.get(`${side}_hand`);

    if (up) {
      this.vA.set(sign * 0.14, -0.98, 0.08).normalize();
      this.vB.set(0, 0, 1);
      this.alignBoneWorldDir(up, this.vA, alpha, this.vB);
    }
    if (fo) {
      this.vA.set(sign * 0.06, -0.95, 0.28).normalize();
      this.alignBoneWorldDir(fo, this.vA, alpha);
    }
    if (ha) {
      ha.bone.quaternion.slerp(ha.restLocalQuat, alpha);
      ha.bone.updateWorldMatrix(false, false);
    }
    this.applyUniformFingerCurl(side, 0.18, fingerAlpha);
  }

  private applyUniformFingerCurl(
    side: 'l' | 'r',
    rad: number,
    fingerAlpha: number
  ): void {
    const theta = clamp(rad, 0, 1.55);
    for (const f of ['thumb', 'index', 'middle', 'ring', 'pinky'] as const) {
      for (const k of [1, 2, 3] as const) {
        const entry = this.mapped.get(`${side}_${f}${k}`);
        if (!entry) continue;
        const scale = f === 'thumb' ? 0.65 : 1.0;
        this.qCurl.setFromAxisAngle(entry.localCurlAxis, theta * scale);
        this.qTargetLocal.copy(entry.restLocalQuat).multiply(this.qCurl);
        if (isFiniteQuat(this.qTargetLocal)) {
          entry.bone.quaternion.slerp(this.qTargetLocal, fingerAlpha);
        }
      }
    }
  }

  /**
   * 4-Stage Automated Test Pose Cycle (10s loop) testing all 5 physical invariants
   * using the EXACT same bind-pose swing-twist solver as live webcam tracking:
   *  0.0–2.5s: Relaxed Arms Down (drops out of T-Pose)
   *  2.5–5.0s: Raise & Wave viewer-right arm (+X) + nod head
   *  5.0–7.5s: Reach Forward (+Z) & bend both elbows 90° upward
   *  7.5–10s : Open Hand -> Full Fist inward finger curl
   */
  private applyTestPoseCycle(
    nowMs: number,
    armAlpha: number,
    fingerAlpha: number
  ): void {
    const cycleSec = (nowMs * 0.001) % 10.0;
    const spine = this.mapped.get('spine');
    const head = this.mapped.get('head');
    if (spine) {
      this.vA.set(0, 1, 0);
      this.alignBoneWorldDir(spine, this.vA, armAlpha);
    }

    if (cycleSec < 2.5) {
      // Stage 0: Relaxed Arms Down
      if (head) this.applyHeadEuler(head, 0, 0, 0, armAlpha);
      this.applyStandbyArm('l', armAlpha, fingerAlpha);
      this.applyStandbyArm('r', armAlpha, fingerAlpha);
    } else if (cycleSec < 5.0) {
      // Stage 1: Wave viewer-right arm (robot 'l' at +X) + nod head
      const wave = Math.sin((cycleSec - 2.5) * 6.5);
      if (head) {
        this.applyHeadEuler(head, Math.sin(cycleSec * 3) * 0.2, 0.25 * wave, 0, armAlpha);
      }
      const lUp = this.mapped.get('l_upper_arm');
      const lFo = this.mapped.get('l_forearm');
      if (lUp) {
        this.vA.set(0.85, 0.45, 0.25).normalize();
        this.vB.set(0.1, 0.9, 0.4).normalize();
        this.alignBoneWorldDir(lUp, this.vA, armAlpha, this.vB);
      }
      if (lFo) {
        this.vA.set(0.2 + wave * 0.45, 0.92, 0.2).normalize();
        this.alignBoneWorldDir(lFo, this.vA, armAlpha);
      }
      this.applyUniformFingerCurl('l', 0.05, fingerAlpha);
      this.applyStandbyArm('r', armAlpha, fingerAlpha);
    } else if (cycleSec < 7.5) {
      // Stage 2: Forward Reach (+Z) + 90° Upward Elbow Bend on both arms
      if (head) this.applyHeadEuler(head, 0.08, 0, 0, armAlpha);
      for (const s of ['l', 'r'] as const) {
        const sign = s === 'l' ? 1 : -1;
        const up = this.mapped.get(`${s}_upper_arm`);
        const fo = this.mapped.get(`${s}_forearm`);
        if (up) {
          this.vA.set(sign * 0.15, -0.55, 0.82).normalize();
          this.vB.set(0, 1, 0);
          this.alignBoneWorldDir(up, this.vA, armAlpha, this.vB);
        }
        if (fo) {
          this.vA.set(sign * 0.05, 0.82, 0.57).normalize();
          this.alignBoneWorldDir(fo, this.vA, armAlpha);
        }
        this.applyUniformFingerCurl(s, 0.15, fingerAlpha);
      }
    } else {
      // Stage 3: Both forearms forward + Open Hand -> Full Inward Fist Curl
      const fistT = 0.5 - 0.5 * Math.cos(((cycleSec - 7.5) / 2.5) * Math.PI * 2);
      if (head) this.applyHeadEuler(head, 0.12, 0, 0, armAlpha);
      for (const s of ['l', 'r'] as const) {
        const sign = s === 'l' ? 1 : -1;
        const up = this.mapped.get(`${s}_upper_arm`);
        const fo = this.mapped.get(`${s}_forearm`);
        if (up) {
          this.vA.set(sign * 0.18, -0.88, 0.42).normalize();
          this.vB.set(0, 0.4, 0.9).normalize();
          this.alignBoneWorldDir(up, this.vA, armAlpha, this.vB);
        }
        if (fo) {
          this.vA.set(sign * 0.05, 0.12, 0.98).normalize();
          this.alignBoneWorldDir(fo, this.vA, armAlpha);
        }
        this.applyUniformFingerCurl(s, fistT * 1.45, fingerAlpha);
      }
    }
  }

  private applyHeadEuler(
    head: MappedBoneEntry,
    pitch: number,
    yaw: number,
    roll: number,
    alpha: number
  ): void {
    this.euler.set(
      clamp(pitch, -0.61, 0.61), // ±35°
      clamp(yaw, -1.05, 1.05),   // ±60°
      clamp(roll, -0.44, 0.44)   // ±25°
    );
    this.qSwing.setFromEuler(this.euler);
    this.qTargetWorld.copy(this.qSwing).multiply(head.restWorldQuat);
    this.applyWorldQuatToBone(head.bone, this.qTargetWorld, alpha);
  }

  /**
   * 2-Bone Analytical Arm IK with natural outward-downward elbow pole vector
   * (guaranteed outward from torso, never clipping into the chest).
   */
  private solveHandsOnlyArm(
    side: 'l' | 'r',
    wristTargetW: THREE.Vector3,
    armAlpha: number,
    poseElbowHintW?: THREE.Vector3
  ): void {
    const up = this.mapped.get(`${side}_upper_arm`);
    const fo = this.mapped.get(`${side}_forearm`);
    if (!up || !fo) return;

    up.bone.getWorldPosition(this.vShoulderW);
    const L1 = this.armLengths[side].upper;
    const L2 = this.armLengths[side].fore;

    this.vA.subVectors(wristTargetW, this.vShoulderW);
    const rawDist = this.vA.length();
    if (rawDist < 1e-4) return;

    const maxReach = (L1 + L2) * 0.98;
    const minReach = Math.abs(L1 - L2) + 0.04;
    const d = clamp(rawDist, minReach, maxReach);
    this.vA.divideScalar(rawDist); // unit S -> W

    // Law of cosines for shoulder bend angle inside (S, E, W) plane
    const cosA = clamp((L1 * L1 + d * d - L2 * L2) / (2 * L1 * d), -1, 1);
    const sinA = Math.sqrt(Math.max(0, 1 - cosA * cosA));

    // Natural outward-downward elbow pole: [-0.5, -0.7, -0.3] for viewerLeft, [+0.5, -0.7, -0.3] for viewerRight
    const outSign = this.sideXSign(side);
    this.vPole.set(outSign * 0.5, -0.7, -0.3).normalize();

    // Optionally blend with real in-frame Pose elbow hint while keeping pole strictly outward
    if (poseElbowHintW) {
      this.vH.subVectors(poseElbowHintW, this.vShoulderW);
      if (this.vH.lengthSq() > 1e-4) {
        this.vH.normalize();
        this.vPole.lerp(this.vH, 0.35).normalize();
        if (this.vPole.x * outSign < 0.2) {
          this.vPole.x = outSign * 0.25;
          this.vPole.normalize();
        }
      }
    }

    // Orthogonalize pole against S->W axis
    this.vB.copy(this.vPole).addScaledVector(this.vA, -this.vPole.dot(this.vA));
    if (this.vB.lengthSq() < 1e-4) {
      this.vB.set(outSign * 0.5, -0.86, 0).normalize();
    } else {
      this.vB.normalize();
    }

    // Elbow world position E = S + L1*(cosA * dir + sinA * poleOrtho)
    this.vElbowW
      .copy(this.vShoulderW)
      .addScaledVector(this.vA, L1 * cosA)
      .addScaledVector(this.vB, L1 * sinA);

    this.vC.subVectors(this.vElbowW, this.vShoulderW); // upperDir
    this.clampUpperArmNoTorsoClip(side, this.vC);
    this.vD.subVectors(wristTargetW, this.vElbowW);    // foreDir
    this.alignBoneWorldDir(up, this.vC, armAlpha, this.vD);
    this.alignBoneWorldDir(fo, this.vD, armAlpha);
  }

  /**
   * Drives the `.glb` skeleton directly from sanitized MediaPipe 3D pose + hands
   * in strict top-down parent-before-child order.
   */
  public syncFromController(
    _controller: PdTorqueController,
    frame: FusedHandFrame | null = null,
    dtSec = 1 / 60,
    testWaveEnabled = false,
    upstreamMirrored = true,
    nowMs = performance.now()
  ): HumanoidDriveStatus {
    if (!this.loaded || !this.modelGroup) {
      this.lastDriveStatus = 'STANDBY';
      return 'STANDBY';
    }

    const dt = clamp(dtSec, 0.001, 0.05);
    const armAlpha = 1 - Math.exp(-16 * dt);
    const fingerAlpha = 1 - Math.exp(-22 * dt);

    if (testWaveEnabled) {
      this.applyTestPoseCycle(nowMs, armAlpha, fingerAlpha);
      this.root.updateMatrixWorld(true);
      this.lastDriveStatus = 'TEST_CYCLE';
      return 'TEST_CYCLE';
    }

    const posePts = frame?.solvedBody?.landmarks3D ?? frame?.pose3D?.landmarks3D ?? null;
    const hasPose = Boolean(posePts && posePts.length >= 25);
    const hands = frame?.hands ?? [];

    if (hasPose) this.lastPoseSeenMs = nowMs;

    const singleCamZScale = (frame?.activeCameraCount ?? 1) <= 1 ? 0.72 : 1.0;
    const flipX = this.mirrorMode !== upstreamMirrored;

    // Convert upstream FusedHandFrame world point into robot-facing (+Z forward) coordinates:
    // Upstream Sandbox/Fusion puts reach-toward-camera into -Z when mirrored; negate Z so
    // reaching toward webcam reaches FORWARD (+Z) on the camera-facing humanoid!
    const toRobotPt = (
      p: { x: number; y: number; z: number },
      out: THREE.Vector3
    ) => {
      const rx = flipX ? -p.x : p.x;
      const ry = p.y;
      const rz = (upstreamMirrored ? -p.z : p.z) * singleCamZScale;
      out.set(rx, ry, rz);
    };

    const poseVis = (idx: number): number => {
      const pt = posePts?.[idx] as { visibility?: number } | undefined;
      return typeof pt?.visibility === 'number' ? pt.visibility : 1.0;
    };
    const poseNormY = (idx: number): number | null => {
      const pt = posePts?.[idx] as { normY?: number } | undefined;
      return typeof pt?.normY === 'number' ? pt.normY : null;
    };
    const isPosePointInFrame = (idx: number, minVis = HIGH_CONF_POSE_VISIBILITY): boolean => {
      if (poseVis(idx) < minVis) return false;
      const ny = poseNormY(idx);
      if (ny !== null && (ny < IN_FRAME_MIN_Y || ny > IN_FRAME_MAX_Y)) {
        return false;
      }
      return true;
    };

    // 1. Torso & Spine (Desk-Sitting Spine Guard: ignore off-frame/low-vis hips completely!)
    const spineEntry = this.mapped.get('spine');
    let hasVisibleShoulders = false;
    let poseMidShoulderY = 0;
    if (
      hasPose &&
      poseVis(11) >= MIN_POSE_VISIBILITY &&
      poseVis(12) >= MIN_POSE_VISIBILITY
    ) {
      toRobotPt(posePts![11], this.vA);
      toRobotPt(posePts![12], this.vB);
      hasVisibleShoulders = true;
      poseMidShoulderY = (this.vA.y + this.vB.y) * 0.5;
    }

    if (spineEntry) {
      const hipsReliable =
        hasVisibleShoulders &&
        isPosePointInFrame(23, HIGH_CONF_POSE_VISIBILITY) &&
        isPosePointInFrame(24, HIGH_CONF_POSE_VISIBILITY);

      if (hipsReliable) {
        toRobotPt(posePts![11], this.vA);
        toRobotPt(posePts![12], this.vB);
        toRobotPt(posePts![23], this.vC);
        toRobotPt(posePts![24], this.vD);
        this.vE.addVectors(this.vA, this.vB).multiplyScalar(0.5); // midSh
        this.vF.addVectors(this.vC, this.vD).multiplyScalar(0.5); // midHp
        this.vG.subVectors(this.vE, this.vF);
        if (this.vG.lengthSq() > 1e-4) {
          this.vG.normalize();
          if (this.captureNeutralPending) {
            this.qSwing.setFromUnitVectors(this.vPlusY, this.vG);
            this.neutralTorsoQuatInv.copy(this.qSwing).invert();
            this.captureNeutralPending = false;
          }
          this.vG.applyQuaternion(this.neutralTorsoQuatInv).normalize();
          // Clamp torso lean strictly to ±24° (sin 24° ≈ 0.406)
          const horiz = Math.hypot(this.vG.x, this.vG.z);
          if (horiz > 0.41) {
            const s = 0.41 / horiz;
            this.vG.set(this.vG.x * s, Math.max(0.91, this.vG.y), this.vG.z * s).normalize();
          }
          this.alignBoneWorldDir(spineEntry, this.vG, armAlpha * 0.65);
        }
      } else if (hasVisibleShoulders) {
        // Desk-sitting upright guard: keep spine strictly upright (+Y) with gentle lateral shoulder tilt (±18°)
        const plusXSh = this.vB.x >= this.vA.x ? this.vB : this.vA;
        const minusXSh = this.vB.x >= this.vA.x ? this.vA : this.vB;
        const shSpanX = Math.max(0.18, plusXSh.x - minusXSh.x);
        const tiltSin = clamp((minusXSh.y - plusXSh.y) / shSpanX, -0.31, 0.31); // ±18°
        this.vG.set(tiltSin, Math.sqrt(Math.max(0.01, 1 - tiltSin * tiltSin)), 0).normalize();
        this.alignBoneWorldDir(spineEntry, this.vG, armAlpha * 0.55);
      } else {
        this.alignBoneWorldDir(spineEntry, this.vPlusY, armAlpha * 0.4);
      }
    }

    // 2. Neck & Head (Auto-zeroed neutral pitch baseline so looking straight at webcam yields pitch ≈ 0°)
    const headEntry = this.mapped.get('head');
    if (headEntry) {
      if (frame?.face3D?.headPose?.quaternion) {
        const q = frame.face3D.headPose.quaternion;
        this.qTargetWorld.set(q[0], q[1], q[2], q[3]).normalize();
        this.euler.setFromQuaternion(this.qTargetWorld, 'YXZ');
        const rawPitch = this.euler.x;
        if (this.neutralHeadPitchRad === null && Math.abs(rawPitch) < 0.75) {
          this.neutralHeadPitchRad = rawPitch;
        }
        const pitch = rawPitch - (this.neutralHeadPitchRad ?? 0);
        const yawSign = this.mirrorMode ? -1 : 1;
        this.applyHeadEuler(
          headEntry,
          pitch,
          this.euler.y * yawSign,
          this.euler.z * yawSign,
          armAlpha
        );
      } else if (
        hasPose &&
        poseVis(0) >= MIN_POSE_VISIBILITY &&
        poseVis(7) >= MIN_POSE_VISIBILITY &&
        poseVis(8) >= MIN_POSE_VISIBILITY
      ) {
        toRobotPt(posePts![0], this.vA); // nose
        toRobotPt(posePts![7], this.vB); // ear L
        toRobotPt(posePts![8], this.vC); // ear R
        this.vD.addVectors(this.vB, this.vC).multiplyScalar(0.5);
        this.vE.subVectors(this.vA, this.vD);
        const yaw = Math.atan2(this.vE.x, Math.max(0.06, Math.abs(this.vE.z) + 0.1));
        const rawPitch = -Math.atan2(this.vE.y, Math.max(0.06, Math.abs(this.vE.z) + 0.1));
        if (this.neutralHeadPitchRad === null && Math.abs(rawPitch) < 0.75) {
          this.neutralHeadPitchRad = rawPitch;
        }
        const pitch = rawPitch - (this.neutralHeadPitchRad ?? 0);
        const plusXEar = this.vB.x >= this.vC.x ? this.vB : this.vC;
        const minusXEar = this.vB.x >= this.vC.x ? this.vC : this.vB;
        const earDiff = this.vF.subVectors(plusXEar, minusXEar);
        const roll = Math.atan2(earDiff.y, Math.max(0.06, Math.abs(earDiff.x)));
        this.applyHeadEuler(headEntry, pitch, yaw, roll, armAlpha * 0.8);
      } else if (nowMs - this.lastPoseSeenMs > TRACKING_TIMEOUT_MS) {
        this.applyHeadEuler(headEntry, 0, 0, 0, armAlpha * 0.4);
      }
    }

    // 3. Prepare Canonical Pose Arm Side Mapping (Viewer-Left -X -> viewerLeftSide, Viewer-Right +X -> viewerRightSide)
    const poseArmBySide: Record<
      'l' | 'r',
      { sh: number; el: number; wr: number } | null
    > = { l: null, r: null };
    const hasPoseWrist: Record<'l' | 'r', boolean> = { l: false, r: false };
    const poseElbowInFrame: Record<'l' | 'r', boolean> = { l: false, r: false };

    if (hasPose) {
      toRobotPt(posePts![11], this.vA);
      toRobotPt(posePts![12], this.vB);
      // Whichever shoulder sits on -X in Canonical Viewer-Screen Space drives viewerLeftSide; +X drives viewerRightSide!
      if (this.vA.x <= this.vB.x) {
        poseArmBySide[this.viewerLeftSide] = { sh: 11, el: 13, wr: 15 };
        poseArmBySide[this.viewerRightSide] = { sh: 12, el: 14, wr: 16 };
      } else {
        poseArmBySide[this.viewerLeftSide] = { sh: 12, el: 14, wr: 16 };
        poseArmBySide[this.viewerRightSide] = { sh: 11, el: 13, wr: 15 };
      }

      for (const s of ['l', 'r'] as const) {
        const a = poseArmBySide[s];
        if (!a) continue;
        poseElbowInFrame[s] = isPosePointInFrame(a.el, HIGH_CONF_POSE_VISIBILITY);
        if (isPosePointInFrame(a.wr, HIGH_CONF_POSE_VISIBILITY)) {
          toRobotPt(posePts![a.wr], this.vWristW);
          hasPoseWrist[s] = true;
          if (s === 'l') this.vPoseWristL.copy(this.vWristW);
          else this.vPoseWristR.copy(this.vWristW);
        }
      }
    }

    // 4. Detected Hands FIRST — High-Confidence Hand ALWAYS Overrides Noisy/Clipped Pose Wrist via 2-Bone IK!
    const armDrivenByHand: Record<'l' | 'r', boolean> = { l: false, r: false };
    const handDriven: Record<'l' | 'r', boolean> = { l: false, r: false };

    for (const hand of hands as FusedHand[]) {
      if (!hand || hand.landmarks3D.length < 21) continue;
      const lm = hand.landmarks3D;
      toRobotPt(lm[0], this.vWristW);

      // Strictly assign by Canonical Viewer-Screen X side when mirrorMode ON:
      // x < 0 (left side of PiP webcam) -> viewerLeftSide (-X arm), NEVER crosses to viewerRightSide!
      let side: 'l' | 'r';
      if (this.mirrorMode) {
        side = this.vWristW.x < 0 ? this.viewerLeftSide : this.viewerRightSide;
        if (handDriven[side]) side = side === 'l' ? 'r' : 'l';
      } else {
        side = hand.handedness === 'Left' ? 'l' : 'r';
        if (handDriven[side]) side = side === 'l' ? 'r' : 'l';
      }
      handDriven[side] = true;
      armDrivenByHand[side] = true;
      this.lastHandSeenMs[side] = nowMs;

      // Map detected hand wrist into Robot World Space relative to the robot's actual shoulder height
      const upEntry = this.mapped.get(`${side}_upper_arm`);
      const shoulderY = upEntry ? upEntry.bone.getWorldPosition(this.vShoulderW).y : 1.4;
      const targetX = clamp(this.vWristW.x * 0.72, -0.68, 0.68);
      const targetY = hasVisibleShoulders
        ? clamp(shoulderY + (this.vWristW.y - poseMidShoulderY) * 1.08, 0.78, shoulderY + 0.36)
        : clamp(shoulderY + (this.vWristW.y - 0.75) * 0.95, 0.78, shoulderY + 0.36);
      const targetZ = clamp(this.vWristW.z * 0.65 + 0.34, 0.12, 0.58);
      const mappedTarget = this.vG.set(targetX, targetY, targetZ);

      // Optional in-frame Pose elbow hint (ONLY when Pose elbow is genuinely inside the webcam frame)
      let elbowHint: THREE.Vector3 | undefined;
      const pArm = poseArmBySide[side];
      if (hasPose && pArm && poseElbowInFrame[side]) {
        toRobotPt(posePts![pArm.el], this.vI);
        elbowHint = this.vI;
      }

      this.solveHandsOnlyArm(side, mappedTarget, armAlpha, elbowHint);

      // Align Hand bone from live palm forward (#0->#9) + cross (#5->#17)
      const handEntry = this.mapped.get(`${side}_hand`);
      if (handEntry) {
        toRobotPt(lm[9], this.vA);
        toRobotPt(lm[5], this.vB);
        toRobotPt(lm[17], this.vC);
        this.vD.subVectors(this.vA, this.vWristW); // palmFwd
        this.vE.subVectors(this.vB, this.vWristW); // indexVec
        this.vF.subVectors(this.vC, this.vWristW); // pinkyVec
        if (this.vD.lengthSq() > 1e-5 && this.vE.lengthSq() > 1e-5 && this.vF.lengthSq() > 1e-5) {
          this.vD.normalize();
          if (side === 'l') this.vG.crossVectors(this.vF, this.vE);
          else this.vG.crossVectors(this.vE, this.vF);
          if (this.vG.lengthSq() > 1e-5) {
            this.vG.normalize(); // live palmNormal
            this.vH.crossVectors(this.vD, this.vG).normalize(); // live side
            this.vG.crossVectors(this.vH, this.vD).normalize();

            const bind = this.handBindBasis[side];
            this.matBasisA.makeBasis(bind.restForwardW, bind.restPalmNormalW, bind.restSideW);
            this.matBasisB.makeBasis(this.vD, this.vG, this.vH);
            this.qBasisBind.setFromRotationMatrix(this.matBasisA);
            this.qBasisLive.setFromRotationMatrix(this.matBasisB);
            this.qSwing.copy(this.qBasisLive).multiply(this.qBasisBind.invert());
            this.qTargetWorld.copy(this.qSwing).multiply(handEntry.restWorldQuat);
            this.applyWorldQuatToBone(handEntry.bone, this.qTargetWorld, armAlpha);
          }
        }
      }

      // Orientation-invariant anatomical bend angles for all 5 fingers
      const bendAngle = (i0: number, i1: number, i2: number): number => {
        this.vA.set(lm[i1].x - lm[i0].x, lm[i1].y - lm[i0].y, lm[i1].z - lm[i0].z);
        this.vB.set(lm[i2].x - lm[i1].x, lm[i2].y - lm[i1].y, lm[i2].z - lm[i1].z);
        if (this.vA.lengthSq() < 1e-6 || this.vB.lengthSq() < 1e-6) return 0;
        this.vA.normalize();
        this.vB.normalize();
        return clamp(Math.acos(clamp(this.vA.dot(this.vB), -1, 1)), 0, 1.55);
      };

      const applyPhalanx = (key: string, theta: number, splayRad = 0) => {
        const entry = this.mapped.get(key);
        if (!entry) return;
        this.qCurl.setFromAxisAngle(entry.localCurlAxis, theta);
        this.qTargetLocal.copy(entry.restLocalQuat).multiply(this.qCurl);
        if (Math.abs(splayRad) > 1e-3) {
          this.qSplay.setFromAxisAngle(entry.localSplayAxis, clamp(splayRad, -0.3, 0.3));
          this.qTargetLocal.multiply(this.qSplay);
        }
        if (isFiniteQuat(this.qTargetLocal)) {
          entry.bone.quaternion.slerp(this.qTargetLocal, fingerAlpha);
        }
      };

      applyPhalanx(`${side}_thumb1`, bendAngle(0, 1, 2) * 0.65);
      applyPhalanx(`${side}_thumb2`, bendAngle(1, 2, 3));
      applyPhalanx(`${side}_thumb3`, bendAngle(2, 3, 4));

      const fingerDefs: ReadonlyArray<[string, number, number, number, number]> = [
        ['index', 5, 6, 7, 8],
        ['middle', 9, 10, 11, 12],
        ['ring', 13, 14, 15, 16],
        ['pinky', 17, 18, 19, 20],
      ];
      for (const [fname, mcp, pip, dip, tip] of fingerDefs) {
        applyPhalanx(`${side}_${fname}1`, bendAngle(0, mcp, pip));
        applyPhalanx(`${side}_${fname}2`, bendAngle(mcp, pip, dip));
        applyPhalanx(`${side}_${fname}3`, bendAngle(pip, dip, tip));
      }
    }

    // 5. Pose-Driven Arms for sides WITHOUT a detected FusedHand (strictly require in-frame high-conf elbow!)
    const armDrivenByPose: Record<'l' | 'r', boolean> = { l: false, r: false };
    if (hasPose) {
      for (const side of ['l', 'r'] as const) {
        if (armDrivenByHand[side]) continue;
        const a = poseArmBySide[side];
        if (!a) continue;
        if (
          poseVis(a.sh) < HIGH_CONF_POSE_VISIBILITY ||
          !poseElbowInFrame[side]
        ) {
          continue;
        }
        toRobotPt(posePts![a.sh], this.vShoulderW);
        toRobotPt(posePts![a.el], this.vElbowW);
        this.vC.subVectors(this.vElbowW, this.vShoulderW); // liveUpperDirW
        this.clampUpperArmNoTorsoClip(side, this.vC);

        const hasWrist = hasPoseWrist[side];
        if (hasWrist) {
          toRobotPt(posePts![a.wr], this.vWristW);
          this.vD.subVectors(this.vWristW, this.vElbowW); // liveForeDirW
        } else {
          this.vD.copy(this.vC);
        }

        const upperEntry = this.mapped.get(`${side}_upper_arm`);
        const foreEntry = this.mapped.get(`${side}_forearm`);

        let bendFront: THREE.Vector3 | undefined;
        if (hasWrist && this.vC.lengthSq() > 1e-4 && this.vD.lengthSq() > 1e-4) {
          this.vE.copy(this.vC).normalize();
          this.vF.copy(this.vD).normalize();
          const dotUF = clamp(this.vE.dot(this.vF), -1, 1);
          if (dotUF < -0.848) {
            this.vF.addScaledVector(this.vE, -dotUF - 0.848).normalize();
          }
          if (Math.abs(dotUF) < 0.94) {
            bendFront = this.vF;
          }
        }

        if (upperEntry) {
          this.alignBoneWorldDir(upperEntry, this.vC, armAlpha, bendFront);
        }
        if (foreEntry && hasWrist) {
          this.alignBoneWorldDir(foreEntry, this.vD, armAlpha);
        }
        armDrivenByPose[side] = true;
      }
    }

    // 6. Graceful Standby Pose for untracked / off-frame arms (relaxed arms down at sides, NEVER T-Pose or X-cross!)
    for (const s of ['l', 'r'] as const) {
      if (!armDrivenByPose[s] && !armDrivenByHand[s]) {
        const lastLimbMs = Math.max(this.lastHandSeenMs[s], armDrivenByPose[s] ? nowMs : -Infinity);
        if (nowMs - lastLimbMs > TRACKING_TIMEOUT_MS || !hasPose) {
          this.applyStandbyArm(s, armAlpha * 0.5, fingerAlpha * 0.5);
        }
      }
    }

    this.root.updateMatrixWorld(true);

    const anyPoseArm = armDrivenByPose.l || armDrivenByPose.r;
    const anyHand = handDriven.l || handDriven.r;
    this.lastDriveStatus =
      anyPoseArm || (hasPose && anyHand)
        ? 'POSE+HANDS'
        : anyHand
          ? 'HANDS_IK'
          : 'STANDBY';
    return this.lastDriveStatus;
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

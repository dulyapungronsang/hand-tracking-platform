import * as THREE from 'three';
import { UPPER_BODY_JOINTS } from '../types/robot';
import type { FusedHandFrame } from '../vision/multiCameraFusion';
import type { PdTorqueController } from './pdTorqueController';
import { RobotKinematicsTree } from './robotKinematics';
import {
  GlbHumanoidModel,
  type GlbLoadStatus,
  type HumanoidDriveStatus,
  type HumanoidFramingMode,
} from './glbHumanoidModel';

const COLOR_LOW = new THREE.Color(0x22d3ee);  // Cyan < 40%
const COLOR_MID = new THREE.Color(0xf59e0b);  // Amber 40-80%
const COLOR_HIGH = new THREE.Color(0xf43f5e); // Crimson > 80% or limit

/**
 * Procedural Industrial Upper-Body Humanoid Robot Digital Twin in Three.js.
 * Uses matte slate/aluminum chassis links, machined joint cylinders, live torque
 * load rings, and an optional translucent cyan wireframe Target Ghost overlay.
 */
export class RobotModelManager {
  public readonly rootGroup: THREE.Group;
  public readonly glbHumanoid: GlbHumanoidModel;
  private readonly ghostGroup: THREE.Group;
  private readonly realGhostGroup: THREE.Group;
  private readonly studioPadGroup: THREE.Group;
  private readonly linkGroups: Record<string, THREE.Group> = {};
  private readonly ghostGroups: Record<string, THREE.Group> = {};
  private readonly realGhostGroups: Record<string, THREE.Group> = {};
  private readonly torqueRingMats: THREE.MeshStandardMaterial[] = [];
  private readonly shellMaterials: THREE.MeshStandardMaterial[] = [];
  private leftEyeReticle: THREE.Mesh | null = null;
  private rightEyeReticle: THREE.Mesh | null = null;
  private readonly ghostKinematics = new RobotKinematicsTree();
  private readonly realGhostKinematics = new RobotKinematicsTree();
  private readonly disposables: Array<{ dispose: () => void }> = [];
  private readonly tmpPos = new THREE.Vector3();
  private readonly tmpQuat = new THREE.Quaternion();
  private readonly tmpScale = new THREE.Vector3();

  constructor(
    scene: THREE.Scene,
    onGlbStatusChange?: (status: GlbLoadStatus) => void
  ) {
    this.rootGroup = new THREE.Group();
    this.rootGroup.visible = false;
    scene.add(this.rootGroup);

    this.glbHumanoid = new GlbHumanoidModel(scene, onGlbStatusChange);

    // Subtle grounded studio circular pad at y = 0 under the .glb humanoid
    this.studioPadGroup = new THREE.Group();
    this.studioPadGroup.visible = false;
    const padDiskGeo = new THREE.CylinderGeometry(0.62, 0.66, 0.016, 48);
    const padDiskMat = new THREE.MeshStandardMaterial({
      color: 0x1b202b,
      roughness: 0.78,
      metalness: 0.25,
    });
    const padDisk = new THREE.Mesh(padDiskGeo, padDiskMat);
    padDisk.position.y = -0.008;
    padDisk.receiveShadow = true;
    const padRimGeo = new THREE.RingGeometry(0.58, 0.615, 48);
    const padRimMat = new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.28,
      side: THREE.DoubleSide,
    });
    const padRim = new THREE.Mesh(padRimGeo, padRimMat);
    padRim.rotation.x = -Math.PI * 0.5;
    padRim.position.y = 0.002;
    this.studioPadGroup.add(padDisk, padRim);
    scene.add(this.studioPadGroup);
    this.disposables.push(padDiskGeo, padDiskMat, padRimGeo, padRimMat);

    this.ghostGroup = new THREE.Group();
    this.ghostGroup.visible = false;
    scene.add(this.ghostGroup);

    this.realGhostGroup = new THREE.Group();
    this.realGhostGroup.visible = false;
    scene.add(this.realGhostGroup);

    const chassisMat = new THREE.MeshStandardMaterial({
      color: 0x1e2430,
      roughness: 0.42,
      metalness: 0.65,
    });
    const alloyMat = new THREE.MeshStandardMaterial({
      color: 0x525d70,
      roughness: 0.28,
      metalness: 0.85,
    });
    const visorMat = new THREE.MeshStandardMaterial({
      color: 0x0b1120,
      roughness: 0.12,
      metalness: 0.9,
      emissive: 0x0ea5e9,
      emissiveIntensity: 0.65,
    });
    const ghostMat = new THREE.MeshBasicMaterial({
      color: 0x22d3ee,
      wireframe: true,
      transparent: true,
      opacity: 0.22,
      depthWrite: false,
    });
    const realGhostMat = new THREE.MeshBasicMaterial({
      color: 0xf59e0b,
      wireframe: true,
      transparent: true,
      opacity: 0.42,
      depthWrite: false,
    });
    this.shellMaterials.push(chassisMat, alloyMat);
    this.disposables.push(chassisMat, alloyMat, visorMat, ghostMat, realGhostMat);

    // Industrial pedestal anchored under pelvis
    const pedGeo = new THREE.CylinderGeometry(0.18, 0.24, 0.62, 24);
    const pedMesh = new THREE.Mesh(pedGeo, chassisMat);
    pedMesh.position.set(0, -0.34, 0);
    pedMesh.castShadow = true;
    pedMesh.receiveShadow = true;

    const pelvisLink = new THREE.Group();
    pelvisLink.matrixAutoUpdate = false;
    const pelvisGeo = new THREE.BoxGeometry(0.28, 0.11, 0.16);
    const pelvisMesh = new THREE.Mesh(pelvisGeo, alloyMat);
    pelvisMesh.castShadow = true;
    pelvisLink.add(pelvisMesh, pedMesh);
    this.rootGroup.add(pelvisLink);
    this.linkGroups.pelvis_link = pelvisLink;
    this.disposables.push(pedGeo, pelvisGeo);

    // Ghost pelvis holder
    const gPelvis = new THREE.Group();
    gPelvis.matrixAutoUpdate = false;
    this.ghostGroup.add(gPelvis);
    this.ghostGroups.pelvis_link = gPelvis;

    const rPelvis = new THREE.Group();
    rPelvis.matrixAutoUpdate = false;
    this.realGhostGroup.add(rPelvis);
    this.realGhostGroups.pelvis_link = rPelvis;

    // Reusable geometries for machined joints & limb links
    const ringGeo = new THREE.TorusGeometry(0.032, 0.0055, 8, 20);
    const smallRingGeo = new THREE.TorusGeometry(0.014, 0.0025, 6, 14);
    const cylGeo = new THREE.CylinderGeometry(0.04, 0.034, 1, 12);
    const handBoxGeo = new THREE.BoxGeometry(0.072, 0.088, 0.024);
    const chestGeo = new THREE.BoxGeometry(0.36, 0.36, 0.18);
    const clavicleGeo = new THREE.BoxGeometry(0.46, 0.06, 0.12);
    const headGeo = new THREE.BoxGeometry(0.15, 0.18, 0.16);
    const visorGeo = new THREE.BoxGeometry(0.12, 0.038, 0.025);
    this.disposables.push(
      ringGeo,
      smallRingGeo,
      cylGeo,
      handBoxGeo,
      chestGeo,
      clavicleGeo,
      headGeo,
      visorGeo
    );

    // Create one link group per joint spec
    for (let i = 0; i < UPPER_BODY_JOINTS.length; i++) {
      const spec = UPPER_BODY_JOINTS[i];
      const lg = new THREE.Group();
      lg.matrixAutoUpdate = false;

      const isMajor =
        spec.id.includes('shoulder') ||
        spec.id.includes('elbow') ||
        spec.id.includes('spine') ||
        spec.id.includes('neck') ||
        spec.id.includes('wrist');

      // Live torque load ring material
      const ringMat = new THREE.MeshStandardMaterial({
        color: 0x0f172a,
        emissive: 0x22d3ee,
        emissiveIntensity: 0.75,
        roughness: 0.3,
        metalness: 0.5,
      });
      this.torqueRingMats.push(ringMat);
      this.disposables.push(ringMat);

      const ringMesh = new THREE.Mesh(isMajor ? ringGeo : smallRingGeo, ringMat);
      if (spec.axis === 'x') ringMesh.rotation.y = Math.PI * 0.5;
      else if (spec.axis === 'y') ringMesh.rotation.x = Math.PI * 0.5;
      lg.add(ringMesh);

      // Attach sculpted industrial geometry to key links
      if (spec.linkName === 'chest_link') {
        const torso = new THREE.Mesh(chestGeo, chassisMat);
        torso.position.set(0, 0.2, 0);
        torso.castShadow = true;
        const clav = new THREE.Mesh(clavicleGeo, alloyMat);
        clav.position.set(0, 0.36, 0);
        clav.castShadow = true;
        lg.add(torso, clav);
      } else if (spec.linkName === 'head_link') {
        const head = new THREE.Mesh(headGeo, chassisMat);
        head.position.set(0, 0.1, 0);
        head.castShadow = true;
        const visor = new THREE.Mesh(visorGeo, visorMat);
        visor.position.set(0, 0.11, 0.082);
        const eyeGeo = new THREE.SphereGeometry(0.011, 10, 8);
        const eyeMat = new THREE.MeshBasicMaterial({ color: 0x38bdf8 });
        this.leftEyeReticle = new THREE.Mesh(eyeGeo, eyeMat);
        this.rightEyeReticle = new THREE.Mesh(eyeGeo, eyeMat);
        this.leftEyeReticle.position.set(0.032, 0.11, 0.098);
        this.rightEyeReticle.position.set(-0.032, 0.11, 0.098);
        this.disposables.push(eyeGeo, eyeMat);
        lg.add(head, visor, this.leftEyeReticle, this.rightEyeReticle);
      } else if (spec.linkName.endsWith('_upper_arm_link')) {
        const arm = new THREE.Mesh(cylGeo, chassisMat);
        arm.scale.set(0.95, spec.linkLengthM, 0.95);
        arm.position.set(0, -spec.linkLengthM * 0.5, 0);
        arm.castShadow = true;
        lg.add(arm);
      } else if (spec.linkName.endsWith('_elbow_link')) {
        const fore = new THREE.Mesh(cylGeo, alloyMat);
        fore.scale.set(0.78, 0.25, 0.78);
        fore.position.set(0, -0.125, 0);
        fore.castShadow = true;
        lg.add(fore);
      } else if (spec.linkName.endsWith('_wrist_link')) {
        const palm = new THREE.Mesh(handBoxGeo, chassisMat);
        palm.position.set(0, 0.044, 0);
        palm.castShadow = true;
        lg.add(palm);
      } else if (
        spec.linkName.includes('_thumb_') ||
        spec.linkName.includes('_index_') ||
        spec.linkName.includes('_middle_') ||
        spec.linkName.includes('_ring_') ||
        spec.linkName.includes('_pinky_')
      ) {
        if (!spec.linkName.endsWith('_knuckle')) {
          const seg = new THREE.Mesh(cylGeo, alloyMat);
          seg.scale.set(0.22, spec.linkLengthM, 0.22);
          seg.position.set(0, spec.linkLengthM * 0.5, 0);
          lg.add(seg);
        }
      }

      this.rootGroup.add(lg);
      this.linkGroups[spec.linkName] = lg;

      // Matching translucent cyan wireframe ghost links for major body parts
      const gg = new THREE.Group();
      gg.matrixAutoUpdate = false;
      if (spec.linkName === 'chest_link') {
        const gTorso = new THREE.Mesh(chestGeo, ghostMat);
        gTorso.position.set(0, 0.2, 0);
        gg.add(gTorso);
      } else if (spec.linkName === 'head_link') {
        const gHead = new THREE.Mesh(headGeo, ghostMat);
        gHead.position.set(0, 0.1, 0);
        gg.add(gHead);
      } else if (spec.linkName.endsWith('_upper_arm_link')) {
        const gArm = new THREE.Mesh(cylGeo, ghostMat);
        gArm.scale.set(1.0, spec.linkLengthM, 1.0);
        gArm.position.set(0, -spec.linkLengthM * 0.5, 0);
        gg.add(gArm);
      } else if (spec.linkName.endsWith('_elbow_link')) {
        const gFore = new THREE.Mesh(cylGeo, ghostMat);
        gFore.scale.set(0.82, 0.25, 0.82);
        gFore.position.set(0, -0.125, 0);
        gg.add(gFore);
      }
      this.ghostGroup.add(gg);
      this.ghostGroups[spec.linkName] = gg;

      // Matching translucent amber Real Hardware Ghost overlay (Phase 20)
      const rg = new THREE.Group();
      rg.matrixAutoUpdate = false;
      if (spec.linkName === 'chest_link') {
        const rTorso = new THREE.Mesh(chestGeo, realGhostMat);
        rTorso.position.set(0, 0.2, 0);
        rg.add(rTorso);
      } else if (spec.linkName === 'head_link') {
        const rHead = new THREE.Mesh(headGeo, realGhostMat);
        rHead.position.set(0, 0.1, 0);
        rg.add(rHead);
      } else if (spec.linkName.endsWith('_upper_arm_link')) {
        const rArm = new THREE.Mesh(cylGeo, realGhostMat);
        rArm.scale.set(1.04, spec.linkLengthM, 1.04);
        rArm.position.set(0, -spec.linkLengthM * 0.5, 0);
        rg.add(rArm);
      } else if (spec.linkName.endsWith('_elbow_link')) {
        const rFore = new THREE.Mesh(cylGeo, realGhostMat);
        rFore.scale.set(0.86, 0.25, 0.86);
        rFore.position.set(0, -0.125, 0);
        rg.add(rFore);
      }
      this.realGhostGroup.add(rg);
      this.realGhostGroups[spec.linkName] = rg;
    }
  }

  public syncFromController(
    controller: PdTorqueController,
    visible: boolean,
    showTargetGhost: boolean,
    baseX: number,
    baseY: number,
    baseZ: number,
    showRealHardwareGhost = false,
    frame: FusedHandFrame | null = null,
    dtSec = 1 / 60,
    testWaveEnabled = false,
    upstreamMirrored = true,
    nowMs = performance.now(),
    showStudioPad = true
  ): HumanoidDriveStatus {
    const useGlb = this.glbHumanoid.loaded;
    this.glbHumanoid.root.visible = visible && useGlb;
    this.studioPadGroup.visible = visible && useGlb && showStudioPad;
    this.rootGroup.visible = visible && !useGlb;
    this.ghostGroup.visible = visible && showTargetGhost && !useGlb;
    this.realGhostGroup.visible =
      visible &&
      showRealHardwareGhost &&
      controller.hardwareBridge.state !== 'DISCONNECTED' &&
      controller.hardwareBridge.lastFeedback !== null;
    if (!visible) return 'STANDBY';

    let driveStatus: HumanoidDriveStatus = 'STANDBY';
    if (useGlb) {
      this.glbHumanoid.root.position.set(baseX, 0, baseZ);
      this.studioPadGroup.position.set(baseX, 0, baseZ);
      driveStatus = this.glbHumanoid.syncFromController(
        controller,
        frame,
        dtSec,
        testWaveEnabled,
        upstreamMirrored,
        nowMs
      );
    } else {
      const hasPose = Boolean(
        (frame?.solvedBody?.landmarks3D?.length ??
          frame?.pose3D?.landmarks3D?.length ??
          0) >= 25
      );
      const hasHands = (frame?.hands?.length ?? 0) > 0;
      driveStatus = testWaveEnabled
        ? 'TEST_CYCLE'
        : hasPose
          ? 'POSE+HANDS'
          : hasHands
            ? 'HANDS_IK'
            : 'STANDBY';
    }

    controller.kinematics.setBasePosition(baseX, baseY, baseZ);
    const mats = controller.kinematics.linkWorldMatrices;

    for (const [linkName, group] of Object.entries(this.linkGroups)) {
      const m = mats[linkName];
      if (!m) continue;
      group.matrix.copy(m);
      group.matrixWorldNeedsUpdate = true;
    }

    if (this.leftEyeReticle && this.rightEyeReticle) {
      const gx = -Math.sin(controller.gazeNeck.eyeYawRad) * 0.022;
      const gy = -Math.sin(controller.gazeNeck.eyePitchRad) * 0.012;
      this.leftEyeReticle.position.set(0.032 + gx, 0.11 + gy, 0.098);
      this.rightEyeReticle.position.set(-0.032 + gx, 0.11 + gy, 0.098);
    }

    // Update live emissive torque rings in-place
    for (let i = 0; i < UPPER_BODY_JOINTS.length; i++) {
      const spec = UPPER_BODY_JOINTS[i];
      const ratio = Math.min(1, Math.abs(controller.torqueCmd[i]) / Math.max(0.01, spec.maxTorqueNm));
      const mat = this.torqueRingMats[i];
      if (controller.limitHit[i] || ratio > 0.8) {
        mat.emissive.copy(COLOR_HIGH);
        mat.emissiveIntensity = 1.1;
      } else if (ratio > 0.4) {
        mat.emissive.copy(COLOR_MID);
        mat.emissiveIntensity = 0.85;
      } else {
        mat.emissive.copy(COLOR_LOW);
        mat.emissiveIntensity = 0.65;
      }
    }

    if (showTargetGhost) {
      this.ghostKinematics.setBasePosition(baseX, baseY, baseZ);
      this.ghostKinematics.updateFK(controller.qTarget);
      const gmats = this.ghostKinematics.linkWorldMatrices;
      for (const [linkName, group] of Object.entries(this.ghostGroups)) {
        const gm = gmats[linkName];
        if (!gm) continue;
        gm.decompose(this.tmpPos, this.tmpQuat, this.tmpScale);
        group.matrix.copy(gm);
        group.matrixWorldNeedsUpdate = true;
      }
    }

    if (this.realGhostGroup.visible) {
      this.realGhostKinematics.setBasePosition(baseX, baseY, baseZ);
      this.realGhostKinematics.updateFK(controller.hardwareBridge.ghostQ);
      const rmats = this.realGhostKinematics.linkWorldMatrices;
      for (const [linkName, group] of Object.entries(this.realGhostGroups)) {
        const rm = rmats[linkName];
        if (!rm) continue;
        rm.decompose(this.tmpPos, this.tmpQuat, this.tmpScale);
        group.matrix.copy(rm);
        group.matrixWorldNeedsUpdate = true;
      }
    }

    return driveStatus;
  }

  public setXRayChassis(enabled: boolean): void {
    for (let i = 0; i < this.shellMaterials.length; i++) {
      const m = this.shellMaterials[i];
      m.transparent = enabled;
      m.opacity = enabled ? 0.25 : 1.0;
      m.depthWrite = !enabled;
      m.needsUpdate = true;
    }
  }

  public setFramingMode(mode: HumanoidFramingMode): void {
    this.glbHumanoid.setFramingMode(mode);
  }

  public dispose(): void {
    this.glbHumanoid.dispose();
    for (const d of this.disposables) {
      d.dispose();
    }
    this.disposables.length = 0;
    this.rootGroup.removeFromParent();
    this.ghostGroup.removeFromParent();
    this.realGhostGroup.removeFromParent();
    this.studioPadGroup.removeFromParent();
  }
}

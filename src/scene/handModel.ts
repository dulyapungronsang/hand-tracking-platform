import * as THREE from 'three';
import { HAND_CONNECTIONS } from '../vision/drawOverlay';
import type {
  DebugCameraPose,
  DebugGhostHand,
} from '../vision/multiCameraFusion';
import type { HandInteractionMode } from './grabController';
import type { HandSlotKey, MappedHand3D } from './handMapping';

const DEBUG_PALETTE = [
  0x34d399, // Emerald (Ref)
  0xf472b6, // Pink
  0xfbbf24, // Amber
  0xa78bfa, // Violet
  0x22d3ee, // Cyan
  0xfb7185, // Rose
];

interface DebugCameraFrustum {
  group: THREE.Group;
  frustumLines: THREE.LineSegments;
  frustumMat: THREE.LineBasicMaterial;
}

interface DebugGhostRig {
  group: THREE.Group;
  boneLines: THREE.LineSegments;
  bonePositions: Float32Array;
  jointPoints: THREE.Points;
  jointPositions: Float32Array;
  lineMat: THREE.LineBasicMaterial;
  pointMat: THREE.PointsMaterial;
}

const HAND_HIDE_TIMEOUT_MS = 150;
const MIN_HAND_BONE_M = 0.004;
const MAX_HAND_BONE_M = 0.14;
const FINGERTIP_SET = new Set([4, 8, 12, 16, 20]);
const UP_AXIS = new THREE.Vector3(0, 1, 0);

interface SingleHandRig {
  group: THREE.Group;
  joints: THREE.Mesh[];
  bones: THREE.Mesh[];
  palmMesh: THREE.Mesh;
  palmPositions: Float32Array;
  palmPosAttr: THREE.BufferAttribute;
  pinchMidpointMesh: THREE.Mesh;
  pinchBridgeMesh: THREE.Mesh;
  baseJointMat: THREE.MeshStandardMaterial;
  boneMat: THREE.MeshStandardMaterial;
  activeTipMat: THREE.MeshStandardMaterial;
  pinchOrbMat: THREE.MeshBasicMaterial;
  lastSeenMs: number;
}

/**
 * Procedural 3D hand rig manager rendering up to 2 hands with reusable
 * sphere joints, cylindrical bone segments, and pinch/grab visual feedback.
 */
export class HandModelManager {
  private readonly rootGroup: THREE.Group;
  private readonly debugGroup: THREE.Group;
  private readonly rigs: Record<HandSlotKey, SingleHandRig>;
  private readonly unitSphereGeo: THREE.SphereGeometry;
  private readonly unitCylinderGeo: THREE.CylinderGeometry;
  private readonly frustumGeo: THREE.BufferGeometry;
  private readonly axesGeo: THREE.BufferGeometry;
  private readonly axesMat: THREE.LineBasicMaterial;
  private readonly debugFrustums: DebugCameraFrustum[] = [];
  private readonly debugGhosts: DebugGhostRig[] = [];
  private readonly cameraColorIndex = new Map<string, number>();
  private readonly disposables: Array<{ dispose: () => void }> = [];

  private readonly tmpDir = new THREE.Vector3();
  private readonly tmpMid = new THREE.Vector3();
  private readonly tmpLocalCamOffset = new THREE.Matrix4();

  constructor(scene: THREE.Scene) {
    this.rootGroup = new THREE.Group();
    scene.add(this.rootGroup);

    this.debugGroup = new THREE.Group();
    this.debugGroup.visible = false;
    scene.add(this.debugGroup);

    this.unitSphereGeo = new THREE.SphereGeometry(1, 14, 12);
    this.unitCylinderGeo = new THREE.CylinderGeometry(1, 1, 1, 10);
    this.frustumGeo = this.createFrustumGeometry();
    this.axesGeo = this.createAxesGeometry();
    this.axesMat = new THREE.LineBasicMaterial({ vertexColors: true });

    // Local camera visual anchor: positioned in front of the local workspace facing +Z
    this.tmpLocalCamOffset.makeTranslation(0, 0.75, -0.78);

    this.disposables.push(
      this.unitSphereGeo,
      this.unitCylinderGeo,
      this.frustumGeo,
      this.axesGeo,
      this.axesMat
    );

    this.rigs = {
      Left: this.createHandRig(0x22d3ee, 0x0e7490),
      Right: this.createHandRig(0x38bdf8, 0x0369a1),
      Secondary: this.createHandRig(0xa78bfa, 0x6d28d9),
    };
  }

  private createFrustumGeometry(): THREE.BufferGeometry {
    const w = 0.075;
    const h = 0.055;
    const z = 0.12;
    const o = new THREE.Vector3(0, 0, 0);
    const tl = new THREE.Vector3(-w, h, z);
    const tr = new THREE.Vector3(w, h, z);
    const br = new THREE.Vector3(w, -h, z);
    const bl = new THREE.Vector3(-w, -h, z);

    const pts = [
      o, tl, o, tr, o, br, o, bl,
      tl, tr, tr, br, br, bl, bl, tl,
    ];
    return new THREE.BufferGeometry().setFromPoints(pts);
  }

  private createAxesGeometry(): THREE.BufferGeometry {
    const len = 0.09;
    const positions = new Float32Array([
      0, 0, 0, len, 0, 0,
      0, 0, 0, 0, len, 0,
      0, 0, 0, 0, 0, len,
    ]);
    const colors = new Float32Array([
      1, 0.25, 0.35, 1, 0.25, 0.35,
      0.2, 0.9, 0.45, 0.2, 0.9, 0.45,
      0.25, 0.65, 1, 0.25, 0.65, 1,
    ]);
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    return geo;
  }

  private getColorForCamera(cameraId: string, isReference: boolean): number {
    if (isReference) return DEBUG_PALETTE[0];
    let idx = this.cameraColorIndex.get(cameraId);
    if (idx === undefined) {
      idx = 1 + (this.cameraColorIndex.size % (DEBUG_PALETTE.length - 1));
      this.cameraColorIndex.set(cameraId, idx);
    }
    return DEBUG_PALETTE[idx];
  }

  private ensureFrustumSlot(index: number): DebugCameraFrustum {
    while (this.debugFrustums.length <= index) {
      const group = new THREE.Group();
      group.matrixAutoUpdate = false;
      const frustumMat = new THREE.LineBasicMaterial({
        color: 0x38bdf8,
        transparent: true,
        opacity: 0.85,
      });
      const frustumLines = new THREE.LineSegments(this.frustumGeo, frustumMat);
      const axesLines = new THREE.LineSegments(this.axesGeo, this.axesMat);
      group.add(frustumLines, axesLines);
      this.debugGroup.add(group);
      this.disposables.push(frustumMat);
      this.debugFrustums.push({ group, frustumLines, frustumMat });
    }
    return this.debugFrustums[index];
  }

  private ensureGhostSlot(index: number): DebugGhostRig {
    while (this.debugGhosts.length <= index) {
      const group = new THREE.Group();
      const bonePositions = new Float32Array(HAND_CONNECTIONS.length * 2 * 3);
      const boneGeo = new THREE.BufferGeometry();
      boneGeo.setAttribute(
        'position',
        new THREE.BufferAttribute(bonePositions, 3)
      );
      const lineMat = new THREE.LineBasicMaterial({
        color: 0xf472b6,
        transparent: true,
        opacity: 0.5,
        depthWrite: false,
      });
      const boneLines = new THREE.LineSegments(boneGeo, lineMat);

      const jointPositions = new Float32Array(21 * 3);
      const jointGeo = new THREE.BufferGeometry();
      jointGeo.setAttribute(
        'position',
        new THREE.BufferAttribute(jointPositions, 3)
      );
      const pointMat = new THREE.PointsMaterial({
        color: 0xf472b6,
        size: 0.011,
        transparent: true,
        opacity: 0.65,
        depthWrite: false,
      });
      const jointPoints = new THREE.Points(jointGeo, pointMat);

      group.add(boneLines, jointPoints);
      this.debugGroup.add(group);
      this.disposables.push(boneGeo, lineMat, jointGeo, pointMat);
      this.debugGhosts.push({
        group,
        boneLines,
        bonePositions,
        jointPoints,
        jointPositions,
        lineMat,
        pointMat,
      });
    }
    return this.debugGhosts[index];
  }

  private createHandRig(
    jointHex: number,
    boneHex: number
  ): SingleHandRig {
    const group = new THREE.Group();
    group.visible = false;
    this.rootGroup.add(group);

    const baseJointMat = new THREE.MeshStandardMaterial({
      color: jointHex,
      roughness: 0.35,
      metalness: 0.2,
    });
    const passiveTipMat = new THREE.MeshStandardMaterial({
      color: 0xe4e4e7,
      roughness: 0.3,
      metalness: 0.1,
    });
    const activeTipMat = new THREE.MeshStandardMaterial({
      color: 0xf4f4f5,
      emissive: 0x18181b,
      emissiveIntensity: 0.6,
      roughness: 0.25,
      metalness: 0.1,
    });
    const boneMat = new THREE.MeshStandardMaterial({
      color: boneHex,
      roughness: 0.45,
      metalness: 0.15,
    });
    const pinchOrbMat = new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.85,
    });

    this.disposables.push(
      baseJointMat,
      passiveTipMat,
      activeTipMat,
      boneMat,
      pinchOrbMat
    );

    const joints: THREE.Mesh[] = [];
    for (let i = 0; i < 21; i++) {
      const isPinchFingerTip = i === 4 || i === 8;
      const isPassiveTip = FINGERTIP_SET.has(i) && !isPinchFingerTip;
      const mat = isPinchFingerTip
        ? activeTipMat
        : isPassiveTip
          ? passiveTipMat
          : baseJointMat;

      const radius = i === 0 ? 0.011 : FINGERTIP_SET.has(i) ? 0.0085 : 0.0072;
      const mesh = new THREE.Mesh(this.unitSphereGeo, mat);
      mesh.scale.setScalar(radius);
      mesh.castShadow = true;
      group.add(mesh);
      joints.push(mesh);
    }

    const bones: THREE.Mesh[] = [];
    for (let i = 0; i < HAND_CONNECTIONS.length; i++) {
      const mesh = new THREE.Mesh(this.unitCylinderGeo, boneMat);
      mesh.castShadow = true;
      group.add(mesh);
      bones.push(mesh);
    }

    // Translucent anatomical palm volume skin connecting #0-#1-#5-#9-#13-#17
    const palmPositions = new Float32Array(4 * 3 * 3); // 4 triangles
    const palmGeo = new THREE.BufferGeometry();
    const palmPosAttr = new THREE.BufferAttribute(palmPositions, 3);
    palmPosAttr.setUsage(THREE.DynamicDrawUsage);
    palmGeo.setAttribute('position', palmPosAttr);
    const palmMat = new THREE.MeshStandardMaterial({
      color: boneHex,
      roughness: 0.55,
      metalness: 0.08,
      transparent: true,
      opacity: 0.42,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    const palmMesh = new THREE.Mesh(palmGeo, palmMat);
    group.add(palmMesh);
    this.disposables.push(palmGeo, palmMat);

    // Pinch midpoint orb & subtle pinch bridge cylinder between #4 and #8
    const pinchMidpointMesh = new THREE.Mesh(this.unitSphereGeo, pinchOrbMat);
    pinchMidpointMesh.visible = false;
    group.add(pinchMidpointMesh);

    const pinchBridgeMesh = new THREE.Mesh(this.unitCylinderGeo, pinchOrbMat);
    pinchBridgeMesh.visible = false;
    group.add(pinchBridgeMesh);

    return {
      group,
      joints,
      bones,
      palmMesh,
      palmPositions,
      palmPosAttr,
      pinchMidpointMesh,
      pinchBridgeMesh,
      baseJointMat,
      boneMat,
      activeTipMat,
      pinchOrbMat,
      lastSeenMs: -Infinity,
    };
  }

  ingestPacketHands(mappedHands: MappedHand3D[], packetTimestampMs: number): void {
    for (const hand of mappedHands) {
      const rig = this.rigs[hand.slotKey];
      rig.lastSeenMs = packetTimestampMs;
      rig.group.visible = true;

      // Update 21 joint spheres
      for (let i = 0; i < 21; i++) {
        rig.joints[i].position.copy(hand.joints[i]);
      }

      // Update translucent palm fan (#0-#1-#5, #0-#5-#9, #0-#9-#13, #0-#13-#17)
      const pp = rig.palmPositions;
      const tris: ReadonlyArray<readonly [number, number, number]> = [
        [0, 1, 5],
        [0, 5, 9],
        [0, 9, 13],
        [0, 13, 17],
      ];
      let ptr = 0;
      for (let t = 0; t < 4; t++) {
        const [a, b, c] = tris[t];
        const pa = hand.joints[a];
        const pb = hand.joints[b];
        const pc = hand.joints[c];
        pp[ptr++] = pa.x; pp[ptr++] = pa.y; pp[ptr++] = pa.z;
        pp[ptr++] = pb.x; pp[ptr++] = pb.y; pp[ptr++] = pb.z;
        pp[ptr++] = pc.x; pp[ptr++] = pc.y; pp[ptr++] = pc.z;
      }
      rig.palmPosAttr.needsUpdate = true;
      rig.palmMesh.geometry.computeVertexNormals();

      // Update 21 cylindrical bone segments
      const boneRadius = 0.0046;
      for (let b = 0; b < HAND_CONNECTIONS.length; b++) {
        const [startIdx, endIdx] = HAND_CONNECTIONS[b];
        const startPt = hand.joints[startIdx];
        const endPt = hand.joints[endIdx];
        const boneMesh = rig.bones[b];

        this.tmpDir.subVectors(endPt, startPt);
        const len = this.tmpDir.length();

        if (!Number.isFinite(len) || len < MIN_HAND_BONE_M || len > MAX_HAND_BONE_M) {
          boneMesh.visible = false;
          continue;
        }

        boneMesh.visible = true;
        this.tmpMid.addVectors(startPt, endPt).multiplyScalar(0.5);
        boneMesh.position.copy(this.tmpMid);
        boneMesh.scale.set(boneRadius, len, boneRadius);
        this.tmpDir.divideScalar(len);
        boneMesh.quaternion.setFromUnitVectors(UP_AXIS, this.tmpDir);
      }

      // Update pinch midpoint indicator & #4-#8 bridge
      const thumbTip = hand.joints[4];
      const indexTip = hand.joints[8];
      rig.pinchMidpointMesh.position.copy(hand.pinchMidpoint);

      const showReticle = hand.metricPinchDistance < 0.07;
      rig.pinchMidpointMesh.visible = showReticle;

      this.tmpDir.subVectors(indexTip, thumbTip);
      const pinchSpan = this.tmpDir.length();
      if (showReticle && pinchSpan > 1e-4) {
        rig.pinchBridgeMesh.visible = true;
        rig.pinchBridgeMesh.position.copy(hand.pinchMidpoint);
        rig.pinchBridgeMesh.scale.set(0.0018, pinchSpan, 0.0018);
        this.tmpDir.divideScalar(pinchSpan);
        rig.pinchBridgeMesh.quaternion.setFromUnitVectors(UP_AXIS, this.tmpDir);
      } else {
        rig.pinchBridgeMesh.visible = false;
      }
    }
  }

  updateFrameState(
    nowMs: number,
    handModes: Record<HandSlotKey, HandInteractionMode>
  ): void {
    for (const key of ['Left', 'Right', 'Secondary'] as const) {
      const rig = this.rigs[key];
      if (nowMs - rig.lastSeenMs > HAND_HIDE_TIMEOUT_MS) {
        rig.group.visible = false;
        continue;
      }

      const mode = handModes[key];
      if (mode === 'grabbing') {
        rig.activeTipMat.color.setHex(0x34d399);
        rig.activeTipMat.emissive.setHex(0x059669);
        rig.pinchOrbMat.color.setHex(0x34d399);
        rig.pinchOrbMat.opacity = 0.95;
        rig.pinchMidpointMesh.visible = true;
        rig.pinchMidpointMesh.scale.setScalar(0.0125);
        rig.joints[4].scale.setScalar(0.011);
        rig.joints[8].scale.setScalar(0.011);
      } else if (mode === 'pinching') {
        rig.activeTipMat.color.setHex(0xfbbf24);
        rig.activeTipMat.emissive.setHex(0xd97706);
        rig.pinchOrbMat.color.setHex(0xfbbf24);
        rig.pinchOrbMat.opacity = 0.9;
        rig.pinchMidpointMesh.visible = true;
        rig.pinchMidpointMesh.scale.setScalar(0.0105);
        rig.joints[4].scale.setScalar(0.0102);
        rig.joints[8].scale.setScalar(0.0102);
      } else {
        rig.activeTipMat.color.setHex(0xf4f4f5);
        rig.activeTipMat.emissive.setHex(0x18181b);
        rig.pinchOrbMat.color.setHex(0x38bdf8);
        rig.pinchOrbMat.opacity = 0.5;
        rig.pinchMidpointMesh.scale.setScalar(0.0065);
        rig.joints[4].scale.setScalar(0.0085);
        rig.joints[8].scale.setScalar(0.0085);
      }
    }
  }

  /**
   * Renders calibrated camera pose frustums/axes and translucent per-camera "ghost hands".
   */
  updateDebugCalibration(
    enabled: boolean,
    poses: readonly DebugCameraPose[],
    ghostHands: readonly DebugGhostHand[]
  ): void {
    if (!enabled) {
      this.debugGroup.visible = false;
      return;
    }

    this.debugGroup.visible = true;

    for (let i = 0; i < poses.length; i++) {
      const pose = poses[i];
      const slot = this.ensureFrustumSlot(i);
      const hex = this.getColorForCamera(pose.cameraId, pose.isReference);
      slot.frustumMat.color.setHex(hex);
      if (pose.isAruco) {
        slot.group.matrix.copy(pose.worldMatrix);
      } else {
        slot.group.matrix.multiplyMatrices(
          pose.worldMatrix,
          this.tmpLocalCamOffset
        );
      }
      slot.group.visible = true;
    }
    for (let i = poses.length; i < this.debugFrustums.length; i++) {
      this.debugFrustums[i].group.visible = false;
    }

    for (let g = 0; g < ghostHands.length; g++) {
      const ghost = ghostHands[g];
      const rig = this.ensureGhostSlot(g);
      const isRef = poses.some(
        (p) => p.cameraId === ghost.cameraId && p.isReference
      );
      const hex = this.getColorForCamera(ghost.cameraId, isRef);
      rig.lineMat.color.setHex(hex);
      rig.pointMat.color.setHex(hex);

      for (let j = 0; j < 21; j++) {
        const pt = ghost.joints[j];
        const base = j * 3;
        rig.jointPositions[base] = pt.x;
        rig.jointPositions[base + 1] = pt.y;
        rig.jointPositions[base + 2] = pt.z;
      }
      (
        rig.jointPoints.geometry.attributes.position as THREE.BufferAttribute
      ).needsUpdate = true;

      for (let b = 0; b < HAND_CONNECTIONS.length; b++) {
        const [aIdx, bIdx] = HAND_CONNECTIONS[b];
        const pa = ghost.joints[aIdx];
        const pb = ghost.joints[bIdx];
        const base = b * 6;
        rig.bonePositions[base] = pa.x;
        rig.bonePositions[base + 1] = pa.y;
        rig.bonePositions[base + 2] = pa.z;
        rig.bonePositions[base + 3] = pb.x;
        rig.bonePositions[base + 4] = pb.y;
        rig.bonePositions[base + 5] = pb.z;
      }
      (
        rig.boneLines.geometry.attributes.position as THREE.BufferAttribute
      ).needsUpdate = true;

      rig.group.visible = true;
    }
    for (let g = ghostHands.length; g < this.debugGhosts.length; g++) {
      this.debugGhosts[g].group.visible = false;
    }
  }

  setPlacement(offsetX: number, visible: boolean): void {
    this.rootGroup.position.x = offsetX;
    this.rootGroup.visible = visible;
    if (!visible) {
      this.debugGroup.visible = false;
    }
  }

  dispose(): void {
    for (const item of this.disposables) {
      item.dispose();
    }
    this.disposables.length = 0;
    this.rootGroup.removeFromParent();
    this.debugGroup.removeFromParent();
  }
}

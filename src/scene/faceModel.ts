import * as THREE from 'three';
import {
  ARKIT_BLENDSHAPE_NAMES,
  type FaceMode,
} from '../types/tracking';
import type { FusedFace3D, FusedPose3D } from '../vision/multiCameraFusion';
import type { SolvedBodyPose } from '../vision/wholeBodyIK';

const FACE_HIDE_TIMEOUT_MS = 320;
const FACE_MESH_COUNT = 478;

/**
 * Canonical facial contour edge indices for crisp 2D/3D wireframe overlays.
 */
export const FACE_CONTOUR_PAIRS: ReadonlyArray<readonly [number, number]> = [
  // Face oval
  [10, 338], [338, 297], [297, 332], [332, 284], [284, 251], [251, 389],
  [389, 356], [356, 454], [454, 323], [323, 361], [361, 288], [288, 397],
  [397, 365], [365, 379], [379, 378], [378, 400], [400, 377], [377, 152],
  [152, 148], [148, 176], [176, 149], [149, 150], [150, 136], [136, 172],
  [172, 58], [58, 132], [132, 93], [93, 234], [234, 127], [127, 162],
  [162, 21], [21, 54], [54, 103], [103, 67], [67, 109], [109, 10],
  // Left eyebrow
  [70, 63], [63, 105], [105, 66], [66, 107],
  // Right eyebrow
  [336, 296], [296, 334], [334, 293], [293, 300],
  // Left eye
  [33, 160], [160, 158], [158, 133], [133, 153], [153, 144], [144, 33],
  // Right eye
  [362, 385], [385, 387], [387, 263], [263, 373], [373, 380], [380, 362],
  // Left & Right iris rings (468..477)
  [469, 470], [470, 471], [471, 472], [472, 469],
  [474, 475], [475, 476], [476, 477], [477, 474],
  // Nose bridge & tip
  [168, 6], [6, 197], [197, 195], [195, 5], [5, 4], [4, 1],
  [98, 2], [2, 327],
  // Outer lips
  [61, 146], [146, 91], [91, 181], [181, 84], [84, 17], [17, 314],
  [314, 405], [405, 321], [321, 375], [375, 291], [291, 409], [409, 270],
  [270, 269], [269, 267], [267, 0], [0, 37], [37, 39], [39, 40], [40, 185], [185, 61],
  // Inner lips
  [78, 95], [95, 88], [88, 178], [178, 87], [87, 14], [14, 317],
  [317, 402], [402, 318], [318, 324], [324, 308], [308, 415], [415, 310],
  [310, 311], [311, 312], [312, 13], [13, 82], [82, 81], [81, 80], [80, 191], [191, 78],
];

// Cached blendshape index map for O(1) lookup without string allocations
const BS_IDX = Object.fromEntries(
  ARKIT_BLENDSHAPE_NAMES.map((name, i) => [name, i])
) as Record<(typeof ARKIT_BLENDSHAPE_NAMES)[number], number>;

/**
 * Dual-layer 3D Face Renderer:
 * 1. `PARAMETRIC_HEAD`: Stylized dark-tech 3D head rig driven by all key ARKit blendshapes.
 * 2. `MESH_478`: Zero-allocation pre-allocated `BufferGeometry` 478-point cloud + contour lines.
 */
export class FaceModelManager {
  private readonly rootGroup: THREE.Group;
  private readonly headGroup: THREE.Group;
  private readonly meshGroup: THREE.Group;

  // Articulated parametric head parts
  private readonly leftPupil: THREE.Mesh;
  private readonly rightPupil: THREE.Mesh;
  private readonly leftEyelidUpper: THREE.Mesh;
  private readonly rightEyelidUpper: THREE.Mesh;
  private readonly leftBrow: THREE.Mesh;
  private readonly rightBrow: THREE.Mesh;
  private readonly jawPivot: THREE.Group;
  private readonly mouthMesh: THREE.Mesh;

  // Pre-allocated zero-allocation 478-point mesh & contour buffers
  private readonly pointPositions = new Float32Array(FACE_MESH_COUNT * 3);
  private readonly pointGeo: THREE.BufferGeometry;
  private readonly pointAttr: THREE.BufferAttribute;
  private readonly linePositions = new Float32Array(FACE_CONTOUR_PAIRS.length * 6);
  private readonly lineGeo: THREE.BufferGeometry;
  private readonly lineAttr: THREE.BufferAttribute;

  private readonly disposables: Array<{ dispose: () => void }> = [];
  private lastSeenMs = -Infinity;
  private latestAnchor = new THREE.Vector3(0, 0.92, -0.35);
  private latestQuat = new THREE.Quaternion();
  private readonly targetAnchor = new THREE.Vector3(0, 0.92, -0.35);
  private readonly targetQuat = new THREE.Quaternion();

  constructor(scene: THREE.Scene) {
    this.rootGroup = new THREE.Group();
    this.rootGroup.visible = false;
    scene.add(this.rootGroup);

    this.headGroup = new THREE.Group();
    this.meshGroup = new THREE.Group();
    this.rootGroup.add(this.headGroup, this.meshGroup);

    // --- 1. Stylized Dark-Tech Parametric Head Rig ---
    const craniumGeo = new THREE.SphereGeometry(0.115, 24, 20);
    craniumGeo.scale(0.86, 1.08, 0.96);
    const craniumMat = new THREE.MeshStandardMaterial({
      color: 0x18181b,
      roughness: 0.42,
      metalness: 0.35,
      emissive: 0x090d16,
      emissiveIntensity: 0.4,
    });
    const craniumMesh = new THREE.Mesh(craniumGeo, craniumMat);
    this.headGroup.add(craniumMesh);

    const visorGeo = new THREE.BoxGeometry(0.165, 0.048, 0.032);
    const visorMat = new THREE.MeshStandardMaterial({
      color: 0x09090b,
      roughness: 0.15,
      metalness: 0.8,
      emissive: 0x0e7490,
      emissiveIntensity: 0.22,
    });
    const visorMesh = new THREE.Mesh(visorGeo, visorMat);
    visorMesh.position.set(0, 0.022, 0.095);
    this.headGroup.add(visorMesh);

    // Subtle nose ridge accent
    const noseGeo = new THREE.ConeGeometry(0.012, 0.042, 4);
    const noseMat = new THREE.MeshStandardMaterial({
      color: 0x27272a,
      roughness: 0.4,
      metalness: 0.4,
    });
    const noseMesh = new THREE.Mesh(noseGeo, noseMat);
    noseMesh.position.set(0, -0.008, 0.112);
    noseMesh.rotation.x = 0.28;
    this.headGroup.add(noseMesh);

    // Eyes (sclera + movable cyan iris/pupils + upper eyelids)
    const scleraGeo = new THREE.SphereGeometry(0.017, 14, 12);
    const scleraMat = new THREE.MeshBasicMaterial({ color: 0x0f172a });
    const pupilGeo = new THREE.SphereGeometry(0.0085, 12, 10);
    const pupilMat = new THREE.MeshBasicMaterial({ color: 0x22d3ee });
    const lidGeo = new THREE.BoxGeometry(0.036, 0.022, 0.018);
    const lidMat = new THREE.MeshStandardMaterial({
      color: 0x1e293b,
      roughness: 0.45,
      metalness: 0.3,
    });

    const createEye = (x: number) => {
      const socket = new THREE.Mesh(scleraGeo, scleraMat);
      socket.position.set(x, 0.024, 0.098);
      this.headGroup.add(socket);

      const pupil = new THREE.Mesh(pupilGeo, pupilMat);
      pupil.position.set(x, 0.024, 0.111);
      this.headGroup.add(pupil);

      const lid = new THREE.Mesh(lidGeo, lidMat);
      lid.position.set(x, 0.04, 0.106);
      this.headGroup.add(lid);

      return { pupil, lid };
    };

    const leftEye = createEye(-0.036);
    const rightEye = createEye(0.036);
    this.leftPupil = leftEye.pupil;
    this.rightPupil = rightEye.pupil;
    this.leftEyelidUpper = leftEye.lid;
    this.rightEyelidUpper = rightEye.lid;

    // Articulated eyebrows
    const browGeo = new THREE.BoxGeometry(0.042, 0.007, 0.012);
    const browMat = new THREE.MeshStandardMaterial({
      color: 0x38bdf8,
      emissive: 0x0284c7,
      emissiveIntensity: 0.55,
      roughness: 0.3,
    });
    this.leftBrow = new THREE.Mesh(browGeo, browMat);
    this.leftBrow.position.set(-0.036, 0.056, 0.104);
    this.rightBrow = new THREE.Mesh(browGeo, browMat);
    this.rightBrow.position.set(0.036, 0.056, 0.104);
    this.headGroup.add(this.leftBrow, this.rightBrow);

    // Animated jaw + mouth aperture
    this.jawPivot = new THREE.Group();
    this.jawPivot.position.set(0, -0.024, 0.04);
    this.headGroup.add(this.jawPivot);

    const chinGeo = new THREE.BoxGeometry(0.095, 0.052, 0.072);
    const chinMesh = new THREE.Mesh(chinGeo, craniumMat);
    chinMesh.position.set(0, -0.048, 0.016);
    this.jawPivot.add(chinMesh);

    const mouthGeo = new THREE.BoxGeometry(0.048, 0.01, 0.014);
    const mouthMat = new THREE.MeshStandardMaterial({
      color: 0x34d399,
      emissive: 0x10b981,
      emissiveIntensity: 0.65,
      roughness: 0.3,
    });
    this.mouthMesh = new THREE.Mesh(mouthGeo, mouthMat);
    this.mouthMesh.position.set(0, -0.052, 0.104);
    this.headGroup.add(this.mouthMesh);

    this.disposables.push(
      craniumGeo, craniumMat, visorGeo, visorMat, noseGeo, noseMat,
      scleraGeo, scleraMat, pupilGeo, pupilMat, lidGeo, lidMat,
      browGeo, browMat, chinGeo, mouthGeo, mouthMat
    );

    // --- 2. Pre-Allocated Zero-Allocation 478-Point Face Mesh & Contours ---
    this.pointGeo = new THREE.BufferGeometry();
    this.pointAttr = new THREE.BufferAttribute(this.pointPositions, 3);
    this.pointAttr.setUsage(THREE.DynamicDrawUsage);
    this.pointGeo.setAttribute('position', this.pointAttr);
    const pointMat = new THREE.PointsMaterial({
      color: 0x38bdf8,
      size: 0.0045,
      sizeAttenuation: true,
      transparent: true,
      opacity: 0.85,
    });
    const pointsObj = new THREE.Points(this.pointGeo, pointMat);
    this.meshGroup.add(pointsObj);

    this.lineGeo = new THREE.BufferGeometry();
    this.lineAttr = new THREE.BufferAttribute(this.linePositions, 3);
    this.lineAttr.setUsage(THREE.DynamicDrawUsage);
    this.lineGeo.setAttribute('position', this.lineAttr);
    const lineMat = new THREE.LineBasicMaterial({
      color: 0x34d399,
      transparent: true,
      opacity: 0.8,
    });
    const linesObj = new THREE.LineSegments(this.lineGeo, lineMat);
    this.meshGroup.add(linesObj);

    this.disposables.push(this.pointGeo, pointMat, this.lineGeo, lineMat);
  }

  ingestFace(
    face: FusedFace3D,
    pose: FusedPose3D | undefined,
    nowMs: number,
    solvedBody?: SolvedBodyPose
  ): void {
    this.lastSeenMs = nowMs;

    // Anchor head to solved neck/head root when Phase 14 IK is active
    if (
      solvedBody &&
      solvedBody.landmarks3D.length >= 1 &&
      pose &&
      pose.landmarks3D[0]?.visibility > 0.35
    ) {
      const hr = solvedBody.landmarks3D[0];
      this.targetAnchor.set(hr.x, hr.y, hr.z);
    } else if (pose && pose.landmarks3D.length >= 13 && pose.landmarks3D[0].visibility > 0.35) {
      const nose = pose.landmarks3D[0];
      this.targetAnchor.set(nose.x, nose.y, nose.z);
    } else {
      this.targetAnchor.set(
        face.headPose.position[0] * 0.45,
        0.9 + face.headPose.position[1] * 0.35,
        -0.38 + face.headPose.position[2] * 0.35
      );
    }

    this.targetQuat.set(
      face.headPose.quaternion[0],
      face.headPose.quaternion[1],
      face.headPose.quaternion[2],
      face.headPose.quaternion[3]
    ).normalize();

    this.latestAnchor.lerp(this.targetAnchor, 0.38);
    this.latestQuat.slerp(this.targetQuat, 0.38);

    this.headGroup.position.copy(this.latestAnchor);
    this.headGroup.quaternion.copy(this.latestQuat);

    // Drive articulated facial rig from the 52 ARKit blendshapes
    const bs = face.blendshapes;
    const g = (name: keyof typeof BS_IDX) => bs[BS_IDX[name]] ?? 0;

    // Eyelids & gaze
    const blinkL = Math.max(g('eyeBlinkLeft'), g('eyeSquintLeft') * 0.45);
    const blinkR = Math.max(g('eyeBlinkRight'), g('eyeSquintRight') * 0.45);
    this.leftEyelidUpper.scale.y = 0.25 + blinkL * 1.4;
    this.leftEyelidUpper.position.y = 0.04 - blinkL * 0.015;
    this.rightEyelidUpper.scale.y = 0.25 + blinkR * 1.4;
    this.rightEyelidUpper.position.y = 0.04 - blinkR * 0.015;

    const lookXL = (g('eyeLookOutLeft') - g('eyeLookInLeft')) * 0.008;
    const lookYL = (g('eyeLookUpLeft') - g('eyeLookDownLeft')) * 0.006;
    const lookXR = (g('eyeLookInRight') - g('eyeLookOutRight')) * 0.008;
    const lookYR = (g('eyeLookUpRight') - g('eyeLookDownRight')) * 0.006;
    this.leftPupil.position.set(-0.036 + lookXL, 0.024 + lookYL, 0.111);
    this.rightPupil.position.set(0.036 + lookXR, 0.024 + lookYR, 0.111);

    // Eyebrows
    const browUp = g('browInnerUp');
    const browDownL = g('browDownLeft');
    const browDownR = g('browDownRight');
    const browOutL = g('browOuterUpLeft');
    const browOutR = g('browOuterUpRight');
    this.leftBrow.position.y =
      0.056 + (browUp * 0.014 + browOutL * 0.008 - browDownL * 0.012);
    this.rightBrow.position.y =
      0.056 + (browUp * 0.014 + browOutR * 0.008 - browDownR * 0.012);
    this.leftBrow.rotation.z = (browUp - browDownL) * 0.35;
    this.rightBrow.rotation.z = -(browUp - browDownR) * 0.35;

    // Jaw & mouth expression
    const jawOpen = g('jawOpen');
    const smile = (g('mouthSmileLeft') + g('mouthSmileRight')) * 0.5;
    const pucker = g('mouthPucker');
    const funnel = g('mouthFunnel');

    this.jawPivot.rotation.x = jawOpen * 0.42;
    this.mouthMesh.scale.set(
      Math.max(0.45, 1 + smile * 0.48 - pucker * 0.5 - funnel * 0.28),
      Math.max(0.65, 1 + jawOpen * 3.1 + funnel * 1.4),
      1
    );
    this.mouthMesh.position.y = -0.052 - jawOpen * 0.012 + smile * 0.004;

    // In-place update of pre-allocated 478-point cloud + contour lines (ZERO allocations)
    if (face.landmarks3D && face.landmarks3D.length >= FACE_MESH_COUNT) {
      const lms = face.landmarks3D;
      for (let i = 0; i < FACE_MESH_COUNT; i++) {
        const pt = lms[i];
        const b = i * 3;
        this.pointPositions[b] = pt.x;
        this.pointPositions[b + 1] = pt.y;
        this.pointPositions[b + 2] = pt.z;
      }
      this.pointAttr.needsUpdate = true;

      for (let e = 0; e < FACE_CONTOUR_PAIRS.length; e++) {
        const [iA, iB] = FACE_CONTOUR_PAIRS[e];
        const pA = lms[iA];
        const pB = lms[iB];
        const off = e * 6;
        this.linePositions[off] = pA.x;
        this.linePositions[off + 1] = pA.y;
        this.linePositions[off + 2] = pA.z;
        this.linePositions[off + 3] = pB.x;
        this.linePositions[off + 4] = pB.y;
        this.linePositions[off + 5] = pB.z;
      }
      this.lineAttr.needsUpdate = true;
    }
  }

  setOffsetX(offsetX: number): void {
    this.rootGroup.position.x = offsetX;
  }

  updateFrameState(nowMs: number, faceMode: FaceMode): void {
    const fresh = nowMs - this.lastSeenMs <= FACE_HIDE_TIMEOUT_MS;
    if (!fresh || faceMode === 'OFF') {
      this.rootGroup.visible = false;
      return;
    }

    this.rootGroup.visible = true;
    this.headGroup.visible = faceMode === 'HEAD' || faceMode === 'BOTH';
    this.meshGroup.visible = faceMode === 'MESH_478' || faceMode === 'BOTH';
  }

  dispose(): void {
    for (const d of this.disposables) {
      d.dispose();
    }
    this.disposables.length = 0;
    this.rootGroup.removeFromParent();
  }
}

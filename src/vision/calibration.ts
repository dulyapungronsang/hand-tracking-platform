import * as THREE from 'three';
import { HandWorkspaceMapper } from '../scene/handMapping';
import type { RelayedHandFramePacket } from '../types/stream';
import type { CameraIntrinsics } from './arucoDetector';
import type { DistortionCoeffs } from './lensCalibration';

export type CalibrationMethod = 'PALM' | 'ARUCO' | 'CHARUCO_BA';

export interface ManualCalibrationTrim {
  offsetX: number;
  offsetY: number;
  offsetZ: number;
  yawDeg: number;
}

export const ZERO_CALIBRATION_TRIM: ManualCalibrationTrim = {
  offsetX: 0,
  offsetY: 0,
  offsetZ: 0,
  yawDeg: 0,
};

export interface CameraCalibration {
  cameraId: string;
  referenceCameraId: string;
  isReference: boolean;
  method?: CalibrationMethod;
  matrixElements: number[]; // 16-element column-major Three.js Matrix4
  intrinsics?: CameraIntrinsics;
  distortion?: DistortionCoeffs;
  reprojectionErrorPx?: number;
  markerSizeMeters?: number;
  residualErrorMeters: number;
  sampleCount: number;
  calibratedAt: number;
  trim: ManualCalibrationTrim;
}

export interface CalibrationSamplePair {
  transform: THREE.Matrix4;
  refAnchors: [THREE.Vector3, THREE.Vector3, THREE.Vector3, THREE.Vector3];
  camAnchors: [THREE.Vector3, THREE.Vector3, THREE.Vector3, THREE.Vector3];
}

export const CALIBRATION_MIN_SCORE = 0.7;
export const CALIBRATION_TARGET_SAMPLES = 20;
export const CALIBRATION_MIN_VALID_SAMPLES = 5;
export const CALIBRATION_DURATION_MS = 3000;

const PALM_ANCHOR_INDICES = [0, 5, 9, 17] as const;
const STORAGE_CAL_PREFIX = 'ht_phase5_cal:';
const STORAGE_REF_PREFIX = 'ht_phase5_ref:';
const Y_UP = new THREE.Vector3(0, 1, 0);

const tmpOrigin = new THREE.Vector3();
const tmpX = new THREE.Vector3();
const tmpY = new THREE.Vector3();
const tmpZ = new THREE.Vector3();
const tmpProj = new THREE.Vector3();
const tmpInvCam = new THREE.Matrix4();
const tmpTrimRot = new THREE.Matrix4();
const tmpTrimQuat = new THREE.Quaternion();
const tmpTransformed = new THREE.Vector3();

/**
 * Builds an orthonormal SE(3) palm frame Matrix4 from 21 mapped 3D hand joints:
 * - Origin: mean of (#0, #5, #9, #17)
 * - xAxis: normalized (#5 - #17)
 * - yAxis: (#9 - #0) orthogonalized against xAxis via Gram-Schmidt
 * - zAxis: xAxis x yAxis
 * Returns false if the hand is curled into a tight fist or degenerate.
 */
export function buildOrthonormalPalmFrame(
  joints: readonly THREE.Vector3[],
  outMatrix: THREE.Matrix4,
  outAnchors?: [THREE.Vector3, THREE.Vector3, THREE.Vector3, THREE.Vector3]
): boolean {
  if (joints.length < 21) return false;

  const p0 = joints[0];
  const p5 = joints[5];
  const p9 = joints[9];
  const p12 = joints[12];
  const p17 = joints[17];

  // Ensure hand is reasonably open (middle fingertip extended beyond middle MCP)
  const wristToMcp = p9.distanceTo(p0);
  const wristToTip = p12.distanceTo(p0);
  if (wristToMcp < 0.025 || wristToTip < wristToMcp * 1.15) {
    return false;
  }

  // Origin = mean(#0, #5, #9, #17)
  tmpOrigin
    .set(0, 0, 0)
    .add(p0)
    .add(p5)
    .add(p9)
    .add(p17)
    .multiplyScalar(0.25);

  // xAxis = normalize(#5 - #17)
  tmpX.subVectors(p5, p17);
  if (tmpX.lengthSq() < 6e-4) return false;
  tmpX.normalize();

  // yAxis = Gram-Schmidt orthogonalization of (#9 - #0) against xAxis
  tmpY.subVectors(p9, p0);
  const dotXY = tmpY.dot(tmpX);
  tmpProj.copy(tmpX).multiplyScalar(dotXY);
  tmpY.sub(tmpProj);
  if (tmpY.lengthSq() < 6e-4) return false;
  tmpY.normalize();

  // zAxis = xAxis x yAxis (guarantees right-handed det = +1 basis)
  tmpZ.crossVectors(tmpX, tmpY);
  if (tmpZ.lengthSq() < 1e-6) return false;
  tmpZ.normalize();

  outMatrix.makeBasis(tmpX, tmpY, tmpZ);
  outMatrix.setPosition(tmpOrigin);

  if (outAnchors) {
    for (let i = 0; i < 4; i++) {
      outAnchors[i].copy(joints[PALM_ANCHOR_INDICES[i]]);
    }
  }

  return true;
}

/**
 * Extracts a single open-palm Matrix4 from a camera's latest packet (if score >= 0.7).
 */
export function extractOpenPalmFrameFromPacket(
  packet: RelayedHandFramePacket,
  mapper: HandWorkspaceMapper,
  defaultAspect: number,
  outMatrix: THREE.Matrix4,
  outAnchors?: [THREE.Vector3, THREE.Vector3, THREE.Vector3, THREE.Vector3]
): boolean {
  if (packet.hands.length !== 1) return false;
  const hand = packet.hands[0];
  if (hand.score < CALIBRATION_MIN_SCORE) return false;

  const isMirrored =
    typeof packet.isMirrored === 'boolean' ? packet.isMirrored : true;
  const mapped = mapper.mapPacket(packet, isMirrored, defaultAspect, false);
  if (mapped.length !== 1) return false;

  return buildOrthonormalPalmFrame(mapped[0].joints, outMatrix, outAnchors);
}

/**
 * Computes per-sample rigid transform `T_camToRef = M_ref * invert(M_cam)`.
 */
export function computeSampleRigidTransform(
  mRef: THREE.Matrix4,
  mCam: THREE.Matrix4,
  outTransform: THREE.Matrix4
): THREE.Matrix4 {
  tmpInvCam.copy(mCam).invert();
  return outTransform.multiplyMatrices(mRef, tmpInvCam);
}

/**
 * Averages N rigid transform samples via hemisphere-aligned quaternion averaging
 * and centroid-locked optimal translation, returning CameraCalibration with RMS residual error.
 */
export function solveAverageCalibration(
  cameraId: string,
  referenceCameraId: string,
  samples: readonly CalibrationSamplePair[],
  existingTrim: ManualCalibrationTrim = ZERO_CALIBRATION_TRIM
): CameraCalibration | null {
  if (samples.length < CALIBRATION_MIN_VALID_SAMPLES) return null;

  const posTmp = new THREE.Vector3();
  const quatTmp = new THREE.Quaternion();
  const scaleTmp = new THREE.Vector3();

  let refQuat: THREE.Quaternion | null = null;
  let qx = 0;
  let qy = 0;
  let qz = 0;
  let qw = 0;

  const meanRefCentroid = new THREE.Vector3();
  const meanCamCentroid = new THREE.Vector3();

  for (let i = 0; i < samples.length; i++) {
    const sample = samples[i];
    sample.transform.decompose(posTmp, quatTmp, scaleTmp);
    quatTmp.normalize();

    if (!refQuat) {
      refQuat = quatTmp.clone();
    } else if (refQuat.dot(quatTmp) < 0) {
      // Align quaternion to same hemisphere before linear accumulation
      quatTmp.set(-quatTmp.x, -quatTmp.y, -quatTmp.z, -quatTmp.w);
    }

    qx += quatTmp.x;
    qy += quatTmp.y;
    qz += quatTmp.z;
    qw += quatTmp.w;

    for (let a = 0; a < 4; a++) {
      meanRefCentroid.add(sample.refAnchors[a]);
      meanCamCentroid.add(sample.camAnchors[a]);
    }
  }

  const avgQuat = new THREE.Quaternion(qx, qy, qz, qw).normalize();
  const invTotalAnchors = 1 / (samples.length * 4);
  meanRefCentroid.multiplyScalar(invTotalAnchors);
  meanCamCentroid.multiplyScalar(invTotalAnchors);

  // Centroid-locked translation: t_avg = meanRef - R_avg * meanCam
  const rotatedCamCentroid = meanCamCentroid.clone().applyQuaternion(avgQuat);
  const avgTranslation = meanRefCentroid.clone().sub(rotatedCamCentroid);

  const avgMatrix = new THREE.Matrix4().compose(
    avgTranslation,
    avgQuat,
    new THREE.Vector3(1, 1, 1)
  );

  // Compute RMS 3D alignment residual across all sample anchor points (meters)
  let sumSqErr = 0;
  let totalPoints = 0;
  for (let i = 0; i < samples.length; i++) {
    const sample = samples[i];
    for (let a = 0; a < 4; a++) {
      tmpTransformed.copy(sample.camAnchors[a]).applyMatrix4(avgMatrix);
      sumSqErr += tmpTransformed.distanceToSquared(sample.refAnchors[a]);
      totalPoints += 1;
    }
  }

  const residualErrorMeters =
    totalPoints > 0 ? Math.sqrt(sumSqErr / totalPoints) : 0;

  return {
    cameraId,
    referenceCameraId,
    isReference: false,
    method: 'PALM',
    matrixElements: Array.from(avgMatrix.elements),
    residualErrorMeters,
    sampleCount: samples.length,
    calibratedAt: Date.now(),
    trim: { ...existingTrim },
  };
}

export function createReferenceCalibration(
  referenceCameraId: string
): CameraCalibration {
  const identity = new THREE.Matrix4().identity();
  return {
    cameraId: referenceCameraId,
    referenceCameraId,
    isReference: true,
    method: 'PALM',
    matrixElements: Array.from(identity.elements),
    residualErrorMeters: 0,
    sampleCount: CALIBRATION_TARGET_SAMPLES,
    calibratedAt: Date.now(),
    trim: { ...ZERO_CALIBRATION_TRIM },
  };
}

export function createArucoCameraCalibration(params: {
  cameraId: string;
  extrinsicElements: number[];
  intrinsics: CameraIntrinsics;
  reprojectionErrorPx: number;
  markerSizeMeters: number;
  sampleCount?: number;
  existingTrim?: ManualCalibrationTrim;
}): CameraCalibration {
  return {
    cameraId: params.cameraId,
    referenceCameraId: 'ARUCO_TABLE_ORIGIN',
    isReference: false,
    method: 'ARUCO',
    matrixElements: [...params.extrinsicElements],
    intrinsics: { ...params.intrinsics },
    reprojectionErrorPx: params.reprojectionErrorPx,
    markerSizeMeters: params.markerSizeMeters,
    residualErrorMeters: 0,
    sampleCount: params.sampleCount ?? 1,
    calibratedAt: Date.now(),
    trim: { ...(params.existingTrim ?? ZERO_CALIBRATION_TRIM) },
  };
}

export function createCharucoBaCameraCalibration(params: {
  cameraId: string;
  extrinsicElements: number[];
  intrinsics: CameraIntrinsics;
  distortion?: DistortionCoeffs;
  reprojectionErrorPx: number;
  sampleCount?: number;
  existingTrim?: ManualCalibrationTrim;
}): CameraCalibration {
  return {
    cameraId: params.cameraId,
    referenceCameraId: 'CHARUCO_BA_ORIGIN',
    isReference: false,
    method: 'CHARUCO_BA',
    matrixElements: [...params.extrinsicElements],
    intrinsics: { ...params.intrinsics },
    ...(params.distortion ? { distortion: { ...params.distortion } } : {}),
    reprojectionErrorPx: params.reprojectionErrorPx,
    residualErrorMeters: 0,
    sampleCount: params.sampleCount ?? 1,
    calibratedAt: Date.now(),
    trim: { ...(params.existingTrim ?? ZERO_CALIBRATION_TRIM) },
  };
}

/**
 * Composes the effective Camera -> World Matrix4 including manual fine-tune offsets
 * (`offsetX`, `offsetY`, `offsetZ`, `yawDeg`).
 */
export function composeEffectiveWorldMatrix(
  calibration: CameraCalibration,
  outMatrix: THREE.Matrix4
): THREE.Matrix4 {
  if (
    calibration.isReference &&
    calibration.method !== 'ARUCO' &&
    calibration.method !== 'CHARUCO_BA'
  ) {
    return outMatrix.identity();
  }

  outMatrix.fromArray(calibration.matrixElements);
  const { offsetX, offsetY, offsetZ, yawDeg } = calibration.trim;

  if (
    offsetX === 0 &&
    offsetY === 0 &&
    offsetZ === 0 &&
    yawDeg === 0
  ) {
    return outMatrix;
  }

  const yawRad = THREE.MathUtils.degToRad(yawDeg);
  tmpTrimQuat.setFromAxisAngle(Y_UP, yawRad);
  tmpTrimRot.makeRotationFromQuaternion(tmpTrimQuat);
  tmpTrimRot.setPosition(offsetX, offsetY, offsetZ);

  return outMatrix.premultiply(tmpTrimRot);
}

// --- localStorage Persistence Keyed by groupCode + cameraId ---

function calStorageKey(groupCode: string, cameraId: string): string {
  return `${STORAGE_CAL_PREFIX}${groupCode.trim().toUpperCase()}:${cameraId}`;
}

function refStorageKey(groupCode: string): string {
  return `${STORAGE_REF_PREFIX}${groupCode.trim().toUpperCase()}`;
}

export function savePreferredReferenceCamera(
  groupCode: string,
  referenceCameraId: string
): void {
  try {
    window.localStorage.setItem(refStorageKey(groupCode), referenceCameraId);
  } catch {
    // Storage quota or private mode
  }
}

export function loadPreferredReferenceCamera(groupCode: string): string | null {
  try {
    return window.localStorage.getItem(refStorageKey(groupCode));
  } catch {
    return null;
  }
}

export function saveCameraCalibration(
  groupCode: string,
  calibration: CameraCalibration
): void {
  try {
    window.localStorage.setItem(
      calStorageKey(groupCode, calibration.cameraId),
      JSON.stringify(calibration)
    );
  } catch {
    // Ignore storage write error
  }
}

export function deleteCameraCalibration(
  groupCode: string,
  cameraId: string
): void {
  try {
    window.localStorage.removeItem(calStorageKey(groupCode, cameraId));
  } catch {
    // Ignore
  }
}

export function clearGroupCalibrations(groupCode: string): void {
  try {
    const prefix = `${STORAGE_CAL_PREFIX}${groupCode.trim().toUpperCase()}:`;
    const keysToRemove: string[] = [];
    for (let i = 0; i < window.localStorage.length; i++) {
      const key = window.localStorage.key(i);
      if (key && key.startsWith(prefix)) {
        keysToRemove.push(key);
      }
    }
    keysToRemove.forEach((k) => window.localStorage.removeItem(k));
    window.localStorage.removeItem(refStorageKey(groupCode));
  } catch {
    // Ignore
  }
}

export function loadGroupCalibrations(
  groupCode: string
): Map<string, CameraCalibration> {
  const result = new Map<string, CameraCalibration>();
  try {
    const prefix = `${STORAGE_CAL_PREFIX}${groupCode.trim().toUpperCase()}:`;
    for (let i = 0; i < window.localStorage.length; i++) {
      const key = window.localStorage.key(i);
      if (!key || !key.startsWith(prefix)) continue;
      const raw = window.localStorage.getItem(key);
      if (!raw) continue;

      const parsed = JSON.parse(raw) as CameraCalibration;
      if (
        parsed &&
        typeof parsed.cameraId === 'string' &&
        Array.isArray(parsed.matrixElements) &&
        parsed.matrixElements.length === 16
      ) {
        parsed.method = parsed.method === 'ARUCO' ? 'ARUCO' : 'PALM';
        parsed.trim = {
          ...ZERO_CALIBRATION_TRIM,
          ...(parsed.trim ?? {}),
        };
        result.set(parsed.cameraId, parsed);
      }
    }
  } catch {
    // Ignore malformed localStorage entries
  }
  return result;
}

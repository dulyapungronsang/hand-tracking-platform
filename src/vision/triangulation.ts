import * as THREE from 'three';
import type { CameraIntrinsics } from './arucoDetector';
import {
  undistortPixel,
  type DistortionCoeffs,
} from './lensCalibration';

export interface RayObservation2D {
  cameraId: string;
  /** Raw unmirrored MediaPipe normalized [0..1] X coordinate */
  uNorm: number;
  /** Raw unmirrored MediaPipe normalized [0..1] Y coordinate */
  vNorm: number;
  weight: number;
  /** Camera-to-World Matrix4 (`T_camToWorld`) */
  extrinsic: THREE.Matrix4;
  intrinsics: CameraIntrinsics;
  distortion?: DistortionCoeffs;
  undistortEnabled?: boolean;
}

export interface TriangulatedPointResult {
  point: THREE.Vector3;
  meanRayErrorMeters: number;
  usedCameras: string[];
}

export interface CameraHandObservation2D {
  cameraId: string;
  /** 21 raw unmirrored MediaPipe normalized landmarks */
  landmarks2D: ReadonlyArray<{ x: number; y: number; z: number }>;
  weight: number;
  extrinsic: THREE.Matrix4;
  intrinsics: CameraIntrinsics;
  distortion?: DistortionCoeffs;
  undistortEnabled?: boolean;
}

export interface TriangulatedHandResult {
  points: THREE.Vector3[]; // 21 World-Space 3D points
  meanErrorMeters: number;
  contributingCameras: string[];
}

export const MIN_PARALLAX_DEG = 8.0;
export const MIN_DET_THRESHOLD = 1e-4;
export const OUTLIER_RAY_ERROR_METERS = 0.06;

const COS_MIN_PARALLAX = Math.cos((MIN_PARALLAX_DEG * Math.PI) / 180);

interface PreparedWorldRay {
  cameraId: string;
  weight: number;
  origin: THREE.Vector3;
  dir: THREE.Vector3;
}

function unprojectWorldRay(obs: RayObservation2D): PreparedWorldRay | null {
  if (obs.weight <= 1e-6) return null;
  const { fx, fy, cx, cy, width, height } = obs.intrinsics;
  if (fx <= 0 || fy <= 0 || width <= 0 || height <= 0) return null;

  const uPx = obs.uNorm * width;
  const vPx = obs.vNorm * height;

  let xCam = (uPx - cx) / fx;
  let yCam = (vPx - cy) / fy;

  if (obs.undistortEnabled !== false && obs.distortion) {
    const und = undistortPixel(uPx, vPx, {
      fx,
      fy,
      cx,
      cy,
      k1: obs.distortion.k1,
      k2: obs.distortion.k2,
      p1: obs.distortion.p1,
      p2: obs.distortion.p2,
    });
    xCam = und.xNorm;
    yCam = und.yNorm;
  }

  const dirCam = new THREE.Vector3(xCam, yCam, 1.0).normalize();

  const origin = new THREE.Vector3().setFromMatrixPosition(obs.extrinsic);
  const dir = dirCam.transformDirection(obs.extrinsic).normalize();

  return {
    cameraId: obs.cameraId,
    weight: obs.weight,
    origin,
    dir,
  };
}

function hasSufficientParallax(rays: readonly PreparedWorldRay[]): boolean {
  if (rays.length < 2) return false;
  for (let i = 0; i < rays.length; i++) {
    for (let j = i + 1; j < rays.length; j++) {
      // Both ~0° parallel and ~180° head-on baseline-crossing rays are collinear (|d_i · d_j| -> 1)
      const absCosAngle = Math.min(1, Math.abs(rays[i].dir.dot(rays[j].dir)));
      if (absCosAngle <= COS_MIN_PARALLAX) {
        return true;
      }
    }
  }
  return false;
}

function solveWeightedRaysLeastSquares(
  rays: readonly PreparedWorldRay[],
  outPoint: THREE.Vector3
): { meanError: number; maxError: number; maxErrorIndex: number } | null {
  if (rays.length < 2 || !hasSufficientParallax(rays)) {
    return null;
  }

  let a00 = 0;
  let a01 = 0;
  let a02 = 0;
  let a11 = 0;
  let a12 = 0;
  let a22 = 0;

  let bx = 0;
  let by = 0;
  let bz = 0;
  let wSum = 0;

  for (let i = 0; i < rays.length; i++) {
    const { dir, origin, weight } = rays[i];
    const dx = dir.x;
    const dy = dir.y;
    const dz = dir.z;

    const p00 = 1 - dx * dx;
    const p01 = -dx * dy;
    const p02 = -dx * dz;
    const p11 = 1 - dy * dy;
    const p12 = -dy * dz;
    const p22 = 1 - dz * dz;

    a00 += weight * p00;
    a01 += weight * p01;
    a02 += weight * p02;
    a11 += weight * p11;
    a12 += weight * p12;
    a22 += weight * p22;

    // (I - d d^T) * o = o - d * (d · o)
    const dDotO = dx * origin.x + dy * origin.y + dz * origin.z;
    bx += weight * (origin.x - dx * dDotO);
    by += weight * (origin.y - dy * dDotO);
    bz += weight * (origin.z - dz * dDotO);
    wSum += weight;
  }

  if (wSum <= 1e-8) return null;

  const invW = 1 / wSum;
  const matA = new THREE.Matrix3().set(
    a00 * invW,
    a01 * invW,
    a02 * invW,
    a01 * invW,
    a11 * invW,
    a12 * invW,
    a02 * invW,
    a12 * invW,
    a22 * invW
  );

  const det = matA.determinant();
  if (!Number.isFinite(det) || Math.abs(det) <= MIN_DET_THRESHOLD) {
    return null;
  }

  const invA = matA.clone().invert();
  outPoint.set(bx * invW, by * invW, bz * invW).applyMatrix3(invA);

  if (
    !Number.isFinite(outPoint.x) ||
    !Number.isFinite(outPoint.y) ||
    !Number.isFinite(outPoint.z)
  ) {
    return null;
  }

  // Verify solved point lies in front of cameras & measure perpendicular ray errors
  let errSum = 0;
  let maxError = -1;
  let maxErrorIndex = -1;
  let positiveDepthCount = 0;

  for (let i = 0; i < rays.length; i++) {
    const { origin, dir } = rays[i];
    const vx = outPoint.x - origin.x;
    const vy = outPoint.y - origin.y;
    const vz = outPoint.z - origin.z;
    const along = vx * dir.x + vy * dir.y + vz * dir.z;
    if (along > 0.04) {
      positiveDepthCount += 1;
    }

    const px = vx - dir.x * along;
    const py = vy - dir.y * along;
    const pz = vz - dir.z * along;
    const perpErr = Math.hypot(px, py, pz);

    errSum += perpErr;
    if (perpErr > maxError) {
      maxError = perpErr;
      maxErrorIndex = i;
    }
  }

  if (positiveDepthCount < 2) {
    return null;
  }

  return {
    meanError: errSum / rays.length,
    maxError,
    maxErrorIndex,
  };
}

/**
 * Triangulates a single 3D World-Space point from >= 2 calibrated 2D camera observations
 * using closed-form weighted 3D ray intersection (`THREE.Matrix3`, zero SVD) with
 * minimum 8° parallax guard and 3+ camera single-outlier rejection (> 6cm).
 */
export function triangulatePoint3D(
  observations: readonly RayObservation2D[],
  outPoint: THREE.Vector3 = new THREE.Vector3()
): TriangulatedPointResult | null {
  if (observations.length < 2) return null;

  const rays: PreparedWorldRay[] = [];
  for (let i = 0; i < observations.length; i++) {
    const ray = unprojectWorldRay(observations[i]);
    if (ray) rays.push(ray);
  }
  if (rays.length < 2) return null;

  const solved = solveWeightedRaysLeastSquares(rays, outPoint);
  if (!solved) return null;

  // Outlier rejection when >= 3 cameras observe the point and one ray deviates > 0.06m
  if (rays.length >= 3 && solved.maxError > OUTLIER_RAY_ERROR_METERS) {
    const filteredRays = rays.filter((_, idx) => idx !== solved.maxErrorIndex);
    const refinedPt = new THREE.Vector3();
    const refined = solveWeightedRaysLeastSquares(filteredRays, refinedPt);
    if (refined) {
      outPoint.copy(refinedPt);
      return {
        point: outPoint,
        meanRayErrorMeters: refined.meanError,
        usedCameras: filteredRays.map((r) => r.cameraId),
      };
    }
  }

  return {
    point: outPoint,
    meanRayErrorMeters: solved.meanError,
    usedCameras: rays.map((r) => r.cameraId),
  };
}

/**
 * Triangulates all 21 hand landmarks into shared World Space from >= 2 ArUco-calibrated cameras.
 * Returns null if camera rays lack sufficient parallax (< 8°) or become degenerate.
 */
export function triangulateHand21(
  views: readonly CameraHandObservation2D[],
  outPoints?: THREE.Vector3[]
): TriangulatedHandResult | null {
  if (views.length < 2) return null;
  for (let v = 0; v < views.length; v++) {
    if (views[v].landmarks2D.length < 21) return null;
  }

  const points: THREE.Vector3[] =
    outPoints && outPoints.length === 21
      ? outPoints
      : Array.from({ length: 21 }, () => new THREE.Vector3());

  const obsBuffer: RayObservation2D[] = views.map((v) => ({
    cameraId: v.cameraId,
    uNorm: 0,
    vNorm: 0,
    weight: v.weight,
    extrinsic: v.extrinsic,
    intrinsics: v.intrinsics,
    distortion: v.distortion,
    undistortEnabled: v.undistortEnabled,
  }));

  let totalErr = 0;
  const usedSet = new Set<string>();

  for (let j = 0; j < 21; j++) {
    for (let v = 0; v < views.length; v++) {
      const lm = views[v].landmarks2D[j];
      obsBuffer[v].uNorm = lm.x;
      obsBuffer[v].vNorm = lm.y;
    }

    const res = triangulatePoint3D(obsBuffer, points[j]);
    if (!res) {
      return null;
    }
    totalErr += res.meanRayErrorMeters;
    for (let c = 0; c < res.usedCameras.length; c++) {
      usedSet.add(res.usedCameras[c]);
    }
  }

  return {
    points,
    meanErrorMeters: totalErr / 21,
    contributingCameras: Array.from(usedSet).sort(),
  };
}

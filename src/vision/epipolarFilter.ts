import * as THREE from 'three';
import type { Handedness, Point3D } from '../types/tracking';
import type { CameraIntrinsics } from './arucoDetector';
import {
  composeEffectiveWorldMatrix,
  type CameraCalibration,
} from './calibration';
import { undistortPixel, type DistortionCoeffs } from './lensCalibration';

const PALM_ANCHOR_INDICES = [0, 5, 9, 13, 17] as const;

export interface EpipolarCameraView {
  cameraId: string;
  handedness: Handedness;
  score: number;
  weight: number;
  intrinsics: CameraIntrinsics;
  distortion?: DistortionCoeffs;
  undistortEnabled?: boolean;
  landmarks2D: ReadonlyArray<Point3D>;
}

export interface EpipolarFilterCounters {
  epipolarRejectedCount: number;
  handednessSwapsFixed: number;
  meanEpipolarErrorPx: number;
}

export interface EpipolarLandmarkMask {
  /** Per landmark index `0..20`: allowed cameraIds after Stage B pruning */
  allowedCamerasByLandmark: Array<Set<string>>;
  /** Label possibly swapped in Stage A */
  resolvedHandednessByCamera: Map<string, Handedness>;
  counters: EpipolarFilterCounters;
}

function skewMatrix3(t: THREE.Vector3): THREE.Matrix3 {
  // [t]_x in row-major order for THREE.Matrix3.set()
  return new THREE.Matrix3().set(
    0, -t.z, t.y,
    t.z, 0, -t.x,
    -t.y, t.x, 0
  );
}

function mat3Mul(a: THREE.Matrix3, b: THREE.Matrix3): THREE.Matrix3 {
  return new THREE.Matrix3().multiplyMatrices(a, b);
}

function median(values: number[]): number {
  if (values.length === 0) return Infinity;
  const sorted = values.slice().sort((a, b) => a - b);
  const mid = sorted.length >> 1;
  return (sorted.length & 1) === 1
    ? sorted[mid]
    : (sorted[mid - 1] + sorted[mid]) * 0.5;
}

/**
 * Converts normalized `[0..1]` pixel coords to undistorted normalized camera ray `(xNorm, yNorm)`.
 */
export function toUndistortedNormalizedCoord(
  uNorm: number,
  vNorm: number,
  intrinsics: CameraIntrinsics,
  distortion?: DistortionCoeffs,
  undistortEnabled = true
): { xNorm: number; yNorm: number } {
  const uPx = uNorm * intrinsics.width;
  const vPx = vNorm * intrinsics.height;
  if (undistortEnabled && distortion) {
    return undistortPixel(uPx, vPx, {
      fx: intrinsics.fx,
      fy: intrinsics.fy,
      cx: intrinsics.cx,
      cy: intrinsics.cy,
      k1: distortion.k1,
      k2: distortion.k2,
      p1: distortion.p1,
      p2: distortion.p2,
    });
  }
  return {
    xNorm: (uPx - intrinsics.cx) / intrinsics.fx,
    yNorm: (vPx - intrinsics.cy) / intrinsics.fy,
  };
}

/**
 * Computes first-order Sampson epipolar distance scaled to pixels (`avgFocalPx`).
 * `E_ij` maps point in camera `i` to epipolar line in camera `j`: `x_j^T * E_ij * x_i = 0`.
 */
export function computeSampsonEpipolarErrorPx(
  xNormI: number,
  yNormI: number,
  xNormJ: number,
  yNormJ: number,
  E_ij: THREE.Matrix3,
  avgFocalPx: number
): number {
  const e = E_ij.elements; // column-major
  // Ex_i = E_ij * [xI, yI, 1]^T
  const ex0 = e[0] * xNormI + e[3] * yNormI + e[6];
  const ex1 = e[1] * xNormI + e[4] * yNormI + e[7];
  const ex2 = e[2] * xNormI + e[5] * yNormI + e[8];

  // E^T x_j = E_ij^T * [xJ, yJ, 1]^T
  const etx0 = e[0] * xNormJ + e[1] * yNormJ + e[2];
  const etx1 = e[3] * xNormJ + e[4] * yNormJ + e[5];

  const algebraic = xNormJ * ex0 + yNormJ * ex1 + ex2;
  const denom = Math.sqrt(ex0 * ex0 + ex1 * ex1 + etx0 * etx0 + etx1 * etx1);
  if (denom < 1e-8) return 0;

  return (Math.abs(algebraic) / denom) * avgFocalPx;
}

/**
 * Caches pairwise Essential Matrices `E_ij = [t_ij]_x * R_ij` between all
 * calibrated cameras so per-frame epipolar checks perform zero matrix inversions.
 */
export class EpipolarGeometryCache {
  private readonly essentialMatrices = new Map<string, THREE.Matrix3>();
  private cachedSignature = '';

  private pairKey(camI: string, camJ: string): string {
    return `${camI}__${camJ}`;
  }

  public updateFromCalibrations(
    calibrations: ReadonlyMap<string, CameraCalibration>
  ): void {
    const entries = Array.from(calibrations.entries()).sort((a, b) =>
      a[0].localeCompare(b[0])
    );

    const sig = entries
      .map(([id, c]) => {
        const m = c.matrixElements;
        return `${id}:${c.calibratedAt}:${m[12].toFixed(3)},${m[13].toFixed(3)},${m[14].toFixed(3)}:${c.trim.offsetX},${c.trim.offsetY},${c.trim.offsetZ},${c.trim.yawDeg}`;
      })
      .join('|');

    if (sig === this.cachedSignature) return;
    this.cachedSignature = sig;
    this.essentialMatrices.clear();

    const worldMats = new Map<string, THREE.Matrix4>();
    const tmpMat = new THREE.Matrix4();
    for (const [id, cal] of entries) {
      composeEffectiveWorldMatrix(cal, tmpMat);
      worldMats.set(id, tmpMat.clone());
    }

    const posI = new THREE.Vector3();
    const posJ = new THREE.Vector3();
    const rotI = new THREE.Matrix3();
    const rotJ = new THREE.Matrix3();
    const worldToCamJ = new THREE.Matrix4();
    const relMat = new THREE.Matrix4();
    const relR = new THREE.Matrix3();
    const relT = new THREE.Vector3();
    const dummyScale = new THREE.Vector3();
    const dummyQuat = new THREE.Quaternion();

    for (let i = 0; i < entries.length; i++) {
      const idI = entries[i][0];
      const matI = worldMats.get(idI)!;
      matI.decompose(posI, dummyQuat, dummyScale);
      rotI.setFromMatrix4(matI);

      for (let j = 0; j < entries.length; j++) {
        if (i === j) continue;
        const idJ = entries[j][0];
        const matJ = worldMats.get(idJ)!;
        matJ.decompose(posJ, dummyQuat, dummyScale);
        rotJ.setFromMatrix4(matJ);

        // T_camI_to_camJ = inverse(T_camJ_to_world) * T_camI_to_world
        worldToCamJ.copy(matJ).invert();
        relMat.multiplyMatrices(worldToCamJ, matI);
        relMat.decompose(relT, dummyQuat, dummyScale);
        relR.setFromMatrix4(relMat);

        if (relT.lengthSq() > 1e-6) {
          relT.normalize();
        }

        const E_ij = mat3Mul(skewMatrix3(relT), relR);
        this.essentialMatrices.set(this.pairKey(idI, idJ), E_ij);
      }
    }
  }

  public getEssentialMatrix(camI: string, camJ: string): THREE.Matrix3 | null {
    return this.essentialMatrices.get(this.pairKey(camI, camJ)) ?? null;
  }

  public clear(): void {
    this.essentialMatrices.clear();
    this.cachedSignature = '';
  }
}

function pairPalmMedianErrorPx(
  viewA: EpipolarCameraView,
  viewB: EpipolarCameraView,
  E_ab: THREE.Matrix3
): number | null {
  const avgFocalPx =
    0.5 *
    (0.5 * (viewA.intrinsics.fx + viewA.intrinsics.fy) +
      0.5 * (viewB.intrinsics.fx + viewB.intrinsics.fy));

  const errs: number[] = [];
  for (let k = 0; k < PALM_ANCHOR_INDICES.length; k++) {
    const idx = PALM_ANCHOR_INDICES[k];
    const lmA = viewA.landmarks2D[idx];
    const lmB = viewB.landmarks2D[idx];
    if (!lmA || !lmB) continue;
    const pA = toUndistortedNormalizedCoord(
      lmA.x,
      lmA.y,
      viewA.intrinsics,
      viewA.distortion,
      viewA.undistortEnabled !== false
    );
    const pB = toUndistortedNormalizedCoord(
      lmB.x,
      lmB.y,
      viewB.intrinsics,
      viewB.distortion,
      viewB.undistortEnabled !== false
    );
    errs.push(
      computeSampsonEpipolarErrorPx(
        pA.xNorm,
        pA.yNorm,
        pB.xNorm,
        pB.yNorm,
        E_ab,
        avgFocalPx
      )
    );
  }
  return errs.length > 0 ? median(errs) : null;
}

/**
 * Stage A — Hand-level consensus & Left/Right handedness swap recovery.
 * Checks palm anchors (#0, #5, #9, #13, #17) across calibrated camera pairs.
 */
export function resolveHandednessSwapsEpipolar(
  leftViews: EpipolarCameraView[],
  rightViews: EpipolarCameraView[],
  cache: EpipolarGeometryCache
): {
  leftViews: EpipolarCameraView[];
  rightViews: EpipolarCameraView[];
  handednessSwapsFixed: number;
} {
  let swaps = 0;
  const outLeft: EpipolarCameraView[] = [];
  const outRight: EpipolarCameraView[] = [];

  const medianErrorAgainstGroup = (
    target: EpipolarCameraView,
    group: readonly EpipolarCameraView[]
  ): number | null => {
    const errs: number[] = [];
    for (const peer of group) {
      if (peer.cameraId === target.cameraId) continue;
      const E = cache.getEssentialMatrix(target.cameraId, peer.cameraId);
      if (!E) continue;
      const e = pairPalmMedianErrorPx(target, peer, E);
      if (e !== null) errs.push(e);
    }
    return errs.length > 0 ? median(errs) : null;
  };

  for (const v of leftViews) {
    const errSame = medianErrorAgainstGroup(v, leftViews);
    const errOpp = medianErrorAgainstGroup(v, rightViews);
    if (errSame !== null && errSame > 18 && errOpp !== null && errOpp < 12) {
      outRight.push({ ...v, handedness: 'Right' });
      swaps += 1;
    } else {
      outLeft.push(v);
    }
  }

  for (const v of rightViews) {
    const errSame = medianErrorAgainstGroup(v, rightViews);
    const errOpp = medianErrorAgainstGroup(v, leftViews);
    if (errSame !== null && errSame > 18 && errOpp !== null && errOpp < 12) {
      outLeft.push({ ...v, handedness: 'Left' });
      swaps += 1;
    } else {
      outRight.push(v);
    }
  }

  return {
    leftViews: outLeft,
    rightViews: outRight,
    handednessSwapsFixed: swaps,
  };
}

/**
 * Stage B — Per-landmark epipolar outlier pruning for a single hand side.
 */
export function filterObservationsEpipolar(
  views: readonly EpipolarCameraView[],
  cache: EpipolarGeometryCache,
  epipolarThresholdPx = 15,
  landmarkCount = 21
): {
  allowedByLandmark: Array<Set<string>>;
  epipolarRejectedCount: number;
  meanEpipolarErrorPx: number;
} {
  const allowedByLandmark: Array<Set<string>> = Array.from(
    { length: landmarkCount },
    () => new Set<string>(views.map((v) => v.cameraId))
  );

  if (views.length < 2) {
    return {
      allowedByLandmark,
      epipolarRejectedCount: 0,
      meanEpipolarErrorPx: 0,
    };
  }

  let rejected = 0;
  let errSum = 0;
  let errCount = 0;

  for (let lmIdx = 0; lmIdx < landmarkCount; lmIdx++) {
    const coords = views.map((v) => {
      const lm = v.landmarks2D[lmIdx];
      return {
        cameraId: v.cameraId,
        weight: v.weight,
        score: v.score,
        avgF: 0.5 * (v.intrinsics.fx + v.intrinsics.fy),
        norm: lm
          ? toUndistortedNormalizedCoord(
              lm.x,
              lm.y,
              v.intrinsics,
              v.distortion,
              v.undistortEnabled !== false
            )
          : null,
      };
    });

    const valid = coords.filter((c) => c.norm !== null);
    if (valid.length < 2) continue;

    if (valid.length === 2) {
      const a = valid[0];
      const b = valid[1];
      const E = cache.getEssentialMatrix(a.cameraId, b.cameraId);
      if (!E) continue;
      const errPx = computeSampsonEpipolarErrorPx(
        a.norm!.xNorm,
        a.norm!.yNorm,
        b.norm!.xNorm,
        b.norm!.yNorm,
        E,
        0.5 * (a.avgF + b.avgF)
      );
      errSum += errPx;
      errCount += 1;

      if (errPx > epipolarThresholdPx) {
        // Keep only the higher-weight camera so triangulation falls back cleanly
        const dropId = a.weight >= b.weight ? b.cameraId : a.cameraId;
        allowedByLandmark[lmIdx].delete(dropId);
        rejected += 1;
      }
      continue;
    }

    // >= 3 cameras: score each by its median pairwise epipolar error
    for (let i = 0; i < valid.length; i++) {
      const ci = valid[i];
      const pairErrs: number[] = [];
      for (let j = 0; j < valid.length; j++) {
        if (i === j) continue;
        const cj = valid[j];
        const E = cache.getEssentialMatrix(ci.cameraId, cj.cameraId);
        if (!E) continue;
        const e = computeSampsonEpipolarErrorPx(
          ci.norm!.xNorm,
          ci.norm!.yNorm,
          cj.norm!.xNorm,
          cj.norm!.yNorm,
          E,
          0.5 * (ci.avgF + cj.avgF)
        );
        pairErrs.push(e);
      }
      if (pairErrs.length === 0) continue;
      const med = median(pairErrs);
      errSum += med;
      errCount += 1;
      if (med > epipolarThresholdPx && allowedByLandmark[lmIdx].size > 1) {
        allowedByLandmark[lmIdx].delete(ci.cameraId);
        rejected += 1;
      }
    }
  }

  return {
    allowedByLandmark,
    epipolarRejectedCount: rejected,
    meanEpipolarErrorPx: errCount > 0 ? errSum / errCount : 0,
  };
}

import * as THREE from 'three';
import type { DetectedCharucoFrame } from './charucoDetector';

export interface DistortionCoeffs {
  k1: number;
  k2: number;
  p1: number;
  p2: number;
}

export interface LensProfile {
  width: number;
  height: number;
  fx: number;
  fy: number;
  cx: number;
  cy: number;
  k1: number;
  k2: number;
  p1: number;
  p2: number;
  rmsErrorPx: number;
  calibratedAt: number;
}

export interface RigidPoseVec {
  rvec: [number, number, number];
  tvec: [number, number, number];
}

const LENS_STORAGE_PREFIX = 'ht_phase12_lens:';

/**
 * Gaussian elimination with partial pivoting for small dense systems (`n <= 20`).
 */
export function solveLinearSystem(A: number[][], b: number[]): number[] | null {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);

  for (let col = 0; col < n; col++) {
    let pivotRow = col;
    let maxAbs = Math.abs(M[col][col]);
    for (let r = col + 1; r < n; r++) {
      const v = Math.abs(M[r][col]);
      if (v > maxAbs) {
        maxAbs = v;
        pivotRow = r;
      }
    }
    if (maxAbs < 1e-12 || !Number.isFinite(maxAbs)) return null;

    if (pivotRow !== col) {
      const tmp = M[col];
      M[col] = M[pivotRow];
      M[pivotRow] = tmp;
    }

    const diag = M[col][col];
    for (let j = col; j <= n; j++) M[col][j] /= diag;
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const f = M[r][col];
      if (f === 0) continue;
      for (let j = col; j <= n; j++) M[r][j] -= f * M[col][j];
    }
  }

  return M.map((row) => row[n]);
}

/**
 * Cyclic Jacobi eigensolver returning the eigenvector corresponding to the
 * smallest eigenvalue of a symmetric matrix `M` (`6x6` or `9x9`).
 */
export function smallestEigenvectorSymmetric(M: number[][]): number[] {
  const n = M.length;
  const A = M.map((r) => [...r]);
  const V = Array.from({ length: n }, (_, i) => {
    const row = new Array<number>(n).fill(0);
    row[i] = 1;
    return row;
  });

  for (let sweep = 0; sweep < 50; sweep++) {
    let maxOff = 0;
    for (let p = 0; p < n - 1; p++) {
      for (let q = p + 1; q < n; q++) {
        const apq = A[p][q];
        if (Math.abs(apq) > maxOff) maxOff = Math.abs(apq);
        if (Math.abs(apq) < 1e-13) continue;

        const app = A[p][p];
        const aqq = A[q][q];
        const tau = (aqq - app) / (2 * apq);
        const t =
          tau >= 0
            ? 1 / (tau + Math.sqrt(1 + tau * tau))
            : -1 / (-tau + Math.sqrt(1 + tau * tau));
        const c = 1 / Math.sqrt(1 + t * t);
        const s = t * c;

        A[p][p] = app - t * apq;
        A[q][q] = aqq + t * apq;
        A[p][q] = 0;
        A[q][p] = 0;

        for (let r = 0; r < n; r++) {
          if (r === p || r === q) continue;
          const arp = A[r][p];
          const arq = A[r][q];
          A[r][p] = c * arp - s * arq;
          A[p][r] = A[r][p];
          A[r][q] = s * arp + c * arq;
          A[q][r] = A[r][q];
        }

        for (let r = 0; r < n; r++) {
          const vrp = V[r][p];
          const vrq = V[r][q];
          V[r][p] = c * vrp - s * vrq;
          V[r][q] = s * vrp + c * vrq;
        }
      }
    }
    if (maxOff < 1e-12) break;
  }

  let minIdx = 0;
  let minVal = A[0][0];
  for (let i = 1; i < n; i++) {
    if (A[i][i] < minVal) {
      minVal = A[i][i];
      minIdx = i;
    }
  }

  return V.map((row) => row[minIdx]);
}

/**
 * Converts Rodrigues 3-vector `rvec` -> 3x3 rotation matrix (row-major 9 elements).
 */
export function rodriguesToMatrix3(rvec: readonly [number, number, number]): number[] {
  const [rx, ry, rz] = rvec;
  const theta = Math.hypot(rx, ry, rz);
  if (theta < 1e-9) {
    return [1, 0, 0, 0, 1, 0, 0, 0, 1];
  }
  const kx = rx / theta;
  const ky = ry / theta;
  const kz = rz / theta;
  const c = Math.cos(theta);
  const s = Math.sin(theta);
  const v = 1 - c;

  return [
    kx * kx * v + c,      kx * ky * v - kz * s, kx * kz * v + ky * s,
    ky * kx * v + kz * s, ky * ky * v + c,      ky * kz * v - kx * s,
    kz * kx * v - ky * s, kz * ky * v + kx * s, kz * kz * v + c,
  ];
}

export function matrix3ToRodrigues(R: readonly number[]): [number, number, number] {
  const trace = R[0] + R[4] + R[8];
  const cosT = Math.min(1, Math.max(-1, (trace - 1) * 0.5));
  const theta = Math.acos(cosT);
  if (theta < 1e-7) return [0, 0, 0];
  const s = 2 * Math.sin(theta);
  if (Math.abs(s) < 1e-7) return [0, 0, 0];
  return [
    ((R[7] - R[5]) / s) * theta,
    ((R[2] - R[6]) / s) * theta,
    ((R[3] - R[1]) / s) * theta,
  ];
}

export function matrix4ToRigidPose(m: THREE.Matrix4): RigidPoseVec {
  const e = m.elements;
  // column-major Three.js -> row-major 3x3
  const R = [e[0], e[4], e[8], e[1], e[5], e[9], e[2], e[6], e[10]];
  return {
    rvec: matrix3ToRodrigues(R),
    tvec: [e[12], e[13], e[14]],
  };
}

export function rigidPoseToMatrix4(pose: RigidPoseVec, out = new THREE.Matrix4()): THREE.Matrix4 {
  const R = rodriguesToMatrix3(pose.rvec);
  return out.set(
    R[0], R[1], R[2], pose.tvec[0],
    R[3], R[4], R[5], pose.tvec[1],
    R[6], R[7], R[8], pose.tvec[2],
    0, 0, 0, 1
  );
}

/**
 * Exact Brown-Conrady camera projection of a 3D point in Camera Space -> distorted pixel `(u, v)`.
 */
export function projectPointDistorted(
  X: number,
  Y: number,
  Z: number,
  lens: Pick<LensProfile, 'fx' | 'fy' | 'cx' | 'cy' | 'k1' | 'k2' | 'p1' | 'p2'>
): { u: number; v: number } {
  const invZ = 1 / Math.max(1e-4, Z);
  const x = X * invZ;
  const y = Y * invZ;
  const r2 = x * x + y * y;
  const r4 = r2 * r2;
  const radial = 1 + lens.k1 * r2 + lens.k2 * r4;
  const xDist = x * radial + 2 * lens.p1 * x * y + lens.p2 * (r2 + 2 * x * x);
  const yDist = y * radial + lens.p1 * (r2 + 2 * y * y) + 2 * lens.p2 * x * y;
  return {
    u: lens.fx * xDist + lens.cx,
    v: lens.fy * yDist + lens.cy,
  };
}

/**
 * Exact 6-iteration Brown-Conrady fixed-point inversion:
 * converts distorted pixel `(uPx, vPx)` -> undistorted normalized camera ray `(xNorm, yNorm)`.
 */
export function undistortPixel(
  uPx: number,
  vPx: number,
  lens: {
    fx: number;
    fy: number;
    cx: number;
    cy: number;
    k1: number;
    k2: number;
    p1: number;
    p2: number;
  }
): { xNorm: number; yNorm: number } {
  const x0 = (uPx - lens.cx) / lens.fx;
  const y0 = (vPx - lens.cy) / lens.fy;

  if (
    lens.k1 === 0 &&
    lens.k2 === 0 &&
    lens.p1 === 0 &&
    lens.p2 === 0
  ) {
    return { xNorm: x0, yNorm: y0 };
  }

  let x = x0;
  let y = y0;
  for (let i = 0; i < 6; i++) {
    const r2 = x * x + y * y;
    const r4 = r2 * r2;
    const icdist = 1 / Math.max(0.25, 1 + lens.k1 * r2 + lens.k2 * r4);
    const deltaX = 2 * lens.p1 * x * y + lens.p2 * (r2 + 2 * x * x);
    const deltaY = lens.p1 * (r2 + 2 * y * y) + 2 * lens.p2 * x * y;
    x = (x0 - deltaX) * icdist;
    y = (y0 - deltaY) * icdist;
  }

  return { xNorm: x, yNorm: y };
}

/**
 * Checks whether a candidate ChArUco frame adds sufficient center/tilt diversity
 * compared to previously captured views during the 12-view Lens Calibration Wizard.
 */
export function isDiverseCharucoView(
  candidate: DetectedCharucoFrame,
  existing: readonly DetectedCharucoFrame[]
): boolean {
  if (existing.length === 0) return true;
  for (let i = 0; i < existing.length; i++) {
    const prev = existing[i];
    const centerDelta = Math.hypot(
      candidate.boardCenterNorm.x - prev.boardCenterNorm.x,
      candidate.boardCenterNorm.y - prev.boardCenterNorm.y
    );
    const tiltDelta = Math.hypot(
      candidate.tiltSignature[0] - prev.tiltSignature[0],
      candidate.tiltSignature[1] - prev.tiltSignature[1]
    );
    if (centerDelta < 0.08 && tiltDelta < 0.14) {
      return false;
    }
  }
  return true;
}

function estimatePoseFromHomography(
  H: readonly number[],
  fx: number,
  fy: number,
  cx: number,
  cy: number
): RigidPoseVec {
  // K^-1 * H columns
  const sSign = H[8] < 0 ? -1 : 1;
  const h1 = new THREE.Vector3(
    ((H[0] - cx * H[6]) / fx) * sSign,
    ((H[3] - cy * H[6]) / fy) * sSign,
    H[6] * sSign
  );
  const h2 = new THREE.Vector3(
    ((H[1] - cx * H[7]) / fx) * sSign,
    ((H[4] - cy * H[7]) / fy) * sSign,
    H[7] * sSign
  );
  const h3 = new THREE.Vector3(
    ((H[2] - cx * H[8]) / fx) * sSign,
    ((H[5] - cy * H[8]) / fy) * sSign,
    H[8] * sSign
  );
  const scale = Math.max(1e-6, Math.sqrt(h1.length() * h2.length()));
  const r1 = h1.clone().normalize();
  const r2 = h2.clone().normalize();
  const r3 = new THREE.Vector3().crossVectors(r1, r2).normalize();
  const r2Ortho = new THREE.Vector3().crossVectors(r3, r1).normalize();
  const R = [
    r1.x, r2Ortho.x, r3.x,
    r1.y, r2Ortho.y, r3.y,
    r1.z, r2Ortho.z, r3.z,
  ];
  const t = h3.divideScalar(scale);
  if (t.z < 0.05) t.z = 0.5;
  return {
    rvec: matrix3ToRodrigues(R),
    tvec: [t.x, t.y, t.z],
  };
}

/**
 * Zhang's Camera Calibration + Damped Levenberg-Marquardt refinement for
 * `[fx, fy, cx, cy, k1, k2, p1, p2]` and per-view `[rvec_k, tvec_k]`.
 */
export function solveLensCalibration(
  views: readonly DetectedCharucoFrame[],
  width: number,
  height: number
): LensProfile | null {
  if (views.length < 4 || width <= 0 || height <= 0) return null;

  // 1. Initial pinhole fallback guess
  const fovRad = (62 * Math.PI) / 180;
  let fx = width * 0.5 / Math.tan(fovRad * 0.5);
  let fy = fx;
  let cx = width * 0.5;
  let cy = height * 0.5;

  // 2. Zhang's closed-form V * b = 0 constraint matrix (zero skew assumed)
  const vRows: number[][] = [];
  const vVec = (H: readonly number[], i: number, j: number): number[] => {
    const h0i = H[i];
    const h1i = H[3 + i];
    const h2i = H[6 + i];
    const h0j = H[j];
    const h1j = H[3 + j];
    const h2j = H[6 + j];
    return [
      h0i * h0j,
      h0i * h1j + h1i * h0j,
      h1i * h1j,
      h2i * h0j + h0i * h2j,
      h2i * h1j + h1i * h2j,
      h2i * h2j,
    ];
  };

  for (const v of views) {
    const H = v.homography;
    const v01 = vVec(H, 0, 1);
    const v00 = vVec(H, 0, 0);
    const v11 = vVec(H, 1, 1);
    vRows.push(v01);
    vRows.push(v00.map((x, k) => x - v11[k]));
  }

  if (vRows.length >= 6) {
    const VtV: number[][] = Array.from({ length: 6 }, () => new Array(6).fill(0));
    for (const r of vRows) {
      for (let i = 0; i < 6; i++) {
        for (let j = 0; j < 6; j++) {
          VtV[i][j] += r[i] * r[j];
        }
      }
    }
    const b = smallestEigenvectorSymmetric(VtV);
    const [B11, B12, B22, B13, B23, B33] = b;
    const denom = B11 * B22 - B12 * B12;
    if (Math.abs(denom) > 1e-12) {
      const v0 = (B12 * B13 - B11 * B23) / denom;
      const lam = B33 - (B13 * B13 + v0 * (B12 * B13 - B11 * B23)) / B11;
      if (lam / B11 > 0 && lam * B11 / denom > 0) {
        const candFx = Math.sqrt(lam / B11);
        const candFy = Math.sqrt((lam * B11) / denom);
        const candCx = -B13 / B11;
        const candCy = v0;
        if (
          candFx > width * 0.35 &&
          candFx < width * 3.0 &&
          candFy > height * 0.35 &&
          candFy < height * 3.0 &&
          candCx > width * 0.2 &&
          candCx < width * 0.8 &&
          candCy > height * 0.2 &&
          candCy < height * 0.8
        ) {
          fx = candFx;
          fy = candFy;
          cx = candCx;
          cy = candCy;
        }
      }
    }
  }

  // 3. Initialize per-view poses & parameter vector [fx, fy, cx, cy, k1, k2, p1, p2]
  const intrinsics = [fx, fy, cx, cy, 0, 0, 0, 0];
  const poses: RigidPoseVec[] = views.map((v) =>
    estimatePoseFromHomography(v.homography, fx, fy, cx, cy)
  );

  const computeTotalRms = (intr: number[], pList: RigidPoseVec[]): number => {
    const lp = {
      fx: intr[0], fy: intr[1], cx: intr[2], cy: intr[3],
      k1: intr[4], k2: intr[5], p1: intr[6], p2: intr[7],
    };
    let sqErr = 0;
    let count = 0;
    for (let k = 0; k < views.length; k++) {
      const R = rodriguesToMatrix3(pList[k].rvec);
      const t = pList[k].tvec;
      for (const c of views[k].corners) {
        const X = R[0] * c.worldX + R[1] * c.worldY + t[0];
        const Y = R[3] * c.worldX + R[4] * c.worldY + t[1];
        const Z = R[6] * c.worldX + R[7] * c.worldY + t[2];
        const proj = projectPointDistorted(X, Y, Z, lp);
        const du = proj.u - c.u;
        const dv = proj.v - c.v;
        sqErr += du * du + dv * dv;
        count += 1;
      }
    }
    return count > 0 ? Math.sqrt(sqErr / count) : Infinity;
  };

  // 4. Alternating Damped Levenberg-Marquardt (22 iterations)
  // Step A: Refine each view's 6-DOF pose (fast 6x6 normal solve)
  // Step B: Refine 8 shared lens params [fx, fy, cx, cy, k1, k2, p1, p2] (fast 8x8 normal solve)
  let currentRms = computeTotalRms(intrinsics, poses);
  let lambdaIntr = 1e-2;

  for (let iter = 0; iter < 22; iter++) {
    const lp = {
      fx: intrinsics[0], fy: intrinsics[1], cx: intrinsics[2], cy: intrinsics[3],
      k1: intrinsics[4], k2: intrinsics[5], p1: intrinsics[6], p2: intrinsics[7],
    };

    // 4a. Refine each view pose
    for (let k = 0; k < views.length; k++) {
      const corners = views[k].corners;
      const basePose = poses[k];
      const vec = [...basePose.rvec, ...basePose.tvec];
      const evalErr = (v6: number[]): number[] => {
        const R = rodriguesToMatrix3([v6[0], v6[1], v6[2]]);
        const out = new Array<number>(corners.length * 2);
        for (let i = 0; i < corners.length; i++) {
          const c = corners[i];
          const X = R[0] * c.worldX + R[1] * c.worldY + v6[3];
          const Y = R[3] * c.worldX + R[4] * c.worldY + v6[4];
          const Z = R[6] * c.worldX + R[7] * c.worldY + v6[5];
          const proj = projectPointDistorted(X, Y, Z, lp);
          out[i * 2] = proj.u - c.u;
          out[i * 2 + 1] = proj.v - c.v;
        }
        return out;
      };

      const r0 = evalErr(vec);
      const cost0 = r0.reduce((s, e) => s + e * e, 0);
      const JtJ = Array.from({ length: 6 }, () => new Array<number>(6).fill(0));
      const Jtr = new Array<number>(6).fill(0);
      const eps = 1e-4;

      const Jcols: number[][] = [];
      for (let j = 0; j < 6; j++) {
        const vp = [...vec];
        vp[j] += eps;
        const rp = evalErr(vp);
        const col = rp.map((val, i) => (val - r0[i]) / eps);
        Jcols.push(col);
      }
      for (let j = 0; j < 6; j++) {
        for (let m = 0; m < r0.length; m++) {
          Jtr[j] -= Jcols[j][m] * r0[m];
        }
        for (let l = j; l < 6; l++) {
          let sum = 0;
          for (let m = 0; m < r0.length; m++) sum += Jcols[j][m] * Jcols[l][m];
          JtJ[j][l] = sum;
          JtJ[l][j] = sum;
        }
        JtJ[j][j] += 1e-3 * (JtJ[j][j] + 1);
      }

      const delta = solveLinearSystem(JtJ, Jtr);
      if (delta) {
        const nextVec = vec.map((v, j) => v + delta[j]);
        const rNext = evalErr(nextVec);
        const costNext = rNext.reduce((s, e) => s + e * e, 0);
        if (costNext < cost0 && nextVec[5] > 0.05) {
          poses[k] = {
            rvec: [nextVec[0], nextVec[1], nextVec[2]],
            tvec: [nextVec[3], nextVec[4], nextVec[5]],
          };
        }
      }
    }

    // 4b. Refine shared 8 lens parameters
    const evalAllIntr = (intr: number[]): number[] => {
      const p = {
        fx: intr[0], fy: intr[1], cx: intr[2], cy: intr[3],
        k1: intr[4], k2: intr[5], p1: intr[6], p2: intr[7],
      };
      const errs: number[] = [];
      for (let k = 0; k < views.length; k++) {
        const R = rodriguesToMatrix3(poses[k].rvec);
        const t = poses[k].tvec;
        for (const c of views[k].corners) {
          const X = R[0] * c.worldX + R[1] * c.worldY + t[0];
          const Y = R[3] * c.worldX + R[4] * c.worldY + t[1];
          const Z = R[6] * c.worldX + R[7] * c.worldY + t[2];
          const proj = projectPointDistorted(X, Y, Z, p);
          errs.push(proj.u - c.u, proj.v - c.v);
        }
      }
      return errs;
    };

    const r0 = evalAllIntr(intrinsics);
    const JtJ = Array.from({ length: 8 }, () => new Array<number>(8).fill(0));
    const Jtr = new Array<number>(8).fill(0);
    const epsArr = [1.0, 1.0, 1.0, 1.0, 1e-4, 1e-4, 1e-4, 1e-4];

    const Jcols: number[][] = [];
    for (let j = 0; j < 8; j++) {
      const ip = [...intrinsics];
      ip[j] += epsArr[j];
      const rp = evalAllIntr(ip);
      Jcols.push(rp.map((val, i) => (val - r0[i]) / epsArr[j]));
    }
    for (let j = 0; j < 8; j++) {
      for (let m = 0; m < r0.length; m++) Jtr[j] -= Jcols[j][m] * r0[m];
      for (let l = j; l < 8; l++) {
        let sum = 0;
        for (let m = 0; m < r0.length; m++) sum += Jcols[j][m] * Jcols[l][m];
        JtJ[j][l] = sum;
        JtJ[l][j] = sum;
      }
      JtJ[j][j] += lambdaIntr * (JtJ[j][j] + 1);
    }

    const delta = solveLinearSystem(JtJ, Jtr);
    if (delta) {
      const nextIntr = intrinsics.map((v, j) => v + delta[j]);
      // Sanity clamp distortion coefficients to prevent overfitting blow-up
      nextIntr[4] = Math.max(-0.85, Math.min(0.85, nextIntr[4]));
      nextIntr[5] = Math.max(-1.2, Math.min(1.2, nextIntr[5]));
      nextIntr[6] = Math.max(-0.08, Math.min(0.08, nextIntr[6]));
      nextIntr[7] = Math.max(-0.08, Math.min(0.08, nextIntr[7]));

      const nextRms = computeTotalRms(nextIntr, poses);
      if (
        nextRms < currentRms &&
        nextIntr[0] > width * 0.3 &&
        nextIntr[1] > height * 0.3
      ) {
        const improved = currentRms - nextRms;
        for (let j = 0; j < 8; j++) intrinsics[j] = nextIntr[j];
        currentRms = nextRms;
        lambdaIntr = Math.max(1e-5, lambdaIntr * 0.5);
        if (improved < 1e-4) break;
      } else {
        lambdaIntr = Math.min(1e4, lambdaIntr * 4);
      }
    }
  }

  return {
    width,
    height,
    fx: intrinsics[0],
    fy: intrinsics[1],
    cx: intrinsics[2],
    cy: intrinsics[3],
    k1: intrinsics[4],
    k2: intrinsics[5],
    p1: intrinsics[6],
    p2: intrinsics[7],
    rmsErrorPx: currentRms,
    calibratedAt: Date.now(),
  };
}

function lensStorageKey(deviceId: string, width: number, height: number): string {
  return `${LENS_STORAGE_PREFIX}${deviceId || 'default'}:${width}x${height}`;
}

export function saveLensProfile(
  deviceId: string,
  profile: LensProfile
): void {
  try {
    localStorage.setItem(
      lensStorageKey(deviceId, profile.width, profile.height),
      JSON.stringify(profile)
    );
  } catch {
    // Storage quota full
  }
}

export function loadLensProfile(
  deviceId: string,
  width: number,
  height: number
): LensProfile | null {
  try {
    const raw = localStorage.getItem(lensStorageKey(deviceId, width, height));
    if (!raw) return null;
    const parsed = JSON.parse(raw) as LensProfile;
    if (
      typeof parsed?.fx === 'number' &&
      typeof parsed?.fy === 'number' &&
      parsed.fx > 0
    ) {
      return parsed;
    }
    return null;
  } catch {
    return null;
  }
}

export function clearLensProfile(
  deviceId: string,
  width: number,
  height: number
): void {
  try {
    localStorage.removeItem(lensStorageKey(deviceId, width, height));
  } catch {
    // Ignore
  }
}

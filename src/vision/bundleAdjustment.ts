import * as THREE from 'three';
import { CHARUCO_INNER_CORNERS_5X7 } from './charucoDetector';
import {
  matrix4ToRigidPose,
  rigidPoseToMatrix4,
  rodriguesToMatrix3,
  solveLinearSystem,
  undistortPixel,
  type LensProfile,
  type RigidPoseVec,
} from './lensCalibration';

export interface CharucoObsCorner {
  id: number;
  u: number; // raw pixel X
  v: number; // raw pixel Y
}

export interface BundleObservationFrame {
  cameraId: string;
  frameIndex: number; // aligned board-pose slot across cameras
  corners: CharucoObsCorner[];
}

export interface BundleAdjustmentInput {
  referenceCameraId: string;
  cameras: Map<string, LensProfile>;
  observations: BundleObservationFrame[];
  squareSizeMeters: number;
  iterations?: number;
}

export interface BundleAdjustmentResult {
  /** Refined Camera -> World Matrix4 per camera (World Origin = Board Frame 0 center, +Y up) */
  cameraWorldMatrices: Map<string, THREE.Matrix4>;
  beforeRmsPx: number;
  afterRmsPx: number;
  perCameraRmsPx: Map<string, number>;
  frameCount: number;
}

const HUBER_DELTA_PX = 3.0;

function huberWeight(err: number): number {
  const absE = Math.abs(err);
  if (absE <= HUBER_DELTA_PX) return 1.0;
  return HUBER_DELTA_PX / absE;
}

const cornerWorldById = new Map<number, { x: number; z: number }>();
function getCornerBoardXZ(
  id: number,
  squareSizeMeters: number
): { x: number; z: number } {
  const key = id * 1000 + Math.round(squareSizeMeters * 10000);
  const cached = cornerWorldById.get(key);
  if (cached) return cached;
  const spec = CHARUCO_INNER_CORNERS_5X7[id];
  const val = spec
    ? { x: spec.unitX * squareSizeMeters, z: spec.unitY * squareSizeMeters }
    : { x: 0, z: 0 };
  cornerWorldById.set(key, val);
  return val;
}

/**
 * Projects board corner `(bx, 0, bz)` through board-to-world pose -> world-to-camera pose
 * into undistorted normalized camera coordinates `(x_n, y_n)` and back to ideal pixels.
 */
function projectCornerViaBA(
  bx: number,
  bz: number,
  boardToWorldR: readonly number[],
  boardToWorldT: readonly [number, number, number],
  worldToCamR: readonly number[],
  worldToCamT: readonly [number, number, number],
  lens: LensProfile
): { u: number; v: number; z: number } {
  // Board (bx, 0, bz) -> World
  const wx = boardToWorldR[0] * bx + boardToWorldR[2] * bz + boardToWorldT[0];
  const wy = boardToWorldR[3] * bx + boardToWorldR[5] * bz + boardToWorldT[1];
  const wz = boardToWorldR[6] * bx + boardToWorldR[8] * bz + boardToWorldT[2];

  // World -> Camera
  const cx = worldToCamR[0] * wx + worldToCamR[1] * wy + worldToCamR[2] * wz + worldToCamT[0];
  const cy = worldToCamR[3] * wx + worldToCamR[4] * wy + worldToCamR[5] * wz + worldToCamT[1];
  const cz = worldToCamR[6] * wx + worldToCamR[7] * wy + worldToCamR[8] * wz + worldToCamT[2];

  const invZ = 1 / Math.max(1e-4, cz);
  return {
    u: lens.fx * (cx * invZ) + lens.cx,
    v: lens.fy * (cy * invZ) + lens.cy,
    z: cz,
  };
}

/**
 * Fast closed-form planar pose estimate (`T_boardToCam`) from undistorted normalized corners.
 */
function estimateBoardToCamPose(
  obs: BundleObservationFrame,
  lens: LensProfile,
  squareSizeMeters: number
): RigidPoseVec | null {
  if (obs.corners.length < 4) return null;

  const AtA = Array.from({ length: 8 }, () => new Array<number>(8).fill(0));
  const Atb = new Array<number>(8).fill(0);

  for (const c of obs.corners) {
    const { x, z } = getCornerBoardXZ(c.id, squareSizeMeters);
    const und = undistortPixel(c.u, c.v, lens);
    const u = und.xNorm;
    const v = und.yNorm;

    const r1 = [x, z, 1, 0, 0, 0, -u * x, -u * z];
    const r2 = [0, 0, 0, x, z, 1, -v * x, -v * z];
    for (let j = 0; j < 8; j++) {
      Atb[j] += r1[j] * u + r2[j] * v;
      for (let k = 0; k < 8; k++) {
        AtA[j][k] += r1[j] * r1[k] + r2[j] * r2[k];
      }
    }
  }
  for (let j = 0; j < 8; j++) AtA[j][j] += 1e-10;
  const h = solveLinearSystem(AtA, Atb);
  if (!h) return null;

  const sign = 1; // positive depth check below
  const c1 = new THREE.Vector3(h[0] * sign, h[3] * sign, h[6] * sign);
  const c3 = new THREE.Vector3(h[1] * sign, h[4] * sign, h[7] * sign);
  const t = new THREE.Vector3(h[2] * sign, h[5] * sign, 1.0);
  const scale = Math.max(1e-6, Math.sqrt(c1.length() * c3.length()));
  t.divideScalar(scale);
  if (t.z < 0) {
    c1.negate();
    c3.negate();
    t.negate();
  }
  if (t.z < 0.05) t.z = 0.5;

  // Symmetric polar orthogonalization (+Y up off board plane y = 0)
  c1.normalize();
  c3.normalize();
  const uP = c1.clone().add(c3);
  const uM = c1.clone().sub(c3);
  if (uP.lengthSq() < 1e-8 || uM.lengthSq() < 1e-8) return null;
  uP.normalize();
  uM.normalize();
  const xAxis = uP.clone().add(uM).normalize();
  const zAxis = uP.clone().sub(uM).normalize();
  const yAxis = new THREE.Vector3().crossVectors(zAxis, xAxis).normalize();

  const mat = new THREE.Matrix4().makeBasis(xAxis, yAxis, zAxis).setPosition(t);
  return matrix4ToRigidPose(mat);
}

/**
 * Multi-Camera Joint Bundle Adjustment (damped Levenberg-Marquardt with Huber loss).
 * Holds per-camera `LensProfile` fixed, anchors Frame 0 flat on table `y = 0` to eliminate
 * gauge freedom, and jointly refines non-reference camera poses & moving board poses.
 */
export function runBundleAdjustment(
  input: BundleAdjustmentInput
): BundleAdjustmentResult | null {
  const { referenceCameraId, cameras, observations, squareSizeMeters } = input;
  const maxIters = input.iterations ?? 20;

  // Pre-undistort all observations once so BA works in ideal pinhole pixel space
  const undistortedObs = observations.map((obs) => {
    const lens = cameras.get(obs.cameraId);
    if (!lens) return null;
    const corners = obs.corners.map((c) => {
      const und = undistortPixel(c.u, c.v, lens);
      return {
        id: c.id,
        u: lens.fx * und.xNorm + lens.cx,
        v: lens.fy * und.yNorm + lens.cy,
      };
    });
    return { ...obs, corners };
  }).filter((o): o is BundleObservationFrame => o !== null && o.corners.length >= 4);

  if (undistortedObs.length === 0) return null;

  // 1. Identify frame index 0 (anchor board resting flat on table y = 0)
  const frameIds = Array.from(new Set(undistortedObs.map((o) => o.frameIndex))).sort((a, b) => a - b);
  const anchorFrameId = frameIds[0];

  // Initial Board-to-Cam poses for every observation
  const b2cMap = new Map<string, RigidPoseVec>();
  for (const obs of undistortedObs) {
    const lens = cameras.get(obs.cameraId)!;
    const pose = estimateBoardToCamPose(obs, lens, squareSizeMeters);
    if (pose) b2cMap.set(`${obs.cameraId}#${obs.frameIndex}`, pose);
  }

  // Initialize camera World-to-Cam poses (`T_worldToCam`) & board poses (`T_boardToWorld`)
  const worldToCam = new Map<string, RigidPoseVec>();
  const boardToWorld = new Map<number, RigidPoseVec>();

  // Anchor Board 0 at World Origin (0,0,0)
  boardToWorld.set(anchorFrameId, { rvec: [0, 0, 0], tvec: [0, 0, 0] });

  // First pass: cameras directly observing anchor Frame 0
  for (const obs of undistortedObs) {
    if (obs.frameIndex !== anchorFrameId) continue;
    const p = b2cMap.get(`${obs.cameraId}#${obs.frameIndex}`);
    if (p) worldToCam.set(obs.cameraId, p);
  }

  // Second pass: chain remaining board frames & cameras via Reference Camera
  for (let pass = 0; pass < 3; pass++) {
    for (const obs of undistortedObs) {
      const pB2C = b2cMap.get(`${obs.cameraId}#${obs.frameIndex}`);
      if (!pB2C) continue;
      const mB2C = rigidPoseToMatrix4(pB2C);

      if (worldToCam.has(obs.cameraId) && !boardToWorld.has(obs.frameIndex)) {
        const mC2W = rigidPoseToMatrix4(worldToCam.get(obs.cameraId)!).invert();
        const mB2W = mC2W.multiply(mB2C);
        boardToWorld.set(obs.frameIndex, matrix4ToRigidPose(mB2W));
      } else if (!worldToCam.has(obs.cameraId) && boardToWorld.has(obs.frameIndex)) {
        const mW2B = rigidPoseToMatrix4(boardToWorld.get(obs.frameIndex)!).invert();
        const mW2C = mB2C.clone().multiply(mW2B);
        worldToCam.set(obs.cameraId, matrix4ToRigidPose(mW2C));
      }
    }
  }

  // Guarantee reference camera is present
  if (!worldToCam.has(referenceCameraId) && worldToCam.size === 0) {
    return null;
  }

  const evalRms = () => {
    let totalSq = 0;
    let totalN = 0;
    const perCamSq = new Map<string, number>();
    const perCamN = new Map<string, number>();

    for (const obs of undistortedObs) {
      const w2c = worldToCam.get(obs.cameraId);
      const b2w = boardToWorld.get(obs.frameIndex);
      const lens = cameras.get(obs.cameraId);
      if (!w2c || !b2w || !lens) continue;

      const Rw2c = rodriguesToMatrix3(w2c.rvec);
      const Rb2w = rodriguesToMatrix3(b2w.rvec);
      let cSq = perCamSq.get(obs.cameraId) ?? 0;
      let cN = perCamN.get(obs.cameraId) ?? 0;

      for (const c of obs.corners) {
        const { x, z } = getCornerBoardXZ(c.id, squareSizeMeters);
        const proj = projectCornerViaBA(x, z, Rb2w, b2w.tvec, Rw2c, w2c.tvec, lens);
        const e2 = (proj.u - c.u) ** 2 + (proj.v - c.v) ** 2;
        totalSq += e2;
        totalN += 1;
        cSq += e2;
        cN += 1;
      }
      perCamSq.set(obs.cameraId, cSq);
      perCamN.set(obs.cameraId, cN);
    }

    const perCameraRmsPx = new Map<string, number>();
    perCamSq.forEach((sq, camId) => {
      const n = perCamN.get(camId) ?? 1;
      perCameraRmsPx.set(camId, Math.sqrt(sq / n));
    });

    return {
      rms: totalN > 0 ? Math.sqrt(totalSq / totalN) : 0,
      perCameraRmsPx,
    };
  };

  const beforeRmsPx = evalRms().rms;
  let damp = 1e-2;
  const eps = 1e-4;

  // Group observations by camera & frame for fast alternating 6x6 LM updates
  const obsByCam = new Map<string, BundleObservationFrame[]>();
  const obsByFrame = new Map<number, BundleObservationFrame[]>();
  for (const obs of undistortedObs) {
    if (!obsByCam.has(obs.cameraId)) obsByCam.set(obs.cameraId, []);
    obsByCam.get(obs.cameraId)!.push(obs);
    if (!obsByFrame.has(obs.frameIndex)) obsByFrame.set(obs.frameIndex, []);
    obsByFrame.get(obs.frameIndex)!.push(obs);
  }

  for (let iter = 0; iter < maxIters; iter++) {
    // 1. Optimize each camera's 6-DOF pose (`worldToCam`)
    obsByCam.forEach((camObsList, camId) => {
      const base = worldToCam.get(camId);
      const lens = cameras.get(camId);
      if (!base || !lens) return;
      const vec = [...base.rvec, ...base.tvec];

      const evalVec = (v6: number[]): number[] => {
        const Rw2c = rodriguesToMatrix3([v6[0], v6[1], v6[2]]);
        const t: [number, number, number] = [v6[3], v6[4], v6[5]];
        const errs: number[] = [];
        for (const obs of camObsList) {
          const b2w = boardToWorld.get(obs.frameIndex);
          if (!b2w) continue;
          const Rb2w = rodriguesToMatrix3(b2w.rvec);
          for (const c of obs.corners) {
            const { x, z } = getCornerBoardXZ(c.id, squareSizeMeters);
            const p = projectCornerViaBA(x, z, Rb2w, b2w.tvec, Rw2c, t, lens);
            errs.push(p.u - c.u, p.v - c.v);
          }
        }
        return errs;
      };

      const r0 = evalVec(vec);
      if (r0.length < 6) return;
      const weights = r0.map(huberWeight);
      const cost0 = r0.reduce((s, e, i) => s + weights[i] * e * e, 0);

      const Jcols: number[][] = [];
      for (let j = 0; j < 6; j++) {
        const vp = [...vec];
        vp[j] += eps;
        const rp = evalVec(vp);
        Jcols.push(rp.map((val, i) => (val - r0[i]) / eps));
      }

      const JtJ = Array.from({ length: 6 }, () => new Array<number>(6).fill(0));
      const Jtr = new Array<number>(6).fill(0);
      for (let j = 0; j < 6; j++) {
        for (let m = 0; m < r0.length; m++) {
          Jtr[j] -= weights[m] * Jcols[j][m] * r0[m];
        }
        for (let l = j; l < 6; l++) {
          let sum = 0;
          for (let m = 0; m < r0.length; m++) {
            sum += weights[m] * Jcols[j][m] * Jcols[l][m];
          }
          JtJ[j][l] = sum;
          JtJ[l][j] = sum;
        }
        JtJ[j][j] += damp * (JtJ[j][j] + 1);
      }

      const d = solveLinearSystem(JtJ, Jtr);
      if (d) {
        const nextVec = vec.map((v, j) => v + d[j]);
        const rNext = evalVec(nextVec);
        const costNext = rNext.reduce((s, e, i) => s + weights[i] * e * e, 0);
        if (costNext < cost0) {
          worldToCam.set(camId, {
            rvec: [nextVec[0], nextVec[1], nextVec[2]],
            tvec: [nextVec[3], nextVec[4], nextVec[5]],
          });
        }
      }
    });

    // 2. Optimize each moving board frame's 6-DOF pose (`boardToWorld`), keeping Frame 0 anchored
    obsByFrame.forEach((fObsList, frameIdx) => {
      if (frameIdx === anchorFrameId) return;
      const base = boardToWorld.get(frameIdx);
      if (!base) return;
      const vec = [...base.rvec, ...base.tvec];

      const evalVec = (v6: number[]): number[] => {
        const Rb2w = rodriguesToMatrix3([v6[0], v6[1], v6[2]]);
        const t: [number, number, number] = [v6[3], v6[4], v6[5]];
        const errs: number[] = [];
        for (const obs of fObsList) {
          const w2c = worldToCam.get(obs.cameraId);
          const lens = cameras.get(obs.cameraId);
          if (!w2c || !lens) continue;
          const Rw2c = rodriguesToMatrix3(w2c.rvec);
          for (const c of obs.corners) {
            const { x, z } = getCornerBoardXZ(c.id, squareSizeMeters);
            const p = projectCornerViaBA(x, z, Rb2w, t, Rw2c, w2c.tvec, lens);
            errs.push(p.u - c.u, p.v - c.v);
          }
        }
        return errs;
      };

      const r0 = evalVec(vec);
      if (r0.length < 6) return;
      const weights = r0.map(huberWeight);
      const cost0 = r0.reduce((s, e, i) => s + weights[i] * e * e, 0);

      const Jcols: number[][] = [];
      for (let j = 0; j < 6; j++) {
        const vp = [...vec];
        vp[j] += eps;
        const rp = evalVec(vp);
        Jcols.push(rp.map((val, i) => (val - r0[i]) / eps));
      }

      const JtJ = Array.from({ length: 6 }, () => new Array<number>(6).fill(0));
      const Jtr = new Array<number>(6).fill(0);
      for (let j = 0; j < 6; j++) {
        for (let m = 0; m < r0.length; m++) {
          Jtr[j] -= weights[m] * Jcols[j][m] * r0[m];
        }
        for (let l = j; l < 6; l++) {
          let sum = 0;
          for (let m = 0; m < r0.length; m++) {
            sum += weights[m] * Jcols[j][m] * Jcols[l][m];
          }
          JtJ[j][l] = sum;
          JtJ[l][j] = sum;
        }
        JtJ[j][j] += damp * (JtJ[j][j] + 1);
      }

      const d = solveLinearSystem(JtJ, Jtr);
      if (d) {
        const nextVec = vec.map((v, j) => v + d[j]);
        const rNext = evalVec(nextVec);
        const costNext = rNext.reduce((s, e, i) => s + weights[i] * e * e, 0);
        if (costNext < cost0) {
          boardToWorld.set(frameIdx, {
            rvec: [nextVec[0], nextVec[1], nextVec[2]],
            tvec: [nextVec[3], nextVec[4], nextVec[5]],
          });
        }
      }
    });

    damp = Math.max(1e-4, damp * 0.85);
  }

  const finalEval = evalRms();
  const cameraWorldMatrices = new Map<string, THREE.Matrix4>();
  worldToCam.forEach((w2c, camId) => {
    cameraWorldMatrices.set(camId, rigidPoseToMatrix4(w2c).invert());
  });

  return {
    cameraWorldMatrices,
    beforeRmsPx,
    afterRmsPx: finalEval.rms,
    perCameraRmsPx: finalEval.perCameraRmsPx,
    frameCount: frameIds.length,
  };
}

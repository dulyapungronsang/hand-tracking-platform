import * as THREE from 'three';
import type { Handedness } from '../types/tracking';

const DEG2RAD = Math.PI / 180;

// 20 parent -> child bone segments ordered along kinematic chains from wrist #0
const BONE_SEGMENTS: ReadonlyArray<readonly [number, number]> = [
  // Thumb (0..3)
  [0, 1],
  [1, 2],
  [2, 3],
  [3, 4],
  // Index (4..7)
  [0, 5],
  [5, 6],
  [6, 7],
  [7, 8],
  // Middle (8..11)
  [0, 9],
  [9, 10],
  [10, 11],
  [11, 12],
  // Ring (12..15)
  [0, 13],
  [13, 14],
  [14, 15],
  [15, 16],
  // Pinky (16..19)
  [0, 17],
  [17, 18],
  [18, 19],
  [19, 20],
];

// Anatomical [minRatio, maxRatio] relative to palm length dist(#0, #9)
const BONE_PALM_RATIOS: ReadonlyArray<readonly [number, number]> = [
  // Thumb
  [0.24, 0.56],
  [0.24, 0.52],
  [0.18, 0.42],
  [0.15, 0.36],
  // Index
  [0.78, 1.18],
  [0.34, 0.60],
  [0.20, 0.42],
  [0.15, 0.34],
  // Middle
  [0.88, 1.12],
  [0.38, 0.64],
  [0.22, 0.46],
  [0.16, 0.35],
  // Ring
  [0.78, 1.14],
  [0.34, 0.60],
  [0.21, 0.44],
  [0.15, 0.34],
  // Pinky
  [0.68, 1.06],
  [0.26, 0.50],
  [0.16, 0.36],
  [0.14, 0.32],
];

const FINGER_CHAINS = [
  // [mcpIdx, pipIdx, dipIdx, tipIdx, proxSegIdx, midSegIdx, distSegIdx]
  [5, 6, 7, 8, 5, 6, 7],     // Index
  [9, 10, 11, 12, 9, 10, 11], // Middle
  [13, 14, 15, 16, 13, 14, 15], // Ring
  [17, 18, 19, 20, 17, 18, 19], // Pinky
] as const;

const MCP_MIN_FLEX_RAD = -20 * DEG2RAD;
const MCP_MAX_FLEX_RAD = 100 * DEG2RAD;
const MCP_MAX_SPLAY_RAD = 25 * DEG2RAD;

const PIP_MIN_FLEX_RAD = 0;
const PIP_MAX_FLEX_RAD = 110 * DEG2RAD;

const DIP_MIN_FLEX_RAD = 0;
const DIP_MAX_FLEX_RAD = 85 * DEG2RAD;

const THUMB_MIN_FLEX_RAD = -40 * DEG2RAD;
const THUMB_MAX_FLEX_RAD = 85 * DEG2RAD;
const THUMB_MAX_CONE_RAD = 85 * DEG2RAD;

const BONE_EMA_ALPHA = 0.08;

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

export interface HandIKBoneState {
  initialized: boolean;
  emaLengths: Float32Array;
}

export function createHandIKBoneState(): HandIKBoneState {
  return {
    initialized: false,
    emaLengths: new Float32Array(20),
  };
}

const defaultStates: Record<Handedness, HandIKBoneState> = {
  Left: createHandIKBoneState(),
  Right: createHandIKBoneState(),
};

export function resetDefaultHandIKStates(): void {
  defaultStates.Left.initialized = false;
  defaultStates.Right.initialized = false;
}

const _inSnap: THREE.Vector3[] = Array.from(
  { length: 21 },
  () => new THREE.Vector3()
);

/**
 * Applies lightweight anatomical bone-length stabilization and joint-angle clamping (IK)
 * to 21 3D hand landmarks so fingers never stretch, hyperextend backward, or twist sideways,
 * while keeping thumb tip `#4` free to execute tight `< 0.045m` pinches with index tip `#8`.
 */
export function applyHandIK(
  landmarks3D: readonly THREE.Vector3[],
  handedness: Handedness,
  boneState: HandIKBoneState = defaultStates[handedness],
  outJoints?: THREE.Vector3[]
): THREE.Vector3[] {
  const out: THREE.Vector3[] =
    outJoints && outJoints.length === 21
      ? outJoints
      : Array.from({ length: 21 }, () => new THREE.Vector3());

  if (landmarks3D.length < 21) {
    for (let i = 0; i < Math.min(landmarks3D.length, 21); i++) {
      out[i].copy(landmarks3D[i]);
    }
    return out;
  }

  // Snapshot inputs before any writes so aliasing (`landmarks3D === outJoints`) is 100% safe
  for (let i = 0; i < 21; i++) {
    _inSnap[i].copy(landmarks3D[i]);
    out[i].copy(_inSnap[i]);
  }
  const src = _inSnap;

  const rawPalmLen = src[0].distanceTo(src[9]);
  if (rawPalmLen < 0.025 || !Number.isFinite(rawPalmLen)) {
    return out;
  }
  const palmLen = clamp(rawPalmLen, 0.045, 0.16);

  // 1. Update slow EMA bone segment lengths clamped to anatomical palm ratios
  for (let s = 0; s < 20; s++) {
    const [pIdx, cIdx] = BONE_SEGMENTS[s];
    const [minR, maxR] = BONE_PALM_RATIOS[s];
    const rawSegLen = src[pIdx].distanceTo(src[cIdx]);
    const clampedSegLen = clamp(rawSegLen, palmLen * minR, palmLen * maxR);

    if (!boneState.initialized || boneState.emaLengths[s] <= 1e-4) {
      boneState.emaLengths[s] = clampedSegLen;
    } else {
      boneState.emaLengths[s] = clamp(
        boneState.emaLengths[s] * (1 - BONE_EMA_ALPHA) +
          clampedSegLen * BONE_EMA_ALPHA,
        palmLen * minR,
        palmLen * maxR
      );
    }
  }
  boneState.initialized = true;

  // 2. Build chirality-aware orthonormal palm basis from (#0, #5, #9, #17)
  const palmY = new THREE.Vector3().subVectors(src[9], src[0]);
  const rawLateral =
    handedness === 'Right'
      ? new THREE.Vector3().subVectors(src[5], src[17])
      : new THREE.Vector3().subVectors(src[17], src[5]);

  if (palmY.lengthSq() < 1e-6 || rawLateral.lengthSq() < 1e-6) {
    return out;
  }
  palmY.normalize();

  const palmarZ = new THREE.Vector3().crossVectors(rawLateral, palmY);
  if (palmarZ.lengthSq() < 1e-7) {
    return out;
  }
  palmarZ.normalize();

  // Self-orient palmarZ against actual observed finger curl (immune to mirrored selfie label flips!)
  let curlVote = 0;
  const voteVec = new THREE.Vector3();
  for (const [mcpIdx, pipIdx, , tipIdx] of FINGER_CHAINS) {
    voteVec.subVectors(src[tipIdx], src[pipIdx]);
    const vLen = voteVec.length();
    if (vLen > 0.01) {
      const mcpToPip = new THREE.Vector3().subVectors(src[pipIdx], src[mcpIdx]);
      if (mcpToPip.length() > 0.01) {
        voteVec.divideScalar(vLen);
        mcpToPip.normalize();
        const bend = new THREE.Vector3().subVectors(voteVec, mcpToPip);
        curlVote += bend.dot(palmarZ);
      }
    }
  }
  if (curlVote < -0.25) {
    palmarZ.negate();
  }

  const lateralX = new THREE.Vector3()
    .crossVectors(palmY, palmarZ)
    .normalize();

  // Stabilize palm metacarpal anchor lengths (#5, #9, #13, #17) from wrist #0
  const tmpDir = new THREE.Vector3();
  for (const [mcpJointIdx, segIdx] of [
    [5, 4],
    [9, 8],
    [13, 12],
    [17, 16],
  ] as const) {
    tmpDir.subVectors(src[mcpJointIdx], out[0]);
    if (tmpDir.lengthSq() > 1e-7) {
      tmpDir.normalize();
      out[mcpJointIdx]
        .copy(out[0])
        .addScaledVector(tmpDir, boneState.emaLengths[segIdx]);
    }
  }

  // 3. Constrain Index, Middle, Ring, and Pinky chains
  const rayForward = new THREE.Vector3();
  const rayLateral = new THREE.Vector3();
  const mcpDir = new THREE.Vector3();
  const planeNormal = new THREE.Vector3();
  const flexOrtho = new THREE.Vector3();
  const pipDir = new THREE.Vector3();
  const dipDir = new THREE.Vector3();

  for (const [
    mcpIdx,
    pipIdx,
    dipIdx,
    tipIdx,
    proxSegIdx,
    midSegIdx,
    distSegIdx,
  ] of FINGER_CHAINS) {
    // Natural metacarpal extension axis for this finger ray
    rayForward.subVectors(out[mcpIdx], out[0]);
    if (rayForward.lengthSq() < 1e-7) {
      rayForward.copy(palmY);
    } else {
      rayForward.normalize();
    }
    // Orthonormalize rayForward & rayLateral against palmarZ
    rayLateral.crossVectors(rayForward, palmarZ);
    if (rayLateral.lengthSq() < 1e-7) {
      rayLateral.copy(lateralX);
    } else {
      rayLateral.normalize();
    }
    rayForward.crossVectors(palmarZ, rayLateral).normalize();

    // 3a. MCP Joint: clamp flexion (-20°..100°) and lateral splay (-25°..25°)
    tmpDir.subVectors(src[pipIdx], src[mcpIdx]);
    if (tmpDir.lengthSq() < 1e-7) {
      mcpDir.copy(rayForward);
    } else {
      tmpDir.normalize();
      const splayComp = clamp(tmpDir.dot(rayLateral), -1, 1);
      const clampedSplay = clamp(
        Math.asin(splayComp),
        -MCP_MAX_SPLAY_RAD,
        MCP_MAX_SPLAY_RAD
      );

      const fComp = tmpDir.dot(rayForward);
      const zComp = tmpDir.dot(palmarZ);
      const rawFlex = Math.atan2(zComp, fComp);
      const clampedFlex = clamp(rawFlex, MCP_MIN_FLEX_RAD, MCP_MAX_FLEX_RAD);

      const cosSplay = Math.cos(clampedSplay);
      mcpDir
        .set(0, 0, 0)
        .addScaledVector(rayForward, cosSplay * Math.cos(clampedFlex))
        .addScaledVector(palmarZ, cosSplay * Math.sin(clampedFlex))
        .addScaledVector(rayLateral, Math.sin(clampedSplay))
        .normalize();

      // Finger 1-DOF flexion plane normal (perpendicular to splayed finger plane)
      planeNormal
        .set(0, 0, 0)
        .addScaledVector(rayLateral, Math.cos(clampedSplay))
        .addScaledVector(rayForward, -Math.sin(clampedSplay))
        .normalize();
    }

    if (planeNormal.lengthSq() < 1e-7) {
      planeNormal.copy(rayLateral);
    }

    out[pipIdx]
      .copy(out[mcpIdx])
      .addScaledVector(mcpDir, boneState.emaLengths[proxSegIdx]);

    // 3b. PIP Joint: project onto 1-DOF flexion plane & clamp flexion [0°..110°]
    // Palmar flexion around planeNormal obeys: flexOrtho = planeNormal x mcpDir
    // Check sign: at 0 splay, planeNormal = rayLateral, mcpDir = rayForward =>
    // rayLateral x rayForward = -(rayForward x rayLateral) = +palmarZ?
    // Wait: rayLateral = rayForward x palmarZ => rayLateral x rayForward = -(rayForward x (rayForward x palmarZ)) = +palmarZ!
    flexOrtho.crossVectors(planeNormal, mcpDir).normalize();
    if (flexOrtho.dot(palmarZ) < 0 && mcpDir.dot(rayForward) > 0.2) {
      flexOrtho.negate();
    }

    tmpDir.subVectors(src[dipIdx], src[pipIdx]);
    if (tmpDir.lengthSq() < 1e-7) {
      pipDir.copy(mcpDir);
    } else {
      // Remove sideways out-of-plane twist component along planeNormal
      const outOfPlane = tmpDir.dot(planeNormal);
      tmpDir.addScaledVector(planeNormal, -outOfPlane);
      if (tmpDir.lengthSq() < 1e-7) {
        pipDir.copy(mcpDir);
      } else {
        tmpDir.normalize();
        const rawPipFlex = Math.atan2(
          tmpDir.dot(flexOrtho),
          tmpDir.dot(mcpDir)
        );
        const clampedPipFlex = clamp(
          rawPipFlex,
          PIP_MIN_FLEX_RAD,
          PIP_MAX_FLEX_RAD
        );
        pipDir
          .set(0, 0, 0)
          .addScaledVector(mcpDir, Math.cos(clampedPipFlex))
          .addScaledVector(flexOrtho, Math.sin(clampedPipFlex))
          .normalize();
      }
    }

    out[dipIdx]
      .copy(out[pipIdx])
      .addScaledVector(pipDir, boneState.emaLengths[midSegIdx]);

    // 3c. DIP Joint: project onto 1-DOF flexion plane & clamp flexion [0°..85°]
    flexOrtho.crossVectors(planeNormal, pipDir).normalize();
    // Ensure flexOrtho continues curling in the same rotational sense around planeNormal
    const testCross = new THREE.Vector3().crossVectors(pipDir, flexOrtho);
    const refCross = new THREE.Vector3().crossVectors(
      rayForward,
      palmarZ
    );
    if (testCross.dot(refCross) < 0) {
      flexOrtho.negate();
    }

    tmpDir.subVectors(src[tipIdx], src[dipIdx]);
    if (tmpDir.lengthSq() < 1e-7) {
      dipDir.copy(pipDir);
    } else {
      const outOfPlane = tmpDir.dot(planeNormal);
      tmpDir.addScaledVector(planeNormal, -outOfPlane);
      if (tmpDir.lengthSq() < 1e-7) {
        dipDir.copy(pipDir);
      } else {
        tmpDir.normalize();
        const rawDipFlex = Math.atan2(
          tmpDir.dot(flexOrtho),
          tmpDir.dot(pipDir)
        );
        const clampedDipFlex = clamp(
          rawDipFlex,
          DIP_MIN_FLEX_RAD,
          DIP_MAX_FLEX_RAD
        );
        dipDir
          .set(0, 0, 0)
          .addScaledVector(pipDir, Math.cos(clampedDipFlex))
          .addScaledVector(flexOrtho, Math.sin(clampedDipFlex))
          .normalize();
      }
    }

    out[tipIdx]
      .copy(out[dipIdx])
      .addScaledVector(dipDir, boneState.emaLengths[distSegIdx]);
  }

  // 4. Thumb Chain (#0 -> #1 -> #2 -> #3 -> #4): generous opposition/flexion cone limits
  // without over-constraining #4 so tight thumb-index pinching (< 0.045m) stays effortless.
  const prevThumbDir = new THREE.Vector3();
  tmpDir.subVectors(src[1], out[0]);
  if (tmpDir.lengthSq() < 1e-7) {
    prevThumbDir.copy(lateralX);
  } else {
    prevThumbDir.copy(tmpDir).normalize();
  }
  out[1].copy(out[0]).addScaledVector(prevThumbDir, boneState.emaLengths[0]);

  for (const [parentIdx, childIdx, segIdx] of [
    [1, 2, 1],
    [2, 3, 2],
    [3, 4, 3],
  ] as const) {
    tmpDir.subVectors(src[childIdx], src[parentIdx]);
    if (tmpDir.lengthSq() < 1e-7) {
      tmpDir.copy(prevThumbDir);
    } else {
      tmpDir.normalize();
      const cosAngle = clamp(tmpDir.dot(prevThumbDir), -1, 1);
      const angle = Math.acos(cosAngle);

      // Clamp backward hyperextension relative to palmarZ (-40°..85°) & max cone (85°)
      const dorsalDot = -tmpDir.dot(palmarZ);
      const parentDorsalDot = -prevThumbDir.dot(palmarZ);
      if (dorsalDot - parentDorsalDot > Math.sin(-THUMB_MIN_FLEX_RAD)) {
        tmpDir.addScaledVector(palmarZ, 0.35).normalize();
      }

      if (angle > THUMB_MAX_CONE_RAD && angle > 1e-5) {
        const t = THUMB_MAX_FLEX_RAD / angle;
        tmpDir.lerpVectors(prevThumbDir, tmpDir, t).normalize();
      }
    }

    out[childIdx]
      .copy(out[parentIdx])
      .addScaledVector(tmpDir, boneState.emaLengths[segIdx]);
    prevThumbDir.copy(tmpDir);
  }

  // Pinch preservation: when raw thumb tip #4 and index tip #8 are in close pinch proximity (< 0.075m),
  // gently steer distal segment #3->#4 toward raw #4 so bone-length smoothing never widens a pinch!
  const rawPinchDist = src[4].distanceTo(src[8]);
  if (rawPinchDist < 0.075) {
    tmpDir.subVectors(src[4], out[3]);
    if (tmpDir.lengthSq() > 1e-7) {
      tmpDir.normalize();
      out[4]
        .copy(out[3])
        .addScaledVector(tmpDir, boneState.emaLengths[3]);
    }
  }

  return out;
}

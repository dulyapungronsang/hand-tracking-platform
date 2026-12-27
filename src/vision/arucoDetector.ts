import * as THREE from 'three';

export interface CameraIntrinsics {
  fx: number;
  fy: number;
  cx: number;
  cy: number;
  width: number;
  height: number;
}

export interface NormalizedCorner2D {
  u: number; // Raw unmirrored [0..1] horizontal video coordinate
  v: number; // Raw unmirrored [0..1] vertical video coordinate
}

export type OrderedQuadCorners = [
  NormalizedCorner2D, // TL (-s/2, 0, -s/2)
  NormalizedCorner2D, // TR (+s/2, 0, -s/2)
  NormalizedCorner2D, // BR (+s/2, 0, +s/2)
  NormalizedCorner2D, // BL (-s/2, 0, +s/2)
];

export interface SolvedMarkerPose {
  /** Camera-to-World Matrix4 (table marker center = (0,0,0), +Y straight up off table) */
  camToWorld: THREE.Matrix4;
  extrinsicElements: number[];
  reprojectionErrorPx: number;
  intrinsics: CameraIntrinsics;
  markerSizeMeters: number;
}

export const DEFAULT_HORIZONTAL_FOV_DEG = 62;
const MAX_DETECT_WIDTH = 480;

/**
 * Canonical OpenCV `DICT_4X4_50` Marker ID 0 inner 4x4 bit grid (1 = white, 0 = black).
 * Surrounded by a 1-cell black border (0) to form a 6x6 marker grid.
 */
export const ARUCO_DICT_4X4_ID0: ReadonlyArray<ReadonlyArray<0 | 1>> = [
  [1, 0, 1, 1],
  [0, 1, 0, 1],
  [0, 0, 1, 1],
  [1, 1, 0, 1],
];

function rotateGrid90CW(
  grid: ReadonlyArray<ReadonlyArray<0 | 1>>
): Array<Array<0 | 1>> {
  const n = grid.length;
  const out: Array<Array<0 | 1>> = Array.from({ length: n }, () =>
    new Array<0 | 1>(n).fill(0)
  );
  for (let r = 0; r < n; r++) {
    for (let c = 0; c < n; c++) {
      out[c][n - 1 - r] = grid[r][c];
    }
  }
  return out;
}

const ID0_ROTATIONS: ReadonlyArray<ReadonlyArray<ReadonlyArray<0 | 1>>> = (() => {
  const r0 = ARUCO_DICT_4X4_ID0.map((row) => [...row]);
  const r1 = rotateGrid90CW(r0);
  const r2 = rotateGrid90CW(r1);
  const r3 = rotateGrid90CW(r2);
  return [r0, r1, r2, r3];
})();

/**
 * Generates a crisp, high-contrast printable/displayable SVG of `DICT_4X4_50` Marker ID 0
 * (6x6 black/white grid inside a 1-cell white quiet zone = 8x8 viewBox).
 */
export function getArucoMarkerSvg(id = 0): string {
  if (id !== 0) {
    throw new Error('Only canonical DICT_4X4_50 Marker ID 0 is supported.');
  }

  const rects: string[] = [
    '<rect x="0" y="0" width="8" height="8.55" fill="#ffffff"/>',
    // 6x6 outer black marker square at (1, 1)
    '<rect x="1" y="1" width="6" height="6" fill="#000000"/>',
  ];

  // Punch white cells for 1-bits inside the 4x4 inner payload at offset (2, 2)
  for (let r = 0; r < 4; r++) {
    for (let c = 0; c < 4; c++) {
      if (ARUCO_DICT_4X4_ID0[r][c] === 1) {
        rects.push(
          `<rect x="${2 + c}" y="${2 + r}" width="1" height="1" fill="#ffffff"/>`
        );
      }
    }
  }

  // Subtle orientation caption in the bottom quiet margin (outside the 1-cell quiet zone)
  rects.push(
    '<text x="4" y="7.82" text-anchor="middle" font-family="monospace" font-size="0.34" fill="#52525b">▲ TOP (-Z) · ARUCO 4x4 ID:0</text>'
  );

  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 8 8.2" shape-rendering="crispEdges">${rects.join('')}</svg>`;
}

export function estimateCameraIntrinsics(
  width: number,
  height: number,
  horizontalFovDeg: number = DEFAULT_HORIZONTAL_FOV_DEG
): CameraIntrinsics {
  const safeW = Math.max(1, width);
  const safeH = Math.max(1, height);
  const clampedFov = Math.min(120, Math.max(30, horizontalFovDeg));
  const halfFovRad = (clampedFov * Math.PI) / 360;
  const fx = safeW * 0.5 / Math.tan(halfFovRad);
  return {
    fx,
    fy: fx,
    cx: safeW * 0.5,
    cy: safeH * 0.5,
    width: safeW,
    height: safeH,
  };
}

// --- General NxN Gaussian Elimination with Partial Pivoting ---

function solveLinearSystem(A: number[][], b: number[]): number[] | null {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);

  for (let col = 0; col < n; col++) {
    let pivotRow = col;
    let maxAbs = Math.abs(M[col][col]);
    for (let row = col + 1; row < n; row++) {
      const val = Math.abs(M[row][col]);
      if (val > maxAbs) {
        maxAbs = val;
        pivotRow = row;
      }
    }
    if (maxAbs < 1e-11) return null;

    if (pivotRow !== col) {
      const tmp = M[col];
      M[col] = M[pivotRow];
      M[pivotRow] = tmp;
    }

    const pivot = M[col][col];
    for (let row = col + 1; row < n; row++) {
      const factor = M[row][col] / pivot;
      if (factor === 0) continue;
      for (let k = col; k <= n; k++) {
        M[row][k] -= factor * M[col][k];
      }
    }
  }

  const x = new Array<number>(n).fill(0);
  for (let row = n - 1; row >= 0; row--) {
    let sum = M[row][n];
    for (let col = row + 1; col < n; col++) {
      sum -= M[row][col] * x[col];
    }
    x[row] = sum / M[row][row];
    if (!Number.isFinite(x[row])) return null;
  }
  return x;
}

/**
 * Solves exact 3x3 planar homography H (with h33 = 1) mapping 4 planar source points
 * `(sx_i, sy_i)` -> 4 destination points `(dx_i, dy_i)`.
 * Returns 9 row-major elements `[h11, h12, h13, h21, h22, h23, h31, h32, 1]`.
 */
export function computePlanarHomography4Point(
  src: ReadonlyArray<readonly [number, number]>,
  dst: ReadonlyArray<readonly [number, number]>
): number[] | null {
  if (src.length !== 4 || dst.length !== 4) return null;
  const A: number[][] = [];
  const b: number[] = [];

  for (let i = 0; i < 4; i++) {
    const [x, y] = src[i];
    const [u, v] = dst[i];
    A.push([x, y, 1, 0, 0, 0, -u * x, -u * y]);
    b.push(u);
    A.push([0, 0, 0, x, y, 1, -v * x, -v * y]);
    b.push(v);
  }

  const h = solveLinearSystem(A, b);
  if (!h) return null;
  return [h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], 1];
}

// --- Offscreen Grayscale + Adaptive Threshold + Contour Quad ArUco Detector ---

interface Pt2D {
  x: number;
  y: number;
}

// 8-connected clockwise Moore neighborhood offsets: W, NW, N, NE, E, SE, S, SW
const MOORE_DX = [-1, -1, 0, 1, 1, 1, 0, -1] as const;
const MOORE_DY = [0, -1, -1, -1, 0, 1, 1, 1] as const;

let sharedOffscreenCanvas: HTMLCanvasElement | null = null;

function getOffscreenContext(
  width: number,
  height: number
): CanvasRenderingContext2D | null {
  if (typeof document === 'undefined') return null;
  if (!sharedOffscreenCanvas) {
    sharedOffscreenCanvas = document.createElement('canvas');
  }
  if (
    sharedOffscreenCanvas.width !== width ||
    sharedOffscreenCanvas.height !== height
  ) {
    sharedOffscreenCanvas.width = width;
    sharedOffscreenCanvas.height = height;
  }
  return sharedOffscreenCanvas.getContext('2d', { willReadFrequently: true });
}

function perpendicularDistance(pt: Pt2D, a: Pt2D, b: Pt2D): number {
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const lenSq = dx * dx + dy * dy;
  if (lenSq < 1e-8) return Math.hypot(pt.x - a.x, pt.y - a.y);
  return Math.abs(dy * pt.x - dx * pt.y + b.x * a.y - b.y * a.x) / Math.sqrt(lenSq);
}

function rdpSimplifySegment(
  pts: readonly Pt2D[],
  startIdx: number,
  endIdx: number,
  epsilon: number,
  out: Pt2D[]
): void {
  if (endIdx <= startIdx + 1) return;
  let maxDist = -1;
  let splitIdx = -1;
  const a = pts[startIdx];
  const b = pts[endIdx];

  for (let i = startIdx + 1; i < endIdx; i++) {
    const d = perpendicularDistance(pts[i], a, b);
    if (d > maxDist) {
      maxDist = d;
      splitIdx = i;
    }
  }

  if (maxDist > epsilon && splitIdx !== -1) {
    rdpSimplifySegment(pts, startIdx, splitIdx, epsilon, out);
    out.push(pts[splitIdx]);
    rdpSimplifySegment(pts, splitIdx, endIdx, epsilon, out);
  }
}

function simplifyClosedContourToQuad(
  contour: readonly Pt2D[],
  perimeter: number
): [Pt2D, Pt2D, Pt2D, Pt2D] | null {
  if (contour.length < 12) return null;

  // Find farthest diameter pair on contour as closed-loop split anchors
  let idxA = 0;
  let maxD1 = -1;
  const p0 = contour[0];
  for (let i = 1; i < contour.length; i++) {
    const d = (contour[i].x - p0.x) ** 2 + (contour[i].y - p0.y) ** 2;
    if (d > maxD1) {
      maxD1 = d;
      idxA = i;
    }
  }

  let idxB = 0;
  let maxD2 = -1;
  const pA = contour[idxA];
  for (let i = 0; i < contour.length; i++) {
    const d = (contour[i].x - pA.x) ** 2 + (contour[i].y - pA.y) ** 2;
    if (d > maxD2) {
      maxD2 = d;
      idxB = i;
    }
  }
  if (idxA === idxB) return null;

  // Reorder cyclic contour starting at idxA
  const n = contour.length;
  const ordered: Pt2D[] = new Array(n + 1);
  for (let i = 0; i < n; i++) {
    ordered[i] = contour[(idxA + i) % n];
  }
  ordered[n] = contour[idxA];
  const splitB = (idxB - idxA + n) % n;

  // Sweep epsilon factor slightly so mildly curved lens distortion still yields 4 corners
  for (const epsRatio of [0.032, 0.048, 0.022, 0.065]) {
    const eps = perimeter * epsRatio;
    const poly: Pt2D[] = [ordered[0]];
    rdpSimplifySegment(ordered, 0, splitB, eps, poly);
    poly.push(ordered[splitB]);
    rdpSimplifySegment(ordered, splitB, n, eps, poly);

    if (poly.length === 4) {
      return [poly[0], poly[1], poly[2], poly[3]];
    }
  }

  return null;
}

function validateAndOrderClockwiseQuad(
  quad: [Pt2D, Pt2D, Pt2D, Pt2D],
  minAreaPx: number,
  maxAreaPx: number
): [Pt2D, Pt2D, Pt2D, Pt2D] | null {
  // Signed shoelace area in image coords (+X right, +Y down => clockwise > 0)
  let signedArea2 = 0;
  for (let i = 0; i < 4; i++) {
    const a = quad[i];
    const b = quad[(i + 1) % 4];
    signedArea2 += a.x * b.y - b.x * a.y;
  }

  const area = Math.abs(signedArea2) * 0.5;
  if (area < minAreaPx || area > maxAreaPx) return null;

  const cw: [Pt2D, Pt2D, Pt2D, Pt2D] =
    signedArea2 > 0
      ? [quad[0], quad[1], quad[2], quad[3]]
      : [quad[0], quad[3], quad[2], quad[1]];

  // Convexity & minimum side-length check
  for (let i = 0; i < 4; i++) {
    const pPrev = cw[(i + 3) % 4];
    const pCurr = cw[i];
    const pNext = cw[(i + 1) % 4];

    const e1x = pCurr.x - pPrev.x;
    const e1y = pCurr.y - pPrev.y;
    const e2x = pNext.x - pCurr.x;
    const e2y = pNext.y - pCurr.y;

    if (e1x * e1x + e1y * e1y < 144) return null; // Side < 12px
    const cross = e1x * e2y - e1y * e2x;
    if (cross <= 0) return null; // Must be strictly convex
  }

  return cw;
}

function refineQuadCornersSubpixel(
  contour: readonly Pt2D[],
  cwQuad: [Pt2D, Pt2D, Pt2D, Pt2D],
  quadCenter: Pt2D
): [Pt2D, Pt2D, Pt2D, Pt2D] {
  const n = contour.length;
  if (n < 24) {
    return [
      { x: cwQuad[0].x + 0.5, y: cwQuad[0].y + 0.5 },
      { x: cwQuad[1].x + 0.5, y: cwQuad[1].y + 0.5 },
      { x: cwQuad[2].x + 0.5, y: cwQuad[2].y + 0.5 },
      { x: cwQuad[3].x + 0.5, y: cwQuad[3].y + 0.5 },
    ];
  }

  // Locate closest contour index for each of the 4 clockwise vertices
  const findClosestIdx = (pts: readonly Pt2D[], target: Pt2D): number => {
    let bestI = 0;
    let bestD = Infinity;
    for (let i = 0; i < pts.length; i++) {
      const d = (pts[i].x - target.x) ** 2 + (pts[i].y - target.y) ** 2;
      if (d < bestD) {
        bestD = d;
        bestI = i;
      }
    }
    return bestI;
  };

  let pts = contour;
  let idxs = cwQuad.map((v) => findClosestIdx(pts, v));
  const dist01 = (idxs[1] - idxs[0] + n) % n;
  const dist03 = (idxs[3] - idxs[0] + n) % n;
  if (dist01 > dist03) {
    pts = [...contour].reverse();
    idxs = cwQuad.map((v) => findClosestIdx(pts, v));
  }

  // Fit 4 straight lines via 2D total-least-squares (PCA) along interior 64% of each side
  const lines: Array<{ nx: number; ny: number; c: number } | null> = [];
  for (let side = 0; side < 4; side++) {
    const start = idxs[side];
    const end = idxs[(side + 1) % 4];
    const span = (end - start + n) % n;
    if (span < 5) {
      lines.push(null);
      continue;
    }

    const trim = Math.max(1, Math.floor(span * 0.18));
    const count = span - 2 * trim;
    if (count < 3) {
      lines.push(null);
      continue;
    }

    let mx = 0;
    let my = 0;
    for (let k = trim; k < span - trim; k++) {
      const p = pts[(start + k) % n];
      mx += p.x + 0.5;
      my += p.y + 0.5;
    }
    mx /= count;
    my /= count;

    let sxx = 0;
    let sxy = 0;
    let syy = 0;
    for (let k = trim; k < span - trim; k++) {
      const p = pts[(start + k) % n];
      const dx = p.x + 0.5 - mx;
      const dy = p.y + 0.5 - my;
      sxx += dx * dx;
      sxy += dx * dy;
      syy += dy * dy;
    }

    const theta = 0.5 * Math.atan2(2 * sxy, sxx - syy);
    const tx = Math.cos(theta);
    const ty = Math.sin(theta);
    let nx = -ty;
    let ny = tx;
    let c = -(nx * mx + ny * my);

    // Orient normal outward from quad center and offset by exact 8-connected pixel half-step
    if (nx * quadCenter.x + ny * quadCenter.y + c > 0) {
      nx = -nx;
      ny = -ny;
      c = -c;
    }
    c -= 0.5 / Math.max(1, Math.abs(nx) + Math.abs(ny));

    lines.push({ nx, ny, c });
  }

  const refined: [Pt2D, Pt2D, Pt2D, Pt2D] = [
    { x: cwQuad[0].x + 0.5, y: cwQuad[0].y + 0.5 },
    { x: cwQuad[1].x + 0.5, y: cwQuad[1].y + 0.5 },
    { x: cwQuad[2].x + 0.5, y: cwQuad[2].y + 0.5 },
    { x: cwQuad[3].x + 0.5, y: cwQuad[3].y + 0.5 },
  ];

  for (let i = 0; i < 4; i++) {
    const lPrev = lines[(i + 3) % 4];
    const lCurr = lines[i];
    if (!lPrev || !lCurr) continue;

    const det = lPrev.nx * lCurr.ny - lPrev.ny * lCurr.nx;
    if (Math.abs(det) < 1e-4) continue;

    const ix = (lPrev.ny * lCurr.c - lCurr.ny * lPrev.c) / det;
    const iy = (lCurr.nx * lPrev.c - lPrev.nx * lCurr.c) / det;
    if (Math.hypot(ix - refined[i].x, iy - refined[i].y) <= 4.5) {
      refined[i] = { x: ix, y: iy };
    }
  }

  return refined;
}

function sampleBiliearGray(
  gray: Uint8Array,
  width: number,
  height: number,
  x: number,
  y: number
): number {
  const cx = Math.min(width - 1.001, Math.max(0, x));
  const cy = Math.min(height - 1.001, Math.max(0, y));
  const x0 = Math.floor(cx);
  const y0 = Math.floor(cy);
  const fx = cx - x0;
  const fy = cy - y0;
  const idx = y0 * width + x0;

  const v00 = gray[idx];
  const v10 = gray[idx + 1];
  const v01 = gray[idx + width];
  const v11 = gray[idx + width + 1];

  return (
    v00 * (1 - fx) * (1 - fy) +
    v10 * fx * (1 - fy) +
    v01 * (1 - fx) * fy +
    v11 * fx * fy
  );
}

/**
 * Pure grayscale buffer ArUco `DICT_4X4_50` ID 0 detector (usable in browser & headless tests).
 * Returns ordered `[TL, TR, BR, BL]` in normalized `[0..1]` image coordinates.
 */
export function detectMarkerCornersFromGrayscale(
  gray: Uint8Array,
  width: number,
  height: number
): OrderedQuadCorners | null {
  if (width < 32 || height < 32 || gray.length < width * height) {
    return null;
  }

  // 1. Build summed-area table (integral image) for fast O(1) local adaptive threshold
  const stride = width + 1;
  const sat = new Int32Array(stride * (height + 1));
  for (let y = 0; y < height; y++) {
    let rowSum = 0;
    const srcOff = y * width;
    const prevSatOff = y * stride;
    const currSatOff = (y + 1) * stride;
    for (let x = 0; x < width; x++) {
      rowSum += gray[srcOff + x];
      sat[currSatOff + x + 1] = sat[prevSatOff + x + 1] + rowSum;
    }
  }

  const radius = Math.max(7, Math.round(Math.min(width, height) / 22));
  const biasC = 7;
  const binary = new Uint8Array(width * height); // 1 = dark pixel

  // Keep 1px zero border around image so Moore contour tracer never steps out of bounds
  for (let y = 1; y < height - 1; y++) {
    const y0 = Math.max(0, y - radius);
    const y1 = Math.min(height, y + radius + 1);
    const rowOff = y * width;
    const sTop = y0 * stride;
    const sBot = y1 * stride;

    for (let x = 1; x < width - 1; x++) {
      const x0 = Math.max(0, x - radius);
      const x1 = Math.min(width, x + radius + 1);
      const count = (x1 - x0) * (y1 - y0);
      const sum =
        sat[sBot + x1] - sat[sTop + x1] - sat[sBot + x0] + sat[sTop + x0];
      if (gray[rowOff + x] * count < sum - biasC * count) {
        binary[rowOff + x] = 1;
      }
    }
  }

  // 2. External Moore-Neighbor contour extraction + quad candidate verification
  const visitedBorder = new Uint8Array(width * height);
  const minAreaPx = Math.max(196, width * height * 0.0025);
  const maxAreaPx = width * height * 0.88;

  let bestCorners: OrderedQuadCorners | null = null;
  let bestScore = -Infinity;

  const gridSrc: Array<[number, number]> = [
    [0, 0],
    [6, 0],
    [6, 6],
    [0, 6],
  ];

  for (let y = 1; y < height - 1; y++) {
    const rowOff = y * width;
    for (let x = 1; x < width - 1; x++) {
      const idx = rowOff + x;
      // Trigger external border start when transitioning light (0) -> dark (1)
      if (binary[idx] === 1 && binary[idx - 1] === 0 && visitedBorder[idx] === 0) {
        const contour: Pt2D[] = [];
        let cx = x;
        let cy = y;
        let backtrackDir = 0; // West (x - 1, y) is guaranteed 0
        let steps = 0;
        const maxSteps = (width + height) * 4;

        while (steps < maxSteps) {
          contour.push({ x: cx, y: cy });
          visitedBorder[cy * width + cx] = 1;

          let foundNext = false;
          for (let k = 1; k <= 8; k++) {
            const dir = (backtrackDir + k) & 7;
            const nx = cx + MOORE_DX[dir];
            const ny = cy + MOORE_DY[dir];
            if (binary[ny * width + nx] === 1) {
              // The neighbor checked just before `dir` was 0 (white); express its direction relative to (nx, ny)
              cx = nx;
              cy = ny;
              backtrackDir = ((dir & ~1) + 6) & 7;
              foundNext = true;
              break;
            }
          }

          if (!foundNext) break;
          steps += 1;
          if (cx === x && cy === y && steps > 4) {
            break;
          }
        }

        if (contour.length < 24) continue;

        let perimeter = 0;
        for (let i = 0; i < contour.length; i++) {
          const a = contour[i];
          const b = contour[(i + 1) % contour.length];
          perimeter += Math.hypot(b.x - a.x, b.y - a.y);
        }

        const rawQuad = simplifyClosedContourToQuad(contour, perimeter);
        if (!rawQuad) continue;

        const rawCwQuad = validateAndOrderClockwiseQuad(
          rawQuad,
          minAreaPx,
          maxAreaPx
        );
        if (!rawCwQuad) continue;

        const quadCenter: Pt2D = {
          x:
            (rawCwQuad[0].x +
              rawCwQuad[1].x +
              rawCwQuad[2].x +
              rawCwQuad[3].x) *
              0.25 +
            0.5,
          y:
            (rawCwQuad[0].y +
              rawCwQuad[1].y +
              rawCwQuad[2].y +
              rawCwQuad[3].y) *
              0.25 +
            0.5,
        };
        const cwQuad = refineQuadCornersSubpixel(contour, rawCwQuad, quadCenter);

        // 3. Perspective warp [0..6]x[0..6] -> cwQuad to sample 6x6 ArUco grid
        const H = computePlanarHomography4Point(gridSrc, [
          [cwQuad[0].x, cwQuad[0].y],
          [cwQuad[1].x, cwQuad[1].y],
          [cwQuad[2].x, cwQuad[2].y],
          [cwQuad[3].x, cwQuad[3].y],
        ]);
        if (!H) continue;

        const cellLuma = new Float32Array(36);
        let borderLumaSum = 0;
        let maxInnerLuma = 0;

        for (let r = 0; r < 6; r++) {
          for (let c = 0; c < 6; c++) {
            let subSum = 0;
            for (const subY of [0.32, 0.5, 0.68]) {
              for (const subX of [0.32, 0.5, 0.68]) {
                const gx = c + subX;
                const gy = r + subY;
                const denom = H[6] * gx + H[7] * gy + 1;
                if (Math.abs(denom) < 1e-6) continue;
                const px = (H[0] * gx + H[1] * gy + H[2]) / denom;
                const py = (H[3] * gx + H[4] * gy + H[5]) / denom;
                subSum += sampleBiliearGray(gray, width, height, px, py);
              }
            }
            const meanCell = subSum / 9;
            cellLuma[r * 6 + c] = meanCell;
            const isBorder = r === 0 || r === 5 || c === 0 || c === 5;
            if (isBorder) {
              borderLumaSum += meanCell;
            } else if (meanCell > maxInnerLuma) {
              maxInnerLuma = meanCell;
            }
          }
        }

        const meanBorderDark = borderLumaSum / 20;
        const contrast = maxInnerLuma - meanBorderDark;
        if (contrast < 24) continue;

        const bitThreshold = meanBorderDark + contrast * 0.48;

        // Verify outer 1-cell black border (at most 1 noisy cell allowed)
        let badBorderCells = 0;
        for (let r = 0; r < 6; r++) {
          for (let c = 0; c < 6; c++) {
            const isBorder = r === 0 || r === 5 || c === 0 || c === 5;
            if (isBorder && cellLuma[r * 6 + c] > bitThreshold) {
              badBorderCells += 1;
            }
          }
        }
        if (badBorderCells > 1) continue;

        // Match inner 4x4 bit pattern against all 4 rotations of ID 0
        for (let rot = 0; rot < 4; rot++) {
          const pattern = ID0_ROTATIONS[rot];
          let hamming = 0;
          for (let r = 0; r < 4; r++) {
            for (let c = 0; c < 4; c++) {
              const bit: 0 | 1 =
                cellLuma[(r + 1) * 6 + (c + 1)] > bitThreshold ? 1 : 0;
              if (bit !== pattern[r][c]) {
                hamming += 1;
              }
            }
          }

          if (hamming <= 1) {
            // If observed inner grid matches ID0 rotated by `rot * 90° CW`,
            // then observed corner `rot` is canonical Top-Left (TL)!
            const ordered: OrderedQuadCorners = [
              { u: cwQuad[rot % 4].x / width, v: cwQuad[rot % 4].y / height },
              {
                u: cwQuad[(rot + 1) % 4].x / width,
                v: cwQuad[(rot + 1) % 4].y / height,
              },
              {
                u: cwQuad[(rot + 2) % 4].x / width,
                v: cwQuad[(rot + 2) % 4].y / height,
              },
              {
                u: cwQuad[(rot + 3) % 4].x / width,
                v: cwQuad[(rot + 3) % 4].y / height,
              },
            ];

            const areaWeight =
              Math.abs(
                (cwQuad[0].x * cwQuad[1].y - cwQuad[1].x * cwQuad[0].y) +
                  (cwQuad[1].x * cwQuad[2].y - cwQuad[2].x * cwQuad[1].y) +
                  (cwQuad[2].x * cwQuad[3].y - cwQuad[3].x * cwQuad[2].y) +
                  (cwQuad[3].x * cwQuad[0].y - cwQuad[0].x * cwQuad[3].y)
              ) * 0.5;
            const candidateScore =
              areaWeight * (hamming === 0 ? 2.5 : 1.0) * (contrast / 100);

            if (candidateScore > bestScore) {
              bestScore = candidateScore;
              bestCorners = ordered;
            }
          }
        }
      }
    }
  }

  return bestCorners;
}

/**
 * Downscales live HTMLVideoElement onto an offscreen <= 480px canvas and detects
 * canonical `DICT_4X4_50` Marker ID 0 corners `[TL, TR, BR, BL]` in normalized `[0..1]` coords.
 */
export function detectMarkerCorners(
  video: HTMLVideoElement
): OrderedQuadCorners | null {
  if (
    video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA ||
    video.videoWidth === 0 ||
    video.videoHeight === 0
  ) {
    return null;
  }

  const scale = Math.min(1, MAX_DETECT_WIDTH / video.videoWidth);
  const w = Math.max(32, Math.round(video.videoWidth * scale));
  const h = Math.max(32, Math.round(video.videoHeight * scale));

  const ctx = getOffscreenContext(w, h);
  if (!ctx) return null;

  ctx.drawImage(video, 0, 0, w, h);
  const rgba = ctx.getImageData(0, 0, w, h).data;
  const gray = new Uint8Array(w * h);

  for (let i = 0, p = 0; i < gray.length; i++, p += 4) {
    gray[i] = (rgba[p] * 77 + rgba[p + 1] * 150 + rgba[p + 2] * 29) >> 8;
  }

  return detectMarkerCornersFromGrayscale(gray, w, h);
}

/**
 * Planar PnP via Homography Decomposition:
 * Solves Camera-to-World Matrix4 (`T_camToWorld`) from 4 ordered normalized image corners
 * `[TL, TR, BR, BL]` of a square table marker on `y = 0` (`(±s/2, 0, ±s/2)`),
 * where World Origin `(0,0,0)` is the marker center and `+Y` points straight up off the table.
 */
export function solveMarkerCameraPose(
  cornersNorm: OrderedQuadCorners,
  intrinsics: CameraIntrinsics,
  markerSizeMeters: number
): SolvedMarkerPose | null {
  if (markerSizeMeters < 0.01 || markerSizeMeters > 2.0) return null;
  const half = markerSizeMeters * 0.5;

  // Marker world corners on table plane y = 0: (X_w, Z_w)
  const worldPlanar: Array<[number, number]> = [
    [-half, -half], // TL
    [half, -half],  // TR
    [half, half],   // BR
    [-half, half],  // BL
  ];

  // Convert normalized [0..1] image coords -> pinhole K^-1 normalized coords (x_n, y_n)
  const obsPixels: Array<[number, number]> = [];
  const obsNormCam: Array<[number, number]> = [];

  for (let i = 0; i < 4; i++) {
    const uPx = cornersNorm[i].u * intrinsics.width;
    const vPx = cornersNorm[i].v * intrinsics.height;
    obsPixels.push([uPx, vPx]);
    obsNormCam.push([
      (uPx - intrinsics.cx) / intrinsics.fx,
      (vPx - intrinsics.cy) / intrinsics.fy,
    ]);
  }

  const H = computePlanarHomography4Point(worldPlanar, obsNormCam);
  if (!H) return null;

  // Columns of H_norm = [h1, h2, h3] where P_cam = c1 * X_w + c3 * Z_w + t_w2c
  const sign = H[8] < 0 ? -1 : 1;
  const h1 = new THREE.Vector3(H[0] * sign, H[3] * sign, H[6] * sign);
  const h2 = new THREE.Vector3(H[1] * sign, H[4] * sign, H[7] * sign);
  const h3 = new THREE.Vector3(H[2] * sign, H[5] * sign, H[8] * sign);

  const n1 = h1.length();
  const n2 = h2.length();
  if (n1 < 1e-7 || n2 < 1e-7) return null;

  const scale = Math.sqrt(n1 * n2);
  const tW2C = h3.clone().divideScalar(scale);
  if (tW2C.z <= 0.05 || tW2C.z > 12.0) {
    return null;
  }

  // Symmetric polar orthogonalization of (r1_raw, r3_raw) in 3D
  const r1Raw = h1.clone().divideScalar(n1);
  const r3Raw = h2.clone().divideScalar(n2);

  const uPlus = r1Raw.clone().add(r3Raw);
  const uMinus = r1Raw.clone().sub(r3Raw);
  if (uPlus.lengthSq() < 1e-8 || uMinus.lengthSq() < 1e-8) return null;
  uPlus.normalize();
  uMinus.normalize();

  const c1 = uPlus.clone().add(uMinus).normalize();
  const c3 = uPlus.clone().sub(uMinus).normalize();
  // Right-handed basis: det([c1, c2, c3]) = +1 => c2 = c3 x c1 (+Y straight up off table)
  const c2 = new THREE.Vector3().crossVectors(c3, c1).normalize();

  const worldToCam = new THREE.Matrix4().makeBasis(c1, c2, c3);
  worldToCam.setPosition(tW2C);

  // Measure RMS pixel reprojection error across the 4 corners
  const worldCorners3D = [
    new THREE.Vector3(-half, 0, -half),
    new THREE.Vector3(half, 0, -half),
    new THREE.Vector3(half, 0, half),
    new THREE.Vector3(-half, 0, half),
  ];

  let sqPxErr = 0;
  const tmpCamPt = new THREE.Vector3();
  for (let i = 0; i < 4; i++) {
    tmpCamPt.copy(worldCorners3D[i]).applyMatrix4(worldToCam);
    if (tmpCamPt.z <= 1e-4) return null;
    const projU = intrinsics.fx * (tmpCamPt.x / tmpCamPt.z) + intrinsics.cx;
    const projV = intrinsics.fy * (tmpCamPt.y / tmpCamPt.z) + intrinsics.cy;
    const du = projU - obsPixels[i][0];
    const dv = projV - obsPixels[i][1];
    sqPxErr += du * du + dv * dv;
  }

  const reprojectionErrorPx = Math.sqrt(sqPxErr / 4);
  if (!Number.isFinite(reprojectionErrorPx) || reprojectionErrorPx > 45) {
    return null;
  }

  const camToWorld = worldToCam.clone().invert();

  return {
    camToWorld,
    extrinsicElements: Array.from(camToWorld.elements),
    reprojectionErrorPx,
    intrinsics: { ...intrinsics },
    markerSizeMeters,
  };
}

/**
 * Averages multiple per-frame SolvedMarkerPose detections (hemisphere-aligned Quaternion
 * + mean camera World origin) to suppress single-frame corner jitter during a 2s scan.
 */
export function averageSolvedMarkerPoses(
  poses: readonly SolvedMarkerPose[]
): SolvedMarkerPose | null {
  if (poses.length === 0) return null;
  if (poses.length === 1) return poses[0];

  const posTmp = new THREE.Vector3();
  const quatTmp = new THREE.Quaternion();
  const scaleTmp = new THREE.Vector3();

  const meanPos = new THREE.Vector3();
  let refQuat: THREE.Quaternion | null = null;
  let qx = 0;
  let qy = 0;
  let qz = 0;
  let qw = 0;
  let errSum = 0;

  for (let i = 0; i < poses.length; i++) {
    poses[i].camToWorld.decompose(posTmp, quatTmp, scaleTmp);
    quatTmp.normalize();

    if (!refQuat) {
      refQuat = quatTmp.clone();
    } else if (refQuat.dot(quatTmp) < 0) {
      quatTmp.set(-quatTmp.x, -quatTmp.y, -quatTmp.z, -quatTmp.w);
    }

    meanPos.add(posTmp);
    qx += quatTmp.x;
    qy += quatTmp.y;
    qz += quatTmp.z;
    qw += quatTmp.w;
    errSum += poses[i].reprojectionErrorPx;
  }

  meanPos.divideScalar(poses.length);
  const meanQuat = new THREE.Quaternion(qx, qy, qz, qw).normalize();
  const avgMat = new THREE.Matrix4().compose(
    meanPos,
    meanQuat,
    new THREE.Vector3(1, 1, 1)
  );

  const last = poses[poses.length - 1];
  return {
    camToWorld: avgMat,
    extrinsicElements: Array.from(avgMat.elements),
    reprojectionErrorPx: errSum / poses.length,
    intrinsics: { ...last.intrinsics },
    markerSizeMeters: last.markerSizeMeters,
  };
}

/**
 * Captures a frozen, raw unmirrored snapshot from a live `<video>` element
 * for the Manual 4-Corner Fallback clicker (`TL -> TR -> BR -> BL`).
 */
export function captureVideoSnapshotDataUrl(
  video: HTMLVideoElement,
  maxWidth = 800
): {
  dataUrl: string;
  videoWidth: number;
  videoHeight: number;
} | null {
  const vw = video.videoWidth;
  const vh = video.videoHeight;
  if (vw < 32 || vh < 32 || video.readyState < 2) return null;

  const scale = vw > maxWidth ? maxWidth / vw : 1;
  const cw = Math.max(32, Math.round(vw * scale));
  const ch = Math.max(32, Math.round(vh * scale));

  const snapCanvas = document.createElement('canvas');
  snapCanvas.width = cw;
  snapCanvas.height = ch;
  const ctx = snapCanvas.getContext('2d');
  if (!ctx) return null;

  ctx.drawImage(video, 0, 0, cw, ch);
  return {
    dataUrl: snapCanvas.toDataURL('image/jpeg', 0.9),
    videoWidth: vw,
    videoHeight: vh,
  };
}

/**
 * Manual 4-Corner Fallback solver: computes exact planar camera pose (`T_camToWorld`)
 * from 4 user-clicked corners `[TL, TR, BR, BL]` in raw unmirrored `[0..1]` snapshot coordinates.
 */
export function solveManualFourCornerPose(
  cornersNorm: OrderedQuadCorners,
  videoWidth: number,
  videoHeight: number,
  horizontalFovDeg = DEFAULT_HORIZONTAL_FOV_DEG,
  markerSizeMeters = 0.1
): SolvedMarkerPose | null {
  const intrinsics = estimateCameraIntrinsics(
    videoWidth,
    videoHeight,
    horizontalFovDeg
  );
  return solveMarkerCameraPose(cornersNorm, intrinsics, markerSizeMeters);
}

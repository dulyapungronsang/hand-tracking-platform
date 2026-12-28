import {
  ARUCO_DICT_4X4_ID0,
  computePlanarHomography4Point,
} from './arucoDetector';

export const CHARUCO_COLS = 5;
export const CHARUCO_ROWS = 7;
export const CHARUCO_INNER_CORNER_COUNT = (CHARUCO_COLS - 1) * (CHARUCO_ROWS - 1); // 24
export const CHARUCO_MARKER_COUNT = 17; // white squares on 5x7 board starting with (0,0) black -> (1,0) white...
export const DEFAULT_SQUARE_SIZE_METERS = 0.035;
export const DEFAULT_MARKER_SIZE_METERS = 0.026;
const MAX_CHARUCO_DETECT_WIDTH = 640;

export interface CharucoCorner2D {
  id: number;
  u: number; // raw unmirrored pixel X
  v: number; // raw unmirrored pixel Y
  worldX: number; // board local X in meters (centered)
  worldY: number; // board local Y in meters (centered)
}

export interface DetectedCharucoFrame {
  markerCount: number;
  homography: number[]; // 9-element row-major 3x3 board(meters) -> image(px)
  corners: CharucoCorner2D[];
  imageWidth: number;
  imageHeight: number;
  boardCenterNorm: { x: number; y: number };
  tiltSignature: [number, number]; // rough projected X/Y foreshortening for view diversity
}

/**
 * Canonical 4x4 bit patterns (1 = white, 0 = black) for IDs 0..16.
 * ID 0 matches `ARUCO_DICT_4X4_ID0` from Phase 8 verbatim so single-marker
 * and ChArUco boards share the exact same dictionary.
 */
export const CHARUCO_DICT_4X4_BITS: ReadonlyArray<
  ReadonlyArray<ReadonlyArray<0 | 1>>
> = [
  ARUCO_DICT_4X4_ID0, // 0
  [[0, 0, 1, 0], [1, 1, 0, 0], [0, 1, 1, 1], [1, 0, 0, 1]], // 1
  [[1, 1, 0, 0], [0, 0, 1, 1], [1, 0, 1, 0], [0, 1, 1, 0]], // 2
  [[0, 1, 0, 0], [1, 0, 1, 1], [1, 1, 0, 0], [0, 0, 1, 1]], // 3
  [[1, 0, 0, 1], [0, 1, 1, 0], [0, 0, 1, 0], [1, 1, 0, 1]], // 4
  [[0, 1, 1, 0], [1, 0, 0, 1], [0, 1, 0, 1], [1, 0, 1, 0]], // 5
  [[1, 1, 1, 0], [0, 0, 0, 1], [1, 0, 0, 1], [0, 1, 1, 1]], // 6
  [[0, 0, 0, 1], [1, 1, 1, 0], [0, 1, 1, 0], [1, 0, 0, 1]], // 7
  [[1, 0, 1, 0], [1, 0, 0, 1], [0, 1, 0, 0], [1, 1, 1, 0]], // 8
  [[0, 1, 0, 1], [0, 1, 1, 0], [1, 0, 1, 1], [0, 0, 0, 1]], // 9
  [[1, 1, 0, 1], [1, 0, 0, 0], [0, 1, 0, 1], [0, 0, 1, 1]], // 10
  [[0, 0, 1, 1], [0, 1, 1, 1], [1, 0, 1, 0], [1, 1, 0, 0]], // 11
  [[1, 0, 0, 0], [0, 1, 0, 1], [1, 1, 1, 0], [0, 1, 0, 1]], // 12
  [[0, 1, 1, 1], [1, 0, 1, 0], [0, 0, 0, 1], [1, 0, 1, 0]], // 13
  [[1, 1, 0, 0], [1, 1, 0, 1], [0, 0, 1, 0], [1, 0, 1, 1]], // 14
  [[0, 0, 1, 1], [0, 0, 1, 0], [1, 1, 0, 1], [0, 1, 0, 0]], // 15
  [[1, 0, 1, 1], [1, 1, 1, 0], [0, 0, 0, 1], [0, 1, 0, 0]], // 16
];

function rotate4x4CW(
  grid: ReadonlyArray<ReadonlyArray<0 | 1>>
): Array<Array<0 | 1>> {
  const out: Array<Array<0 | 1>> = Array.from({ length: 4 }, () =>
    new Array<0 | 1>(4).fill(0)
  );
  for (let r = 0; r < 4; r++) {
    for (let c = 0; c < 4; c++) {
      out[c][3 - r] = grid[r][c];
    }
  }
  return out;
}

const DICT_ROTATIONS: ReadonlyArray<
  ReadonlyArray<ReadonlyArray<ReadonlyArray<0 | 1>>>
> = CHARUCO_DICT_4X4_BITS.map((base) => {
  const r0 = base.map((row) => [...row]);
  const r1 = rotate4x4CW(r0);
  const r2 = rotate4x4CW(r1);
  const r3 = rotate4x4CW(r2);
  return [r0, r1, r2, r3];
});

interface MarkerBoardSlot {
  id: number;
  col: number;
  row: number;
  /** 4 ordered marker corner board coords (TL, TR, BR, BL) in unit-square space */
  cornersUnit: Array<[number, number]>;
}

/**
 * Computes canonical square-slot layout for a 5x7 ChArUco board:
 * `(col + row) % 2 === 0` is BLACK, `(col + row) % 2 === 1` is WHITE holding marker ID 0..16.
 */
function buildBoardMarkerSlots(
  cols = CHARUCO_COLS,
  rows = CHARUCO_ROWS,
  markerToSquareRatio = DEFAULT_MARKER_SIZE_METERS / DEFAULT_SQUARE_SIZE_METERS
): MarkerBoardSlot[] {
  const slots: MarkerBoardSlot[] = [];
  const margin = (1 - markerToSquareRatio) * 0.5;
  let id = 0;
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      if ((c + r) % 2 === 1) {
        if (id >= CHARUCO_DICT_4X4_BITS.length) break;
        const x0 = c + margin - cols * 0.5;
        const y0 = r + margin - rows * 0.5;
        const x1 = c + 1 - margin - cols * 0.5;
        const y1 = r + 1 - margin - rows * 0.5;
        slots.push({
          id,
          col: c,
          row: r,
          cornersUnit: [
            [x0, y0], // TL
            [x1, y0], // TR
            [x1, y1], // BR
            [x0, y1], // BL
          ],
        });
        id += 1;
      }
    }
  }
  return slots;
}

const BOARD_SLOTS_5X7 = buildBoardMarkerSlots(CHARUCO_COLS, CHARUCO_ROWS);

export interface InnerCornerSpec {
  id: number;
  col: number; // 1..4
  row: number; // 1..6
  unitX: number; // centered board unit coords
  unitY: number;
  adjacentMarkerIds: number[];
}

export const CHARUCO_INNER_CORNERS_5X7: ReadonlyArray<InnerCornerSpec> = (() => {
  const slotByCR = new Map<string, number>();
  for (const s of BOARD_SLOTS_5X7) {
    slotByCR.set(`${s.col},${s.row}`, s.id);
  }
  const corners: InnerCornerSpec[] = [];
  let id = 0;
  for (let r = 1; r < CHARUCO_ROWS; r++) {
    for (let c = 1; c < CHARUCO_COLS; c++) {
      const adj: number[] = [];
      for (const [dc, dr] of [[-1, -1], [0, -1], [-1, 0], [0, 0]] as const) {
        const mId = slotByCR.get(`${c + dc},${r + dr}`);
        if (mId !== undefined) adj.push(mId);
      }
      corners.push({
        id,
        col: c,
        row: r,
        unitX: c - CHARUCO_COLS * 0.5,
        unitY: r - CHARUCO_ROWS * 0.5,
        adjacentMarkerIds: adj,
      });
      id += 1;
    }
  }
  return corners;
})();

/**
 * Generates a crisp, printable vector SVG for the canonical 5x7 ChArUco board
 * with exact embedded `DICT_4X4_50` IDs `0..16`.
 */
export function getCharucoBoardSvg(
  cols = CHARUCO_COLS,
  rows = CHARUCO_ROWS,
  squareSizeMm = 35,
  markerSizeMm = 26
): string {
  const pad = 0.6;
  const vbW = cols + pad * 2;
  const vbH = rows + pad * 2 + 0.45;
  const ratio = Math.min(0.92, Math.max(0.5, markerSizeMm / squareSizeMm));
  const margin = (1 - ratio) * 0.5;
  const cell = ratio / 6;

  const els: string[] = [
    `<rect x="0" y="0" width="${vbW}" height="${vbH}" fill="#ffffff"/>`,
  ];

  let mId = 0;
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const sx = pad + c;
      const sy = pad + r;
      if ((c + r) % 2 === 0) {
        els.push(
          `<rect x="${sx.toFixed(4)}" y="${sy.toFixed(4)}" width="1" height="1" fill="#000000"/>`
        );
      } else if (mId < CHARUCO_DICT_4X4_BITS.length) {
        const mx = sx + margin;
        const my = sy + margin;
        els.push(
          `<rect x="${mx.toFixed(4)}" y="${my.toFixed(4)}" width="${ratio.toFixed(4)}" height="${ratio.toFixed(4)}" fill="#000000"/>`
        );
        const bits = CHARUCO_DICT_4X4_BITS[mId];
        for (let br = 0; br < 4; br++) {
          for (let bc = 0; bc < 4; bc++) {
            if (bits[br][bc] === 1) {
              els.push(
                `<rect x="${(mx + (bc + 1) * cell).toFixed(4)}" y="${(my + (br + 1) * cell).toFixed(4)}" width="${cell.toFixed(4)}" height="${cell.toFixed(4)}" fill="#ffffff"/>`
              );
            }
          }
        }
        mId += 1;
      }
    }
  }

  els.push(
    `<text x="${(vbW * 0.5).toFixed(3)}" y="${(rows + pad * 2 + 0.25).toFixed(3)}" text-anchor="middle" font-family="monospace" font-size="0.22" fill="#3f3f46">CHARUCO ${cols}x${rows} · DICT_4X4 IDs 0..${mId - 1} · SQ=${squareSizeMm}mm · MK=${markerSizeMm}mm</text>`
  );

  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${vbW} ${vbH}" shape-rendering="crispEdges">${els.join('')}</svg>`;
}

// --- Multi-Marker Quad Extraction + Normalized DLT Homography + Sub-Pixel Saddle Refinement ---

interface Pt2D {
  x: number;
  y: number;
}

const MOORE_DX = [-1, -1, 0, 1, 1, 1, 0, -1] as const;
const MOORE_DY = [0, -1, -1, -1, 0, 1, 1, 1] as const;

let sharedCanvas: HTMLCanvasElement | null = null;
function getCtx(w: number, h: number): CanvasRenderingContext2D | null {
  if (typeof document === 'undefined') return null;
  if (!sharedCanvas) sharedCanvas = document.createElement('canvas');
  if (sharedCanvas.width !== w || sharedCanvas.height !== h) {
    sharedCanvas.width = w;
    sharedCanvas.height = h;
  }
  return sharedCanvas.getContext('2d', { willReadFrequently: true });
}

function solveLinearSmall(A: number[][], b: number[]): number[] | null {
  const n = b.length;
  const M = A.map((row, i) => [...row, b[i]]);

  for (let col = 0; col < n; col++) {
    let pivot = col;
    let maxVal = Math.abs(M[col][col]);
    for (let r = col + 1; r < n; r++) {
      const v = Math.abs(M[r][col]);
      if (v > maxVal) {
        maxVal = v;
        pivot = r;
      }
    }
    if (maxVal < 1e-12) return null;
    if (pivot !== col) {
      const tmp = M[col];
      M[col] = M[pivot];
      M[pivot] = tmp;
    }
    const diag = M[col][col];
    for (let j = col; j <= n; j++) M[col][j] /= diag;
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const f = M[r][col];
      for (let j = col; j <= n; j++) M[r][j] -= f * M[col][j];
    }
  }
  return M.map((row) => row[n]);
}

/**
 * Computes least-squares planar homography `H` (`src[i] -> dst[i]`) via normal equations
 * on `2N x 8` constraints (h8 = 1) with coordinate centering/normalization for stability.
 */
function computeHomographyLeastSquares(
  src: ReadonlyArray<[number, number]>,
  dst: ReadonlyArray<[number, number]>
): number[] | null {
  const n = src.length;
  if (n < 4) return null;

  // Normalize src and dst
  const norm = (pts: ReadonlyArray<[number, number]>) => {
    let mx = 0;
    let my = 0;
    for (const [x, y] of pts) {
      mx += x;
      my += y;
    }
    mx /= pts.length;
    my /= pts.length;
    let meanD = 0;
    for (const [x, y] of pts) {
      meanD += Math.hypot(x - mx, y - my);
    }
    meanD /= pts.length;
    const s = meanD > 1e-8 ? Math.SQRT2 / meanD : 1;
    return {
      mx,
      my,
      s,
      pts: pts.map(([x, y]) => [(x - mx) * s, (y - my) * s] as [number, number]),
    };
  };

  const nS = norm(src);
  const nD = norm(dst);

  const AtA: number[][] = Array.from({ length: 8 }, () => new Array(8).fill(0));
  const Atb: number[] = new Array(8).fill(0);

  for (let i = 0; i < n; i++) {
    const [x, y] = nS.pts[i];
    const [u, v] = nD.pts[i];

    const r1 = [x, y, 1, 0, 0, 0, -u * x, -u * y];
    const r2 = [0, 0, 0, x, y, 1, -v * x, -v * y];

    for (let j = 0; j < 8; j++) {
      Atb[j] += r1[j] * u + r2[j] * v;
      for (let k = 0; k < 8; k++) {
        AtA[j][k] += r1[j] * r1[k] + r2[j] * r2[k];
      }
    }
  }

  for (let j = 0; j < 8; j++) AtA[j][j] += 1e-10;
  const h = solveLinearSmall(AtA, Atb);
  if (!h) return null;

  // Denormalize: H = inv(T_dst) * H_n * T_src
  const Hn = [h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], 1];
  const matMul3 = (A: number[], B: number[]) => {
    const C = new Array<number>(9).fill(0);
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) {
        C[r * 3 + c] =
          A[r * 3] * B[c] +
          A[r * 3 + 1] * B[3 + c] +
          A[r * 3 + 2] * B[6 + c];
      }
    }
    return C;
  };

  const Tsrc = [nS.s, 0, -nS.s * nS.mx, 0, nS.s, -nS.s * nS.my, 0, 0, 1];
  const invTdst = [
    1 / nD.s,
    0,
    nD.mx,
    0,
    1 / nD.s,
    nD.my,
    0,
    0,
    1,
  ];
  const H = matMul3(invTdst, matMul3(Hn, Tsrc));
  const scale = Math.abs(H[8]) > 1e-9 ? H[8] : 1;
  return H.map((v) => v / scale);
}

function perpDist(pt: Pt2D, a: Pt2D, b: Pt2D): number {
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const lenSq = dx * dx + dy * dy;
  if (lenSq < 1e-8) return Math.hypot(pt.x - a.x, pt.y - a.y);
  return Math.abs(dy * pt.x - dx * pt.y + b.x * a.y - b.y * a.x) / Math.sqrt(lenSq);
}

function rdp(pts: readonly Pt2D[], s: number, e: number, eps: number, out: Pt2D[]): void {
  if (e <= s + 1) return;
  let maxD = -1;
  let split = -1;
  for (let i = s + 1; i < e; i++) {
    const d = perpDist(pts[i], pts[s], pts[e]);
    if (d > maxD) {
      maxD = d;
      split = i;
    }
  }
  if (maxD > eps && split !== -1) {
    rdp(pts, s, split, eps, out);
    out.push(pts[split]);
    rdp(pts, split, e, eps, out);
  }
}

function simplifyToQuad(contour: readonly Pt2D[], perimeter: number): [Pt2D, Pt2D, Pt2D, Pt2D] | null {
  if (contour.length < 12) return null;
  let iA = 0;
  let dA = -1;
  for (let i = 1; i < contour.length; i++) {
    const d = (contour[i].x - contour[0].x) ** 2 + (contour[i].y - contour[0].y) ** 2;
    if (d > dA) {
      dA = d;
      iA = i;
    }
  }
  let iB = 0;
  let dB = -1;
  for (let i = 0; i < contour.length; i++) {
    const d = (contour[i].x - contour[iA].x) ** 2 + (contour[i].y - contour[iA].y) ** 2;
    if (d > dB) {
      dB = d;
      iB = i;
    }
  }
  if (iA === iB) return null;
  const n = contour.length;
  const ord: Pt2D[] = new Array(n + 1);
  for (let i = 0; i < n; i++) ord[i] = contour[(iA + i) % n];
  ord[n] = contour[iA];
  const splitB = (iB - iA + n) % n;

  for (const ratio of [0.032, 0.048, 0.022, 0.065]) {
    const eps = perimeter * ratio;
    const poly: Pt2D[] = [ord[0]];
    rdp(ord, 0, splitB, eps, poly);
    poly.push(ord[splitB]);
    rdp(ord, splitB, n, eps, poly);
    if (poly.length === 4) {
      let area2 = 0;
      for (let i = 0; i < 4; i++) {
        const a = poly[i];
        const b = poly[(i + 1) % 4];
        area2 += a.x * b.y - b.x * a.y;
      }
      const cw: [Pt2D, Pt2D, Pt2D, Pt2D] =
        area2 > 0
          ? [poly[0], poly[1], poly[2], poly[3]]
          : [poly[0], poly[3], poly[2], poly[1]];
      let valid = Math.abs(area2) * 0.5 >= 100;
      for (let i = 0; i < 4 && valid; i++) {
        const p0 = cw[(i + 3) % 4];
        const p1 = cw[i];
        const p2 = cw[(i + 1) % 4];
        const e1x = p1.x - p0.x;
        const e1y = p1.y - p0.y;
        const e2x = p2.x - p1.x;
        const e2y = p2.y - p1.y;
        if (e1x * e1x + e1y * e1y < 64 || e1x * e2y - e1y * e2x <= 0) {
          valid = false;
        }
      }
      if (valid) return cw;
    }
  }
  return null;
}

function sampleGrayBilinear(
  gray: Uint8Array,
  w: number,
  h: number,
  x: number,
  y: number
): number {
  const cx = Math.min(w - 1.001, Math.max(0, x));
  const cy = Math.min(h - 1.001, Math.max(0, y));
  const x0 = Math.floor(cx);
  const y0 = Math.floor(cy);
  const fx = cx - x0;
  const fy = cy - y0;
  const idx = y0 * w + x0;
  return (
    gray[idx] * (1 - fx) * (1 - fy) +
    gray[idx + 1] * fx * (1 - fy) +
    gray[idx + w] * (1 - fx) * fy +
    gray[idx + w + 1] * fx * fy
  );
}

/**
 * Compact 7x7 gradient-orthogonality saddle-point sub-pixel corner refiner
 * (`sum(g * g^T) * p = sum(g * (g · q))`, matching classic OpenCV cornerSubPix).
 */
export function refineCornerSubpixel7x7(
  gray: Uint8Array,
  width: number,
  height: number,
  uInit: number,
  vInit: number
): { u: number; v: number } {
  let u = uInit;
  let v = vInit;
  const half = 3; // 7x7 patch

  for (let iter = 0; iter < 4; iter++) {
    let a = 0;
    let b = 0;
    let c = 0;
    let bb1 = 0;
    let bb2 = 0;

    for (let dy = -half; dy <= half; dy++) {
      for (let dx = -half; dx <= half; dx++) {
        const px = u + dx;
        const py = v + dy;
        if (px < 2 || px >= width - 2 || py < 2 || py >= height - 2) continue;

        const gx =
          sampleGrayBilinear(gray, width, height, px + 1, py) -
          sampleGrayBilinear(gray, width, height, px - 1, py);
        const gy =
          sampleGrayBilinear(gray, width, height, px, py + 1) -
          sampleGrayBilinear(gray, width, height, px, py - 1);

        // Gaussian weighting inside 7x7 window
        const w = Math.exp(-(dx * dx + dy * dy) / 7.5);
        const gxx = gx * gx * w;
        const gxy = gx * gy * w;
        const gyy = gy * gy * w;

        a += gxx;
        b += gxy;
        c += gyy;
        bb1 += gxx * px + gxy * py;
        bb2 += gxy * px + gyy * py;
      }
    }

    const det = a * c - b * b;
    if (Math.abs(det) < 1e-4) break;

    const nu = (c * bb1 - b * bb2) / det;
    const nv = (a * bb2 - b * bb1) / det;
    const step = Math.hypot(nu - u, nv - v);
    if (!Number.isFinite(step) || step > 2.2) break;

    u = nu;
    v = nv;
    if (step < 0.03) break;
  }

  return { u, v };
}

/**
 * Pure grayscale ChArUco 5x7 detector (usable in browser & headless verification tests).
 */
export function detectCharucoFromGrayscale(
  gray: Uint8Array,
  width: number,
  height: number,
  squareSizeMeters = DEFAULT_SQUARE_SIZE_METERS,
  markerSizeMeters = DEFAULT_MARKER_SIZE_METERS
): DetectedCharucoFrame | null {
  if (width < 64 || height < 64 || gray.length < width * height) return null;

  // 1. Integral-image adaptive threshold
  const stride = width + 1;
  const sat = new Int32Array(stride * (height + 1));
  for (let y = 0; y < height; y++) {
    let rowSum = 0;
    const sOff = y * width;
    const pSat = y * stride;
    const cSat = (y + 1) * stride;
    for (let x = 0; x < width; x++) {
      rowSum += gray[sOff + x];
      sat[cSat + x + 1] = sat[pSat + x + 1] + rowSum;
    }
  }

  const radius = Math.max(7, Math.round(Math.min(width, height) / 28));
  const binary = new Uint8Array(width * height);
  for (let y = 1; y < height - 1; y++) {
    const y0 = Math.max(0, y - radius);
    const y1 = Math.min(height, y + radius + 1);
    const rOff = y * width;
    for (let x = 1; x < width - 1; x++) {
      const x0 = Math.max(0, x - radius);
      const x1 = Math.min(width, x + radius + 1);
      const count = (x1 - x0) * (y1 - y0);
      const sum =
        sat[y1 * stride + x1] -
        sat[y0 * stride + x1] -
        sat[y1 * stride + x0] +
        sat[y0 * stride + x0];
      if (gray[rOff + x] * count < sum - 6 * count) {
        binary[rOff + x] = 1;
      }
    }
  }

  // 2. Detect all visible DICT_4X4 markers IDs 0..16
  const visited = new Uint8Array(width * height);
  const gridSrc: Array<[number, number]> = [[0, 0], [6, 0], [6, 6], [0, 6]];
  const detectedMarkers = new Map<
    number,
    { score: number; cornersPx: Array<[number, number]> }
  >();

  for (let y = 1; y < height - 1; y++) {
    const rOff = y * width;
    for (let x = 1; x < width - 1; x++) {
      const idx = rOff + x;
      if (binary[idx] === 1 && binary[idx - 1] === 0 && visited[idx] === 0) {
        const contour: Pt2D[] = [];
        let cx = x;
        let cy = y;
        let back = 0;
        let steps = 0;
        const maxSteps = (width + height) * 3;
        while (steps < maxSteps) {
          contour.push({ x: cx, y: cy });
          visited[cy * width + cx] = 1;
          let found = false;
          for (let k = 1; k <= 8; k++) {
            const d = (back + k) & 7;
            const nx = cx + MOORE_DX[d];
            const ny = cy + MOORE_DY[d];
            if (binary[ny * width + nx] === 1) {
              cx = nx;
              cy = ny;
              back = ((d & ~1) + 6) & 7;
              found = true;
              break;
            }
          }
          if (!found) break;
          steps += 1;
          if (cx === x && cy === y && steps > 4) break;
        }

        if (contour.length < 20) continue;
        let perim = 0;
        for (let i = 0; i < contour.length; i++) {
          const a = contour[i];
          const b = contour[(i + 1) % contour.length];
          perim += Math.hypot(b.x - a.x, b.y - a.y);
        }

        const cwQuad = simplifyToQuad(contour, perim);
        if (!cwQuad) continue;

        const H = computePlanarHomography4Point(gridSrc, [
          [cwQuad[0].x, cwQuad[0].y],
          [cwQuad[1].x, cwQuad[1].y],
          [cwQuad[2].x, cwQuad[2].y],
          [cwQuad[3].x, cwQuad[3].y],
        ]);
        if (!H) continue;

        const cells = new Float32Array(36);
        let borderSum = 0;
        let maxIn = 0;
        for (let r = 0; r < 6; r++) {
          for (let c = 0; c < 6; c++) {
            let lSum = 0;
            for (const sy of [0.35, 0.5, 0.65]) {
              for (const sx of [0.35, 0.5, 0.65]) {
                const gx = c + sx;
                const gy = r + sy;
                const denom = H[6] * gx + H[7] * gy + 1;
                const px = (H[0] * gx + H[1] * gy + H[2]) / denom;
                const py = (H[3] * gx + H[4] * gy + H[5]) / denom;
                lSum += sampleGrayBilinear(gray, width, height, px, py);
              }
            }
            const val = lSum / 9;
            cells[r * 6 + c] = val;
            if (r === 0 || r === 5 || c === 0 || c === 5) borderSum += val;
            else if (val > maxIn) maxIn = val;
          }
        }

        const dark = borderSum / 20;
        const contrast = maxIn - dark;
        if (contrast < 22) continue;
        const thresh = dark + contrast * 0.48;

        let badBorder = 0;
        for (let r = 0; r < 6; r++) {
          for (let c = 0; c < 6; c++) {
            if (
              (r === 0 || r === 5 || c === 0 || c === 5) &&
              cells[r * 6 + c] > thresh
            ) {
              badBorder += 1;
            }
          }
        }
        if (badBorder > 1) continue;

        // Match against canonical IDs 0..16 across all 4 rotations
        let bestId = -1;
        let bestRot = 0;
        let bestHamming = 2;
        for (let id = 0; id < DICT_ROTATIONS.length; id++) {
          for (let rot = 0; rot < 4; rot++) {
            const pat = DICT_ROTATIONS[id][rot];
            let hamming = 0;
            for (let r = 0; r < 4; r++) {
              for (let c = 0; c < 4; c++) {
                const bit: 0 | 1 = cells[(r + 1) * 6 + (c + 1)] > thresh ? 1 : 0;
                if (bit !== pat[r][c]) hamming += 1;
              }
            }
            if (hamming === 0 && bestHamming > 0) {
              bestId = id;
              bestRot = rot;
              bestHamming = 0;
            }
          }
          if (bestHamming === 0) break;
        }

        if (bestId !== -1) {
          const ordered: Array<[number, number]> = [
            [cwQuad[bestRot % 4].x + 0.5, cwQuad[bestRot % 4].y + 0.5],
            [cwQuad[(bestRot + 1) % 4].x + 0.5, cwQuad[(bestRot + 1) % 4].y + 0.5],
            [cwQuad[(bestRot + 2) % 4].x + 0.5, cwQuad[(bestRot + 2) % 4].y + 0.5],
            [cwQuad[(bestRot + 3) % 4].x + 0.5, cwQuad[(bestRot + 3) % 4].y + 0.5],
          ];
          const prev = detectedMarkers.get(bestId);
          if (!prev || contrast > prev.score) {
            detectedMarkers.set(bestId, { score: contrast, cornersPx: ordered });
          }
        }
      }
    }
  }

  if (detectedMarkers.size < 3) return null;

  // 3. Build board(meters) -> image(px) homography via least-squares DLT
  const slots =
    Math.abs(markerSizeMeters / squareSizeMeters - DEFAULT_MARKER_SIZE_METERS / DEFAULT_SQUARE_SIZE_METERS) < 0.01
      ? BOARD_SLOTS_5X7
      : buildBoardMarkerSlots(CHARUCO_COLS, CHARUCO_ROWS, markerSizeMeters / squareSizeMeters);

  const srcBoard: Array<[number, number]> = [];
  const dstPx: Array<[number, number]> = [];

  detectedMarkers.forEach((found, id) => {
    const slot = slots[id];
    if (!slot) return;
    for (let k = 0; k < 4; k++) {
      srcBoard.push([
        slot.cornersUnit[k][0] * squareSizeMeters,
        slot.cornersUnit[k][1] * squareSizeMeters,
      ]);
      dstPx.push(found.cornersPx[k]);
    }
  });

  const H = computeHomographyLeastSquares(srcBoard, dstPx);
  if (!H) return null;

  // 4. Project all 24 inner chessboard corners adjacent to detected markers & refine sub-pixel
  const corners: CharucoCorner2D[] = [];
  let sumU = 0;
  let sumV = 0;

  for (const spec of CHARUCO_INNER_CORNERS_5X7) {
    const hasAdj = spec.adjacentMarkerIds.some((mid) => detectedMarkers.has(mid));
    if (!hasAdj) continue;

    const wx = spec.unitX * squareSizeMeters;
    const wy = spec.unitY * squareSizeMeters;
    const denom = H[6] * wx + H[7] * wy + H[8];
    if (Math.abs(denom) < 1e-8) continue;

    const rawU = (H[0] * wx + H[1] * wy + H[2]) / denom;
    const rawV = (H[3] * wx + H[4] * wy + H[5]) / denom;
    if (rawU < 5 || rawU >= width - 5 || rawV < 5 || rawV >= height - 5) continue;

    const refined = refineCornerSubpixel7x7(gray, width, height, rawU, rawV);
    corners.push({
      id: spec.id,
      u: refined.u,
      v: refined.v,
      worldX: wx,
      worldY: wy,
    });
    sumU += refined.u;
    sumV += refined.v;
  }

  if (corners.length < 4) return null;

  return {
    markerCount: detectedMarkers.size,
    homography: H,
    corners,
    imageWidth: width,
    imageHeight: height,
    boardCenterNorm: {
      x: sumU / corners.length / width,
      y: sumV / corners.length / height,
    },
    tiltSignature: [H[6] * 0.5, H[7] * 0.5],
  };
}

/**
 * Downscales live `<video>` onto an offscreen <= 640px canvas and detects the 5x7 ChArUco board.
 * Scales corner coordinates back to full `video.videoWidth x video.videoHeight`.
 */
export function detectCharucoBoard(
  video: HTMLVideoElement,
  squareSizeMeters = DEFAULT_SQUARE_SIZE_METERS,
  markerSizeMeters = DEFAULT_MARKER_SIZE_METERS
): DetectedCharucoFrame | null {
  if (
    video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA ||
    video.videoWidth === 0 ||
    video.videoHeight === 0
  ) {
    return null;
  }

  const vw = video.videoWidth;
  const vh = video.videoHeight;
  const scale = Math.min(1, MAX_CHARUCO_DETECT_WIDTH / vw);
  const w = Math.max(64, Math.round(vw * scale));
  const h = Math.max(64, Math.round(vh * scale));
  const invScale = vw / w;

  const ctx = getCtx(w, h);
  if (!ctx) return null;

  ctx.drawImage(video, 0, 0, w, h);
  const rgba = ctx.getImageData(0, 0, w, h).data;
  const gray = new Uint8Array(w * h);
  for (let i = 0, p = 0; i < gray.length; i++, p += 4) {
    gray[i] = (rgba[p] * 77 + rgba[p + 1] * 150 + rgba[p + 2] * 29) >> 8;
  }

  const det = detectCharucoFromGrayscale(
    gray,
    w,
    h,
    squareSizeMeters,
    markerSizeMeters
  );
  if (!det) return null;

  if (Math.abs(invScale - 1) > 1e-4) {
    for (const c of det.corners) {
      c.u *= invScale;
      c.v *= invScale;
    }
    det.homography[0] *= invScale;
    det.homography[1] *= invScale;
    det.homography[2] *= invScale;
    det.homography[3] *= invScale;
    det.homography[4] *= invScale;
    det.homography[5] *= invScale;
    det.imageWidth = vw;
    det.imageHeight = vh;
  }

  return det;
}

/**
 * Phase 23: Zero-Dependency Standards-Compliant QR Code SVG Generator
 * - Byte Mode (ISO/IEC 18004) with automatic Version 1–6 selection at EC Level M
 * - Real algorithmic GF(256) (polynomial 0x11d) Reed-Solomon error correction
 * - Exact finder, separator, timing, alignment, dark module, and BCH(15,5) format bits
 * - Mask pattern 0 `(r + c) % 2 === 0` + mandatory 4-module `#FFFFFF` quiet zone
 * - Client-side URL hash `#join=<b64url>` pairing builder/parser (never hits HTTP logs)
 */

interface QrVersionSpec {
  version: number;
  size: number;
  totalDataCodewords: number;
  ecPerBlock: number;
  blocks: number[]; // data codewords per block
  alignments: number[];
}

// ISO/IEC 18004 EC Level M tables for Versions 1–6
const QR_VERSIONS_M: ReadonlyArray<QrVersionSpec> = [
  { version: 1, size: 21, totalDataCodewords: 16, ecPerBlock: 10, blocks: [16], alignments: [] },
  { version: 2, size: 25, totalDataCodewords: 28, ecPerBlock: 16, blocks: [28], alignments: [6, 18] },
  { version: 3, size: 29, totalDataCodewords: 44, ecPerBlock: 26, blocks: [44], alignments: [6, 22] },
  { version: 4, size: 33, totalDataCodewords: 64, ecPerBlock: 18, blocks: [32, 32], alignments: [6, 26] },
  { version: 5, size: 37, totalDataCodewords: 86, ecPerBlock: 24, blocks: [43, 43], alignments: [6, 30] },
  { version: 6, size: 41, totalDataCodewords: 108, ecPerBlock: 16, blocks: [27, 27, 27, 27], alignments: [6, 34] },
];

// GF(256) exp/log tables using primitive polynomial x^8 + x^4 + x^3 + x^2 + 1 (0x11d)
const GF_EXP = new Uint8Array(512);
const GF_LOG = new Uint8Array(256);
(() => {
  let x = 1;
  for (let i = 0; i < 255; i++) {
    GF_EXP[i] = x;
    GF_LOG[x] = i;
    x <<= 1;
    if (x & 0x100) x ^= 0x11d;
  }
  for (let i = 255; i < 512; i++) {
    GF_EXP[i] = GF_EXP[i - 255];
  }
})();

function gfMul(a: number, b: number): number {
  if (a === 0 || b === 0) return 0;
  return GF_EXP[GF_LOG[a] + GF_LOG[b]];
}

function rsGeneratorPoly(ecLen: number): Uint8Array {
  let poly = new Uint8Array([1]);
  for (let i = 0; i < ecLen; i++) {
    const next = new Uint8Array(poly.length + 1);
    const root = GF_EXP[i];
    for (let j = 0; j < poly.length; j++) {
      next[j] ^= poly[j];
      next[j + 1] ^= gfMul(poly[j], root);
    }
    poly = next;
  }
  return poly;
}

function rsComputeEc(data: Uint8Array, ecLen: number): Uint8Array {
  const gen = rsGeneratorPoly(ecLen);
  const rem = new Uint8Array(ecLen);
  for (let i = 0; i < data.length; i++) {
    const factor = data[i] ^ rem[0];
    rem.copyWithin(0, 1);
    rem[ecLen - 1] = 0;
    if (factor !== 0) {
      for (let j = 0; j < ecLen; j++) {
        rem[j] ^= gfMul(gen[j + 1], factor);
      }
    }
  }
  return rem;
}

function encodeFormatInfo(ecLevelBits: number, maskPattern: number): number {
  const data = (ecLevelBits << 3) | maskPattern; // EC M = 00 (0)
  let rem = data << 10;
  const poly = 0x537; // BCH(15,5) generator
  for (let i = 14; i >= 10; i--) {
    if ((rem >> i) & 1) {
      rem ^= poly << (i - 10);
    }
  }
  return ((data << 10) | rem) ^ 0x5412;
}

function chooseVersion(byteLen: number): QrVersionSpec {
  // Byte mode overhead: 4-bit mode + 8-bit length + 4-bit terminator -> 2 bytes
  const needed = byteLen + 2;
  for (const spec of QR_VERSIONS_M) {
    if (needed <= spec.totalDataCodewords) return spec;
  }
  return QR_VERSIONS_M[QR_VERSIONS_M.length - 1];
}

function buildCodewords(bytes: Uint8Array, spec: QrVersionSpec): Uint8Array {
  const bits: number[] = [];
  const pushBits = (val: number, len: number) => {
    for (let i = len - 1; i >= 0; i--) {
      bits.push((val >> i) & 1);
    }
  };

  // Byte mode indicator (0100) + 8-bit character count (versions 1..9)
  pushBits(0b0100, 4);
  pushBits(bytes.length, 8);
  for (let i = 0; i < bytes.length; i++) {
    pushBits(bytes[i], 8);
  }

  const maxBits = spec.totalDataCodewords * 8;
  const term = Math.min(4, maxBits - bits.length);
  pushBits(0, term);
  while (bits.length % 8 !== 0) bits.push(0);

  const data = new Uint8Array(spec.totalDataCodewords);
  let pos = 0;
  for (let i = 0; i < bits.length && pos < data.length; i += 8) {
    let b = 0;
    for (let j = 0; j < 8; j++) b = (b << 1) | (bits[i + j] ?? 0);
    data[pos++] = b;
  }
  let padToggle = true;
  while (pos < data.length) {
    data[pos++] = padToggle ? 0xec : 0x11;
    padToggle = !padToggle;
  }

  // Split into RS blocks & interleave data + EC codewords
  const dataBlocks: Uint8Array[] = [];
  const ecBlocks: Uint8Array[] = [];
  let offset = 0;
  for (const bLen of spec.blocks) {
    const blk = data.slice(offset, offset + bLen);
    offset += bLen;
    dataBlocks.push(blk);
    ecBlocks.push(rsComputeEc(blk, spec.ecPerBlock));
  }

  const out: number[] = [];
  const maxDataLen = Math.max(...spec.blocks);
  for (let i = 0; i < maxDataLen; i++) {
    for (const blk of dataBlocks) {
      if (i < blk.length) out.push(blk[i]);
    }
  }
  for (let i = 0; i < spec.ecPerBlock; i++) {
    for (const ec of ecBlocks) {
      out.push(ec[i]);
    }
  }
  return new Uint8Array(out);
}

export function encodeQrMatrix(text: string): boolean[][] {
  const utf8 = new TextEncoder().encode(text);
  const spec = chooseVersion(utf8.length);
  const maxPayload = spec.totalDataCodewords - 2;
  const payload = utf8.length > maxPayload ? utf8.slice(0, maxPayload) : utf8;
  const codewords = buildCodewords(payload, spec);

  const n = spec.size;
  const modules: boolean[][] = Array.from({ length: n }, () =>
    new Array<boolean>(n).fill(false)
  );
  const reserved: boolean[][] = Array.from({ length: n }, () =>
    new Array<boolean>(n).fill(false)
  );

  const setFn = (r: number, c: number, dark: boolean) => {
    if (r < 0 || r >= n || c < 0 || c >= n) return;
    modules[r][c] = dark;
    reserved[r][c] = true;
  };

  // Finder patterns + separators
  const drawFinder = (top: number, left: number) => {
    for (let dr = -1; dr <= 7; dr++) {
      for (let dc = -1; dc <= 7; dc++) {
        const r = top + dr;
        const c = left + dc;
        if (r < 0 || r >= n || c < 0 || c >= n) continue;
        const inOuter = dr >= 0 && dr <= 6 && dc >= 0 && dc <= 6;
        const isBorder = dr === 0 || dr === 6 || dc === 0 || dc === 6;
        const isCenter = dr >= 2 && dr <= 4 && dc >= 2 && dc <= 4;
        setFn(r, c, inOuter && (isBorder || isCenter));
      }
    }
  };
  drawFinder(0, 0);
  drawFinder(0, n - 7);
  drawFinder(n - 7, 0);

  // Timing patterns
  for (let i = 8; i < n - 8; i++) {
    const dark = i % 2 === 0;
    if (!reserved[6][i]) setFn(6, i, dark);
    if (!reserved[i][6]) setFn(i, 6, dark);
  }

  // Alignment patterns (versions >= 2)
  for (const ar of spec.alignments) {
    for (const ac of spec.alignments) {
      if (reserved[ar][ac]) continue;
      for (let dr = -2; dr <= 2; dr++) {
        for (let dc = -2; dc <= 2; dc++) {
          const dist = Math.max(Math.abs(dr), Math.abs(dc));
          setFn(ar + dr, ac + dc, dist !== 1);
        }
      }
    }
  }

  // Dark module
  setFn(4 * spec.version + 9, 8, true);

  // Reserve format info strips
  for (let i = 0; i < 9; i++) {
    if (!reserved[8][i]) reserved[8][i] = true;
    if (!reserved[i][8]) reserved[i][8] = true;
  }
  for (let i = 0; i < 8; i++) {
    reserved[8][n - 1 - i] = true;
    reserved[n - 1 - i][8] = true;
  }

  // Zigzag data placement + Mask 0: (r + c) % 2 === 0
  let bitIdx = 0;
  const totalBits = codewords.length * 8;
  let upward = true;
  for (let right = n - 1; right >= 1; right -= 2) {
    if (right === 6) right--; // Skip vertical timing column
    for (let step = 0; step < n; step++) {
      const r = upward ? n - 1 - step : step;
      for (let dx = 0; dx < 2; dx++) {
        const c = right - dx;
        if (reserved[r][c]) continue;
        let bit = false;
        if (bitIdx < totalBits) {
          bit = ((codewords[bitIdx >> 3] >> (7 - (bitIdx & 7))) & 1) === 1;
          bitIdx++;
        }
        if ((r + c) % 2 === 0) bit = !bit; // Mask 0
        modules[r][c] = bit;
      }
    }
    upward = !upward;
  }

  // Write BCH(15,5) format info (EC Level M = 00, Mask 0)
  const fmt = encodeFormatInfo(0b00, 0);
  const fBit = (idx: number) => ((fmt >> idx) & 1) === 1;

  // Copy 1 (top-left)
  for (let i = 0; i <= 5; i++) modules[8][i] = fBit(14 - i);
  modules[8][7] = fBit(8);
  modules[8][8] = fBit(7);
  modules[7][8] = fBit(6);
  for (let i = 0; i <= 5; i++) modules[5 - i][8] = fBit(5 - i);

  // Copy 2 (bottom-left & top-right)
  for (let i = 0; i <= 6; i++) modules[n - 1 - i][8] = fBit(14 - i);
  for (let i = 0; i <= 7; i++) modules[8][n - 8 + i] = fBit(7 - i);

  return modules;
}

export function generateQrSvg(text: string, sizePx = 220): string {
  const matrix = encodeQrMatrix(text);
  const quiet = 4;
  const dim = matrix.length + quiet * 2;
  const rects: string[] = [];

  for (let r = 0; r < matrix.length; r++) {
    for (let c = 0; c < matrix[r].length; c++) {
      if (matrix[r][c]) {
        rects.push(`<rect x="${c + quiet}" y="${r + quiet}" width="1" height="1"/>`);
      }
    }
  }

  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${dim} ${dim}" width="${sizePx}" height="${sizePx}" shape-rendering="crispEdges"><rect width="${dim}" height="${dim}" fill="#FFFFFF"/><g fill="#000000">${rects.join('')}</g></svg>`;
}

export interface JoinHashPayload {
  groupCode: string;
  password?: string;
  role: 'DETECTOR';
}

function toBase64Url(str: string): string {
  const bytes = new TextEncoder().encode(str);
  let bin = '';
  for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
  return btoa(bin).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
}

function fromBase64Url(b64u: string): string {
  const pad = b64u.length % 4 === 0 ? '' : '='.repeat(4 - (b64u.length % 4));
  const b64 = b64u.replace(/-/g, '+').replace(/_/g, '/') + pad;
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new TextDecoder().decode(bytes);
}

export function buildDetectorJoinUrl(params: {
  groupCode: string;
  password?: string;
}): string {
  const compact: { g: string; p?: string; r: 'DETECTOR' } = {
    g: params.groupCode.trim().toUpperCase(),
    r: 'DETECTOR',
  };
  if (params.password) compact.p = params.password;
  const encoded = toBase64Url(JSON.stringify(compact));
  return `${window.location.origin}${window.location.pathname}#join=${encoded}`;
}

export function parseAndClearJoinHash(): JoinHashPayload | null {
  if (typeof window === 'undefined') return null;
  const hash = window.location.hash;
  if (!hash || !hash.startsWith('#join=')) return null;

  const raw = hash.slice(6);
  // Immediately clear fragment so credentials never linger in browser history/screenshots
  try {
    window.history.replaceState(
      null,
      '',
      window.location.pathname + window.location.search
    );
  } catch {
    // Ignore history restrictions
  }

  try {
    const parsed = JSON.parse(fromBase64Url(raw)) as {
      g?: unknown;
      p?: unknown;
      r?: unknown;
    };
    if (typeof parsed.g !== 'string' || parsed.g.trim().length < 4) {
      return null;
    }
    return {
      groupCode: parsed.g.trim().toUpperCase().slice(0, 6),
      password: typeof parsed.p === 'string' && parsed.p ? parsed.p : undefined,
      role: 'DETECTOR',
    };
  } catch {
    return null;
  }
}

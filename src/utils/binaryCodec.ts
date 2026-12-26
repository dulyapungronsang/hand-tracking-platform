import type { RelayedHandFramePacket } from '../types/stream';
import type {
  HandFramePacket,
  Point3D,
  PoseLandmark2D,
  TrackedHand,
  TrackedPose,
} from '../types/tracking';

/**
 * Compact Zero-Dependency Binary Codec (Version 1)
 *
 * Layout (4-byte aligned throughout):
 * - Header (16 bytes):
 *   [0]     uint8   version (1)
 *   [1]     uint8   flags: bits 0..1 = handCount (0..2),
 *                          bit 2 (0x04) = hasPose,
 *                          bit 3 (0x08) = isMirrored,
 *                          bit 4 (0x10) = hasClientLatency
 *   [2]     uint8   cameraId UTF-8 byte length (0..64)
 *   [3]     uint8   reserved (0)
 *   [4..5]  uint16  clientLatencyMs * 10 (little-endian)
 *   [6..7]  uint16  magic 0x5036 ("P6")
 *   [8..15] float64 timestamp (little-endian)
 * - CameraId block:
 *   [16 .. 16 + paddedCamLen - 1] UTF-8 bytes padded to multiple of 4 bytes
 * - Float32 payload block (4-byte aligned):
 *   Per Hand (128 Float32s = 512 bytes):
 *     [0]       handedness (0 = 'Left', 1 = 'Right')
 *     [1]       score
 *     [2..64]   21 normalized landmarks (x, y, z)
 *     [65..127] 21 world landmarks (x, y, z)
 *   Optional Pose (232 Float32s = 928 bytes):
 *     [0]        score
 *     [1..132]   33 normalized landmarks (x, y, z, visibility)
 *     [133..231] 33 world landmarks (x, y, z)
 */

export const BINARY_CODEC_VERSION = 1;
export const MAX_BINARY_FRAME_BYTES = 4096;

const HEADER_BYTES = 16;
const MAGIC_UINT16 = 0x5036;
const FLOATS_PER_HAND = 2 + 21 * 3 + 21 * 3; // 128 floats = 512 bytes
const FLOATS_PER_POSE = 1 + 33 * 4 + 33 * 3; // 232 floats = 928 bytes

const FLAG_HAS_POSE = 0x04;
const FLAG_IS_MIRRORED = 0x08;
const FLAG_HAS_LATENCY = 0x10;

const textEncoder = new TextEncoder();
const textDecoder = new TextDecoder();

const IS_LITTLE_ENDIAN = (() => {
  const buf = new ArrayBuffer(2);
  new DataView(buf).setUint16(0, 0x00ff, true);
  return new Uint16Array(buf)[0] === 0x00ff;
})();

function align4(n: number): number {
  return (n + 3) & ~3;
}

export function encodeFrameBinary(
  packet: HandFramePacket | RelayedHandFramePacket
): ArrayBuffer {
  const relayed = packet as RelayedHandFramePacket;
  const handCount = Math.min(2, packet.hands.length);
  const hasPose = Boolean(
    packet.pose &&
      packet.pose.landmarks.length >= 33 &&
      packet.pose.worldLandmarks.length >= 33
  );
  const isMirrored =
    typeof relayed.isMirrored === 'boolean' ? relayed.isMirrored : true;
  const hasLatency =
    typeof relayed.clientLatencyMs === 'number' &&
    Number.isFinite(relayed.clientLatencyMs) &&
    relayed.clientLatencyMs >= 0;

  const camBytesFull = textEncoder.encode(packet.cameraId || 'default');
  const camByteLen = Math.min(64, camBytesFull.byteLength);
  const camPaddedLen = align4(camByteLen);

  const floatCount =
    handCount * FLOATS_PER_HAND + (hasPose ? FLOATS_PER_POSE : 0);
  const floatOffset = HEADER_BYTES + camPaddedLen;
  const totalBytes = floatOffset + floatCount * 4;

  const buffer = new ArrayBuffer(totalBytes);
  const view = new DataView(buffer);
  const byteView = new Uint8Array(buffer);

  let flags = handCount & 0x03;
  if (hasPose) flags |= FLAG_HAS_POSE;
  if (isMirrored) flags |= FLAG_IS_MIRRORED;
  if (hasLatency) flags |= FLAG_HAS_LATENCY;

  const latencyTenths = hasLatency
    ? Math.min(65535, Math.max(0, Math.round(relayed.clientLatencyMs! * 10)))
    : 0;

  view.setUint8(0, BINARY_CODEC_VERSION);
  view.setUint8(1, flags);
  view.setUint8(2, camByteLen);
  view.setUint8(3, 0);
  view.setUint16(4, latencyTenths, true);
  view.setUint16(6, MAGIC_UINT16, true);
  view.setFloat64(8, packet.timestamp, true);

  if (camByteLen > 0) {
    byteView.set(camBytesFull.subarray(0, camByteLen), HEADER_BYTES);
  }

  if (floatCount === 0) {
    return buffer;
  }

  if (IS_LITTLE_ENDIAN) {
    const f32 = new Float32Array(buffer, floatOffset, floatCount);
    let ptr = 0;

    for (let h = 0; h < handCount; h++) {
      const hand = packet.hands[h];
      f32[ptr++] = hand.handedness === 'Left' ? 0 : 1;
      f32[ptr++] = hand.score;

      for (let i = 0; i < 21; i++) {
        const lm = hand.landmarks[i];
        f32[ptr++] = lm?.x ?? 0;
        f32[ptr++] = lm?.y ?? 0;
        f32[ptr++] = lm?.z ?? 0;
      }
      for (let i = 0; i < 21; i++) {
        const wlm = hand.worldLandmarks[i];
        f32[ptr++] = wlm?.x ?? 0;
        f32[ptr++] = wlm?.y ?? 0;
        f32[ptr++] = wlm?.z ?? 0;
      }
    }

    if (hasPose && packet.pose) {
      f32[ptr++] = packet.pose.score;
      for (let i = 0; i < 33; i++) {
        const plm = packet.pose.landmarks[i];
        f32[ptr++] = plm?.x ?? 0;
        f32[ptr++] = plm?.y ?? 0;
        f32[ptr++] = plm?.z ?? 0;
        f32[ptr++] = plm?.visibility ?? 1;
      }
      for (let i = 0; i < 33; i++) {
        const pw = packet.pose.worldLandmarks[i];
        f32[ptr++] = pw?.x ?? 0;
        f32[ptr++] = pw?.y ?? 0;
        f32[ptr++] = pw?.z ?? 0;
      }
    }
  } else {
    let bytePtr = floatOffset;
    const writeF32 = (val: number) => {
      view.setFloat32(bytePtr, val, true);
      bytePtr += 4;
    };

    for (let h = 0; h < handCount; h++) {
      const hand = packet.hands[h];
      writeF32(hand.handedness === 'Left' ? 0 : 1);
      writeF32(hand.score);
      for (let i = 0; i < 21; i++) {
        const lm = hand.landmarks[i];
        writeF32(lm?.x ?? 0);
        writeF32(lm?.y ?? 0);
        writeF32(lm?.z ?? 0);
      }
      for (let i = 0; i < 21; i++) {
        const wlm = hand.worldLandmarks[i];
        writeF32(wlm?.x ?? 0);
        writeF32(wlm?.y ?? 0);
        writeF32(wlm?.z ?? 0);
      }
    }

    if (hasPose && packet.pose) {
      writeF32(packet.pose.score);
      for (let i = 0; i < 33; i++) {
        const plm = packet.pose.landmarks[i];
        writeF32(plm?.x ?? 0);
        writeF32(plm?.y ?? 0);
        writeF32(plm?.z ?? 0);
        writeF32(plm?.visibility ?? 1);
      }
      for (let i = 0; i < 33; i++) {
        const pw = packet.pose.worldLandmarks[i];
        writeF32(pw?.x ?? 0);
        writeF32(pw?.y ?? 0);
        writeF32(pw?.z ?? 0);
      }
    }
  }

  return buffer;
}

export function toArrayBuffer(
  input: ArrayBuffer | Uint8Array | ArrayBufferView
): ArrayBuffer {
  if (input instanceof ArrayBuffer) {
    return input;
  }
  if (
    input.byteOffset === 0 &&
    input.byteLength === input.buffer.byteLength &&
    input.buffer instanceof ArrayBuffer
  ) {
    return input.buffer;
  }
  return input.buffer.slice(
    input.byteOffset,
    input.byteOffset + input.byteLength
  ) as ArrayBuffer;
}

export function decodeFrameBinary(
  rawBuffer: ArrayBuffer | Uint8Array,
  overrideCameraId?: string
): RelayedHandFramePacket {
  const buffer = toArrayBuffer(rawBuffer);
  if (
    buffer.byteLength < HEADER_BYTES ||
    buffer.byteLength > MAX_BINARY_FRAME_BYTES
  ) {
    throw new Error(`Invalid binary frame byteLength: ${buffer.byteLength}`);
  }

  const view = new DataView(buffer);
  const version = view.getUint8(0);
  if (version !== BINARY_CODEC_VERSION) {
    throw new Error(`Unsupported binary codec version: ${version}`);
  }

  const magic = view.getUint16(6, true);
  if (magic !== MAGIC_UINT16) {
    throw new Error('Corrupt binary frame header magic');
  }

  const flags = view.getUint8(1);
  const handCount = flags & 0x03;
  if (handCount > 2) {
    throw new Error(`Invalid binary handCount: ${handCount}`);
  }
  const hasPose = (flags & FLAG_HAS_POSE) !== 0;
  const isMirrored = (flags & FLAG_IS_MIRRORED) !== 0;
  const hasLatency = (flags & FLAG_HAS_LATENCY) !== 0;

  const camByteLen = view.getUint8(2);
  if (camByteLen > 64) {
    throw new Error('Invalid cameraId length in binary header');
  }
  const camPaddedLen = align4(camByteLen);
  const latencyTenths = view.getUint16(4, true);
  const timestamp = view.getFloat64(8, true);

  const floatOffset = HEADER_BYTES + camPaddedLen;
  const expectedFloats =
    handCount * FLOATS_PER_HAND + (hasPose ? FLOATS_PER_POSE : 0);
  const expectedBytes = floatOffset + expectedFloats * 4;

  if (buffer.byteLength < expectedBytes) {
    throw new Error('Truncated binary landmark payload');
  }

  let cameraId = overrideCameraId;
  if (!cameraId) {
    cameraId =
      camByteLen > 0
        ? textDecoder.decode(new Uint8Array(buffer, HEADER_BYTES, camByteLen))
        : 'default';
  }

  let readFloat: (idx: number) => number;
  if (IS_LITTLE_ENDIAN) {
    const f32 = new Float32Array(buffer, floatOffset, expectedFloats);
    readFloat = (idx: number) => f32[idx];
  } else {
    readFloat = (idx: number) => view.getFloat32(floatOffset + idx * 4, true);
  }

  let ptr = 0;
  const hands: TrackedHand[] = new Array(handCount);

  for (let h = 0; h < handCount; h++) {
    const handedness = readFloat(ptr++) < 0.5 ? 'Left' : 'Right';
    const score = readFloat(ptr++);

    const landmarks: Point3D[] = new Array(21);
    for (let i = 0; i < 21; i++) {
      landmarks[i] = {
        x: readFloat(ptr++),
        y: readFloat(ptr++),
        z: readFloat(ptr++),
      };
    }

    const worldLandmarks: Point3D[] = new Array(21);
    for (let i = 0; i < 21; i++) {
      worldLandmarks[i] = {
        x: readFloat(ptr++),
        y: readFloat(ptr++),
        z: readFloat(ptr++),
      };
    }

    hands[h] = {
      handedness,
      score,
      landmarks,
      worldLandmarks,
    };
  }

  let pose: TrackedPose | undefined = undefined;
  if (hasPose) {
    const poseScore = readFloat(ptr++);
    const poseLandmarks: PoseLandmark2D[] = new Array(33);
    for (let i = 0; i < 33; i++) {
      poseLandmarks[i] = {
        x: readFloat(ptr++),
        y: readFloat(ptr++),
        z: readFloat(ptr++),
        visibility: readFloat(ptr++),
      };
    }

    const poseWorldLandmarks: Point3D[] = new Array(33);
    for (let i = 0; i < 33; i++) {
      poseWorldLandmarks[i] = {
        x: readFloat(ptr++),
        y: readFloat(ptr++),
        z: readFloat(ptr++),
      };
    }

    pose = {
      score: poseScore,
      landmarks: poseLandmarks,
      worldLandmarks: poseWorldLandmarks,
    };
  }

  const packet: RelayedHandFramePacket = {
    timestamp,
    cameraId,
    hands,
    isMirrored,
  };

  if (pose) {
    packet.pose = pose;
  }
  if (hasLatency) {
    packet.clientLatencyMs = latencyTenths / 10;
  }

  return packet;
}

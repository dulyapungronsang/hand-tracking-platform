import type { RelayedHandFramePacket } from '../types/stream';
import type {
  DetectedObject2D,
  FaceTrackingData,
  HandFramePacket,
  Point3D,
  PoseLandmark2D,
  TrackedHand,
  TrackedPose,
} from '../types/tracking';

/**
 * Compact Zero-Dependency Binary Codec (Version 2, backward-compatible decode for v1)
 *
 * Layout (4-byte aligned throughout):
 * - Header (16 bytes):
 *   [0]     uint8   version (2)
 *   [1]     uint8   flags: bits 0..1 = handCount (0..2),
 *                          bit 2 (0x04) = hasPose,
 *                          bit 3 (0x08) = isMirrored,
 *                          bit 4 (0x10) = hasClientLatency,
 *                          bit 5 (0x20) = hasFaceBlendshapes,
 *                          bit 6 (0x40) = hasFaceMesh478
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
 * - Optional Face Blendshapes block (v2, 84 bytes, 4-byte aligned):
 *     [0..3]     float32 score
 *     [4..15]    3 x float32 headPose.position
 *     [16..31]   4 x float32 headPose.quaternion
 *     [32..83]   52 x uint8 blendshapes quantized round(clamp(v,0,1) * 255)
 * - Optional Face Mesh 478 block (v2, 2884 bytes, 4-byte aligned):
 *     [0..11]    3 x float32 nose anchor (#1 x, y, z)
 *     [12..15]   float32 rangeScale (max abs delta from anchor, >= 0.2)
 *     [16..2883] 478 * 3 x int16 relative coords quantized round((v - anchor) / rangeScale * 32767)
 */

export const BINARY_CODEC_VERSION = 3;
export const MAX_BINARY_FRAME_BYTES = 8192;
const MAX_OBJECTS_PER_FRAME = 8;
const BYTES_PER_OBJECT = 19; // uint16 classId + uint8 scoreQ + 4 x float32 (cx, cy, w, h)

const HEADER_BYTES = 16;
const MAGIC_UINT16 = 0x5036;
const FLOATS_PER_HAND = 2 + 21 * 3 + 21 * 3; // 128 floats = 512 bytes
const FLOATS_PER_POSE = 1 + 33 * 4 + 33 * 3; // 232 floats = 928 bytes
const FACE_BLENDSHAPE_COUNT = 52;
const FACE_BLENDSHAPE_BLOCK_BYTES = 4 + 12 + 16 + FACE_BLENDSHAPE_COUNT; // 84 bytes
const FACE_MESH_COUNT = 478;
const FACE_MESH_HEADER_BYTES = 16; // 3x float32 anchor + 1x float32 rangeScale
const FACE_MESH_INT16_BYTES = FACE_MESH_COUNT * 3 * 2; // 2868 bytes
const FACE_MESH_BLOCK_BYTES = FACE_MESH_HEADER_BYTES + FACE_MESH_INT16_BYTES; // 2884 bytes

const FLAG_HAS_POSE = 0x04;
const FLAG_IS_MIRRORED = 0x08;
const FLAG_HAS_LATENCY = 0x10;
const FLAG_HAS_FACE_BLENDSHAPES = 0x20;
const FLAG_HAS_FACE_MESH_478 = 0x40;
const FLAG_HAS_OBJECTS = 0x80;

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

export interface EncodeBinaryOptions {
  includeFaceMesh?: boolean;
}

export function encodeFrameBinary(
  packet: HandFramePacket | RelayedHandFramePacket,
  options?: EncodeBinaryOptions
): ArrayBuffer {
  const relayed = packet as RelayedHandFramePacket;
  const handCount = Math.min(2, packet.hands.length);
  const hasPose = Boolean(
    packet.pose &&
      packet.pose.landmarks.length >= 33 &&
      packet.pose.worldLandmarks.length >= 33
  );
  const hasFaceBlendshapes = Boolean(
    packet.face && packet.face.blendshapes.length >= FACE_BLENDSHAPE_COUNT
  );
  const wantFaceMesh = options?.includeFaceMesh ?? true;
  const hasFaceMesh478 = Boolean(
    hasFaceBlendshapes &&
      wantFaceMesh &&
      packet.face?.landmarks &&
      packet.face.landmarks.length >= FACE_MESH_COUNT
  );
  const objList =
    packet.objects && packet.objects.length > 0
      ? packet.objects.slice(0, MAX_OBJECTS_PER_FRAME)
      : null;
  const hasObjects = Boolean(objList && objList.length > 0);
  const objectsBlockBytes = hasObjects
    ? 1 + objList!.length * BYTES_PER_OBJECT
    : 0;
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
  const faceBlockOffset = floatOffset + floatCount * 4;
  const faceMeshOffset =
    faceBlockOffset + (hasFaceBlendshapes ? FACE_BLENDSHAPE_BLOCK_BYTES : 0);
  const objectsOffset =
    faceMeshOffset + (hasFaceMesh478 ? FACE_MESH_BLOCK_BYTES : 0);
  const totalBytes = objectsOffset + objectsBlockBytes;

  const buffer = new ArrayBuffer(totalBytes);
  const view = new DataView(buffer);
  const byteView = new Uint8Array(buffer);

  let flags = handCount & 0x03;
  if (hasPose) flags |= FLAG_HAS_POSE;
  if (isMirrored) flags |= FLAG_IS_MIRRORED;
  if (hasLatency) flags |= FLAG_HAS_LATENCY;
  if (hasFaceBlendshapes) flags |= FLAG_HAS_FACE_BLENDSHAPES;
  if (hasFaceMesh478) flags |= FLAG_HAS_FACE_MESH_478;
  if (hasObjects) flags |= FLAG_HAS_OBJECTS;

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

  // 1. Hands & optional Pose Float32 block
  if (floatCount > 0) {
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
  }

  // 2. Optional Face Blendshapes block (84 bytes: score + 7x float32 headPose + 52x uint8)
  if (hasFaceBlendshapes && packet.face) {
    const f = packet.face;
    view.setFloat32(faceBlockOffset, f.score, true);
    view.setFloat32(faceBlockOffset + 4, f.headPose.position[0], true);
    view.setFloat32(faceBlockOffset + 8, f.headPose.position[1], true);
    view.setFloat32(faceBlockOffset + 12, f.headPose.position[2], true);
    view.setFloat32(faceBlockOffset + 16, f.headPose.quaternion[0], true);
    view.setFloat32(faceBlockOffset + 20, f.headPose.quaternion[1], true);
    view.setFloat32(faceBlockOffset + 24, f.headPose.quaternion[2], true);
    view.setFloat32(faceBlockOffset + 28, f.headPose.quaternion[3], true);

    const bsStart = faceBlockOffset + 32;
    for (let i = 0; i < FACE_BLENDSHAPE_COUNT; i++) {
      const v = f.blendshapes[i] ?? 0;
      const q = v <= 0 ? 0 : v >= 1 ? 255 : Math.round(v * 255);
      byteView[bsStart + i] = q;
    }
  }

  // 3. Optional 478 Face Mesh quantized to Int16 relative to nose tip anchor #1 (2884 bytes)
  if (hasFaceMesh478 && packet.face?.landmarks) {
    const lms = packet.face.landmarks;
    const anchor = lms[1] ?? lms[0];
    const ax = anchor?.x ?? 0.5;
    const ay = anchor?.y ?? 0.5;
    const az = anchor?.z ?? 0;

    let maxAbsDelta = 0.2;
    for (let i = 0; i < FACE_MESH_COUNT; i++) {
      const pt = lms[i];
      const dx = Math.abs(pt.x - ax);
      const dy = Math.abs(pt.y - ay);
      const dz = Math.abs(pt.z - az);
      if (dx > maxAbsDelta) maxAbsDelta = dx;
      if (dy > maxAbsDelta) maxAbsDelta = dy;
      if (dz > maxAbsDelta) maxAbsDelta = dz;
    }
    const rangeScale = maxAbsDelta;
    const invScale = 32767 / rangeScale;

    view.setFloat32(faceMeshOffset, ax, true);
    view.setFloat32(faceMeshOffset + 4, ay, true);
    view.setFloat32(faceMeshOffset + 8, az, true);
    view.setFloat32(faceMeshOffset + 12, rangeScale, true);

    const int16Offset = faceMeshOffset + FACE_MESH_HEADER_BYTES;
    if (IS_LITTLE_ENDIAN) {
      const i16 = new Int16Array(buffer, int16Offset, FACE_MESH_COUNT * 3);
      let p = 0;
      for (let i = 0; i < FACE_MESH_COUNT; i++) {
        const pt = lms[i];
        i16[p++] = clampInt16((pt.x - ax) * invScale);
        i16[p++] = clampInt16((pt.y - ay) * invScale);
        i16[p++] = clampInt16((pt.z - az) * invScale);
      }
    } else {
      let bytePtr = int16Offset;
      for (let i = 0; i < FACE_MESH_COUNT; i++) {
        const pt = lms[i];
        view.setInt16(bytePtr, clampInt16((pt.x - ax) * invScale), true);
        view.setInt16(bytePtr + 2, clampInt16((pt.y - ay) * invScale), true);
        view.setInt16(bytePtr + 4, clampInt16((pt.z - az) * invScale), true);
        bytePtr += 6;
      }
    }
  }

  // 4. Optional Detected Objects block (v3, 1 + N * 19 bytes)
  if (hasObjects && objList) {
    let oPtr = objectsOffset;
    view.setUint8(oPtr++, objList.length);
    for (let i = 0; i < objList.length; i++) {
      const obj = objList[i];
      view.setUint16(oPtr, Math.max(0, Math.min(65535, obj.classId)), true);
      oPtr += 2;
      view.setUint8(
        oPtr++,
        Math.max(0, Math.min(255, Math.round(obj.score * 255)))
      );
      view.setFloat32(oPtr, obj.cx, true);
      oPtr += 4;
      view.setFloat32(oPtr, obj.cy, true);
      oPtr += 4;
      view.setFloat32(oPtr, obj.w, true);
      oPtr += 4;
      view.setFloat32(oPtr, obj.h, true);
      oPtr += 4;
    }
  }

  return buffer;
}

function clampInt16(v: number): number {
  const r = Math.round(v);
  return r < -32767 ? -32767 : r > 32767 ? 32767 : r;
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
  if (version !== 1 && version !== 2 && version !== BINARY_CODEC_VERSION) {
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
  const hasFaceBlendshapes =
    version >= 2 && (flags & FLAG_HAS_FACE_BLENDSHAPES) !== 0;
  const hasFaceMesh478 =
    version >= 2 && hasFaceBlendshapes && (flags & FLAG_HAS_FACE_MESH_478) !== 0;
  const hasObjects = version >= 3 && (flags & FLAG_HAS_OBJECTS) !== 0;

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
  const faceBlockOffset = floatOffset + expectedFloats * 4;
  const faceMeshOffset =
    faceBlockOffset + (hasFaceBlendshapes ? FACE_BLENDSHAPE_BLOCK_BYTES : 0);
  const objectsOffset =
    faceMeshOffset + (hasFaceMesh478 ? FACE_MESH_BLOCK_BYTES : 0);
  const minExpectedBytes = objectsOffset + (hasObjects ? 1 : 0);

  if (buffer.byteLength < minExpectedBytes) {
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

  let face: FaceTrackingData | undefined = undefined;
  if (hasFaceBlendshapes) {
    const byteView = new Uint8Array(buffer);
    const faceScore = view.getFloat32(faceBlockOffset, true);
    const position: [number, number, number] = [
      view.getFloat32(faceBlockOffset + 4, true),
      view.getFloat32(faceBlockOffset + 8, true),
      view.getFloat32(faceBlockOffset + 12, true),
    ];
    const quaternion: [number, number, number, number] = [
      view.getFloat32(faceBlockOffset + 16, true),
      view.getFloat32(faceBlockOffset + 20, true),
      view.getFloat32(faceBlockOffset + 24, true),
      view.getFloat32(faceBlockOffset + 28, true),
    ];

    const blendshapes: number[] = new Array(FACE_BLENDSHAPE_COUNT);
    const bsStart = faceBlockOffset + 32;
    for (let i = 0; i < FACE_BLENDSHAPE_COUNT; i++) {
      blendshapes[i] = byteView[bsStart + i] / 255;
    }

    let faceLandmarks: Point3D[] | undefined = undefined;
    if (hasFaceMesh478) {
      const ax = view.getFloat32(faceMeshOffset, true);
      const ay = view.getFloat32(faceMeshOffset + 4, true);
      const az = view.getFloat32(faceMeshOffset + 8, true);
      const rangeScale = view.getFloat32(faceMeshOffset + 12, true);
      const scaleFactor = rangeScale / 32767;
      const int16Offset = faceMeshOffset + FACE_MESH_HEADER_BYTES;

      faceLandmarks = new Array(FACE_MESH_COUNT);
      if (IS_LITTLE_ENDIAN) {
        const i16 = new Int16Array(buffer, int16Offset, FACE_MESH_COUNT * 3);
        let p = 0;
        for (let i = 0; i < FACE_MESH_COUNT; i++) {
          faceLandmarks[i] = {
            x: ax + i16[p++] * scaleFactor,
            y: ay + i16[p++] * scaleFactor,
            z: az + i16[p++] * scaleFactor,
          };
        }
      } else {
        let bytePtr = int16Offset;
        for (let i = 0; i < FACE_MESH_COUNT; i++) {
          faceLandmarks[i] = {
            x: ax + view.getInt16(bytePtr, true) * scaleFactor,
            y: ay + view.getInt16(bytePtr + 2, true) * scaleFactor,
            z: az + view.getInt16(bytePtr + 4, true) * scaleFactor,
          };
          bytePtr += 6;
        }
      }
    }

    face = {
      score: faceScore,
      headPose: { position, quaternion },
      blendshapes,
      ...(faceLandmarks ? { landmarks: faceLandmarks } : {}),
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
  if (face) {
    packet.face = face;
  }
  if (hasObjects) {
    const count = Math.min(MAX_OBJECTS_PER_FRAME, view.getUint8(objectsOffset));
    const needed = objectsOffset + 1 + count * BYTES_PER_OBJECT;
    if (buffer.byteLength >= needed && count > 0) {
      const objects: DetectedObject2D[] = new Array(count);
      let oPtr = objectsOffset + 1;
      for (let i = 0; i < count; i++) {
        const classId = view.getUint16(oPtr, true);
        oPtr += 2;
        const score = view.getUint8(oPtr++) / 255;
        const cx = view.getFloat32(oPtr, true);
        oPtr += 4;
        const cy = view.getFloat32(oPtr, true);
        oPtr += 4;
        const w = view.getFloat32(oPtr, true);
        oPtr += 4;
        const h = view.getFloat32(oPtr, true);
        oPtr += 4;
        objects[i] = { classId, score, cx, cy, w, h };
      }
      packet.objects = objects;
    }
  }
  if (hasLatency) {
    packet.clientLatencyMs = latencyTenths / 10;
  }

  return packet;
}

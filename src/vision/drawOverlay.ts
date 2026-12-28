import { FACE_CONTOUR_PAIRS } from '../scene/faceModel';
import { getObjectClassName } from './objectTracker';
import type { HandFramePacket } from '../types/tracking';
import type { OrderedQuadCorners } from './arucoDetector';

/**
 * Standard 21-landmark MediaPipe hand skeleton connections.
 */
export const HAND_CONNECTIONS: ReadonlyArray<readonly [number, number]> = [
  // Thumb
  [0, 1],
  [1, 2],
  [2, 3],
  [3, 4],
  // Index finger
  [0, 5],
  [5, 6],
  [6, 7],
  [7, 8],
  // Middle finger
  [5, 9],
  [9, 10],
  [10, 11],
  [11, 12],
  // Ring finger
  [9, 13],
  [13, 14],
  [14, 15],
  [15, 16],
  // Pinky & palm base
  [13, 17],
  [0, 17],
  [17, 18],
  [18, 19],
  [19, 20],
];

/**
 * Standard 33-landmark MediaPipe upper/lower body skeleton connections.
 */
export const POSE_CONNECTIONS: ReadonlyArray<readonly [number, number]> = [
  // Head / ears
  [0, 7],
  [0, 8],
  // Shoulders & torso
  [11, 12],
  [11, 23],
  [12, 24],
  [23, 24],
  // Left arm
  [11, 13],
  [13, 15],
  // Right arm
  [12, 14],
  [14, 16],
  // Left leg
  [23, 25],
  [25, 27],
  [27, 29],
  [27, 31],
  // Right leg
  [24, 26],
  [26, 28],
  [28, 30],
  [28, 32],
];

const POSE_KEY_JOINTS = [
  0, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28,
] as const;
const MIN_POSE_VISIBILITY = 0.35;

const FINGERTIP_INDICES = new Set([4, 8, 12, 16, 20]);

interface RenderedRect {
  offsetX: number;
  offsetY: number;
  drawWidth: number;
  drawHeight: number;
}

/**
 * Computes the exact displayed content rectangle of an `object-contain` video element.
 */
function getContainedVideoRect(
  containerWidth: number,
  containerHeight: number,
  videoWidth: number,
  videoHeight: number
): RenderedRect {
  if (
    containerWidth <= 0 ||
    containerHeight <= 0 ||
    videoWidth <= 0 ||
    videoHeight <= 0
  ) {
    return {
      offsetX: 0,
      offsetY: 0,
      drawWidth: containerWidth,
      drawHeight: containerHeight,
    };
  }

  const containerAspect = containerWidth / containerHeight;
  const videoAspect = videoWidth / videoHeight;

  let drawWidth: number;
  let drawHeight: number;

  if (videoAspect > containerAspect) {
    drawWidth = containerWidth;
    drawHeight = containerWidth / videoAspect;
  } else {
    drawHeight = containerHeight;
    drawWidth = containerHeight * videoAspect;
  }

  return {
    offsetX: (containerWidth - drawWidth) * 0.5,
    offsetY: (containerHeight - drawHeight) * 0.5,
    drawWidth,
    drawHeight,
  };
}

function syncCanvasResolution(
  canvas: HTMLCanvasElement,
  cssWidth: number,
  cssHeight: number
): CanvasRenderingContext2D | null {
  const dpr = window.devicePixelRatio || 1;
  const targetWidth = Math.max(1, Math.round(cssWidth * dpr));
  const targetHeight = Math.max(1, Math.round(cssHeight * dpr));

  if (canvas.width !== targetWidth || canvas.height !== targetHeight) {
    canvas.width = targetWidth;
    canvas.height = targetHeight;
  }

  const ctx = canvas.getContext('2d');
  if (!ctx) return null;

  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return ctx;
}

export function clearOverlay(canvas: HTMLCanvasElement | null): void {
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  ctx.save();
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.restore();
}

export function drawHandOverlay(
  canvas: HTMLCanvasElement,
  video: HTMLVideoElement,
  packet: HandFramePacket | null,
  isMirrored: boolean,
  markerCorners?: OrderedQuadCorners | null,
  showRoiBoxes = false
): void {
  const cssWidth = video.clientWidth;
  const cssHeight = video.clientHeight;
  if (cssWidth === 0 || cssHeight === 0) return;

  const ctx = syncCanvasResolution(canvas, cssWidth, cssHeight);
  if (!ctx) return;

  ctx.clearRect(0, 0, cssWidth, cssHeight);

  const hasHandsOrPose = Boolean(
    packet &&
      (packet.hands.length > 0 ||
        Boolean(packet.pose) ||
        Boolean(packet.face?.landmarks) ||
        (showRoiBoxes && packet.roiBoxes && packet.roiBoxes.length > 0))
  );
  if (!hasHandsOrPose && !markerCorners) return;

  const rect = getContainedVideoRect(
    cssWidth,
    cssHeight,
    video.videoWidth,
    video.videoHeight
  );

  // Draw detected ArUco marker corners ([TL, TR, BR, BL]) when scanning
  if (markerCorners) {
    const cornerLabels = ['TL', 'TR', 'BR', 'BL'] as const;
    const screenPts = markerCorners.map((c) => ({
      x: rect.offsetX + (isMirrored ? 1 - c.u : c.u) * rect.drawWidth,
      y: rect.offsetY + c.v * rect.drawHeight,
    }));

    ctx.lineWidth = 2.5;
    ctx.strokeStyle = '#4ade80';
    ctx.fillStyle = 'rgba(34, 197, 94, 0.14)';
    ctx.beginPath();
    ctx.moveTo(screenPts[0].x, screenPts[0].y);
    for (let i = 1; i < 4; i++) {
      ctx.lineTo(screenPts[i].x, screenPts[i].y);
    }
    ctx.closePath();
    ctx.fill();
    ctx.stroke();

    ctx.font = '700 11px "JetBrains Mono", ui-monospace, monospace';
    ctx.textBaseline = 'middle';
    for (let i = 0; i < 4; i++) {
      const pt = screenPts[i];
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, 4.5, 0, Math.PI * 2);
      ctx.fillStyle = i === 0 ? '#facc15' : '#4ade80';
      ctx.fill();
      ctx.strokeStyle = '#09090b';
      ctx.lineWidth = 1.5;
      ctx.stroke();

      ctx.fillStyle = '#fef08a';
      ctx.fillText(cornerLabels[i], pt.x + 7, pt.y - 7);
    }
  }

  if (!packet) return;

  // Optional Dynamic ROI Debug Boxes (FACE / LEFT_HAND / RIGHT_HAND)
  if (showRoiBoxes && packet.roiBoxes && packet.roiBoxes.length > 0) {
    ctx.save();
    ctx.setLineDash([5, 4]);
    ctx.lineWidth = 1.5;
    ctx.font = '600 10px "JetBrains Mono", ui-monospace, monospace';
    ctx.textBaseline = 'top';

    for (const box of packet.roiBoxes) {
      const boxColor =
        box.label === 'FACE'
          ? '#f472b6'
          : box.label === 'LEFT_HAND'
            ? '#22d3ee'
            : '#34d399';
      const xNorm = isMirrored ? 1 - (box.x + box.w) : box.x;
      const sx = rect.offsetX + xNorm * rect.drawWidth;
      const sy = rect.offsetY + box.y * rect.drawHeight;
      const sw = box.w * rect.drawWidth;
      const sh = box.h * rect.drawHeight;

      ctx.strokeStyle = boxColor;
      ctx.strokeRect(sx, sy, sw, sh);
      ctx.fillStyle = boxColor;
      ctx.fillText(`ROI:${box.label}`, sx + 4, Math.max(rect.offsetY + 2, sy + 3));
    }
    ctx.restore();
  }

  // Phase 15: Optional YOLO11 2D Object Detection bounding boxes
  if (packet.objects && packet.objects.length > 0) {
    ctx.save();
    ctx.lineWidth = 2;
    ctx.font = '600 11px "JetBrains Mono", ui-monospace, monospace';
    ctx.textBaseline = 'top';
    for (const obj of packet.objects) {
      const xMinRaw = obj.cx - obj.w * 0.5;
      const xNorm = isMirrored ? 1 - (xMinRaw + obj.w) : xMinRaw;
      const sx = rect.offsetX + xNorm * rect.drawWidth;
      const sy = rect.offsetY + (obj.cy - obj.h * 0.5) * rect.drawHeight;
      const sw = obj.w * rect.drawWidth;
      const sh = obj.h * rect.drawHeight;

      ctx.strokeStyle = '#22d3ee';
      ctx.strokeRect(sx, sy, sw, sh);
      const label = `${getObjectClassName(obj.classId)} ${Math.round(obj.score * 100)}%`;
      const tw = ctx.measureText(label).width + 8;
      ctx.fillStyle = 'rgba(9, 9, 11, 0.85)';
      ctx.fillRect(sx, Math.max(rect.offsetY, sy - 16), tw, 16);
      ctx.fillStyle = '#22d3ee';
      ctx.fillText(label, sx + 4, Math.max(rect.offsetY + 2, sy - 14));
    }
    ctx.restore();
  }

  // Optional 478-point Face Contours (oval, brows, eyes, irises, nose, lips)
  if (packet.face?.landmarks && packet.face.landmarks.length >= 478) {
    const faceLms = packet.face.landmarks;
    ctx.lineWidth = 1.2;
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.72)';
    ctx.beginPath();
    for (let i = 0; i < FACE_CONTOUR_PAIRS.length; i++) {
      const [iA, iB] = FACE_CONTOUR_PAIRS[i];
      const pA = faceLms[iA];
      const pB = faceLms[iB];
      const ax = rect.offsetX + (isMirrored ? 1 - pA.x : pA.x) * rect.drawWidth;
      const ay = rect.offsetY + pA.y * rect.drawHeight;
      const bx = rect.offsetX + (isMirrored ? 1 - pB.x : pB.x) * rect.drawWidth;
      const by = rect.offsetY + pB.y * rect.drawHeight;
      ctx.moveTo(ax, ay);
      ctx.lineTo(bx, by);
    }
    ctx.stroke();

    // Crisp iris center dots (#468 left, #473 right)
    ctx.fillStyle = '#22d3ee';
    for (const irisIdx of [468, 473] as const) {
      const iris = faceLms[irisIdx];
      const ix = rect.offsetX + (isMirrored ? 1 - iris.x : iris.x) * rect.drawWidth;
      const iy = rect.offsetY + iris.y * rect.drawHeight;
      ctx.beginPath();
      ctx.arc(ix, iy, 2.5, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  // Draw optional 33-landmark 2D body skeleton underneath hand landmarks
  if (packet.pose && packet.pose.landmarks.length >= 33) {
    const poseLandmarks = packet.pose.landmarks;
    const toPoseScreen = (idx: number): { x: number; y: number } => {
      const lm = poseLandmarks[idx];
      const normX = isMirrored ? 1 - lm.x : lm.x;
      return {
        x: rect.offsetX + normX * rect.drawWidth,
        y: rect.offsetY + lm.y * rect.drawHeight,
      };
    };

    ctx.lineWidth = 2;
    ctx.lineCap = 'round';
    ctx.strokeStyle = 'rgba(167, 139, 250, 0.72)';
    ctx.beginPath();
    for (const [aIdx, bIdx] of POSE_CONNECTIONS) {
      const la = poseLandmarks[aIdx];
      const lb = poseLandmarks[bIdx];
      if (
        (la?.visibility ?? 0) < MIN_POSE_VISIBILITY ||
        (lb?.visibility ?? 0) < MIN_POSE_VISIBILITY
      ) {
        continue;
      }
      const pa = toPoseScreen(aIdx);
      const pb = toPoseScreen(bIdx);
      ctx.moveTo(pa.x, pa.y);
      ctx.lineTo(pb.x, pb.y);
    }
    ctx.stroke();

    for (const idx of POSE_KEY_JOINTS) {
      const lm = poseLandmarks[idx];
      if (!lm || lm.visibility < MIN_POSE_VISIBILITY) continue;
      const pt = toPoseScreen(idx);
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, idx === 0 ? 4 : 3, 0, Math.PI * 2);
      ctx.fillStyle = 'rgba(139, 92, 246, 0.85)';
      ctx.fill();
      ctx.lineWidth = 1.25;
      ctx.strokeStyle = 'rgba(221, 214, 254, 0.9)';
      ctx.stroke();
    }
  }

  for (const hand of packet.hands) {
    const { landmarks, handedness, score } = hand;
    if (landmarks.length < 21) continue;

    const isLeft = handedness === 'Left';
    const boneColor = isLeft ? '#22d3ee' : '#34d399';
    const jointFill = isLeft ? '#0891b2' : '#059669';
    const tipFill = '#fafafa';

    const toScreen = (idx: number): { x: number; y: number } => {
      const lm = landmarks[idx];
      const normX = isMirrored ? 1 - lm.x : lm.x;
      return {
        x: rect.offsetX + normX * rect.drawWidth,
        y: rect.offsetY + lm.y * rect.drawHeight,
      };
    };

    // 1. Bone connections
    ctx.lineWidth = 2.25;
    ctx.lineCap = 'round';
    ctx.strokeStyle = boneColor;
    ctx.beginPath();
    for (const [startIdx, endIdx] of HAND_CONNECTIONS) {
      const a = toScreen(startIdx);
      const b = toScreen(endIdx);
      ctx.moveTo(a.x, a.y);
      ctx.lineTo(b.x, b.y);
    }
    ctx.stroke();

    // 2. All 21 landmarks
    for (let i = 0; i < landmarks.length; i++) {
      const pt = toScreen(i);
      const isTip = FINGERTIP_INDICES.has(i);
      const isWrist = i === 0;
      const radius = isWrist ? 5 : isTip ? 4.25 : 3.25;

      ctx.beginPath();
      ctx.arc(pt.x, pt.y, radius, 0, Math.PI * 2);
      ctx.fillStyle = isTip ? tipFill : jointFill;
      ctx.fill();
      ctx.lineWidth = 1.5;
      ctx.strokeStyle = boneColor;
      ctx.stroke();
    }

    // 3. Handedness + confidence badge anchored near wrist (landmark 0)
    const wrist = toScreen(0);
    const labelText = `${handedness} ${(score * 100).toFixed(0)}%`;

    ctx.font = '600 12px "JetBrains Mono", ui-monospace, monospace';
    const textMetrics = ctx.measureText(labelText);
    const padX = 7;
    const boxHeight = 22;
    const boxWidth = Math.ceil(textMetrics.width + padX * 2);

    const clampedX = Math.min(
      Math.max(rect.offsetX + 4, wrist.x - boxWidth * 0.5),
      rect.offsetX + rect.drawWidth - boxWidth - 4
    );
    const clampedY = Math.min(
      Math.max(rect.offsetY + 4, wrist.y + 12),
      rect.offsetY + rect.drawHeight - boxHeight - 4
    );

    ctx.fillStyle = 'rgba(9, 9, 11, 0.86)';
    ctx.strokeStyle = boneColor;
    ctx.lineWidth = 1.25;
    ctx.beginPath();
    ctx.roundRect(clampedX, clampedY, boxWidth, boxHeight, 4);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = boneColor;
    ctx.textBaseline = 'middle';
    ctx.fillText(labelText, clampedX + padX, clampedY + boxHeight * 0.5 + 0.5);
  }
}

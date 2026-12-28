import { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { useI18n } from '../i18n/I18nContext';
import { LOCAL_DISPLAY_CAMERA_ID } from '../hooks/useTrackingStream';
import { HandWorkspaceMapper } from '../scene/handMapping';
import type {
  CameraStreamEntry,
  Phase13SyncSettings,
  SourceSelection,
  SyncTelemetrySnapshot,
} from '../types/stream';
import type { BoneCaptureStatus } from '../vision/boneCalibration';
import type { Phase14Settings } from './Scene3D';
import {
  averageSolvedMarkerPoses,
  captureVideoSnapshotDataUrl,
  DEFAULT_HORIZONTAL_FOV_DEG,
  detectMarkerCorners,
  estimateCameraIntrinsics,
  getArucoMarkerSvg,
  solveManualFourCornerPose,
  solveMarkerCameraPose,
  type NormalizedCorner2D,
  type OrderedQuadCorners,
  type SolvedMarkerPose,
} from '../vision/arucoDetector';
import {
  DEFAULT_MARKER_SIZE_METERS,
  DEFAULT_SQUARE_SIZE_METERS,
  detectCharucoBoard,
  getCharucoBoardSvg,
} from '../vision/charucoDetector';
import {
  runBundleAdjustment,
  type BundleObservationFrame,
} from '../vision/bundleAdjustment';
import {
  loadLensProfile,
  type LensProfile,
} from '../vision/lensCalibration';
import type { CharucoObsPayload } from '../services/socketClient';
import {
  CALIBRATION_DURATION_MS,
  CALIBRATION_MIN_VALID_SAMPLES,
  CALIBRATION_TARGET_SAMPLES,
  computeSampleRigidTransform,
  createArucoCameraCalibration,
  createCharucoBaCameraCalibration,
  createReferenceCalibration,
  extractOpenPalmFrameFromPacket,
  solveAverageCalibration,
  ZERO_CALIBRATION_TRIM,
  type CalibrationMethod,
  type CalibrationSamplePair,
  type CameraCalibration,
  type ManualCalibrationTrim,
} from '../vision/calibration';

const ARUCO_SCAN_DURATION_MS = 2000;
const ARUCO_MAX_SAMPLES = 15;
const CORNER_LABELS = ['TL', 'TR', 'BR', 'BL'] as const;

export interface CalibrationPanelProps {
  streams: CameraStreamEntry[];
  streamEntriesRef: React.MutableRefObject<Map<string, CameraStreamEntry>>;
  referenceCameraId: string | null;
  onChangeReferenceCamera: (cameraId: string) => void;
  calibrations: Map<string, CameraCalibration>;
  contributingCameras: string[];
  meanTriangulationErrorMeters?: number | null;
  triangulationEnabled: boolean;
  onToggleTriangulation: () => void;
  ikEnabled: boolean;
  onToggleIK: () => void;
  undistortEnabled?: boolean;
  onToggleUndistort?: () => void;
  phase13Settings?: Phase13SyncSettings;
  onUpdatePhase13Settings?: (next: Phase13SyncSettings) => void;
  syncTelemetry?: SyncTelemetrySnapshot | null;
  phase14Settings?: Phase14Settings;
  onUpdatePhase14Settings?: (next: Phase14Settings) => void;
  boneCaptureStatus?: BoneCaptureStatus | null;
  boneLengthDriftMm?: number;
  onStartTPoseCalibrate?: () => void;
  onResetBoneProfile?: () => void;
  onSnapFloorToFeet?: () => void;
  onSetFloorY?: (floorY: number) => void;
  onTriggerGroupCharucoBaScan?: (
    squareSizeMeters: number,
    markerSizeMeters: number,
    durationMs: number
  ) => void;
  latestRemoteCharucoObs?: (CharucoObsPayload & { seq: number }) | null;
  localVideoRef?: React.RefObject<HTMLVideoElement | null>;
  localCameraRunning?: boolean;
  onLocalMarkerCorners?: (corners: OrderedQuadCorners | null) => void;
  onTriggerGroupMarkerScan?: (
    markerSizeMeters: number,
    durationMs: number
  ) => void;
  onSaveArucoCalibration: (cal: CameraCalibration) => void;
  sourceSelection: SourceSelection;
  onSelectSource: (selection: SourceSelection) => void;
  debugOverlay: boolean;
  onToggleDebugOverlay: () => void;
  videoAspect: number;
  onSaveCalibrations: (
    refCameraId: string,
    solved: CameraCalibration[]
  ) => void;
  onUpdateCameraTrim: (cameraId: string, trim: ManualCalibrationTrim) => void;
  onResetCameraCalibration: (cameraId: string) => void;
  onClearAllCalibrations: () => void;
  embedded?: boolean;
}

interface CaptureProgress {
  remainingSec: number;
  collectedSamples: number;
  targetSamples: number;
}

export default function CalibrationPanel({
  streams,
  streamEntriesRef,
  referenceCameraId,
  onChangeReferenceCamera,
  calibrations,
  contributingCameras,
  meanTriangulationErrorMeters = null,
  triangulationEnabled,
  onToggleTriangulation,
  ikEnabled,
  onToggleIK,
  undistortEnabled = true,
  onToggleUndistort,
  phase13Settings,
  onUpdatePhase13Settings,
  syncTelemetry = null,
  phase14Settings,
  onUpdatePhase14Settings,
  boneCaptureStatus = null,
  boneLengthDriftMm = 0,
  onStartTPoseCalibrate,
  onResetBoneProfile,
  onSnapFloorToFeet,
  onSetFloorY,
  onTriggerGroupCharucoBaScan,
  latestRemoteCharucoObs = null,
  localVideoRef,
  localCameraRunning = false,
  onLocalMarkerCorners,
  onTriggerGroupMarkerScan,
  onSaveArucoCalibration,
  sourceSelection,
  onSelectSource,
  debugOverlay,
  onToggleDebugOverlay,
  videoAspect,
  onSaveCalibrations,
  onUpdateCameraTrim,
  onResetCameraCalibration,
  onClearAllCalibrations,
  embedded = false,
}: CalibrationPanelProps) {
  const { t } = useI18n();
  const [expanded, setExpanded] = useState(false);
  const [calibrationMethod, setCalibrationMethod] =
    useState<CalibrationMethod>('CHARUCO_BA');
  const [charucoSquareMm, setCharucoSquareMm] = useState<number>(35);
  const [charucoModalOpen, setCharucoModalOpen] = useState(false);
  const [baSummary, setBaSummary] = useState<{
    beforeRmsPx: number;
    afterRmsPx: number;
    frameCount: number;
  } | null>(null);
  const baObsBufferRef = useRef<BundleObservationFrame[]>([]);
  const baLensMapRef = useRef<Map<string, LensProfile>>(new Map());
  const baActiveRef = useRef(false);
  const baFrameIdxByCamRef = useRef<Map<string, number>>(new Map());
  const [markerSizeCm, setMarkerSizeCm] = useState<number>(10);
  const [localFovDeg, setLocalFovDeg] = useState<number>(
    DEFAULT_HORIZONTAL_FOV_DEG
  );
  const [markerModalOpen, setMarkerModalOpen] = useState(false);

  // Manual 4-corner fallback modal state (for Display's local camera)
  const [manualSnapshot, setManualSnapshot] = useState<{
    dataUrl: string;
    videoWidth: number;
    videoHeight: number;
  } | null>(null);
  const [manualCorners, setManualCorners] = useState<NormalizedCorner2D[]>([]);
  const [manualError, setManualError] = useState<string | null>(null);

  const [tuningCameraId, setTuningCameraId] = useState<string | null>(null);
  const [syncPanelOpen, setSyncPanelOpen] = useState(true);
  const [bodyIkPanelOpen, setBodyIkPanelOpen] = useState(true);
  const [capturing, setCapturing] = useState(false);
  const [progress, setProgress] = useState<CaptureProgress>({
    remainingSec: 2.0,
    collectedSamples: 0,
    targetSamples: ARUCO_MAX_SAMPLES,
  });
  const [statusMessage, setStatusMessage] = useState<string | null>(null);

  const captureTimerRef = useRef<number | null>(null);
  const calibrationsLiveRef = useRef(calibrations);
  calibrationsLiveRef.current = calibrations;

  useEffect(() => {
    return () => {
      if (captureTimerRef.current !== null) {
        window.clearInterval(captureTimerRef.current);
      }
      onLocalMarkerCorners?.(null);
    };
  }, [onLocalMarkerCorners]);

  const markerSizeMeters = Math.min(1.0, Math.max(0.02, markerSizeCm / 100));
  const charucoSquareMeters = Math.min(0.25, Math.max(0.01, charucoSquareMm / 1000));
  const charucoMarkerMeters = charucoSquareMeters * (DEFAULT_MARKER_SIZE_METERS / DEFAULT_SQUARE_SIZE_METERS);

  // Collect incoming remote ChArUco observations during active 4s BA scan
  const lastRemoteCharucoSeqRef = useRef(0);
  useEffect(() => {
    if (
      !latestRemoteCharucoObs ||
      latestRemoteCharucoObs.seq === lastRemoteCharucoSeqRef.current ||
      !baActiveRef.current
    ) {
      return;
    }
    lastRemoteCharucoSeqRef.current = latestRemoteCharucoObs.seq;
    const obs = latestRemoteCharucoObs;
    const idx = baFrameIdxByCamRef.current.get(obs.cameraId) ?? 0;
    baFrameIdxByCamRef.current.set(obs.cameraId, idx + 1);

    baObsBufferRef.current.push({
      cameraId: obs.cameraId,
      frameIndex: idx,
      corners: obs.corners,
    });

    if (obs.lensProfile) {
      baLensMapRef.current.set(obs.cameraId, obs.lensProfile);
    } else if (!baLensMapRef.current.has(obs.cameraId)) {
      const fallbackIntr = estimateCameraIntrinsics(640, 480, DEFAULT_HORIZONTAL_FOV_DEG);
      baLensMapRef.current.set(obs.cameraId, {
        ...fallbackIntr,
        k1: 0,
        k2: 0,
        p1: 0,
        p2: 0,
        rmsErrorPx: 0,
        calibratedAt: 0,
      });
    }
  }, [latestRemoteCharucoObs]);

  const startCharucoBundleAdjustment = () => {
    if (capturing) return;

    const onlineRemoteCount = streams.filter(
      (s) => !s.isLocal && s.status === 'ONLINE'
    ).length;
    const hasLocal = Boolean(
      localCameraRunning &&
        localVideoRef?.current &&
        localVideoRef.current.readyState >= 2
    );

    if (onlineRemoteCount === 0 && !hasLocal) {
      setStatusMessage('No active cameras available for ChArUco Bundle Adjustment.');
      return;
    }

    baObsBufferRef.current = [];
    baLensMapRef.current = new Map();
    baFrameIdxByCamRef.current = new Map();
    baActiveRef.current = true;

    if (hasLocal && localVideoRef?.current) {
      const vw = localVideoRef.current.videoWidth || 640;
      const vh = localVideoRef.current.videoHeight || 480;
      const localLens =
        loadLensProfile(LOCAL_DISPLAY_CAMERA_ID, vw, vh) ?? {
          ...estimateCameraIntrinsics(vw, vh, localFovDeg),
          k1: 0,
          k2: 0,
          p1: 0,
          p2: 0,
          rmsErrorPx: 0,
          calibratedAt: 0,
        };
      baLensMapRef.current.set(LOCAL_DISPLAY_CAMERA_ID, localLens);
    }

    if (onlineRemoteCount > 0) {
      onTriggerGroupCharucoBaScan?.(charucoSquareMeters, charucoMarkerMeters, 4000);
    }

    setCapturing(true);
    setProgress({ remainingSec: 4.0, collectedSamples: 0, targetSamples: 12 });
    setStatusMessage('Move & tilt ChArUco 5x7 board across all camera views (4s)...');

    const startMs = performance.now();
    captureTimerRef.current = window.setInterval(() => {
      const elapsed = performance.now() - startMs;
      const remainingSec = Math.max(0, (4000 - elapsed) / 1000);

      if (hasLocal && localVideoRef?.current) {
        const localIdx = baFrameIdxByCamRef.current.get(LOCAL_DISPLAY_CAMERA_ID) ?? 0;
        if (localIdx < 12) {
          const det = detectCharucoBoard(
            localVideoRef.current,
            charucoSquareMeters,
            charucoMarkerMeters
          );
          if (det && det.corners.length >= 4) {
            baFrameIdxByCamRef.current.set(LOCAL_DISPLAY_CAMERA_ID, localIdx + 1);
            baObsBufferRef.current.push({
              cameraId: LOCAL_DISPLAY_CAMERA_ID,
              frameIndex: localIdx,
              corners: det.corners.map((c) => ({ id: c.id, u: c.u, v: c.v })),
            });
          }
        }
      }

      setProgress({
        remainingSec: Number(remainingSec.toFixed(1)),
        collectedSamples: Math.min(12, baObsBufferRef.current.length),
        targetSamples: 12,
      });

      if (elapsed >= 4000) {
        if (captureTimerRef.current !== null) {
          window.clearInterval(captureTimerRef.current);
          captureTimerRef.current = null;
        }
        baActiveRef.current = false;
        setCapturing(false);

        const obs = baObsBufferRef.current;
        if (obs.length === 0) {
          setStatusMessage('No ChArUco 5x7 corners detected. Check board lighting and size.');
          return;
        }

        const refCam =
          referenceCameraId && baLensMapRef.current.has(referenceCameraId)
            ? referenceCameraId
            : Array.from(baLensMapRef.current.keys())[0];

        const baRes = runBundleAdjustment({
          referenceCameraId: refCam,
          cameras: baLensMapRef.current,
          observations: obs,
          squareSizeMeters: charucoSquareMeters,
          iterations: 20,
        });

        if (!baRes) {
          setStatusMessage('Bundle Adjustment failed — ensure >= 4 ChArUco corners visible.');
          return;
        }

        baRes.cameraWorldMatrices.forEach((mat, camId) => {
          const lp = baLensMapRef.current.get(camId);
          if (!lp) return;
          const prevTrim =
            calibrationsLiveRef.current.get(camId)?.trim ?? ZERO_CALIBRATION_TRIM;
          const cal = createCharucoBaCameraCalibration({
            cameraId: camId,
            extrinsicElements: Array.from(mat.elements),
            intrinsics: {
              fx: lp.fx,
              fy: lp.fy,
              cx: lp.cx,
              cy: lp.cy,
              width: lp.width,
              height: lp.height,
            },
            distortion: { k1: lp.k1, k2: lp.k2, p1: lp.p1, p2: lp.p2 },
            reprojectionErrorPx: baRes.perCameraRmsPx.get(camId) ?? baRes.afterRmsPx,
            sampleCount: baRes.frameCount,
            existingTrim: prevTrim,
          });
          onSaveArucoCalibration(cal);
        });

        setBaSummary({
          beforeRmsPx: baRes.beforeRmsPx,
          afterRmsPx: baRes.afterRmsPx,
          frameCount: baRes.frameCount,
        });
        setStatusMessage(
          `BA Complete (${baRes.cameraWorldMatrices.size} cam): ${baRes.beforeRmsPx.toFixed(2)}px → ${baRes.afterRmsPx.toFixed(2)}px`
        );
      }
    }, 260);
  };

  const handlePrintCharucoBoard = () => {
    const svg = getCharucoBoardSvg(5, 7, charucoSquareMm, Math.round(charucoSquareMm * 0.74));
    const win = window.open('', '_blank', 'width=760,height=920');
    if (!win) return;
    win.document.write(`<!doctype html><html><head><title>ChArUco 5x7 (${charucoSquareMm}mm)</title><style>@page{margin:10mm;}body{margin:0;display:flex;flex-direction:column;align-items:center;font-family:monospace;background:#fff;color:#111;}svg{width:${((charucoSquareMm * 6.2) / 10).toFixed(2)}cm;height:auto;max-width:95vw;}</style></head><body>${svg}<script>window.onload=()=>setTimeout(()=>window.print(),180);</script></body></html>`);
    win.document.close();
  };

  const startArucoScanAll = () => {
    if (capturing) return;

    const onlineRemoteCount = streams.filter(
      (s) => !s.isLocal && s.status === 'ONLINE'
    ).length;
    const hasLocalVideo = Boolean(
      localCameraRunning &&
        localVideoRef?.current &&
        localVideoRef.current.readyState >= 2
    );

    if (onlineRemoteCount === 0 && !hasLocalVideo) {
      setStatusMessage(
        'No active camera available. Enable Local Detector or connect a remote Detector first.'
      );
      return;
    }

    // 1. Trigger remote Detector 2s local marker scans over Socket.IO
    if (onlineRemoteCount > 0) {
      onTriggerGroupMarkerScan?.(markerSizeMeters, ARUCO_SCAN_DURATION_MS);
    }

    const scanStartedAtUnix = Date.now();
    setCapturing(true);
    setProgress({
      remainingSec: ARUCO_SCAN_DURATION_MS / 1000,
      collectedSamples: 0,
      targetSamples: ARUCO_MAX_SAMPLES,
    });
    setStatusMessage(
      'Keep ArUco Marker ID 0 flat on the table in view of cameras (2s)...'
    );

    const startMs = performance.now();
    const localPoses: SolvedMarkerPose[] = [];

    captureTimerRef.current = window.setInterval(() => {
      const nowMs = performance.now();
      const elapsedMs = nowMs - startMs;
      const remainingSec = Math.max(
        0,
        (ARUCO_SCAN_DURATION_MS - elapsedMs) / 1000
      );

      if (
        hasLocalVideo &&
        localVideoRef?.current &&
        localPoses.length < ARUCO_MAX_SAMPLES
      ) {
        const videoEl = localVideoRef.current;
        const corners = detectMarkerCorners(videoEl);
        if (corners) {
          onLocalMarkerCorners?.(corners);
          const intrinsics = estimateCameraIntrinsics(
            videoEl.videoWidth || 640,
            videoEl.videoHeight || 480,
            localFovDeg
          );
          const solved = solveMarkerCameraPose(
            corners,
            intrinsics,
            markerSizeMeters
          );
          if (solved) {
            localPoses.push(solved);
          }
        }
      }

      // Count newly arrived remote ArUco calibrations during this scan
      let newlySolvedRemote = 0;
      calibrationsLiveRef.current.forEach((cal) => {
        if (
          cal.cameraId !== LOCAL_DISPLAY_CAMERA_ID &&
          cal.method === 'ARUCO' &&
          cal.calibratedAt >= scanStartedAtUnix - 150
        ) {
          newlySolvedRemote += 1;
        }
      });

      const sampleScore = hasLocalVideo
        ? localPoses.length
        : Math.min(
            ARUCO_MAX_SAMPLES,
            Math.round((elapsedMs / ARUCO_SCAN_DURATION_MS) * ARUCO_MAX_SAMPLES)
          );

      setProgress({
        remainingSec: Number(remainingSec.toFixed(1)),
        collectedSamples: sampleScore,
        targetSamples: ARUCO_MAX_SAMPLES,
      });

      const localDone = !hasLocalVideo || localPoses.length >= ARUCO_MAX_SAMPLES;
      const remoteDone =
        onlineRemoteCount === 0 || newlySolvedRemote >= onlineRemoteCount;

      if (
        elapsedMs >= ARUCO_SCAN_DURATION_MS ||
        (localDone && remoteDone && elapsedMs >= 600)
      ) {
        if (captureTimerRef.current !== null) {
          window.clearInterval(captureTimerRef.current);
          captureTimerRef.current = null;
        }
        setCapturing(false);

        let localSolved = false;
        let localErrPx = 0;
        if (localPoses.length > 0) {
          const averaged = averageSolvedMarkerPoses(localPoses);
          if (averaged) {
            const existingTrim =
              calibrationsLiveRef.current.get(LOCAL_DISPLAY_CAMERA_ID)?.trim ??
              ZERO_CALIBRATION_TRIM;
            const localCal = createArucoCameraCalibration({
              cameraId: LOCAL_DISPLAY_CAMERA_ID,
              extrinsicElements: averaged.extrinsicElements,
              intrinsics: averaged.intrinsics,
              reprojectionErrorPx: averaged.reprojectionErrorPx,
              markerSizeMeters,
              sampleCount: localPoses.length,
              existingTrim,
            });
            onSaveArucoCalibration(localCal);
            localSolved = true;
            localErrPx = averaged.reprojectionErrorPx;
          }
        }

        window.setTimeout(() => {
          onLocalMarkerCorners?.(null);
        }, 900);

        let remoteSolvedFinal = 0;
        calibrationsLiveRef.current.forEach((cal) => {
          if (
            cal.cameraId !== LOCAL_DISPLAY_CAMERA_ID &&
            cal.method === 'ARUCO' &&
            cal.calibratedAt >= scanStartedAtUnix - 150
          ) {
            remoteSolvedFinal += 1;
          }
        });

        const totalSolved = (localSolved ? 1 : 0) + remoteSolvedFinal;
        if (totalSolved > 0) {
          const parts: string[] = [];
          if (localSolved) {
            parts.push(
              `Local ±${localErrPx.toFixed(1)}px (${localPoses.length} frames)`
            );
          }
          if (remoteSolvedFinal > 0) {
            parts.push(`${remoteSolvedFinal} remote Detector(s)`);
          }
          setStatusMessage(
            `ArUco calibrated (${parts.join(' + ')}) to Table Origin (0,0,0).`
          );
        } else if (onlineRemoteCount > 0 && !hasLocalVideo) {
          setStatusMessage(
            'Awaiting remote Detector marker pose(s)... If harsh glare blocks detection, use Manual 4-Corner on the Detector.'
          );
        } else {
          setStatusMessage(
            'Marker ID 0 not detected. Ensure flat lighting with white border visible, or click "MANUAL 4-CORNER".'
          );
        }
      }
    }, 90);
  };

  const handleOpenManualLocalModal = () => {
    if (!localVideoRef?.current || !localCameraRunning) return;
    const snap = captureVideoSnapshotDataUrl(localVideoRef.current);
    if (!snap) {
      setStatusMessage('Local video frame not ready yet.');
      return;
    }
    setManualSnapshot(snap);
    setManualCorners([]);
    setManualError(null);
  };

  const handleManualImageClick = (
    e: React.MouseEvent<HTMLDivElement, MouseEvent>
  ) => {
    if (manualCorners.length >= 4) return;
    const rect = e.currentTarget.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const u = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
    const v = Math.min(1, Math.max(0, (e.clientY - rect.top) / rect.height));
    setManualCorners((prev) => [...prev, { u, v }]);
    setManualError(null);
  };

  const handleApplyManualFourCorners = () => {
    if (!manualSnapshot || manualCorners.length !== 4) return;
    const quad: OrderedQuadCorners = [
      manualCorners[0],
      manualCorners[1],
      manualCorners[2],
      manualCorners[3],
    ];
    const solved = solveManualFourCornerPose(
      quad,
      manualSnapshot.videoWidth,
      manualSnapshot.videoHeight,
      localFovDeg,
      markerSizeMeters
    );
    if (!solved) {
      setManualError(
        'Invalid corner geometry. Click outer black marker square corners clockwise: TL → TR → BR → BL.'
      );
      return;
    }

    const existingTrim =
      calibrationsLiveRef.current.get(LOCAL_DISPLAY_CAMERA_ID)?.trim ??
      ZERO_CALIBRATION_TRIM;
    const localCal = createArucoCameraCalibration({
      cameraId: LOCAL_DISPLAY_CAMERA_ID,
      extrinsicElements: solved.extrinsicElements,
      intrinsics: solved.intrinsics,
      reprojectionErrorPx: solved.reprojectionErrorPx,
      markerSizeMeters,
      sampleCount: 1,
      existingTrim,
    });
    onSaveArucoCalibration(localCal);
    onLocalMarkerCorners?.(quad);
    window.setTimeout(() => onLocalMarkerCorners?.(null), 1500);
    setManualSnapshot(null);
    setManualCorners([]);
    setStatusMessage(
      `Manual 4-Corner ArUco calibrated (Local ±${solved.reprojectionErrorPx.toFixed(1)}px).`
    );
  };

  const handlePrintMarker = () => {
    const svg = getArucoMarkerSvg(0);
    const sizeCm = Math.max(4, Math.min(30, markerSizeCm));
    // Outer SVG viewBox has 8 units wide where the 6x6 black border spans 6/8 of width
    const totalSvgCm = ((sizeCm * 8) / 6).toFixed(2);
    const win = window.open('', '_blank', 'width=680,height=760');
    if (!win) return;
    win.document.write(`<!doctype html>
<html>
<head>
  <title>ArUco Marker DICT_4X4_50 ID 0 (${sizeCm} cm)</title>
  <style>
    @page { margin: 12mm; }
    body {
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      display: flex;
      flex-direction: column;
      align-items: center;
      justify-content: center;
      margin: 0;
      padding: 20px;
      background: #ffffff;
      color: #18181b;
    }
    .marker-box {
      width: ${totalSvgCm}cm;
      max-width: 92vw;
    }
    .marker-box svg {
      width: 100%;
      height: auto;
      display: block;
    }
    .meta {
      margin-top: 12px;
      font-size: 12px;
      text-align: center;
      color: #3f3f46;
    }
    @media print {
      .no-print { display: none; }
    }
  </style>
</head>
<body>
  <div class="marker-box">${svg}</div>
  <div class="meta">
    <strong>DICT_4X4_50 · ID 0</strong> · Black square side = <strong>${sizeCm} cm</strong> (print at 100% scale, lay flat on table)
  </div>
  <script>window.onload = () => { setTimeout(() => window.print(), 180); };</script>
</body>
</html>`);
    win.document.close();
  };

  const startPalmCalibrationCapture = () => {
    if (capturing) return;

    const liveMap = streamEntriesRef.current;
    const resolvedRefId =
      referenceCameraId && liveMap.has(referenceCameraId)
        ? referenceCameraId
        : streams.find((s) => s.status === 'ONLINE')?.cameraId ?? null;

    if (!resolvedRefId) {
      setStatusMessage(
        'No online cameras available. Start Local Cam or a Detector stream first.'
      );
      return;
    }

    onChangeReferenceCamera(resolvedRefId);
    setCapturing(true);
    setStatusMessage(
      'Hold one open palm steady where all cameras can see it (score ≥ 0.7)...'
    );
    setProgress({
      remainingSec: CALIBRATION_DURATION_MS / 1000,
      collectedSamples: 0,
      targetSamples: CALIBRATION_TARGET_SAMPLES,
    });

    const startMs = performance.now();
    const refMapper = new HandWorkspaceMapper();
    const targetMappers = new Map<string, HandWorkspaceMapper>();
    const samplesByCam = new Map<string, CalibrationSamplePair[]>();
    const lastPacketTsByCam = new Map<string, number>();

    const mRef = new THREE.Matrix4();
    const mCam = new THREE.Matrix4();

    // Initialize sample buckets for every non-reference online camera
    liveMap.forEach((entry, camId) => {
      if (camId !== resolvedRefId && entry.status === 'ONLINE') {
        samplesByCam.set(camId, []);
        targetMappers.set(camId, new HandWorkspaceMapper());
      }
    });

    captureTimerRef.current = window.setInterval(() => {
      const nowMs = performance.now();
      const elapsedMs = nowMs - startMs;
      const remainingSec = Math.max(
        0,
        (CALIBRATION_DURATION_MS - elapsedMs) / 1000
      );

      const refEntry = liveMap.get(resolvedRefId);
      const refFresh =
        refEntry &&
        refEntry.status === 'ONLINE' &&
        refEntry.lastPacket &&
        nowMs - refEntry.lastReceivedAt <= 180;

      if (refFresh && refEntry?.lastPacket) {
        const refAnchors: [
          THREE.Vector3,
          THREE.Vector3,
          THREE.Vector3,
          THREE.Vector3,
        ] = [
          new THREE.Vector3(),
          new THREE.Vector3(),
          new THREE.Vector3(),
          new THREE.Vector3(),
        ];

        const refValid = extractOpenPalmFrameFromPacket(
          refEntry.lastPacket,
          refMapper,
          videoAspect,
          mRef,
          refAnchors
        );

        if (refValid) {
          liveMap.forEach((targetEntry, camId) => {
            if (camId === resolvedRefId || targetEntry.status !== 'ONLINE') {
              return;
            }
            if (
              !targetEntry.lastPacket ||
              nowMs - targetEntry.lastReceivedAt > 180
            ) {
              return;
            }

            const pktTs = targetEntry.lastPacket.timestamp;
            if (lastPacketTsByCam.get(camId) === pktTs) {
              return;
            }

            let bucket = samplesByCam.get(camId);
            if (!bucket) {
              bucket = [];
              samplesByCam.set(camId, bucket);
            }
            if (bucket.length >= CALIBRATION_TARGET_SAMPLES) {
              return;
            }

            let mapper = targetMappers.get(camId);
            if (!mapper) {
              mapper = new HandWorkspaceMapper();
              targetMappers.set(camId, mapper);
            }

            const camAnchors: [
              THREE.Vector3,
              THREE.Vector3,
              THREE.Vector3,
              THREE.Vector3,
            ] = [
              new THREE.Vector3(),
              new THREE.Vector3(),
              new THREE.Vector3(),
              new THREE.Vector3(),
            ];

            const camValid = extractOpenPalmFrameFromPacket(
              targetEntry.lastPacket,
              mapper,
              videoAspect,
              mCam,
              camAnchors
            );

            if (camValid) {
              lastPacketTsByCam.set(camId, pktTs);
              const sampleTransform = computeSampleRigidTransform(
                mRef,
                mCam,
                new THREE.Matrix4()
              );
              bucket.push({
                transform: sampleTransform,
                refAnchors: [
                  refAnchors[0].clone(),
                  refAnchors[1].clone(),
                  refAnchors[2].clone(),
                  refAnchors[3].clone(),
                ],
                camAnchors,
              });
            }
          });
        }
      }

      let maxSamples = 0;
      let allTargetsFull = samplesByCam.size > 0;
      samplesByCam.forEach((list) => {
        if (list.length > maxSamples) maxSamples = list.length;
        if (list.length < CALIBRATION_TARGET_SAMPLES) allTargetsFull = false;
      });

      setProgress({
        remainingSec: Number(remainingSec.toFixed(1)),
        collectedSamples:
          samplesByCam.size === 0
            ? Math.min(
                CALIBRATION_TARGET_SAMPLES,
                Math.round(
                  (elapsedMs / CALIBRATION_DURATION_MS) *
                    CALIBRATION_TARGET_SAMPLES
                )
              )
            : maxSamples,
        targetSamples: CALIBRATION_TARGET_SAMPLES,
      });

      if (elapsedMs >= CALIBRATION_DURATION_MS || allTargetsFull) {
        if (captureTimerRef.current !== null) {
          window.clearInterval(captureTimerRef.current);
          captureTimerRef.current = null;
        }
        setCapturing(false);

        const solvedList: CameraCalibration[] = [
          createReferenceCalibration(resolvedRefId),
        ];
        let calibratedTargets = 0;
        let insufficientTargets = 0;

        samplesByCam.forEach((sampleList, camId) => {
          const prevTrim =
            calibrations.get(camId)?.trim ?? ZERO_CALIBRATION_TRIM;
          const solved = solveAverageCalibration(
            camId,
            resolvedRefId,
            sampleList,
            prevTrim
          );
          if (solved) {
            solvedList.push(solved);
            calibratedTargets += 1;
          } else {
            insufficientTargets += 1;
          }
        });

        onSaveCalibrations(resolvedRefId, solvedList);

        if (samplesByCam.size === 0) {
          setStatusMessage(
            'Reference camera locked (World Origin). Connect a 2nd camera to align multi-angle views.'
          );
        } else if (calibratedTargets > 0 && insufficientTargets === 0) {
          setStatusMessage(
            `Open-Palm calibrated ${calibratedTargets} secondary camera(s). Switched to FUSED mode.`
          );
        } else if (calibratedTargets > 0) {
          setStatusMessage(
            `Calibrated ${calibratedTargets} camera(s); ${insufficientTargets} had <${CALIBRATION_MIN_VALID_SAMPLES} overlapping open-palm samples.`
          );
        } else {
          setStatusMessage(
            `Calibration incomplete (<${CALIBRATION_MIN_VALID_SAMPLES} shared samples). Ensure both cameras see one open hand.`
          );
        }
      }
    }, 85);
  };

  const contributingSet = new Set(contributingCameras);
  const hasCalibrated = calibrations.size > 0;
  const arucoCalibratedCount = Array.from(calibrations.values()).filter(
    (c) => c.method === 'ARUCO'
  ).length;

  return (
    <section
      className={
        embedded
          ? 'w-full font-mono'
          : 'rounded border border-zinc-800 bg-zinc-900/50 font-mono'
      }
    >
      {/* Collapsible Header */}
      <div className="flex items-center justify-between border-b border-zinc-800 px-3.5 py-2.5">
        <button
          type="button"
          onClick={() => setExpanded((prev) => !prev)}
          aria-expanded={expanded}
          className="flex items-center gap-2 text-[11px] font-semibold uppercase tracking-wider text-zinc-300 hover:text-zinc-100"
        >
          <span className="text-zinc-500">{expanded ? '▼' : '▶'}</span>
          <span>{t('calibration.title')}</span>
        </button>

        <button
          type="button"
          onClick={onToggleDebugOverlay}
          aria-pressed={debugOverlay}
          className={`rounded border px-2 py-0.5 text-[10px] transition-colors ${
            debugOverlay
              ? 'border-fuchsia-500/50 bg-fuchsia-500/15 text-fuchsia-300'
              : 'border-zinc-700 bg-zinc-950 text-zinc-400 hover:text-zinc-200'
          }`}
        >
          DEBUG OVERLAY: {debugOverlay ? 'ON' : 'OFF'}
        </button>
      </div>

      {expanded && (
        <div className="space-y-3 p-3.5 text-xs">
          {/* Input Mode Switch: FUSED / AUTO / MANUAL */}
          <div>
            <div className="mb-1 text-[10px] text-zinc-500">
              3D INPUT ROUTING MODE
            </div>
            <div className="grid grid-cols-3 gap-1 rounded border border-zinc-800 bg-zinc-950 p-1 text-[10px]">
              <button
                type="button"
                onClick={() => onSelectSource({ mode: 'FUSED' })}
                className={`rounded py-1 font-semibold transition-colors ${
                  sourceSelection.mode === 'FUSED'
                    ? 'bg-emerald-500/20 text-emerald-300'
                    : 'text-zinc-400 hover:text-zinc-200'
                }`}
              >
                FUSED
              </button>
              <button
                type="button"
                onClick={() => onSelectSource({ mode: 'AUTO' })}
                className={`rounded py-1 font-semibold transition-colors ${
                  sourceSelection.mode === 'AUTO'
                    ? 'bg-cyan-500/20 text-cyan-300'
                    : 'text-zinc-400 hover:text-zinc-200'
                }`}
              >
                AUTO (1-CAM)
              </button>
              <button
                type="button"
                disabled={streams.length === 0}
                onClick={() => {
                  const firstCam = streams[0]?.cameraId;
                  if (firstCam) {
                    onSelectSource({ mode: 'MANUAL', cameraId: firstCam });
                  }
                }}
                className={`rounded py-1 font-semibold transition-colors disabled:opacity-40 ${
                  sourceSelection.mode === 'MANUAL'
                    ? 'bg-amber-500/20 text-amber-300'
                    : 'text-zinc-400 hover:text-zinc-200'
                }`}
              >
                MANUAL
              </button>
            </div>
          </div>

          {/* Phase 8 A/B Toggles: 2D-to-3D Triangulation & Finger IK Guard */}
          <div className="space-y-1.5 rounded border border-zinc-800 bg-zinc-950 p-2 text-[10px]">
            <div className="grid grid-cols-2 gap-1.5">
              <button
                type="button"
                onClick={onToggleTriangulation}
                aria-pressed={triangulationEnabled}
                className={`rounded border px-2 py-1 font-semibold transition-colors ${
                  triangulationEnabled
                    ? 'border-cyan-500/50 bg-cyan-500/15 text-cyan-300'
                    : 'border-zinc-800 bg-zinc-900 text-zinc-400 hover:text-zinc-200'
                }`}
              >
                2D→3D TRIANGULATION: {triangulationEnabled ? 'ON' : 'OFF'}
              </button>
              <button
                type="button"
                onClick={onToggleIK}
                aria-pressed={ikEnabled}
                className={`rounded border px-2 py-1 font-semibold transition-colors ${
                  ikEnabled
                    ? 'border-emerald-500/50 bg-emerald-500/15 text-emerald-300'
                    : 'border-zinc-800 bg-zinc-900 text-zinc-400 hover:text-zinc-200'
                }`}
              >
                FINGER IK GUARD: {ikEnabled ? 'ON' : 'OFF'}
              </button>
            </div>
            <div className="flex items-center justify-between pt-0.5 text-[10px]">
              <span className="text-zinc-500">MEAN TRIANGULATION ERROR</span>
              <span
                className={
                  meanTriangulationErrorMeters !== null
                    ? 'font-semibold text-cyan-300'
                    : 'text-zinc-500'
                }
              >
                {meanTriangulationErrorMeters !== null
                  ? `±${(meanTriangulationErrorMeters * 100).toFixed(1)} cm`
                  : arucoCalibratedCount >= 2
                    ? 'AWAITING ≥2 CAM RAYS'
                    : '— (CALIBRATE ≥2 CAMS)'}
              </span>
            </div>
            {onToggleUndistort && (
              <button
                type="button"
                onClick={onToggleUndistort}
                aria-pressed={undistortEnabled}
                className={`mt-1 w-full rounded border px-2 py-1 text-[10px] font-semibold transition-colors ${
                  undistortEnabled
                    ? 'border-sky-500/50 bg-sky-500/15 text-sky-300'
                    : 'border-zinc-800 bg-zinc-900 text-zinc-400 hover:text-zinc-200'
                }`}
              >
                LENS UNDISTORTION: {undistortEnabled ? 'ON' : 'OFF'}
              </button>
            )}
          </div>

          {/* Calibration Solver Switch: ChArUco+BA / ArUco Table / Open Palm */}
          <div>
            <div className="mb-1 text-[10px] text-zinc-500">
              CALIBRATION METHOD
            </div>
            <div className="grid grid-cols-3 gap-1 rounded border border-zinc-800 bg-zinc-950 p-1 text-[9px]">
              <button
                type="button"
                disabled={capturing}
                onClick={() => setCalibrationMethod('CHARUCO_BA')}
                className={`rounded py-1 font-semibold transition-colors ${
                  calibrationMethod === 'CHARUCO_BA'
                    ? 'bg-sky-500/25 text-sky-300'
                    : 'text-zinc-400 hover:text-zinc-200'
                }`}
              >
                CHARUCO + BA
              </button>
              <button
                type="button"
                disabled={capturing}
                onClick={() => setCalibrationMethod('ARUCO')}
                className={`rounded py-1 font-semibold transition-colors ${
                  calibrationMethod === 'ARUCO'
                    ? 'bg-emerald-500/20 text-emerald-300'
                    : 'text-zinc-400 hover:text-zinc-200'
                }`}
              >
                ARUCO ID 0
              </button>
              <button
                type="button"
                disabled={capturing}
                onClick={() => setCalibrationMethod('PALM')}
                className={`rounded py-1 font-semibold transition-colors ${
                  calibrationMethod === 'PALM'
                    ? 'bg-amber-500/20 text-amber-300'
                    : 'text-zinc-400 hover:text-zinc-200'
                }`}
              >
                OPEN PALM
              </button>
            </div>
          </div>

          {calibrationMethod === 'CHARUCO_BA' ? (
            <div className="space-y-2.5 rounded border border-zinc-800/90 bg-zinc-950/70 p-2.5">
              <div className="grid grid-cols-2 gap-2">
                <div>
                  <label
                    htmlFor="charuco-sq-mm"
                    className="mb-1 block text-[10px] text-zinc-500"
                  >
                    SQUARE SIZE (MM)
                  </label>
                  <input
                    id="charuco-sq-mm"
                    type="number"
                    min={15}
                    max={120}
                    step={1}
                    disabled={capturing}
                    value={charucoSquareMm}
                    onChange={(e) =>
                      setCharucoSquareMm(
                        Math.max(15, Math.min(120, Number(e.target.value) || 35))
                      )
                    }
                    className="h-8 w-full rounded border border-zinc-700 bg-zinc-950 px-2 text-[11px] text-zinc-100 focus:border-sky-500 focus:outline-none"
                  />
                </div>
                <div className="flex items-end">
                  <button
                    type="button"
                    onClick={() => setCharucoModalOpen(true)}
                    className="h-8 w-full rounded border border-zinc-700 bg-zinc-900 px-2 text-[10px] font-semibold text-zinc-200 hover:border-zinc-500 hover:bg-zinc-800"
                  >
                    PRINT 5×7 BOARD
                  </button>
                </div>
              </div>

              <div className="flex items-center gap-2">
                <button
                  type="button"
                  disabled={capturing || (streams.length === 0 && !localCameraRunning)}
                  onClick={startCharucoBundleAdjustment}
                  className="flex-1 rounded border border-sky-500/50 bg-sky-500/15 px-3 py-1.5 text-[10px] font-semibold text-sky-300 transition-colors hover:bg-sky-500/25 disabled:opacity-50"
                >
                  {capturing
                    ? `BA SCAN (${progress.remainingSec.toFixed(1)}s)...`
                    : 'RUN MULTI-CAM BUNDLE ADJ (4s)'}
                </button>
                {hasCalibrated && !capturing && (
                  <button
                    type="button"
                    onClick={() => {
                      onClearAllCalibrations();
                      setBaSummary(null);
                      setStatusMessage('Cleared saved group calibrations.');
                    }}
                    className="rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-[10px] text-zinc-400 hover:border-rose-500/40 hover:text-rose-300"
                  >
                    CLEAR
                  </button>
                )}
              </div>

              {baSummary && (
                <div className="flex items-center justify-between rounded border border-sky-500/30 bg-sky-950/25 px-2.5 py-1.5 text-[10px]">
                  <span className="text-sky-200">BA GLOBAL RMS</span>
                  <span className="font-semibold text-emerald-300">
                    {baSummary.beforeRmsPx.toFixed(2)}px → {baSummary.afterRmsPx.toFixed(2)}px
                  </span>
                </div>
              )}
            </div>
          ) : calibrationMethod === 'ARUCO' ? (
            <div className="space-y-2.5 rounded border border-zinc-800/90 bg-zinc-950/70 p-2.5">
              <div className="grid grid-cols-2 gap-2">
                <div>
                  <label
                    htmlFor="aruco-size-cm"
                    className="mb-1 block text-[10px] text-zinc-500"
                  >
                    MARKER SIZE (CM)
                  </label>
                  <input
                    id="aruco-size-cm"
                    type="number"
                    min={2}
                    max={100}
                    step={0.5}
                    disabled={capturing}
                    value={markerSizeCm}
                    onChange={(e) =>
                      setMarkerSizeCm(
                        Math.max(2, Math.min(100, Number(e.target.value) || 10))
                      )
                    }
                    className="h-8 w-full rounded border border-zinc-700 bg-zinc-950 px-2 text-[11px] text-zinc-100 focus:border-emerald-500 focus:outline-none"
                  />
                </div>

                <div>
                  <label
                    htmlFor="local-fov-slider"
                    className="mb-1 flex justify-between text-[10px] text-zinc-500"
                  >
                    <span>LOCAL CAM HFOV</span>
                    <span className="text-zinc-300">{localFovDeg}°</span>
                  </label>
                  <input
                    id="local-fov-slider"
                    type="range"
                    min={40}
                    max={100}
                    step={1}
                    disabled={capturing}
                    value={localFovDeg}
                    onChange={(e) => setLocalFovDeg(Number(e.target.value))}
                    className="mt-2 h-1.5 w-full accent-emerald-400"
                  />
                </div>
              </div>

              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  onClick={() => setMarkerModalOpen(true)}
                  className="flex-1 rounded border border-zinc-700 bg-zinc-900 px-2.5 py-1.5 text-[10px] font-semibold text-zinc-200 hover:border-zinc-500 hover:bg-zinc-800"
                >
                  SHOW / PRINT MARKER (ID 0)
                </button>

                {localCameraRunning && (
                  <button
                    type="button"
                    disabled={capturing}
                    onClick={handleOpenManualLocalModal}
                    title="Click 4 marker corners manually if glare prevents auto-detection"
                    className="rounded border border-cyan-500/40 bg-cyan-500/10 px-2 py-1.5 text-[10px] font-semibold text-cyan-300 hover:bg-cyan-500/20 disabled:opacity-50"
                  >
                    MANUAL 4-PT
                  </button>
                )}
              </div>

              <div className="flex items-center gap-2">
                <button
                  type="button"
                  disabled={capturing || (streams.length === 0 && !localCameraRunning)}
                  onClick={startArucoScanAll}
                  className="flex-1 rounded border border-emerald-500/50 bg-emerald-500/15 px-3 py-1.5 text-[11px] font-semibold text-emerald-300 transition-colors hover:bg-emerald-500/25 disabled:opacity-50"
                >
                  {capturing
                    ? `SCANNING MARKER (${progress.remainingSec.toFixed(1)}s)...`
                    : 'SCAN MARKER ON ALL CAMERAS (2s)'}
                </button>

                {hasCalibrated && !capturing && (
                  <button
                    type="button"
                    onClick={() => {
                      onClearAllCalibrations();
                      setStatusMessage('Cleared saved group calibrations.');
                    }}
                    className="rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-[10px] text-zinc-400 hover:border-rose-500/40 hover:text-rose-300"
                  >
                    CLEAR
                  </button>
                )}
              </div>
            </div>
          ) : (
            <div className="space-y-2.5">
              {/* Phase 5 Fallback: Reference Camera Selector & Open-Palm Capture */}
              <div>
                <label
                  htmlFor="ref-camera-select"
                  className="mb-1 block text-[10px] text-zinc-500"
                >
                  REFERENCE CAMERA (WORLD ORIGIN)
                </label>
                <select
                  id="ref-camera-select"
                  value={referenceCameraId ?? ''}
                  disabled={capturing || streams.length === 0}
                  onChange={(e) => onChangeReferenceCamera(e.target.value)}
                  className="h-8 w-full rounded border border-zinc-700 bg-zinc-950 px-2 text-[11px] text-zinc-200 focus:border-emerald-500 focus:outline-none disabled:opacity-50"
                >
                  {streams.length === 0 ? (
                    <option value="">No cameras connected</option>
                  ) : (
                    streams.map((s) => (
                      <option key={s.cameraId} value={s.cameraId}>
                        {s.label} ({s.isLocal ? 'LOCAL' : 'REMOTE'})
                      </option>
                    ))
                  )}
                </select>
              </div>

              <div className="flex items-center gap-2">
                <button
                  type="button"
                  disabled={capturing || streams.length === 0}
                  onClick={startPalmCalibrationCapture}
                  className="flex-1 rounded border border-amber-500/50 bg-amber-500/15 px-3 py-1.5 text-[11px] font-semibold text-amber-300 transition-colors hover:bg-amber-500/25 disabled:opacity-50"
                >
                  {capturing
                    ? `CALIBRATING PALM (${progress.remainingSec.toFixed(1)}s)...`
                    : hasCalibrated
                      ? 'RECALIBRATE PALM (3s)'
                      : 'CALIBRATE ALL CAMERAS (3s)'}
                </button>

                {hasCalibrated && !capturing && (
                  <button
                    type="button"
                    onClick={() => {
                      onClearAllCalibrations();
                      setStatusMessage('Cleared saved group calibrations.');
                    }}
                    className="rounded border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-[10px] text-zinc-400 hover:border-rose-500/40 hover:text-rose-300"
                  >
                    CLEAR
                  </button>
                )}
              </div>
            </div>
          )}

          {/* Progress Bar & Prompt During Capture */}
          {capturing && (
            <div className="space-y-1.5 rounded border border-amber-500/40 bg-amber-950/20 p-2.5 text-[10px]">
              <div className="flex justify-between text-amber-200">
                <span>
                  {calibrationMethod === 'ARUCO'
                    ? 'Keep ArUco ID 0 flat on table in view'
                    : 'Hold one open palm steady in shared view'}
                </span>
                <span>
                  Samples: {progress.collectedSamples}/{progress.targetSamples}
                </span>
              </div>
              <div className="h-1.5 w-full overflow-hidden rounded bg-zinc-800">
                <div
                  className="h-full bg-emerald-400 transition-all duration-100"
                  style={{
                    width: `${Math.min(
                      100,
                      (progress.collectedSamples / progress.targetSamples) * 100
                    )}%`,
                  }}
                />
              </div>
            </div>
          )}

          {statusMessage && !capturing && (
            <div className="rounded border border-zinc-800 bg-zinc-950 px-2.5 py-2 text-[10px] text-zinc-300">
              {statusMessage}
            </div>
          )}

          {/* Per-Camera Calibration Badges, Fusion Contribution Dots & Manual Trim */}
          {streams.length > 0 && (
            <div className="space-y-1.5 border-t border-zinc-800 pt-2.5">
              {streams.map((stream) => {
                const cal = calibrations.get(stream.cameraId);
                const isBa = Boolean(cal && cal.method === 'CHARUCO_BA');
                const isAruco = Boolean(cal && cal.method === 'ARUCO');
                const isRef =
                  !isBa && !isAruco && stream.cameraId === referenceCameraId;
                const isPalmAligned =
                  !isBa &&
                  !isAruco &&
                  !isRef &&
                  Boolean(
                    cal &&
                      (!referenceCameraId ||
                        cal.referenceCameraId === referenceCameraId)
                  );
                const canTrimOrReset = Boolean(
                  cal && (isBa || isAruco || isPalmAligned)
                );
                const isContributing =
                  sourceSelection.mode === 'FUSED' &&
                  contributingSet.has(stream.cameraId);
                const isTuning = tuningCameraId === stream.cameraId;
                const trim = cal?.trim ?? ZERO_CALIBRATION_TRIM;

                return (
                  <div
                    key={stream.cameraId}
                    className="rounded border border-zinc-800/90 bg-zinc-950 p-2 text-[10px]"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <div className="flex min-w-0 items-center gap-1.5">
                        <span
                          title={
                            isContributing
                              ? 'Actively contributing to fused 3D hand'
                              : 'Idle in fusion'
                          }
                          className={`inline-block h-2 w-2 shrink-0 rounded-full ${
                            isContributing
                              ? 'bg-emerald-400 shadow-[0_0_6px_#34d399]'
                              : 'bg-zinc-700'
                          }`}
                        />
                        <span className="truncate font-semibold text-zinc-200">
                          {stream.label}
                        </span>
                      </div>

                      <div className="flex shrink-0 items-center gap-1">
                        {isBa && cal ? (
                          <span className="rounded border border-sky-500/40 bg-sky-500/15 px-1.5 py-0.5 text-[9px] font-semibold text-sky-300">
                            {cal.distortion ? 'LENS OK' : 'DEFAULT FOV'} · BA ±{(cal.reprojectionErrorPx ?? 0).toFixed(1)}px
                          </span>
                        ) : isAruco && cal ? (
                          <span className="rounded border border-cyan-500/40 bg-cyan-500/15 px-1.5 py-0.5 text-[9px] font-semibold text-cyan-300">
                            ARUCO ±{(cal.reprojectionErrorPx ?? 0).toFixed(1)}px
                          </span>
                        ) : isRef && cal ? (
                          <span className="rounded border border-amber-500/40 bg-amber-500/15 px-1.5 py-0.5 text-[9px] font-semibold text-amber-300">
                            PALM REF
                          </span>
                        ) : isPalmAligned && cal ? (
                          <span className="rounded border border-emerald-500/40 bg-emerald-500/15 px-1.5 py-0.5 text-[9px] font-semibold text-emerald-300">
                            PALM ±{(cal.residualErrorMeters * 100).toFixed(1)}cm
                          </span>
                        ) : (
                          <span className="rounded border border-zinc-700 bg-zinc-900 px-1.5 py-0.5 text-[9px] text-zinc-400">
                            UNCALIBRATED
                          </span>
                        )}

                        {canTrimOrReset && cal && (
                          <>
                            <button
                              type="button"
                              onClick={() =>
                                setTuningCameraId(
                                  isTuning ? null : stream.cameraId
                                )
                              }
                              className="rounded border border-zinc-700 bg-zinc-900 px-1.5 py-0.5 text-[9px] text-zinc-300 hover:border-zinc-500"
                            >
                              TRIM
                            </button>
                            <button
                              type="button"
                              onClick={() =>
                                onResetCameraCalibration(stream.cameraId)
                              }
                              className="rounded border border-zinc-700 bg-zinc-900 px-1.5 py-0.5 text-[9px] text-zinc-400 hover:border-rose-500/40 hover:text-rose-300"
                            >
                              RESET
                            </button>
                          </>
                        )}
                      </div>
                    </div>

                    {/* Optional Lightweight Manual Fine-Tune Trim Sliders */}
                    {isTuning && canTrimOrReset && cal && (
                      <div className="mt-2 space-y-1.5 border-t border-zinc-800 pt-2">
                        {(
                          [
                            ['offsetX', 'ΔX (m)', -0.4, 0.4, 0.01],
                            ['offsetY', 'ΔY (m)', -0.4, 0.4, 0.01],
                            ['offsetZ', 'ΔZ (m)', -0.4, 0.4, 0.01],
                            ['yawDeg', 'Yaw (°)', -45, 45, 1],
                          ] as const
                        ).map(([field, label, min, max, step]) => (
                          <div
                            key={field}
                            className="grid grid-cols-[54px_1fr_44px] items-center gap-2"
                          >
                            <span className="text-zinc-400">{label}</span>
                            <input
                              type="range"
                              min={min}
                              max={max}
                              step={step}
                              value={trim[field]}
                              onChange={(e) =>
                                onUpdateCameraTrim(stream.cameraId, {
                                  ...trim,
                                  [field]: Number(e.target.value),
                                })
                              }
                              className="h-1 accent-emerald-400"
                            />
                            <span className="text-right text-zinc-300">
                              {field === 'yawDeg'
                                ? `${trim[field].toFixed(0)}°`
                                : trim[field].toFixed(2)}
                            </span>
                          </div>
                        ))}
                        <div className="flex justify-end">
                          <button
                            type="button"
                            onClick={() =>
                              onUpdateCameraTrim(stream.cameraId, {
                                ...ZERO_CALIBRATION_TRIM,
                              })
                            }
                            className="text-[9px] text-zinc-400 hover:text-zinc-200"
                          >
                            ZERO TRIM
                          </button>
                        </div>
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}

          {/* Phase 13: Collapsible Sync & Filter Controls */}
          {phase13Settings && onUpdatePhase13Settings && (
            <div className="border-t border-zinc-800 pt-2.5">
              <button
                type="button"
                onClick={() => setSyncPanelOpen((p) => !p)}
                className="flex w-full items-center justify-between text-[10px] font-semibold uppercase tracking-wider text-zinc-300 hover:text-zinc-100"
              >
                <span>
                  {syncPanelOpen ? '▼' : '▶'} Sync &amp; Filter (Phase 13)
                </span>
                <span className="rounded border border-cyan-500/40 bg-cyan-500/10 px-1.5 py-0.5 text-[9px] text-cyan-300">
                  {phase13Settings.filterMode === 'KALMAN_3D'
                    ? 'KALMAN 3D'
                    : '1€ EURO'}
                </span>
              </button>

              {syncPanelOpen && (
                <div className="mt-2 space-y-2 rounded border border-zinc-800/90 bg-zinc-950 p-2.5 text-[10px]">
                  <div className="grid grid-cols-3 gap-1.5">
                    <button
                      type="button"
                      onClick={() =>
                        onUpdatePhase13Settings({
                          ...phase13Settings,
                          temporalSyncEnabled:
                            !phase13Settings.temporalSyncEnabled,
                        })
                      }
                      className={`rounded border px-1.5 py-1 text-[9px] font-semibold ${
                        phase13Settings.temporalSyncEnabled
                          ? 'border-emerald-500/50 bg-emerald-500/15 text-emerald-300'
                          : 'border-zinc-700 bg-zinc-900 text-zinc-400'
                      }`}
                    >
                      SYNC: {phase13Settings.temporalSyncEnabled ? 'ON' : 'OFF'}
                    </button>

                    <button
                      type="button"
                      onClick={() =>
                        onUpdatePhase13Settings({
                          ...phase13Settings,
                          epipolarFilterEnabled:
                            !phase13Settings.epipolarFilterEnabled,
                        })
                      }
                      className={`rounded border px-1.5 py-1 text-[9px] font-semibold ${
                        phase13Settings.epipolarFilterEnabled
                          ? 'border-sky-500/50 bg-sky-500/15 text-sky-300'
                          : 'border-zinc-700 bg-zinc-900 text-zinc-400'
                      }`}
                    >
                      EPI:{' '}
                      {phase13Settings.epipolarFilterEnabled ? 'ON' : 'OFF'}
                    </button>

                    <button
                      type="button"
                      onClick={() =>
                        onUpdatePhase13Settings({
                          ...phase13Settings,
                          filterMode:
                            phase13Settings.filterMode === 'KALMAN_3D'
                              ? 'ONE_EURO'
                              : 'KALMAN_3D',
                        })
                      }
                      className="rounded border border-cyan-500/50 bg-cyan-500/15 px-1.5 py-1 text-[9px] font-semibold text-cyan-300"
                    >
                      {phase13Settings.filterMode === 'KALMAN_3D'
                        ? 'KALMAN_3D'
                        : 'ONE_EURO'}
                    </button>
                  </div>

                  {/* Sync Buffer Mode / Slider */}
                  <div className="space-y-1">
                    <div className="flex items-center justify-between text-[9px] text-zinc-400">
                      <span>
                        SYNC BUFFER:{' '}
                        <strong className="text-zinc-200">
                          {phase13Settings.syncDelayMode === 'AUTO'
                            ? 'AUTO'
                            : `${phase13Settings.syncDelayManualMs}ms`}
                        </strong>
                      </span>
                      <button
                        type="button"
                        onClick={() =>
                          onUpdatePhase13Settings({
                            ...phase13Settings,
                            syncDelayMode:
                              phase13Settings.syncDelayMode === 'AUTO'
                                ? 'MANUAL'
                                : 'AUTO',
                          })
                        }
                        className="rounded border border-zinc-700 px-1.5 py-0.5 text-[9px] text-zinc-300 hover:bg-zinc-800"
                      >
                        {phase13Settings.syncDelayMode === 'AUTO'
                          ? 'MANUAL'
                          : 'AUTO'}
                      </button>
                    </div>
                    {phase13Settings.syncDelayMode === 'MANUAL' && (
                      <input
                        type="range"
                        min={15}
                        max={80}
                        step={1}
                        value={phase13Settings.syncDelayManualMs}
                        onChange={(e) =>
                          onUpdatePhase13Settings({
                            ...phase13Settings,
                            syncDelayManualMs: Number(e.target.value),
                          })
                        }
                        className="w-full accent-cyan-400"
                      />
                    )}
                  </div>

                  {/* Epipolar Threshold Slider */}
                  <div className="space-y-1">
                    <div className="flex justify-between text-[9px] text-zinc-400">
                      <span>EPIPOLAR THRESHOLD</span>
                      <strong className="text-zinc-200">
                        {phase13Settings.epipolarThresholdPx}px
                      </strong>
                    </div>
                    <input
                      type="range"
                      min={8}
                      max={30}
                      step={1}
                      value={phase13Settings.epipolarThresholdPx}
                      onChange={(e) =>
                        onUpdatePhase13Settings({
                          ...phase13Settings,
                          epipolarThresholdPx: Number(e.target.value),
                        })
                      }
                      className="w-full accent-sky-400"
                    />
                  </div>

                  {/* Live Telemetry Badges */}
                  <div className="grid grid-cols-2 gap-1.5 pt-1 text-[9px]">
                    <div className="rounded bg-zinc-900 px-2 py-1">
                      <div className="text-zinc-500">SYNC SPREAD</div>
                      <div className="text-zinc-100">
                        {(syncTelemetry?.syncSpreadMs ?? 0).toFixed(1)} ms
                      </div>
                    </div>
                    <div className="rounded bg-zinc-900 px-2 py-1">
                      <div className="text-zinc-500">EPIPOLAR ERR</div>
                      <div className="text-zinc-100">
                        {(syncTelemetry?.meanEpipolarErrorPx ?? 0).toFixed(1)}{' '}
                        px
                      </div>
                    </div>
                    <div className="rounded bg-zinc-900 px-2 py-1">
                      <div className="text-zinc-500">OUTLIERS DROPPED</div>
                      <div className="text-amber-300">
                        {syncTelemetry?.epipolarRejectedCount ?? 0}
                      </div>
                    </div>
                    <div className="rounded bg-zinc-900 px-2 py-1">
                      <div className="text-zinc-500">SWAPS FIXED</div>
                      <div className="text-emerald-300">
                        {syncTelemetry?.handednessSwapsFixed ?? 0}
                      </div>
                    </div>
                  </div>
                </div>
              )}
            </div>
          )}

          {/* Phase 14: Collapsible Whole-Body IK & Foot Grounding */}
          {phase14Settings && onUpdatePhase14Settings && (
            <div className="border-t border-zinc-800 pt-2.5">
              <button
                type="button"
                onClick={() => setBodyIkPanelOpen((p) => !p)}
                className="flex w-full items-center justify-between text-[10px] font-semibold uppercase tracking-wider text-zinc-300 hover:text-zinc-100"
              >
                <span>
                  {bodyIkPanelOpen ? '▼' : '▶'} Whole-Body IK &amp; Grounding
                  (Phase 14)
                </span>
                <span className="rounded border border-violet-500/40 bg-violet-500/10 px-1.5 py-0.5 text-[9px] text-violet-300">
                  {phase14Settings.groundingMode}
                </span>
              </button>

              {bodyIkPanelOpen && (
                <div className="mt-2 space-y-2 rounded border border-zinc-800/90 bg-zinc-950 p-2.5 text-[10px]">
                  <div className="flex items-center gap-1.5">
                    <button
                      type="button"
                      disabled={
                        boneCaptureStatus?.phase === 'COUNTDOWN' ||
                        boneCaptureStatus?.phase === 'CAPTURING'
                      }
                      onClick={onStartTPoseCalibrate}
                      className="flex-1 rounded border border-violet-500/50 bg-violet-500/15 px-2 py-1.5 text-[10px] font-semibold text-violet-200 hover:bg-violet-500/25 disabled:opacity-60"
                    >
                      {boneCaptureStatus?.phase === 'COUNTDOWN'
                        ? `HOLD T-POSE IN ${boneCaptureStatus.remainingSec.toFixed(1)}s...`
                        : boneCaptureStatus?.phase === 'CAPTURING'
                          ? `HOLD T-POSE... ${boneCaptureStatus.collectedSamples}/${boneCaptureStatus.targetSamples}`
                          : 'T-POSE CALIBRATE (3s + 2s)'}
                    </button>
                    <button
                      type="button"
                      onClick={onResetBoneProfile}
                      className="rounded border border-zinc-700 bg-zinc-900 px-2 py-1.5 text-[9px] text-zinc-300 hover:bg-zinc-800"
                    >
                      RESET
                    </button>
                  </div>

                  {/* Compact Bone Profile Summary */}
                  <div className="rounded bg-zinc-900 px-2 py-1 text-[9px] text-zinc-300">
                    Arm:{' '}
                    <strong className="text-zinc-100">
                      {Math.round(
                        (phase14Settings.boneProfile.upperArm +
                          phase14Settings.boneProfile.forearm) *
                          100
                      )}
                      cm
                    </strong>{' '}
                    | Leg:{' '}
                    <strong className="text-zinc-100">
                      {Math.round(
                        (phase14Settings.boneProfile.thigh +
                          phase14Settings.boneProfile.shin) *
                          100
                      )}
                      cm
                    </strong>{' '}
                    | Floor Y:{' '}
                    <strong className="text-sky-300">
                      {phase14Settings.boneProfile.calibratedFloorY.toFixed(2)}m
                    </strong>{' '}
                    | Drift:{' '}
                    <strong className="text-emerald-300">
                      ±{boneLengthDriftMm.toFixed(1)}mm
                    </strong>
                  </div>

                  {/* A/B Toggles */}
                  <div className="grid grid-cols-3 gap-1.5">
                    <button
                      type="button"
                      onClick={() =>
                        onUpdatePhase14Settings({
                          ...phase14Settings,
                          wholeBodyIKEnabled:
                            !phase14Settings.wholeBodyIKEnabled,
                        })
                      }
                      className={`rounded border px-1.5 py-1 text-[9px] font-semibold ${
                        phase14Settings.wholeBodyIKEnabled
                          ? 'border-emerald-500/50 bg-emerald-500/15 text-emerald-300'
                          : 'border-zinc-700 bg-zinc-900 text-zinc-400'
                      }`}
                    >
                      IK: {phase14Settings.wholeBodyIKEnabled ? 'ON' : 'OFF'}
                    </button>

                    <button
                      type="button"
                      onClick={() =>
                        onUpdatePhase14Settings({
                          ...phase14Settings,
                          wristStitchEnabled:
                            !phase14Settings.wristStitchEnabled,
                        })
                      }
                      className={`rounded border px-1.5 py-1 text-[9px] font-semibold ${
                        phase14Settings.wristStitchEnabled
                          ? 'border-cyan-500/50 bg-cyan-500/15 text-cyan-300'
                          : 'border-zinc-700 bg-zinc-900 text-zinc-400'
                      }`}
                    >
                      STITCH:{' '}
                      {phase14Settings.wristStitchEnabled ? 'ON' : 'OFF'}
                    </button>

                    <button
                      type="button"
                      onClick={() =>
                        onUpdatePhase14Settings({
                          ...phase14Settings,
                          groundingMode:
                            phase14Settings.groundingMode === 'OFF'
                              ? 'FOOT_LOCK'
                              : phase14Settings.groundingMode === 'FOOT_LOCK'
                                ? 'FULL_BODY_SNAP'
                                : 'OFF',
                        })
                      }
                      className="rounded border border-sky-500/50 bg-sky-500/15 px-1.5 py-1 text-[9px] font-semibold text-sky-300"
                    >
                      {phase14Settings.groundingMode === 'FULL_BODY_SNAP'
                        ? 'FULL_SNAP'
                        : phase14Settings.groundingMode}
                    </button>
                  </div>

                  {/* Floor Y fine-tune slider + quick snap */}
                  <div className="space-y-1">
                    <div className="flex items-center justify-between text-[9px] text-zinc-400">
                      <span>
                        FLOOR Y:{' '}
                        <strong className="text-zinc-200">
                          {phase14Settings.boneProfile.calibratedFloorY.toFixed(
                            2
                          )}
                          m
                        </strong>
                      </span>
                      <button
                        type="button"
                        onClick={onSnapFloorToFeet}
                        className="rounded border border-zinc-700 px-1.5 py-0.5 text-[9px] text-sky-300 hover:bg-zinc-800"
                      >
                        SNAP FLOOR TO FEET
                      </button>
                    </div>
                    <input
                      type="range"
                      min={-1.6}
                      max={0.2}
                      step={0.01}
                      value={phase14Settings.boneProfile.calibratedFloorY}
                      onChange={(e) => onSetFloorY?.(Number(e.target.value))}
                      className="w-full accent-sky-400"
                    />
                  </div>
                </div>
              )}
            </div>
          )}
        </div>
      )}

      {/* Printable / Tablet-Displayable Canonical ArUco Marker ID 0 Modal */}
      {charucoModalOpen && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-4 backdrop-blur-sm">
          <div className="w-full max-w-md rounded border border-zinc-700 bg-zinc-950 p-4 font-mono shadow-2xl">
            <div className="mb-3 flex items-center justify-between border-b border-zinc-800 pb-2">
              <span className="text-xs font-semibold text-zinc-100">
                CHARUCO BOARD 5×7 (DICT_4X4 IDs 0..16)
              </span>
              <button
                type="button"
                onClick={() => setCharucoModalOpen(false)}
                className="rounded border border-zinc-700 px-2 py-0.5 text-[10px] text-zinc-300 hover:bg-zinc-800"
              >
                CLOSE
              </button>
            </div>

            <div
              className="mx-auto w-64 rounded bg-white p-2 shadow-inner"
              dangerouslySetInnerHTML={{
                __html: getCharucoBoardSvg(
                  5,
                  7,
                  charucoSquareMm,
                  Math.round(charucoSquareMm * 0.74)
                ),
              }}
            />

            <p className="mt-3 text-[11px] text-zinc-400">
              Print at 100% scale or show flat on a tablet. Square side:{' '}
              <strong className="text-zinc-200">{charucoSquareMm} mm</strong>.
            </p>

            <div className="mt-4 flex justify-end gap-2">
              <button
                type="button"
                onClick={handlePrintCharucoBoard}
                className="rounded border border-sky-500/50 bg-sky-500/15 px-3 py-1.5 text-xs font-semibold text-sky-300 hover:bg-sky-500/25"
              >
                PRINT BOARD
              </button>
              <button
                type="button"
                onClick={() => setCharucoModalOpen(false)}
                className="rounded border border-zinc-700 bg-zinc-900 px-3 py-1.5 text-xs text-zinc-300 hover:bg-zinc-800"
              >
                DONE
              </button>
            </div>
          </div>
        </div>
      )}

      {markerModalOpen && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-4 backdrop-blur-sm">
          <div className="w-full max-w-md rounded border border-zinc-700 bg-zinc-950 p-4 font-mono shadow-2xl">
            <div className="mb-3 flex items-center justify-between border-b border-zinc-800 pb-2">
              <span className="text-xs font-semibold text-zinc-100">
                CANONICAL ARUCO MARKER · DICT_4X4_50 (ID 0)
              </span>
              <button
                type="button"
                onClick={() => setMarkerModalOpen(false)}
                className="rounded border border-zinc-700 px-2 py-0.5 text-[10px] text-zinc-300 hover:bg-zinc-800"
              >
                CLOSE
              </button>
            </div>

            <div
              className="mx-auto w-64 sm:w-72 rounded bg-white p-2 shadow-inner"
              dangerouslySetInnerHTML={{ __html: getArucoMarkerSvg(0) }}
            />

            <p className="mt-3 text-[11px] leading-relaxed text-zinc-400">
              Place flat on your table (printed on paper or shown full-brightness
              on a flat tablet). Measure the outer <strong>black square</strong>{' '}
              side length in cm and enter it in <strong>Marker Size (cm)</strong>{' '}
              (current: <strong className="text-zinc-200">{markerSizeCm} cm</strong>).
            </p>

            <div className="mt-4 flex items-center justify-end gap-2">
              <button
                type="button"
                onClick={handlePrintMarker}
                className="rounded border border-emerald-500/50 bg-emerald-500/15 px-3 py-1.5 text-xs font-semibold text-emerald-300 hover:bg-emerald-500/25"
              >
                PRINT MARKER ({markerSizeCm} CM)
              </button>
              <button
                type="button"
                onClick={() => setMarkerModalOpen(false)}
                className="rounded border border-zinc-700 bg-zinc-900 px-3 py-1.5 text-xs text-zinc-300 hover:bg-zinc-800"
              >
                DONE
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Manual 4-Corner Snapshot Clicker Modal (Local Camera Fallback) */}
      {manualSnapshot && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/85 p-4 backdrop-blur-sm">
          <div className="w-full max-w-2xl rounded border border-zinc-700 bg-zinc-950 p-4 font-mono shadow-2xl">
            <div className="mb-2.5 flex items-center justify-between border-b border-zinc-800 pb-2">
              <span className="text-xs font-semibold text-cyan-300">
                MANUAL 4-CORNER ARUCO FALLBACK (RAW UNMIRRORED FRAME)
              </span>
              <button
                type="button"
                onClick={() => setManualSnapshot(null)}
                className="rounded border border-zinc-700 px-2 py-0.5 text-[10px] text-zinc-300 hover:bg-zinc-800"
              >
                CANCEL
              </button>
            </div>

            <div className="mb-2 text-[11px] text-zinc-300">
              Click the 4 outer corners of the black marker square clockwise:{' '}
              <strong className="text-emerald-300">
                1:TL (▲ Top-Left) → 2:TR → 3:BR → 4:BL
              </strong>{' '}
              ({manualCorners.length}/4 selected)
            </div>

            <div
              onClick={handleManualImageClick}
              className="relative mx-auto cursor-crosshair select-none overflow-hidden rounded border border-zinc-700 bg-black"
              style={{
                aspectRatio: `${manualSnapshot.videoWidth} / ${manualSnapshot.videoHeight}`,
                maxHeight: '58vh',
              }}
            >
              <img
                src={manualSnapshot.dataUrl}
                alt="Frozen calibration frame"
                draggable={false}
                className="h-full w-full object-fill"
              />
              {manualCorners.map((pt, idx) => (
                <div
                  key={idx}
                  style={{
                    left: `${pt.u * 100}%`,
                    top: `${pt.v * 100}%`,
                  }}
                  className="pointer-events-none absolute -translate-x-1/2 -translate-y-1/2"
                >
                  <span className="flex h-5 w-5 items-center justify-center rounded-full border border-black bg-emerald-400 text-[10px] font-bold text-black shadow">
                    {CORNER_LABELS[idx]}
                  </span>
                </div>
              ))}
            </div>

            {manualError && (
              <div className="mt-2 rounded border border-rose-500/40 bg-rose-950/30 px-2.5 py-1.5 text-[11px] text-rose-300">
                {manualError}
              </div>
            )}

            <div className="mt-3 flex items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  disabled={manualCorners.length === 0}
                  onClick={() =>
                    setManualCorners((prev) => prev.slice(0, prev.length - 1))
                  }
                  className="rounded border border-zinc-700 bg-zinc-900 px-2.5 py-1 text-[11px] text-zinc-300 hover:bg-zinc-800 disabled:opacity-40"
                >
                  UNDO POINT
                </button>
                <button
                  type="button"
                  disabled={manualCorners.length === 0}
                  onClick={() => {
                    setManualCorners([]);
                    setManualError(null);
                  }}
                  className="rounded border border-zinc-700 bg-zinc-900 px-2.5 py-1 text-[11px] text-zinc-300 hover:bg-zinc-800 disabled:opacity-40"
                >
                  RESET
                </button>
              </div>

              <button
                type="button"
                disabled={manualCorners.length !== 4}
                onClick={handleApplyManualFourCorners}
                className="rounded border border-emerald-500/50 bg-emerald-500/20 px-3.5 py-1.5 text-xs font-semibold text-emerald-300 hover:bg-emerald-500/30 disabled:opacity-40"
              >
                SOLVE CAMERA POSE
              </button>
            </div>
          </div>
        </div>
      )}
    </section>
  );
}

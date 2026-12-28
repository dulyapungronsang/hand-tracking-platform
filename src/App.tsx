import { useCallback, useEffect, useRef, useState } from 'react';
import CalibrationPanel from './components/CalibrationPanel';
import CameraStreamsPanel from './components/CameraStreamsPanel';
import ErrorBoundary from './components/ErrorBoundary';
import DetectorWorkspace, {
  type DetectorMarkerScanSignal,
} from './components/DetectorWorkspace';
import GroupLobby from './components/GroupLobby';
import Scene3D, { type Phase14Settings } from './components/Scene3D';
import {
  BoneCalibrationController,
  loadBodyBoneProfile,
  type BoneCaptureStatus,
} from './vision/boneCalibration';
import SharedRoomPanel from './components/SharedRoomPanel';
import { useCamera } from './hooks/useCamera';
import {
  useSharedRoom,
  type SharedRoomBridge,
} from './hooks/useSharedRoom';
import {
  LOCAL_DISPLAY_CAMERA_ID,
  useTrackingStream,
} from './hooks/useTrackingStream';
import type { GrabState } from './scene/grabController';
import {
  fetchGroupSession,
  getCustomServerUrl,
  GroupApiError,
} from './services/groupApi';
import {
  connectGroupSocket,
  type CharucoBaStartRequest,
  type CharucoObsPayload,
  type GroupSocketConnection,
  type MarkerCalibrationPosePayload,
} from './services/socketClient';
import type { AuthSession, GroupRole, GroupState } from './types/group';
import type { SandboxSceneSnapshot } from './types/sandbox';
import type { SharedRoomState } from './types/sharedRoom';
import type {
  CameraStreamEntry,
  DisplayReceiveTelemetry,
  Phase13SyncSettings,
  SourceSelection,
  SyncTelemetrySnapshot,
} from './types/stream';
import type { TemporalSyncBuffer } from './vision/temporalSync';
import {
  RESOLUTION_PRESETS,
  type HandFrameListener,
  type HandFramePacket,
  type HandFrameStream,
  type HudMetrics,
  type ModelStatus,
  type ResolutionPresetId,
  type TrackingMode,
} from './types/tracking';
import type { OrderedQuadCorners } from './vision/arucoDetector';
import {
  clearGroupCalibrations,
  createArucoCameraCalibration,
  deleteCameraCalibration,
  loadGroupCalibrations,
  loadPreferredReferenceCamera,
  saveCameraCalibration,
  savePreferredReferenceCamera,
  ZERO_CALIBRATION_TRIM,
  type CameraCalibration,
  type ManualCalibrationTrim,
} from './vision/calibration';
import { clearOverlay, drawHandOverlay } from './vision/drawOverlay';
import { handFrameStream, HandTracker } from './vision/handTracker';
import { HolisticTracker } from './vision/holisticTracker';
import type { FusedHandFrame } from './vision/multiCameraFusion';
import { PoseTracker } from './vision/poseTracker';

const AUTH_STORAGE_KEY = 'ht_phase3_auth';
const GROUP_CODE_STORAGE_KEY = 'ht_phase3_group_code';

const HUD_THROTTLE_MS = 125; // ~8 Hz HUD refresh
const JSON_SAMPLE_MS = 200; // 5 Hz JSON inspector refresh when open

export interface AppProps {
  /**
   * Optional decoupled callback or custom stream injection for Phase 2 / Phase 4 consumers.
   * Defaults to the shared `handFrameStream` singleton.
   */
  frameStream?: HandFrameStream;
  onFramePacket?: HandFrameListener;
}

function formatModelStatus(status: ModelStatus): {
  label: string;
  badgeClass: string;
} {
  switch (status) {
    case 'loading':
      return {
        label: 'LOADING WASM/MODEL',
        badgeClass: 'border-amber-500/40 bg-amber-500/10 text-amber-300',
      };
    case 'ready-gpu':
      return {
        label: 'READY · GPU',
        badgeClass: 'border-emerald-500/40 bg-emerald-500/10 text-emerald-300',
      };
    case 'ready-cpu':
      return {
        label: 'READY · CPU FALLBACK',
        badgeClass: 'border-cyan-500/40 bg-cyan-500/10 text-cyan-300',
      };
    case 'error':
      return {
        label: 'MODEL ERROR',
        badgeClass: 'border-rose-500/40 bg-rose-500/10 text-rose-300',
      };
  }
}

function formatGrabState(state: GrabState): {
  badgeClass: string;
  textClass: string;
} {
  switch (state) {
    case 'GRABBING':
      return {
        badgeClass: 'border-emerald-500/50 bg-emerald-500/15 text-emerald-300',
        textClass: 'text-emerald-400',
      };
    case 'PINCHING':
      return {
        badgeClass: 'border-amber-500/50 bg-amber-500/15 text-amber-300',
        textClass: 'text-amber-300',
      };
    case 'IDLE':
      return {
        badgeClass: 'border-zinc-700 bg-zinc-900/90 text-zinc-400',
        textClass: 'text-zinc-300',
      };
  }
}

interface RemoteMarkerPoseEvent {
  seq: number;
  pose: MarkerCalibrationPosePayload;
}

interface DisplayWorkspaceProps extends AppProps {
  groupCode: string;
  streamEntriesRef: React.MutableRefObject<Map<string, CameraStreamEntry>>;
  temporalSyncRef: React.MutableRefObject<TemporalSyncBuffer>;
  streams: CameraStreamEntry[];
  activeSourceCameraId: string | null;
  sourceSelection: SourceSelection;
  onSelectSource: (selection: SourceSelection) => void;
  rxTelemetry: DisplayReceiveTelemetry;
  remoteMarkerPoseEvent?: RemoteMarkerPoseEvent | null;
  onTriggerGroupMarkerScan?: (
    markerSizeMeters: number,
    durationMs: number
  ) => void;
  latestRemoteCharucoObs?: (CharucoObsPayload & { seq: number }) | null;
  onTriggerGroupCharucoBaScan?: (
    squareSizeMeters: number,
    markerSizeMeters: number,
    durationMs: number
  ) => void;
  onLocalDisplayFrame: (packet: HandFramePacket, isMirrored: boolean) => void;
  onRemoveLocalDisplayStream: () => void;
  sharedRoomProps?: {
    canConnectSharedRoom: boolean;
    roomState: SharedRoomState | null;
    inSharedRoom: boolean;
    isHost: boolean;
    myAccountId: string | null;
    busy: boolean;
    error: string | null;
    onClearError: () => void;
    onCreateRoom: (password?: string) => Promise<boolean>;
    onJoinRoom: (roomCode: string, password?: string) => Promise<boolean>;
    onLeaveRoom: () => Promise<void>;
    sharedBridge: SharedRoomBridge;
  };
}

function TrackingWorkspace({
  groupCode,
  streamEntriesRef,
  temporalSyncRef,
  frameStream = handFrameStream,
  onFramePacket,
  streams,
  activeSourceCameraId,
  sourceSelection,
  onSelectSource,
  rxTelemetry,
  remoteMarkerPoseEvent = null,
  onTriggerGroupMarkerScan,
  latestRemoteCharucoObs = null,
  onTriggerGroupCharucoBaScan,
  onLocalDisplayFrame,
  onRemoveLocalDisplayStream,
  sharedRoomProps,
}: DisplayWorkspaceProps) {
  const {
    videoRef,
    devices,
    selectedDeviceId,
    activeCameraId,
    resolution,
    activeDimensions,
    isRunning,
    isStarting,
    isMirrored,
    error: cameraError,
    stopCamera,
    toggleCamera,
    selectDevice,
    selectResolution,
    toggleMirror,
  } = useCamera();

  const canvasRef = useRef<HTMLCanvasElement>(null);
  const trackerRef = useRef<HandTracker | null>(null);
  const poseTrackerRef = useRef<PoseTracker | null>(null);
  const holisticTrackerRef = useRef<HolisticTracker | null>(null);
  const localPacketRef = useRef<HandFramePacket | null>(null);

  const [localTrackingMode, setLocalTrackingMode] =
    useState<TrackingMode>('HOLISTIC_543');
  const localTrackingModeRef = useRef<TrackingMode>(localTrackingMode);
  localTrackingModeRef.current = localTrackingMode;
  const [showBodyPose, setShowBodyPose] = useState(true);
  const [localShowRoi, setLocalShowRoi] = useState(false);
  const localShowRoiRef = useRef(localShowRoi);
  localShowRoiRef.current = localShowRoi;

  // Strict ref state for zero-rerender requestAnimationFrame loop
  const isMirroredRef = useRef(isMirrored);
  const activeCameraIdRef = useRef(activeCameraId);
  const modelStatusRef = useRef<ModelStatus>('loading');
  const modelErrorRef = useRef<string | null>(null);
  const onFramePacketRef = useRef<HandFrameListener | undefined>(onFramePacket);
  const onLocalDisplayFrameRef = useRef(onLocalDisplayFrame);
  const onRemoveLocalStreamRef = useRef(onRemoveLocalDisplayStream);

  isMirroredRef.current = isMirrored;
  activeCameraIdRef.current = activeCameraId;
  onFramePacketRef.current = onFramePacket;
  onLocalDisplayFrameRef.current = onLocalDisplayFrame;
  onRemoveLocalStreamRef.current = onRemoveLocalDisplayStream;

  const [hud, setHud] = useState<HudMetrics>({
    fps: 0,
    latencyMs: 0,
    handCount: 0,
    modelStatus: 'loading',
    modelError: null,
  });

  const [inspectorOpen, setInspectorOpen] = useState(false);
  const [inspectorPaused, setInspectorPaused] = useState(false);
  const [sampledJson, setSampledJson] = useState<string>('null');
  const [copied, setCopied] = useState(false);

  // Phase 2 3D scene & interaction controls
  const [grabState, setGrabState] = useState<GrabState>('IDLE');
  const [smoothingEnabled, setSmoothingEnabled] = useState(true);
  const [resetSignal, setResetSignal] = useState(0);
  const [pipOpen, setPipOpen] = useState(true);
  const pipOpenRef = useRef(pipOpen);
  pipOpenRef.current = pipOpen;

  // Phase 5 Multi-Camera Calibration & Fusion state (ref-driven for 60fps Scene3D)
  const [calibrations, setCalibrations] = useState<
    Map<string, CameraCalibration>
  >(() => loadGroupCalibrations(groupCode));
  const calibrationsRef = useRef<Map<string, CameraCalibration>>(calibrations);
  calibrationsRef.current = calibrations;

  const [preferredRefCamId, setPreferredRefCamId] = useState<string | null>(
    () => loadPreferredReferenceCamera(groupCode)
  );
  const [debugCalibrationOverlay, setDebugCalibrationOverlay] = useState(false);
  const [triangulationEnabled, setTriangulationEnabled] = useState(true);
  const [ikEnabled, setIkEnabled] = useState(true);
  const [undistortEnabled, setUndistortEnabled] = useState(true);
  const [phase13Settings, setPhase13Settings] = useState<Phase13SyncSettings>({
    temporalSyncEnabled: true,
    epipolarFilterEnabled: true,
    filterMode: 'KALMAN_3D',
    syncDelayMode: 'AUTO',
    syncDelayManualMs: 30,
    epipolarThresholdPx: 15,
  });
  const boneCalibratorRef = useRef<BoneCalibrationController>(
    new BoneCalibrationController()
  );
  const [phase14Settings, setPhase14Settings] = useState<Phase14Settings>(() => ({
    wholeBodyIKEnabled: true,
    wristStitchEnabled: true,
    groundingMode: 'FOOT_LOCK',
    boneProfile: loadBodyBoneProfile(),
  }));
  const [boneCaptureStatus, setBoneCaptureStatus] =
    useState<BoneCaptureStatus | null>(null);
  const [boneLengthDriftMm, setBoneLengthDriftMm] = useState(0);
  const localMarkerCornersRef = useRef<OrderedQuadCorners | null>(null);
  const fusedFrameRef = useRef<FusedHandFrame | null>(null);
  const sandboxSnapshotGetterRef = useRef<(() => SandboxSceneSnapshot) | null>(
    null
  );
  const [inspectorTab, setInspectorTab] = useState<'FRAME' | 'SANDBOX'>(
    'FRAME'
  );
  const [fusedSummary, setFusedSummary] = useState<{
    contributingCameras: string[];
    handCount: number;
    activeCameraCount: number;
    meanTriangulationErrorMeters: number | null;
    syncTelemetry: SyncTelemetrySnapshot | null;
  }>({
    contributingCameras: [],
    handCount: 0,
    activeCameraCount: 0,
    meanTriangulationErrorMeters: null,
    syncTelemetry: null,
  });

  const handleSaveArucoCalibration = useCallback(
    (cal: CameraCalibration) => {
      const next = new Map(calibrationsRef.current);
      next.set(cal.cameraId, cal);
      calibrationsRef.current = next;
      setCalibrations(next);
      saveCameraCalibration(groupCode, cal);
      onSelectSource({ mode: 'FUSED' });
    },
    [groupCode, onSelectSource]
  );

  // Ingest compact solved ArUco marker poses sent from remote Detectors over Socket.IO
  const lastRemotePoseSeqRef = useRef<number>(0);
  useEffect(() => {
    if (
      !remoteMarkerPoseEvent ||
      remoteMarkerPoseEvent.seq === lastRemotePoseSeqRef.current
    ) {
      return;
    }
    lastRemotePoseSeqRef.current = remoteMarkerPoseEvent.seq;
    const { pose } = remoteMarkerPoseEvent;
    const existingTrim =
      calibrationsRef.current.get(pose.cameraId)?.trim ?? ZERO_CALIBRATION_TRIM;
    const remoteCal = createArucoCameraCalibration({
      cameraId: pose.cameraId,
      extrinsicElements: pose.extrinsicElements,
      intrinsics: pose.intrinsics,
      reprojectionErrorPx: pose.reprojectionErrorPx,
      markerSizeMeters: pose.markerSizeMeters,
      existingTrim,
    });
    handleSaveArucoCalibration(remoteCal);
  }, [handleSaveArucoCalibration, remoteMarkerPoseEvent]);

  // Reload stored calibrations on group switch & default to FUSED when >= 1 camera is calibrated
  useEffect(() => {
    const stored = loadGroupCalibrations(groupCode);
    const storedRef = loadPreferredReferenceCamera(groupCode);
    setCalibrations(stored);
    calibrationsRef.current = stored;
    setPreferredRefCamId(storedRef);
    if (stored.size >= 1) {
      onSelectSource({ mode: 'FUSED' });
    }
  }, [groupCode, onSelectSource]);

  // Sample FusedHandFrame telemetry at 5 Hz for HUD dots without per-frame re-renders
  useEffect(() => {
    if (sourceSelection.mode !== 'FUSED') {
      setFusedSummary((prev) =>
        prev.contributingCameras.length === 0 &&
        prev.handCount === 0 &&
        prev.meanTriangulationErrorMeters === null
          ? prev
          : {
              contributingCameras: [],
              handCount: 0,
              activeCameraCount: 0,
              meanTriangulationErrorMeters: null,
              syncTelemetry: null,
            }
      );
      return;
    }

    const timer = window.setInterval(() => {
      const f = fusedFrameRef.current;
      if (!f) return;
      const contribSet = new Set<string>();
      for (const h of f.hands) {
        for (const cid of h.contributingCameras) {
          contribSet.add(cid);
        }
      }
      setFusedSummary({
        contributingCameras: Array.from(contribSet),
        handCount: f.hands.length,
        activeCameraCount: f.activeCameraCount,
        meanTriangulationErrorMeters: f.meanTriangulationErrorMeters ?? null,
        syncTelemetry: f.syncTelemetry ?? null,
      });
      if (f.solvedBody) {
        setBoneLengthDriftMm(f.solvedBody.boneLengthDriftMm);
      }
      const bStatus = boneCalibratorRef.current.getStatus(performance.now());
      setBoneCaptureStatus((prev) =>
        prev?.phase === bStatus.phase &&
        prev?.collectedSamples === bStatus.collectedSamples &&
        Math.abs((prev?.remainingSec ?? 0) - bStatus.remainingSec) < 0.09
          ? prev
          : bStatus
      );
      if (bStatus.phase === 'DONE') {
        const latestProf = boneCalibratorRef.current.getProfile();
        setPhase14Settings((prev) =>
          prev.boneProfile.calibratedAt === latestProf.calibratedAt
            ? prev
            : { ...prev, boneProfile: latestProf }
        );
      }
    }, JSON_SAMPLE_MS);

    return () => window.clearInterval(timer);
  }, [sourceSelection.mode]);

  // Optional direct prop listener registration onto decoupled stream
  useEffect(() => {
    if (!onFramePacket) return;
    return frameStream.subscribe((packet) => {
      onFramePacketRef.current?.(packet);
    });
  }, [frameStream, onFramePacket]);

  // Initialize MediaPipe HandLandmarker once on mount
  useEffect(() => {
    const tracker = new HandTracker();
    trackerRef.current = tracker;

    void tracker.init((status, err) => {
      modelStatusRef.current = status;
      modelErrorRef.current = err;
      setHud((prev) => ({
        ...prev,
        modelStatus: status,
        modelError: err,
      }));
    });

    return () => {
      tracker.close();
      trackerRef.current = null;
      poseTrackerRef.current?.close();
      poseTrackerRef.current = null;
      holisticTrackerRef.current?.close();
      holisticTrackerRef.current = null;
    };
  }, []);

  // Lazily load PoseLandmarker lite model when Display's Local Detector uses HANDS_AND_POSE
  useEffect(() => {
    if (localTrackingMode !== 'HANDS_AND_POSE') {
      poseTrackerRef.current?.clearCache();
      return;
    }
    if (!poseTrackerRef.current) {
      poseTrackerRef.current = new PoseTracker();
    }
    void poseTrackerRef.current.init();
  }, [localTrackingMode]);

  // Lazily load HolisticTracker (543 landmarks + Dynamic ROI fallback) on Display Local Detector
  useEffect(() => {
    if (localTrackingMode !== 'HOLISTIC_543') return;
    if (!holisticTrackerRef.current) {
      holisticTrackerRef.current = new HolisticTracker();
    }
    void holisticTrackerRef.current.init('LITE', (status, err) => {
      if (status === 'ready-gpu' || status === 'ready-cpu') {
        modelStatusRef.current = status;
        modelErrorRef.current = null;
        setHud((prev) => ({ ...prev, modelStatus: status, modelError: null }));
      } else if (status === 'error' && err) {
        console.warn('[App] Holistic init failed, falling back to HandTracker:', err);
      }
    });
  }, [localTrackingMode]);

  // Re-align canvas immediately on window/container resize or mirror flip
  useEffect(() => {
    const videoEl = videoRef.current;
    const canvasEl = canvasRef.current;
    if (!videoEl || !canvasEl) return;

    const redrawLatest = () => {
      if (!isRunning || !pipOpenRef.current) {
        clearOverlay(canvasEl);
        return;
      }
      drawHandOverlay(
        canvasEl,
        videoEl,
        localPacketRef.current,
        isMirroredRef.current,
        localMarkerCornersRef.current,
        localShowRoiRef.current
      );
    };

    redrawLatest();

    const observer = new ResizeObserver(() => {
      redrawLatest();
    });
    observer.observe(videoEl);

    return () => {
      observer.disconnect();
    };
  }, [frameStream, isMirrored, isRunning, pipOpen, videoRef]);

  // High-frequency rAF detection loop (strictly ref-driven, throttled HUD commit)
  useEffect(() => {
    const canvasEl = canvasRef.current;

    if (!isRunning) {
      localPacketRef.current = null;
      onRemoveLocalStreamRef.current();
      clearOverlay(canvasEl);
      setHud((prev) => ({
        ...prev,
        fps: 0,
        latencyMs: 0,
        handCount: 0,
      }));
      return;
    }

    let rafId = 0;
    let lastVideoTime = -1;
    let frameCounter = 0;
    let fpsWindowStart = performance.now();
    let lastHudCommit = 0;
    let smoothedFps = 0;
    let latestLatency = 0;
    let latestHands = 0;

    const loop = () => {
      const videoEl = videoRef.current;
      const overlayEl = canvasRef.current;
      const tracker = trackerRef.current;
      const now = performance.now();

      const holisticReady =
        localTrackingModeRef.current === 'HOLISTIC_543' &&
        holisticTrackerRef.current?.isReady();

      if (
        videoEl &&
        overlayEl &&
        (holisticReady || tracker?.isReady()) &&
        !videoEl.paused &&
        videoEl.currentTime !== lastVideoTime
      ) {
        lastVideoTime = videoEl.currentTime;

        let packet: HandFramePacket | null = null;
        let latencyMs = 0;

        try {
          if (holisticReady && holisticTrackerRef.current) {
            const hOut = holisticTrackerRef.current.detect(
              videoEl,
              now,
              activeCameraIdRef.current
            );
            if (hOut) {
              packet = hOut.packet;
              latencyMs = hOut.latencyMs;
            } else if (tracker?.isReady()) {
              // Seamless fallback to HandTracker if Holistic returns null/degrades
              const output = tracker.detect(
                videoEl,
                now,
                activeCameraIdRef.current
              );
              if (output) {
                packet = output.packet;
                latencyMs = output.latencyMs;
              }
            }
          } else if (tracker?.isReady()) {
            const output = tracker.detect(
              videoEl,
              now,
              activeCameraIdRef.current
            );
            if (output) {
              packet = output.packet;
              latencyMs = output.latencyMs;
              if (
                localTrackingModeRef.current === 'HANDS_AND_POSE' &&
                poseTrackerRef.current?.isReady()
              ) {
                const poseOut = poseTrackerRef.current.detectHalfCadence(
                  videoEl,
                  now
                );
                if (poseOut.pose) {
                  packet.pose = poseOut.pose;
                }
                latencyMs += poseOut.latencyMs;
              }
            }
          }
        } catch (err) {
          console.warn('[TrackingLoop] Frame detection error (continuing):', err);
        }

        if (packet) {
          localPacketRef.current = packet;

          // 1. Feed local Display camera directly in-memory (0 ms, no server round-trip)
          onLocalDisplayFrameRef.current(packet, isMirroredRef.current);

          // 2. Render aligned 2D overlay (hands, pose, face contours, ROI) on local PiP
          if (pipOpenRef.current) {
            drawHandOverlay(
              overlayEl,
              videoEl,
              packet,
              isMirroredRef.current,
              localMarkerCornersRef.current,
              localShowRoiRef.current
            );
          }

          // 3. Accumulate diagnostics in local closure/refs (no React render)
          frameCounter += 1;
          latestLatency = latencyMs;
          latestHands = packet.hands.length;

          const elapsed = now - fpsWindowStart;
          if (elapsed >= 250) {
            const instantFps = (frameCounter * 1000) / elapsed;
            smoothedFps =
              smoothedFps === 0
                ? instantFps
                : smoothedFps * 0.65 + instantFps * 0.35;
            frameCounter = 0;
            fpsWindowStart = now;
          }
        }
      }

      if (now - lastHudCommit >= HUD_THROTTLE_MS) {
        lastHudCommit = now;
        setHud({
          fps: Math.round(smoothedFps),
          latencyMs: Number(latestLatency.toFixed(1)),
          handCount: latestHands,
          modelStatus: modelStatusRef.current,
          modelError: modelErrorRef.current,
        });
      }

      rafId = requestAnimationFrame(loop);
    };

    rafId = requestAnimationFrame(loop);

    return () => {
      cancelAnimationFrame(rafId);
      clearOverlay(canvasRef.current);
    };
  }, [frameStream, isRunning, videoRef]);

  // Sampled JSON inspector (only runs when expanded and unpaused)
  useEffect(() => {
    if (!inspectorOpen || inspectorPaused) return;

    const sample = () => {
      if (inspectorTab === 'SANDBOX') {
        const snap = sandboxSnapshotGetterRef.current?.() ?? null;
        setSampledJson(snap ? JSON.stringify(snap, null, 2) : 'null');
        return;
      }
      if (sourceSelection.mode === 'FUSED') {
        const latestFused = fusedFrameRef.current;
        setSampledJson(
          latestFused ? JSON.stringify(latestFused, null, 2) : 'null'
        );
        return;
      }
      const latest: HandFramePacket | null = frameStream.latestRef.current;
      setSampledJson(latest ? JSON.stringify(latest, null, 2) : 'null');
    };

    sample();
    const timer = window.setInterval(sample, JSON_SAMPLE_MS);
    return () => window.clearInterval(timer);
  }, [
    frameStream,
    inspectorOpen,
    inspectorPaused,
    inspectorTab,
    sourceSelection.mode,
  ]);

  const handleCopyJson = async () => {
    try {
      await navigator.clipboard.writeText(sampledJson);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1200);
    } catch {
      // Clipboard blocked
    }
  };

  const handleToggleLocalDetector = () => {
    if (isRunning || isStarting) {
      stopCamera();
      onRemoveLocalDisplayStream();
    } else {
      toggleCamera();
    }
  };

  // Resolve Reference Camera: user choice -> 'local-display' if online -> first online camera
  const effectiveReferenceCameraId: string | null = (() => {
    if (
      preferredRefCamId &&
      (streams.some((s) => s.cameraId === preferredRefCamId) ||
        calibrations.has(preferredRefCamId))
    ) {
      return preferredRefCamId;
    }
    const localOnline = streams.find(
      (s) => s.cameraId === LOCAL_DISPLAY_CAMERA_ID && s.status === 'ONLINE'
    );
    if (localOnline) return localOnline.cameraId;
    const firstOnline = streams.find((s) => s.status === 'ONLINE');
    return firstOnline?.cameraId ?? streams[0]?.cameraId ?? null;
  })();

  const handleChangeReferenceCamera = (cameraId: string) => {
    setPreferredRefCamId(cameraId);
    savePreferredReferenceCamera(groupCode, cameraId);
  };

  const handleSaveCalibrations = (
    refCamId: string,
    solvedList: CameraCalibration[]
  ) => {
    setPreferredRefCamId(refCamId);
    savePreferredReferenceCamera(groupCode, refCamId);

    const next = new Map(calibrationsRef.current);
    for (const cal of solvedList) {
      next.set(cal.cameraId, cal);
      saveCameraCalibration(groupCode, cal);
    }
    calibrationsRef.current = next;
    setCalibrations(next);
    onSelectSource({ mode: 'FUSED' });
  };

  const handleUpdateCameraTrim = (
    cameraId: string,
    trim: ManualCalibrationTrim
  ) => {
    const existing = calibrationsRef.current.get(cameraId);
    if (!existing) return;
    const updated: CameraCalibration = { ...existing, trim };
    const next = new Map(calibrationsRef.current);
    next.set(cameraId, updated);
    calibrationsRef.current = next;
    setCalibrations(next);
    saveCameraCalibration(groupCode, updated);
  };

  const handleResetCameraCalibration = (cameraId: string) => {
    const next = new Map(calibrationsRef.current);
    next.delete(cameraId);
    calibrationsRef.current = next;
    setCalibrations(next);
    deleteCameraCalibration(groupCode, cameraId);
  };

  const handleClearAllCalibrations = () => {
    const empty = new Map<string, CameraCalibration>();
    calibrationsRef.current = empty;
    setCalibrations(empty);
    clearGroupCalibrations(groupCode);
    onSelectSource({ mode: 'AUTO' });
  };

  // Desktop studio keyboard shortcuts (ignored while typing inside inputs/selects)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') return;
      switch (e.key.toLowerCase()) {
        case 'c':
          if (isRunning || isStarting) {
            stopCamera();
            onRemoveLocalDisplayStream();
          } else {
            toggleCamera();
          }
          break;
        case 'r':
          setResetSignal((n) => n + 1);
          break;
        case 'm':
          toggleMirror();
          break;
        case 'f':
          setSmoothingEnabled((p) => !p);
          break;
        case 'p':
          setShowBodyPose((p) => !p);
          break;
        case 'h':
          setPipOpen((p) => !p);
          break;
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [
    isRunning,
    isStarting,
    onRemoveLocalDisplayStream,
    stopCamera,
    toggleCamera,
    toggleMirror,
  ]);

  const statusMeta = formatModelStatus(hud.modelStatus);
  const grabMeta = formatGrabState(grabState);
  const videoAspect = activeDimensions
    ? activeDimensions.width / activeDimensions.height
    : 4 / 3;
  const activeStreamEntry =
    streams.find((s) => s.cameraId === activeSourceCameraId) ?? null;
  const isFusedMode = sourceSelection.mode === 'FUSED';

  return (
    <div className="flex-1 flex flex-col">
      {/* Top Control Bar */}
      <header className="border-b border-zinc-800/80 bg-[#0c0f16]/90 px-4 py-2.5 backdrop-blur-md">
        <div className="mx-auto max-w-[1680px] flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <div className="flex items-center gap-2 font-mono text-xs font-semibold tracking-wider text-zinc-100">
              <span
                className={`inline-block h-2 w-2 rounded-full ${
                  activeStreamEntry?.status === 'ONLINE'
                    ? 'bg-emerald-400 shadow-[0_0_8px_rgba(52,211,153,0.7)]'
                    : 'bg-zinc-600'
                }`}
              />
              <span>DulyaIndustry</span>
              <span className="rounded border border-zinc-700/80 bg-zinc-900 px-1.5 py-0.5 text-[9px] font-medium tracking-widest text-zinc-400">
                STUDIO
              </span>
            </div>
            <span
              className={`rounded border px-2 py-0.5 font-mono text-[11px] font-medium ${statusMeta.badgeClass}`}
            >
              {statusMeta.label}
            </span>
          </div>

          {/* Local Detector & 3D Controls */}
          <div className="flex flex-wrap items-center gap-2">
            {(isRunning || isStarting) && (
              <>
                <label className="sr-only" htmlFor="camera-select">
                  Local Camera Device
                </label>
                <select
                  id="camera-select"
                  value={selectedDeviceId}
                  onChange={(e) => selectDevice(e.target.value)}
                  disabled={isStarting}
                  className="h-8 max-w-[180px] truncate rounded border border-zinc-700 bg-zinc-950 px-2.5 font-mono text-xs text-zinc-200 focus:border-emerald-500 focus:outline-none disabled:opacity-50"
                >
                  {devices.length === 0 ? (
                    <option value="">Default Video Input</option>
                  ) : (
                    devices.map((device) => (
                      <option key={device.deviceId} value={device.deviceId}>
                        {device.label}
                      </option>
                    ))
                  )}
                </select>

                <label className="sr-only" htmlFor="resolution-select">
                  Resolution Preset
                </label>
                <select
                  id="resolution-select"
                  value={resolution}
                  onChange={(e) =>
                    selectResolution(e.target.value as ResolutionPresetId)
                  }
                  disabled={isStarting}
                  className="h-8 rounded border border-zinc-700 bg-zinc-950 px-2.5 font-mono text-xs text-zinc-200 focus:border-emerald-500 focus:outline-none disabled:opacity-50"
                >
                  {Object.values(RESOLUTION_PRESETS).map((preset) => (
                    <option key={preset.id} value={preset.id}>
                      {preset.label}
                    </option>
                  ))}
                </select>

                <button
                  type="button"
                  onClick={toggleMirror}
                  aria-pressed={isMirrored}
                  className={`h-8 rounded border px-2.5 font-mono text-xs transition-colors ${
                    isMirrored
                      ? 'border-zinc-600 bg-zinc-800 text-zinc-100'
                      : 'border-zinc-800 bg-zinc-950 text-zinc-400 hover:text-zinc-200'
                  }`}
                >
                  MIRROR: {isMirrored ? 'ON' : 'OFF'}
                </button>

                <button
                  type="button"
                  onClick={() =>
                    setLocalTrackingMode((prev) =>
                      prev === 'HANDS_ONLY'
                        ? 'HANDS_AND_POSE'
                        : prev === 'HANDS_AND_POSE'
                          ? 'HOLISTIC_543'
                          : 'HANDS_ONLY'
                    )
                  }
                  className={`h-8 rounded border px-2.5 font-mono text-xs transition-colors ${
                    localTrackingMode === 'HOLISTIC_543'
                      ? 'border-sky-500/50 bg-sky-500/15 text-sky-300'
                      : localTrackingMode === 'HANDS_AND_POSE'
                        ? 'border-violet-500/50 bg-violet-500/15 text-violet-300'
                        : 'border-zinc-800 bg-zinc-950 text-zinc-400 hover:text-zinc-200'
                  }`}
                >
                  LOCAL:{' '}
                  {localTrackingMode === 'HOLISTIC_543'
                    ? 'HOLISTIC 543'
                    : localTrackingMode === 'HANDS_AND_POSE'
                      ? 'HANDS+POSE'
                      : 'HANDS'}
                </button>

                {localTrackingMode === 'HOLISTIC_543' && (
                  <button
                    type="button"
                    onClick={() => setLocalShowRoi((prev) => !prev)}
                    aria-pressed={localShowRoi}
                    className={`h-8 rounded border px-2 font-mono text-xs transition-colors ${
                      localShowRoi
                        ? 'border-pink-500/50 bg-pink-500/15 text-pink-300'
                        : 'border-zinc-800 bg-zinc-950 text-zinc-400 hover:text-zinc-200'
                    }`}
                  >
                    ROI: {localShowRoi ? 'ON' : 'OFF'}
                  </button>
                )}
              </>
            )}

            <button
              type="button"
              onClick={() => setShowBodyPose((prev) => !prev)}
              aria-pressed={showBodyPose}
              className={`h-8 rounded border px-2.5 font-mono text-xs transition-colors ${
                showBodyPose
                  ? 'border-violet-500/40 bg-violet-500/15 text-violet-300'
                  : 'border-zinc-800 bg-zinc-950 text-zinc-400 hover:text-zinc-200'
              }`}
            >
              3D POSE: {showBodyPose ? 'ON' : 'OFF'}
            </button>

            <button
              type="button"
              onClick={() => setSmoothingEnabled((prev) => !prev)}
              aria-pressed={smoothingEnabled}
              className={`h-8 rounded border px-2.5 font-mono text-xs transition-colors ${
                smoothingEnabled
                  ? 'border-cyan-500/40 bg-cyan-500/15 text-cyan-300'
                  : 'border-zinc-800 bg-zinc-950 text-zinc-400 hover:text-zinc-200'
              }`}
            >
              1€ FILTER: {smoothingEnabled ? 'ON' : 'OFF'}
            </button>

            <button
              type="button"
              onClick={() => setResetSignal((n) => n + 1)}
              className="h-8 rounded border border-zinc-700 bg-zinc-900 px-2.5 font-mono text-xs text-zinc-200 transition-colors hover:border-zinc-500 hover:bg-zinc-800"
            >
              RESET SCENE
            </button>

            <button
              type="button"
              onClick={handleToggleLocalDetector}
              disabled={isStarting}
              className={`h-8 rounded border px-3.5 font-mono text-xs font-semibold transition-colors disabled:opacity-50 ${
                isRunning
                  ? 'border-rose-500/50 bg-rose-500/15 text-rose-300 hover:bg-rose-500/25'
                  : 'border-emerald-500/50 bg-emerald-500/15 text-emerald-300 hover:bg-emerald-500/25'
              }`}
            >
              {isStarting
                ? 'STARTING LOCAL...'
                : isRunning
                  ? 'LOCAL DETECTOR: ON'
                  : 'LOCAL DETECTOR: OFF'}
            </button>
          </div>
        </div>
      </header>

      {/* Workspace Body: full-height fixed 3D viewport + scrollable right inspector on desktop */}
      <main className="mx-auto w-full max-w-[1680px] flex-1 p-3 lg:p-4 grid grid-cols-1 lg:grid-cols-[1fr_360px] gap-3.5 lg:h-[calc(100vh-108px)] lg:overflow-hidden">
        {/* Left: Primary 3D Physics Stage + Collapsible Local 2D Camera PiP */}
        <section className="relative min-h-[500px] lg:min-h-0 lg:h-full overflow-hidden rounded-lg border border-zinc-800/85 bg-[#07090e] shadow-[0_0_0_1px_rgba(255,255,255,0.02)]">
          <Scene3D
            frameStream={frameStream}
            streamEntriesRef={streamEntriesRef}
            calibrationsRef={calibrationsRef}
            referenceCameraId={effectiveReferenceCameraId}
            sourceMode={sourceSelection.mode}
            debugCalibrationOverlay={debugCalibrationOverlay}
            showBodyPose={showBodyPose}
            triangulationEnabled={triangulationEnabled}
            ikEnabled={ikEnabled}
            undistortEnabled={undistortEnabled}
            temporalSyncRef={temporalSyncRef}
            phase13Settings={phase13Settings}
            phase14Settings={phase14Settings}
            boneCalibratorRef={boneCalibratorRef}
            fusedFrameRef={fusedFrameRef}
            sandboxSnapshotGetterRef={sandboxSnapshotGetterRef}
            sharedBridge={sharedRoomProps?.sharedBridge}
            isMirrored={isMirrored}
            videoAspect={videoAspect}
            smoothingEnabled={smoothingEnabled}
            resetSignal={resetSignal}
            onGrabStateChange={setGrabState}
          />

          {/* Top-left 3D Interaction & Active Source Pill */}
          <div className="pointer-events-none absolute left-3 top-3 flex flex-wrap items-center gap-2">
            <span
              className={`rounded border px-2.5 py-1 font-mono text-[11px] font-semibold backdrop-blur ${grabMeta.badgeClass}`}
            >
              GRAB: {grabState}
            </span>
            <span className="rounded border border-zinc-800 bg-zinc-950/85 px-2.5 py-1 font-mono text-[10px] text-zinc-300 backdrop-blur">
              FEED:{' '}
              <strong className="text-emerald-300">
                {isFusedMode
                  ? `FUSED (${fusedSummary.contributingCameras.length}/${fusedSummary.activeCameraCount} CAMS)`
                  : activeStreamEntry
                    ? activeStreamEntry.label
                    : 'NONE'}
              </strong>{' '}
              ({sourceSelection.mode})
            </span>
          </div>

          {/* Camera / Model Error Banner */}
          {cameraError && (
            <div className="absolute left-3 right-3 top-12 z-20 max-w-md rounded border border-rose-500/40 bg-rose-950/85 px-3.5 py-2.5 font-mono text-xs text-rose-200 backdrop-blur">
              <div className="font-semibold">LOCAL_CAMERA_ERROR</div>
              <div className="mt-0.5 text-rose-300">{cameraError}</div>
            </div>
          )}

          {/* Easy 1-Click Start Camera CTA when no camera is active */}
          {!isRunning && !isStarting && streams.length === 0 && (
            <div className="pointer-events-none absolute inset-0 z-10 flex items-center justify-center p-4">
              <div className="pointer-events-auto flex flex-col items-center gap-3 rounded-lg border border-zinc-700/80 bg-zinc-950/85 px-6 py-5 text-center font-mono shadow-2xl backdrop-blur">
                <div className="text-sm font-semibold text-zinc-100">
                  DulyaIndustry 3D Tracking
                </div>
                <div className="max-w-xs text-[11px] text-zinc-400">
                  กดปุ่มด้านล่างเพื่อเปิดกล้องและเริ่มใช้งานทันที ไม่ต้องสมัครหรือต่อเซิร์ฟเวอร์
                </div>
                <button
                  type="button"
                  onClick={handleToggleLocalDetector}
                  className="rounded-md border border-emerald-400/70 bg-emerald-500/20 px-5 py-2.5 text-xs font-bold tracking-wide text-emerald-200 shadow-lg transition hover:bg-emerald-500/35"
                >
                  ▶ เปิดกล้องเริ่มใช้งาน (START CAMERA)
                </button>
              </div>
            </div>
          )}

          {hud.modelError && (
            <div className="absolute right-3 top-3 z-20 max-w-sm rounded border border-rose-500/40 bg-zinc-950/90 px-3 py-2 font-mono text-xs text-rose-300">
              MODEL_LOAD_ERROR: {hud.modelError}
            </div>
          )}

          {/* Collapsible Local Detector PiP (visible when Local Detector is active; video stays mounted) */}
          <div
            className={
              isRunning || isStarting
                ? 'absolute bottom-3 left-3 z-10 overflow-hidden rounded border border-zinc-700/90 bg-zinc-950/90 shadow-xl backdrop-blur'
                : 'pointer-events-none absolute bottom-0 left-0 h-px w-px overflow-hidden opacity-0'
            }
          >
            <div className="flex items-center justify-between gap-4 border-b border-zinc-800 px-2.5 py-1.5">
              <span className="flex items-center gap-1.5 font-mono text-[10px] font-semibold uppercase tracking-wider text-zinc-300">
                <span
                  className={`inline-block h-1.5 w-1.5 rounded-full ${
                    isRunning ? 'bg-emerald-400' : 'bg-zinc-600'
                  }`}
                />
                <span>LOCAL DETECTOR PiP</span>
              </span>
              <button
                type="button"
                onClick={() => setPipOpen((prev) => !prev)}
                aria-expanded={pipOpen}
                className="rounded border border-zinc-700 bg-zinc-900 px-1.5 py-0.5 font-mono text-[10px] text-zinc-300 hover:border-zinc-500 hover:text-zinc-100"
              >
                {pipOpen ? 'HIDE' : 'SHOW'}
              </button>
            </div>

            <div
              className={
                pipOpen && (isRunning || isStarting)
                  ? 'relative aspect-[4/3] w-56 sm:w-64 bg-black'
                  : 'pointer-events-none h-px w-px overflow-hidden opacity-0'
              }
            >
              <video
                ref={videoRef}
                autoPlay
                playsInline
                muted
                className={`h-full w-full object-contain ${
                  isMirrored ? '-scale-x-100' : ''
                } ${isRunning ? 'opacity-100' : 'opacity-0'}`}
              />
              <canvas
                ref={canvasRef}
                className="pointer-events-none absolute inset-0 h-full w-full"
              />

              {pipOpen && !isRunning && (
                <div className="absolute inset-0 flex items-center justify-center p-3 text-center font-mono text-[10px] text-zinc-500">
                  {isStarting ? 'STARTING STREAM...' : 'LOCAL CAM OFF'}
                </div>
              )}
            </div>
          </div>

          {/* Desktop Keyboard Shortcut Hint Strip */}
          <div className="pointer-events-none hidden lg:flex absolute bottom-3 left-1/2 -translate-x-1/2 z-10 items-center gap-2.5 rounded-full border border-zinc-800/80 bg-[#0b0e14]/80 px-3 py-1 font-mono text-[10px] text-zinc-400 backdrop-blur-md">
            <span><kbd className="text-zinc-200">C</kbd> Cam</span>
            <span className="text-zinc-700">·</span>
            <span><kbd className="text-zinc-200">R</kbd> Reset</span>
            <span className="text-zinc-700">·</span>
            <span><kbd className="text-zinc-200">M</kbd> Mirror</span>
            <span className="text-zinc-700">·</span>
            <span><kbd className="text-zinc-200">F</kbd> Filter</span>
            <span className="text-zinc-700">·</span>
            <span><kbd className="text-zinc-200">P</kbd> Pose</span>
            <span className="text-zinc-700">·</span>
            <span><kbd className="text-zinc-200">H</kbd> PiP</span>
          </div>
        </section>

        {/* Right: Independently Scrollable Pro Inspector Sidebar */}
        <aside className="flex flex-col gap-3.5 lg:h-full lg:overflow-y-auto lg:pr-1">
          {sharedRoomProps && (
            <SharedRoomPanel
              canConnectSharedRoom={sharedRoomProps.canConnectSharedRoom}
              roomState={sharedRoomProps.roomState}
              inSharedRoom={sharedRoomProps.inSharedRoom}
              isHost={sharedRoomProps.isHost}
              myAccountId={sharedRoomProps.myAccountId}
              busy={sharedRoomProps.busy}
              error={sharedRoomProps.error}
              onClearError={sharedRoomProps.onClearError}
              onCreateRoom={sharedRoomProps.onCreateRoom}
              onJoinRoom={sharedRoomProps.onJoinRoom}
              onLeaveRoom={sharedRoomProps.onLeaveRoom}
            />
          )}

          <CameraStreamsPanel
            streams={streams}
            activeSourceCameraId={activeSourceCameraId}
            contributingCameras={fusedSummary.contributingCameras}
            sourceSelection={sourceSelection}
            onSelectSource={onSelectSource}
            localDetectorEnabled={isRunning || isStarting}
            onToggleLocalDetector={handleToggleLocalDetector}
          />

          <CalibrationPanel
            streams={streams}
            streamEntriesRef={streamEntriesRef}
            referenceCameraId={effectiveReferenceCameraId}
            onChangeReferenceCamera={handleChangeReferenceCamera}
            calibrations={calibrations}
            contributingCameras={fusedSummary.contributingCameras}
            meanTriangulationErrorMeters={
              fusedSummary.meanTriangulationErrorMeters
            }
            triangulationEnabled={triangulationEnabled}
            onToggleTriangulation={() =>
              setTriangulationEnabled((prev) => !prev)
            }
            ikEnabled={ikEnabled}
            onToggleIK={() => setIkEnabled((prev) => !prev)}
            undistortEnabled={undistortEnabled}
            onToggleUndistort={() => setUndistortEnabled((prev) => !prev)}
            phase13Settings={phase13Settings}
            onUpdatePhase13Settings={setPhase13Settings}
            syncTelemetry={fusedSummary.syncTelemetry}
            phase14Settings={phase14Settings}
            onUpdatePhase14Settings={setPhase14Settings}
            boneCaptureStatus={boneCaptureStatus}
            boneLengthDriftMm={boneLengthDriftMm}
            onStartTPoseCalibrate={() => {
              boneCalibratorRef.current.startCapture(performance.now());
              setBoneCaptureStatus(
                boneCalibratorRef.current.getStatus(performance.now())
              );
            }}
            onResetBoneProfile={() => {
              const def = boneCalibratorRef.current.resetProfile();
              setPhase14Settings((prev) => ({ ...prev, boneProfile: def }));
              setBoneCaptureStatus(null);
            }}
            onSnapFloorToFeet={() => {
              const pose = fusedFrameRef.current?.pose3D;
              if (!pose) return;
              const updated = boneCalibratorRef.current.snapFloorToFeet(
                pose.landmarks3D
              );
              setPhase14Settings((prev) => ({ ...prev, boneProfile: updated }));
            }}
            onSetFloorY={(fy) => {
              const updated = boneCalibratorRef.current.setFloorY(fy);
              setPhase14Settings((prev) => ({ ...prev, boneProfile: updated }));
            }}
            onTriggerGroupCharucoBaScan={onTriggerGroupCharucoBaScan}
            latestRemoteCharucoObs={latestRemoteCharucoObs}
            localVideoRef={videoRef}
            localCameraRunning={isRunning}
            onLocalMarkerCorners={(corners) => {
              localMarkerCornersRef.current = corners;
            }}
            onTriggerGroupMarkerScan={onTriggerGroupMarkerScan}
            onSaveArucoCalibration={handleSaveArucoCalibration}
            sourceSelection={sourceSelection}
            onSelectSource={onSelectSource}
            debugOverlay={debugCalibrationOverlay}
            onToggleDebugOverlay={() =>
              setDebugCalibrationOverlay((prev) => !prev)
            }
            videoAspect={videoAspect}
            onSaveCalibrations={handleSaveCalibrations}
            onUpdateCameraTrim={handleUpdateCameraTrim}
            onResetCameraCalibration={handleResetCameraCalibration}
            onClearAllCalibrations={handleClearAllCalibrations}
          />

          {/* Performance & Interaction HUD */}
          <section className="rounded border border-zinc-800 bg-zinc-900/50 p-3.5">
            <div className="mb-3 flex items-center justify-between border-b border-zinc-800 pb-2">
              <h2 className="font-mono text-[11px] font-semibold uppercase tracking-wider text-zinc-400">
                Display & Local Diagnostics
              </h2>
              <button
                type="button"
                onClick={() => setResetSignal((n) => n + 1)}
                className="rounded border border-zinc-700 bg-zinc-950 px-2 py-0.5 font-mono text-[10px] text-zinc-300 hover:border-zinc-500 hover:text-zinc-100"
              >
                RESET SCENE
              </button>
            </div>

            <div className="grid grid-cols-2 gap-2.5 font-mono">
              <div className="rounded border border-zinc-800/90 bg-zinc-950 p-2.5">
                <div className="text-[10px] text-zinc-500">ACTIVE FEED FPS</div>
                <div className="mt-0.5 text-lg font-semibold text-zinc-100">
                  {activeStreamEntry ? activeStreamEntry.fps : '—'}
                </div>
              </div>

              <div className="rounded border border-zinc-800/90 bg-zinc-950 p-2.5">
                <div className="text-[10px] text-zinc-500">FEED LATENCY</div>
                <div className="mt-0.5 text-lg font-semibold text-zinc-100">
                  {activeStreamEntry
                    ? activeStreamEntry.isLocal
                      ? '0 ms'
                      : `${activeStreamEntry.latencyMs.toFixed(1)} ms`
                    : '—'}
                </div>
              </div>

              <div className="rounded border border-zinc-800/90 bg-zinc-950 p-2.5">
                <div className="text-[10px] text-zinc-500">ACTIVE HANDS</div>
                <div className="mt-0.5 text-lg font-semibold text-emerald-400">
                  {isFusedMode
                    ? `${fusedSummary.handCount} / 2`
                    : activeStreamEntry
                      ? `${activeStreamEntry.handCount} / 2`
                      : '0 / 2'}
                </div>
              </div>

              <div className="rounded border border-zinc-800/90 bg-zinc-950 p-2.5">
                <div className="text-[10px] text-zinc-500">GRAB STATE</div>
                <div className={`mt-0.5 text-sm font-semibold ${grabMeta.textClass}`}>
                  {grabState}
                </div>
              </div>
            </div>

            <dl className="mt-3 space-y-1.5 border-t border-zinc-800 pt-2.5 font-mono text-[11px]">
              <div className="flex justify-between gap-2">
                <dt className="text-zinc-500">NET RX PAYLOAD</dt>
                <dd className="text-emerald-300">
                  {rxTelemetry.bytesPerFrame > 0
                    ? `${rxTelemetry.bytesPerFrame} B/f · ${rxTelemetry.bandwidthKBps.toFixed(1)} KB/s`
                    : '0 B/f · 0.0 KB/s'}
                </dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt className="text-zinc-500">LOCAL INFERENCE</dt>
                <dd className="text-zinc-300">
                  {isRunning
                    ? `${hud.fps} fps · ${hud.latencyMs.toFixed(1)} ms`
                    : 'OFF'}
                </dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt className="text-zinc-500">ONE-EURO FILTER</dt>
                <dd className="text-zinc-300">
                  {smoothingEnabled ? 'ENABLED' : 'BYPASSED'}
                </dd>
              </div>
            </dl>
          </section>

          {/* Collapsible HandFramePacket Raw JSON Inspector */}
          <section className="flex flex-1 flex-col rounded border border-zinc-800 bg-zinc-900/50">
            <div className="flex items-center justify-between border-b border-zinc-800 px-3.5 py-2.5">
              <button
                type="button"
                onClick={() => setInspectorOpen((prev) => !prev)}
                aria-expanded={inspectorOpen}
                className="flex items-center gap-2 font-mono text-[11px] font-semibold uppercase tracking-wider text-zinc-300 hover:text-zinc-100"
              >
                <span className="text-zinc-500">
                  {inspectorOpen ? '▼' : '▶'}
                </span>
                <span>
                  {isFusedMode ? 'FusedHandFrame JSON' : 'HandFramePacket JSON'}
                </span>
              </button>

              {inspectorOpen && (
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() =>
                      setInspectorTab((t) =>
                        t === 'FRAME' ? 'SANDBOX' : 'FRAME'
                      )
                    }
                    className="rounded border border-cyan-500/40 bg-cyan-500/10 px-2 py-0.5 font-mono text-[10px] text-cyan-300 hover:bg-cyan-500/20"
                  >
                    {inspectorTab === 'SANDBOX' ? 'SANDBOX SNAP' : 'HAND FRAME'}
                  </button>
                  <button
                    type="button"
                    onClick={() => setInspectorPaused((p) => !p)}
                    className={`rounded border px-2 py-0.5 font-mono text-[10px] ${
                      inspectorPaused
                        ? 'border-amber-500/40 bg-amber-500/15 text-amber-300'
                        : 'border-zinc-700 bg-zinc-950 text-zinc-300 hover:border-zinc-600'
                    }`}
                  >
                    {inspectorPaused ? 'RESUME' : 'PAUSE'}
                  </button>
                  <button
                    type="button"
                    onClick={() => void handleCopyJson()}
                    className="rounded border border-zinc-700 bg-zinc-950 px-2 py-0.5 font-mono text-[10px] text-zinc-300 hover:border-zinc-600"
                  >
                    {copied ? 'COPIED' : 'COPY'}
                  </button>
                </div>
              )}
            </div>

            {inspectorOpen ? (
              <pre className="max-h-[360px] flex-1 overflow-auto bg-zinc-950 p-3 font-mono text-[11px] leading-relaxed text-zinc-300">
                {sampledJson}
              </pre>
            ) : (
              <div className="px-3.5 py-3 font-mono text-[11px] text-zinc-500">
                Collapsed (5 Hz sampled readout paused to preserve frame budget).
              </div>
            )}
          </section>
        </aside>
      </main>
    </div>
  );
}

function loadStoredAuth(): AuthSession | null {
  try {
    const raw = window.sessionStorage.getItem(AUTH_STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as AuthSession;
    if (parsed?.token && parsed?.account?.accountId && parsed?.account?.username) {
      return parsed;
    }
    return null;
  } catch {
    return null;
  }
}

export default function App(props: AppProps) {
  const [authSession, setAuthSession] = useState<AuthSession | null>(() =>
    loadStoredAuth()
  );
  const [activeGroupCode, setActiveGroupCode] = useState<string | null>(() =>
    window.sessionStorage.getItem(GROUP_CODE_STORAGE_KEY)
  );
  const [groupState, setGroupState] = useState<GroupState | null>(null);
  const [restoringGroup, setRestoringGroup] = useState<boolean>(() =>
    Boolean(loadStoredAuth() && window.sessionStorage.getItem(GROUP_CODE_STORAGE_KEY))
  );
  const [soloMode, setSoloMode] = useState<boolean>(() => {
    if (typeof window === 'undefined') return true;
    const params = new URLSearchParams(window.location.search);
    if (params.get('solo') === '0' || params.get('group')) return false;
    const hasSavedGroup = Boolean(
      loadStoredAuth() && window.sessionStorage.getItem(GROUP_CODE_STORAGE_KEY)
    );
    return !hasSavedGroup;
  });
  const [socketConnected, setSocketConnected] = useState(false);
  const [socketConn, setSocketConn] = useState<GroupSocketConnection | null>(
    null
  );
  const [codeCopied, setCodeCopied] = useState(false);
  const [inviteCopied, setInviteCopied] = useState(false);
  const [roleBusy, setRoleBusy] = useState(false);
  const [roleNotice, setRoleNotice] = useState<string | null>(null);
  const [remoteMarkerPoseEvent, setRemoteMarkerPoseEvent] =
    useState<RemoteMarkerPoseEvent | null>(null);
  const [detectorMarkerScanSignal, setDetectorMarkerScanSignal] =
    useState<DetectorMarkerScanSignal | null>(null);
  const [latestRemoteCharucoObs, setLatestRemoteCharucoObs] = useState<
    (CharucoObsPayload & { seq: number }) | null
  >(null);
  const [charucoBaScanSignal, setCharucoBaScanSignal] = useState<
    (CharucoBaStartRequest & { seq: number }) | null
  >(null);

  const socketConnRef = useRef<GroupSocketConnection | null>(null);

  const currentAccountId = authSession?.account.accountId ?? null;
  const activeRole: GroupRole = soloMode
    ? 'DISPLAY'
    : currentAccountId &&
        groupState &&
        groupState.displayAccountId === currentAccountId
      ? 'DISPLAY'
      : 'DETECTOR';

  const sharedRoom = useSharedRoom(
    socketConn?.rawSocket ?? null,
    activeRole === 'DISPLAY' && !soloMode && Boolean(socketConnected),
    currentAccountId
  );

  const {
    streamEntriesRef,
    temporalSyncRef,
    displayFrameStream,
    streamsSnapshot,
    activeSourceCameraId,
    sourceSelection,
    setSourceSelection,
    streamRateHz,
    setStreamRateHz,
    transportCodec,
    setTransportCodec,
    forceRelay,
    setForceRelay,
    retryP2P,
    detectorMetrics,
    displayRxTelemetry,
    ingestDetectorFrame,
    ingestLocalDisplayFrame,
    removeLocalDisplayStream,
    triggerGroupMarkerScan,
    sendDetectorMarkerPose,
    triggerGroupCharucoBaScan,
    sendDetectorCharucoObs,
  } = useTrackingStream({
    role: activeRole,
    socketConn,
    socketConnected,
    hasDisplayInGroup: soloMode || Boolean(groupState?.displayAccountId),
    onRemoteMarkerPose: (pose) => {
      setRemoteMarkerPoseEvent((prev) => ({
        seq: (prev?.seq ?? 0) + 1,
        pose,
      }));
    },
    onStartMarkerScanRequest: (req) => {
      setDetectorMarkerScanSignal((prev) => ({
        seq: (prev?.seq ?? 0) + 1,
        markerSizeMeters: req.markerSizeMeters,
        durationMs: req.durationMs,
      }));
    },
    onRemoteCharucoObs: (obs) => {
      setLatestRemoteCharucoObs((prev) => ({
        ...obs,
        seq: (prev?.seq ?? 0) + 1,
      }));
    },
    onStartCharucoBaRequest: (req) => {
      setCharucoBaScanSignal((prev) => ({
        ...req,
        seq: (prev?.seq ?? 0) + 1,
      }));
    },
  });

  const persistAuth = (session: AuthSession | null) => {
    setAuthSession(session);
    if (session) {
      window.sessionStorage.setItem(AUTH_STORAGE_KEY, JSON.stringify(session));
    } else {
      window.sessionStorage.removeItem(AUTH_STORAGE_KEY);
    }
  };

  const persistGroupCode = (code: string | null) => {
    setActiveGroupCode(code);
    if (code) {
      window.sessionStorage.setItem(GROUP_CODE_STORAGE_KEY, code);
    } else {
      window.sessionStorage.removeItem(GROUP_CODE_STORAGE_KEY);
    }
  };

  // Restore group membership across browser refresh (reclaims DISPLAY within 10s grace window)
  useEffect(() => {
    if (!restoringGroup) return;
    if (!authSession || !activeGroupCode) {
      setRestoringGroup(false);
      return;
    }

    let cancelled = false;
    void (async () => {
      try {
        const restored = await fetchGroupSession(
          authSession.token,
          activeGroupCode
        );
        if (!cancelled) {
          setGroupState(restored);
        }
      } catch (err) {
        if (!cancelled) {
          persistGroupCode(null);
          setGroupState(null);
          if (err instanceof GroupApiError && err.status === 401) {
            persistAuth(null);
          }
        }
      } finally {
        if (!cancelled) {
          setRestoringGroup(false);
        }
      }
    })();

    return () => {
      cancelled = true;
    };
  }, [activeGroupCode, authSession, restoringGroup]);

  // Connect Socket.IO room presence when inside an active group
  useEffect(() => {
    if (!authSession || !activeGroupCode || restoringGroup) {
      return;
    }

    const conn = connectGroupSocket(authSession.token, activeGroupCode, {
      onGroupState: (nextState) => {
        setGroupState(nextState);
        setRoleNotice(null);
      },
      onConnectionChange: (connected) => {
        setSocketConnected(connected);
      },
      onAuthOrMembershipError: (reason) => {
        setSocketConnected(false);
        if (reason === 'UNAUTHORIZED') {
          persistGroupCode(null);
          setGroupState(null);
          persistAuth(null);
        } else {
          setRoleNotice('การเชื่อมต่อกลุ่มหลุดชั่วคราว กำลังพยายามเชื่อมต่อใหม่...');
        }
      },
    });

    socketConnRef.current = conn;
    setSocketConn(conn);

    return () => {
      conn.disconnect();
      socketConnRef.current = null;
      setSocketConn(null);
      setSocketConnected(false);
    };
  }, [activeGroupCode, authSession, restoringGroup]);

  const handleEnteredGroup = (group: GroupState) => {
    setGroupState(group);
    persistGroupCode(group.groupCode);
    setRoleNotice(null);
  };

  const handleLeaveGroup = async () => {
    if (socketConnRef.current) {
      await socketConnRef.current.leaveGroup();
      socketConnRef.current = null;
    }
    setSocketConn(null);
    persistGroupCode(null);
    setGroupState(null);
    setSocketConnected(false);
    setRoleNotice(null);
  };

  const handleSignOut = () => {
    void handleLeaveGroup();
    persistAuth(null);
  };

  const handleClaimDisplay = async () => {
    if (!socketConnRef.current || roleBusy) return;
    setRoleBusy(true);
    setRoleNotice(null);
    const res = await socketConnRef.current.claimDisplay();
    if (!res.ok) {
      setRoleNotice(
        res.code === 'DISPLAY_SLOT_TAKEN'
          ? 'Display slot was just claimed by another member.'
          : 'Unable to claim Display role.'
      );
    }
    setRoleBusy(false);
  };

  const handleReleaseDisplay = async () => {
    if (!socketConnRef.current || roleBusy) return;
    setRoleBusy(true);
    setRoleNotice(null);
    await socketConnRef.current.releaseDisplay();
    setRoleBusy(false);
  };

  const handleCopyGroupCode = async () => {
    if (!groupState) return;
    try {
      await navigator.clipboard.writeText(groupState.groupCode);
      setCodeCopied(true);
      window.setTimeout(() => setCodeCopied(false), 1200);
    } catch {
      // Clipboard blocked
    }
  };

  const handleCopyInviteLink = async () => {
    if (!groupState) return;
    try {
      const url = new URL(window.location.href);
      url.searchParams.delete('solo');
      url.searchParams.set('group', groupState.groupCode);
      const customSrv = getCustomServerUrl();
      if (customSrv) {
        url.searchParams.set('server', customSrv);
      }
      await navigator.clipboard.writeText(url.toString());
      setInviteCopied(true);
      window.setTimeout(() => setInviteCopied(false), 1500);
    } catch {
      // Clipboard blocked
    }
  };

  const isInsecureContext =
    typeof window !== 'undefined' && !window.isSecureContext;

  const insecureBanner = isInsecureContext ? (
    <div className="border-b border-amber-500/40 bg-amber-950/80 px-4 py-2 text-center font-mono text-xs text-amber-200">
      <strong>HTTPS REQUIRED FOR CAMERA ACCESS:</strong> This page is loaded over
      an insecure origin (<code className="text-amber-100">{window.location.origin}</code>).
      Browsers block <code className="text-amber-100">getUserMedia</code> outside{' '}
      <code className="text-amber-100">HTTPS</code> or{' '}
      <code className="text-amber-100">localhost</code>. Use HTTPS (e.g., Cloudflare
      Tunnel) for mobile devices.
    </div>
  ) : null;

  if (soloMode) {
    return (
      <ErrorBoundary>
      <div className="min-h-screen bg-zinc-950 text-zinc-100 flex flex-col">
        {insecureBanner}
        <div className="border-b border-zinc-800 bg-zinc-950 px-4 py-2">
          <div className="mx-auto max-w-7xl flex flex-wrap items-center justify-between gap-2.5 font-mono text-xs">
            <div className="flex flex-wrap items-center gap-2.5">
              <span className="flex items-center gap-1.5 text-emerald-300 font-semibold">
                <span className="inline-block h-2 w-2 rounded-full bg-emerald-400" />
                <span>DulyaIndustry · SOLO MODE (ไม่ต้องต่อเซิร์ฟเวอร์)</span>
              </span>
            </div>

            <button
              type="button"
              onClick={() => {
                removeLocalDisplayStream();
                setSoloMode(false);
              }}
              className="rounded border border-cyan-500/50 bg-cyan-500/15 px-2.5 py-1 text-[11px] font-semibold text-cyan-300 hover:bg-cyan-500/25"
            >
              เชื่อมต่อหลายเครื่อง / มือถือ →
            </button>
          </div>
        </div>

        <TrackingWorkspace
          groupCode="SOLO_LOCAL"
          streamEntriesRef={streamEntriesRef}
          temporalSyncRef={temporalSyncRef}
          frameStream={displayFrameStream}
          onFramePacket={props.onFramePacket}
          streams={streamsSnapshot}
          activeSourceCameraId={activeSourceCameraId}
          sourceSelection={sourceSelection}
          onSelectSource={setSourceSelection}
          rxTelemetry={displayRxTelemetry}
          onLocalDisplayFrame={ingestLocalDisplayFrame}
          onRemoveLocalDisplayStream={removeLocalDisplayStream}
        />
      </div>
      </ErrorBoundary>
    );
  }

  if (restoringGroup) {
    return (
      <div className="min-h-screen bg-zinc-950 text-zinc-400 flex flex-col">
        {insecureBanner}
        <div className="flex-1 flex items-center justify-center font-mono text-xs">
          RECONNECTING TO GROUP SESSION...
        </div>
      </div>
    );
  }

  if (!authSession || !groupState || !activeGroupCode) {
    return (
      <div className="min-h-screen bg-zinc-950 flex flex-col">
        {insecureBanner}
        <GroupLobby
          authSession={authSession}
          onAuthenticated={persistAuth}
          onSignOut={handleSignOut}
          onEnteredGroup={handleEnteredGroup}
          onStartSoloMode={() => setSoloMode(true)}
        />
      </div>
    );
  }

  const myAccountId = authSession.account.accountId;
  const myRole: GroupRole =
    groupState.displayAccountId === myAccountId ? 'DISPLAY' : 'DETECTOR';

  const onlineMembers = groupState.members.filter((m) => m.online);
  const onlineDisplays = onlineMembers.filter(
    (m) => m.accountId === groupState.displayAccountId
  ).length;
  const onlineDetectors = onlineMembers.filter(
    (m) => m.accountId !== groupState.displayAccountId
  ).length;
  const displayInGrace =
    groupState.displayAccountId !== null && onlineDisplays === 0;

  return (
    <div className="min-h-screen bg-zinc-950 text-zinc-100 flex flex-col">
      {insecureBanner}
      {/* Phase 3 Group Status & Role Lock Top Bar */}
      <div className="border-b border-zinc-800 bg-zinc-950 px-4 py-2">
        <div className="mx-auto max-w-7xl flex flex-wrap items-center justify-between gap-2.5 font-mono text-xs">
          <div className="flex flex-wrap items-center gap-2.5">
            <span className="flex items-center gap-1.5 text-zinc-300">
              <span
                className={`inline-block h-2 w-2 rounded-full ${
                  socketConnected ? 'bg-emerald-400' : 'bg-amber-400'
                }`}
                title={socketConnected ? 'Socket connected' : 'Reconnecting'}
              />
              <strong className="text-zinc-100">{groupState.name}</strong>
            </span>

            <div className="flex items-center rounded border border-zinc-700 bg-zinc-900">
              <span className="px-2 py-0.5 text-[11px] tracking-widest text-zinc-200">
                CODE: <strong>{groupState.groupCode}</strong>
              </span>
              <button
                type="button"
                onClick={() => void handleCopyGroupCode()}
                className="border-l border-zinc-700 px-2 py-0.5 text-[10px] text-zinc-300 hover:bg-zinc-800 hover:text-zinc-100"
              >
                {codeCopied ? 'COPIED' : 'COPY'}
              </button>
              <button
                type="button"
                onClick={() => void handleCopyInviteLink()}
                className="border-l border-zinc-700 px-2 py-0.5 text-[10px] text-cyan-300 hover:bg-zinc-800 hover:text-cyan-200"
              >
                {inviteCopied ? 'LINK COPIED' : 'SHARE LINK'}
              </button>
            </div>

            <span
              className={`rounded border px-2 py-0.5 text-[11px] font-semibold ${
                myRole === 'DISPLAY'
                  ? 'border-amber-500/50 bg-amber-500/15 text-amber-300'
                  : 'border-cyan-500/50 bg-cyan-500/15 text-cyan-300'
              }`}
            >
              ROLE: {myRole} ({authSession.account.username})
            </span>

            <span className="rounded border border-zinc-800 bg-zinc-900/80 px-2.5 py-0.5 text-[11px] text-zinc-300">
              {onlineDisplays} Display
              {displayInGrace ? ' (10s grace)' : ''} | {onlineDetectors}{' '}
              {onlineDetectors === 1 ? 'Detector' : 'Detectors'}
            </span>

            {roleNotice && (
              <span className="text-[11px] text-rose-300">{roleNotice}</span>
            )}
          </div>

          <div className="flex items-center gap-2">
            {myRole === 'DISPLAY' && (
              <button
                type="button"
                disabled={roleBusy || !socketConnected}
                onClick={() => void handleReleaseDisplay()}
                className="rounded border border-amber-500/40 bg-amber-500/10 px-2.5 py-1 text-[11px] text-amber-300 hover:bg-amber-500/20 disabled:opacity-50"
              >
                RELEASE DISPLAY
              </button>
            )}

            {myRole === 'DETECTOR' && groupState.displayAccountId === null && (
              <button
                type="button"
                disabled={roleBusy || !socketConnected}
                onClick={() => void handleClaimDisplay()}
                className="rounded border border-emerald-500/50 bg-emerald-500/15 px-2.5 py-1 text-[11px] font-semibold text-emerald-300 hover:bg-emerald-500/25 disabled:opacity-50"
              >
                CLAIM DISPLAY
              </button>
            )}

            <button
              type="button"
              onClick={() => void handleLeaveGroup()}
              className="rounded border border-zinc-700 bg-zinc-900 px-2.5 py-1 text-[11px] text-zinc-300 hover:border-rose-500/50 hover:text-rose-300"
            >
              LEAVE GROUP
            </button>
          </div>
        </div>
      </div>

      {/* Role-Specific Workspace: DISPLAY (3D + Multi-Camera Streams) vs DETECTOR (2D Uplink Only) */}
      {myRole === 'DISPLAY' ? (
        <TrackingWorkspace
          groupCode={groupState.groupCode}
          streamEntriesRef={streamEntriesRef}
          temporalSyncRef={temporalSyncRef}
          frameStream={displayFrameStream}
          onFramePacket={props.onFramePacket}
          streams={streamsSnapshot}
          activeSourceCameraId={activeSourceCameraId}
          sourceSelection={sourceSelection}
          onSelectSource={setSourceSelection}
          rxTelemetry={displayRxTelemetry}
          remoteMarkerPoseEvent={remoteMarkerPoseEvent}
          onTriggerGroupMarkerScan={triggerGroupMarkerScan}
          latestRemoteCharucoObs={latestRemoteCharucoObs}
          onTriggerGroupCharucoBaScan={triggerGroupCharucoBaScan}
          onLocalDisplayFrame={ingestLocalDisplayFrame}
          onRemoveLocalDisplayStream={removeLocalDisplayStream}
          sharedRoomProps={{
            canConnectSharedRoom: socketConnected && myRole === 'DISPLAY',
            roomState: sharedRoom.roomState,
            inSharedRoom: sharedRoom.inSharedRoom,
            isHost: sharedRoom.isHost,
            myAccountId: currentAccountId,
            busy: sharedRoom.busy,
            error: sharedRoom.error,
            onClearError: sharedRoom.clearError,
            onCreateRoom: sharedRoom.createRoom,
            onJoinRoom: sharedRoom.joinRoom,
            onLeaveRoom: sharedRoom.leaveRoom,
            sharedBridge: sharedRoom.sharedBridge,
          }}
        />
      ) : (
        <DetectorWorkspace
          socketConnected={socketConnected}
          hasDisplayInGroup={Boolean(groupState.displayAccountId)}
          streamRateHz={streamRateHz}
          onChangeStreamRateHz={setStreamRateHz}
          transportCodec={transportCodec}
          onChangeTransportCodec={setTransportCodec}
          forceRelay={forceRelay}
          onToggleForceRelay={setForceRelay}
          onRetryP2P={retryP2P}
          txMetrics={detectorMetrics}
          markerScanSignal={detectorMarkerScanSignal}
          onSendMarkerPose={sendDetectorMarkerPose}
          charucoBaScanSignal={charucoBaScanSignal}
          onSendCharucoObs={sendDetectorCharucoObs}
          onDetectorFrame={ingestDetectorFrame}
        />
      )}
    </div>
  );
}

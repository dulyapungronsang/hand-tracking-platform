import { useCallback, useEffect, useRef, useState } from 'react';
import type {
  CharucoBaStartRequest,
  CharucoObsPayload,
  GroupSocketConnection,
  MarkerCalibrationPosePayload,
  MarkerCalibrationRequest,
} from '../services/socketClient';
import {
  DetectorWebRtcSender,
  DisplayWebRtcReceiver,
} from '../services/webrtcTransport';
import type { GroupRole } from '../types/group';
import type {
  CameraStreamEntry,
  DetectorTransmitMetrics,
  DetectorTransportState,
  DisplayReceiveTelemetry,
  RelayedHandFramePacket,
  SourceSelection,
  StreamRateHz,
  StreamTransport,
  TransportCodec,
} from '../types/stream';
import type { HandFramePacket, HandFrameStream } from '../types/tracking';
import {
  decodeFrameBinary,
  encodeFrameBinary,
} from '../utils/binaryCodec';
import { createHandFrameStream } from '../vision/handTracker';
import { TemporalSyncBuffer } from '../vision/temporalSync';

export const LOCAL_DISPLAY_CAMERA_ID = 'local-display';
const STALE_TIMEOUT_MS = 1500;
const AUTO_SWITCH_HYSTERESIS_MS = 250;
const IDLE_HEARTBEAT_INTERVAL_MS = 1000; // 1 Hz idle keep-alive
const PING_INTERVAL_MS = 3000; // RTT probe every 3s
const HUD_COMMIT_INTERVAL_MS = 200; // 5 Hz React HUD refresh

interface InternalStreamRecord {
  entry: CameraStreamEntry;
  frameCountWindow: number;
  windowStartMs: number;
}

export interface UseTrackingStreamOptions {
  role: GroupRole;
  socketConn: GroupSocketConnection | null;
  socketConnected: boolean;
  hasDisplayInGroup: boolean;
  onRemoteMarkerPose?: (pose: MarkerCalibrationPosePayload) => void;
  onStartMarkerScanRequest?: (req: MarkerCalibrationRequest) => void;
  onStartCharucoBaRequest?: (req: CharucoBaStartRequest) => void;
  onRemoteCharucoObs?: (obs: CharucoObsPayload) => void;
}

export interface UseTrackingStreamResult {
  /** Ref-backed Map<string, CameraStreamEntry> for direct zero-rerender fusion & calibration */
  streamEntriesRef: React.MutableRefObject<Map<string, CameraStreamEntry>>;
  /** Phase 13: Ref-backed NTP-lite clock offset estimator + ring-buffer synchronizer */
  temporalSyncRef: React.MutableRefObject<TemporalSyncBuffer>;
  /** Decoupled HandFrameStream routed into Scene3D on the Display client (AUTO/MANUAL modes) */
  displayFrameStream: HandFrameStream;
  /** Throttled (~5 Hz) list of connected camera streams for CameraStreamsPanel */
  streamsSnapshot: CameraStreamEntry[];
  /** Currently active cameraId feeding Scene3D */
  activeSourceCameraId: string | null;
  /** Current source routing policy ('AUTO' or manual lock) */
  sourceSelection: SourceSelection;
  setSourceSelection: (next: SourceSelection) => void;
  /** Detector outgoing rate cap (12, 15, 20, or 30 Hz) */
  streamRateHz: StreamRateHz;
  setStreamRateHz: (hz: StreamRateHz) => void;
  /** Transport wire codec ('BINARY' default vs 'JSON' fallback) */
  transportCodec: TransportCodec;
  setTransportCodec: (codec: TransportCodec) => void;
  /** Force Socket.IO relay on Detector for instant A/B latency comparison vs WebRTC P2P */
  forceRelay: boolean;
  setForceRelay: (force: boolean) => void;
  /** Manually re-trigger WebRTC P2P handshake when fallback is active */
  retryP2P: () => void;
  /** Throttled (~5 Hz) Detector transmit telemetry */
  detectorMetrics: DetectorTransmitMetrics;
  /** Throttled (~5 Hz) Display incoming network payload telemetry */
  displayRxTelemetry: DisplayReceiveTelemetry;
  /** Called inside Detector rAF loop on each local inference (optional dynamicRateCapHz override for adaptive throttling) */
  ingestDetectorFrame: (
    packet: HandFramePacket,
    isMirrored: boolean,
    dynamicRateCapHz?: number,
    sendFullFaceMesh?: boolean
  ) => void;
  /** Called inside Display rAF loop when Display's optional Local Detector is active */
  ingestLocalDisplayFrame: (packet: HandFramePacket, isMirrored: boolean) => void;
  /** Immediately removes Display's local camera entry when toggled off */
  removeLocalDisplayStream: () => void;
  /** Display -> broadcast 2s local ArUco table marker scan trigger to all group Detectors */
  triggerGroupMarkerScan: (markerSizeMeters: number, durationMs?: number) => void;
  /** Detector -> unicast solved compact CameraCalibrationPose (~150B JSON) to active Display */
  sendDetectorMarkerPose: (pose: MarkerCalibrationPosePayload) => void;
  /** Display -> broadcast 4s multi-camera ChArUco Bundle Adjustment scan trigger */
  triggerGroupCharucoBaScan: (
    squareSizeMeters: number,
    markerSizeMeters: number,
    durationMs?: number
  ) => void;
  /** Detector -> send sparse 2D ChArUco corners + LensProfile to active Display */
  sendDetectorCharucoObs: (obs: CharucoObsPayload) => void;
}

function computeAvgConfidence(packet: HandFramePacket): number {
  if (packet.hands.length === 0) return 0;
  let sum = 0;
  for (let i = 0; i < packet.hands.length; i++) {
    sum += packet.hands[i].score;
  }
  return sum / packet.hands.length;
}

export function useTrackingStream({
  role,
  socketConn,
  socketConnected,
  hasDisplayInGroup,
  onRemoteMarkerPose,
  onStartMarkerScanRequest,
  onStartCharucoBaRequest,
  onRemoteCharucoObs,
}: UseTrackingStreamOptions): UseTrackingStreamResult {
  const displayStreamRef = useRef<HandFrameStream | null>(null);
  if (!displayStreamRef.current) {
    displayStreamRef.current = createHandFrameStream();
  }
  const displayFrameStream = displayStreamRef.current;

  // Ref-based stream registry (zero per-frame React state updates)
  const streamsMapRef = useRef<Map<string, InternalStreamRecord>>(new Map());
  const streamEntriesRef = useRef<Map<string, CameraStreamEntry>>(new Map());
  const temporalSyncRef = useRef<TemporalSyncBuffer>(new TemporalSyncBuffer());
  const relaySocketIdByCameraRef = useRef<Map<string, string>>(new Map());
  const lastDetectorCameraIdRef = useRef<string>('default');
  const activeCameraIdRef = useRef<string | null>(null);
  const hysteresisRef = useRef<{
    candidateId: string | null;
    sinceMs: number;
  }>({ candidateId: null, sinceMs: 0 });

  const [sourceSelection, setSourceSelectionState] = useState<SourceSelection>({
    mode: 'AUTO',
  });
  const sourceSelectionRef = useRef<SourceSelection>(sourceSelection);
  sourceSelectionRef.current = sourceSelection;

  const [streamRateHz, setStreamRateHzState] = useState<StreamRateHz>(30);
  const streamRateHzRef = useRef<StreamRateHz>(streamRateHz);
  streamRateHzRef.current = streamRateHz;

  const [transportCodec, setTransportCodecState] =
    useState<TransportCodec>('BINARY');
  const transportCodecRef = useRef<TransportCodec>(transportCodec);
  transportCodecRef.current = transportCodec;

  const [forceRelay, setForceRelayState] = useState(false);
  const forceRelayRef = useRef(forceRelay);
  forceRelayRef.current = forceRelay;

  const [streamsSnapshot, setStreamsSnapshot] = useState<CameraStreamEntry[]>(
    []
  );
  const [activeSourceCameraId, setActiveSourceCameraId] = useState<
    string | null
  >(null);

  const [detectorMetrics, setDetectorMetrics] =
    useState<DetectorTransmitMetrics>({
      txFps: 0,
      latencyMs: 0,
      relayLatencyMs: 0,
      p2pLatencyMs: null,
      transportState: 'RELAY',
      p2pRetriesExhausted: false,
      rateCapHz: 30,
      isIdleHeartbeat: false,
      bytesPerFrame: 0,
      bandwidthKBps: 0,
    });

  const [displayRxTelemetry, setDisplayRxTelemetry] =
    useState<DisplayReceiveTelemetry>({
      bytesPerFrame: 0,
      bandwidthKBps: 0,
    });

  // Live refs for hot-path access without effect re-binds
  const roleRef = useRef(role);
  const socketConnRef = useRef(socketConn);
  const socketConnectedRef = useRef(socketConnected);
  const hasDisplayRef = useRef(hasDisplayInGroup);
  const halfRttMsRef = useRef(0);
  const p2pHalfRttMsRef = useRef<number | null>(null);
  const detectorSenderRef = useRef<DetectorWebRtcSender | null>(null);
  const displayReceiverRef = useRef<DisplayWebRtcReceiver | null>(null);
  const detectorTransportStateRef = useRef<DetectorTransportState>('RELAY');
  const p2pRetriesExhaustedRef = useRef(false);
  const onRemoteMarkerPoseRef = useRef(onRemoteMarkerPose);
  const onStartMarkerScanRef = useRef(onStartMarkerScanRequest);
  const onStartCharucoBaRef = useRef(onStartCharucoBaRequest);
  const onRemoteCharucoObsRef = useRef(onRemoteCharucoObs);

  roleRef.current = role;
  socketConnRef.current = socketConn;
  socketConnectedRef.current = socketConnected;
  hasDisplayRef.current = hasDisplayInGroup;
  onRemoteMarkerPoseRef.current = onRemoteMarkerPose;
  onStartMarkerScanRef.current = onStartMarkerScanRequest;
  onStartCharucoBaRef.current = onStartCharucoBaRequest;
  onRemoteCharucoObsRef.current = onRemoteCharucoObs;

  const triggerGroupMarkerScan = useCallback(
    (markerSizeMeters: number, durationMs = 2000) => {
      socketConnRef.current?.requestMarkerCalibration({
        markerSizeMeters,
        durationMs,
      });
    },
    []
  );

  const sendDetectorMarkerPose = useCallback(
    (pose: MarkerCalibrationPosePayload) => {
      socketConnRef.current?.sendMarkerCalibrationPose(pose);
    },
    []
  );

  const triggerGroupCharucoBaScan = useCallback(
    (squareSizeMeters: number, markerSizeMeters: number, durationMs = 4000) => {
      socketConnRef.current?.requestCharucoBaScan({
        squareSizeMeters,
        markerSizeMeters,
        durationMs,
      });
    },
    []
  );

  const sendDetectorCharucoObs = useCallback((obs: CharucoObsPayload) => {
    socketConnRef.current?.sendCharucoObservation(obs);
  }, []);

  useEffect(() => {
    if (!socketConn) return;
    const unsubMarker = socketConn.subscribeMarkerCalibration({
      onStartMarkerScan: (req) => {
        if (roleRef.current === 'DETECTOR') {
          onStartMarkerScanRef.current?.(req);
        }
      },
      onMarkerPose: (pose) => {
        if (roleRef.current === 'DISPLAY') {
          onRemoteMarkerPoseRef.current?.(pose);
        }
      },
    });
    const unsubCharuco = socketConn.subscribeCharucoCalibration({
      onStartCharucoBa: (req) => {
        if (roleRef.current === 'DETECTOR') {
          onStartCharucoBaRef.current?.(req);
        }
      },
      onCharucoObs: (obs) => {
        if (roleRef.current === 'DISPLAY') {
          onRemoteCharucoObsRef.current?.(obs);
        }
      },
    });
    return () => {
      unsubMarker();
      unsubCharuco();
    };
  }, [socketConn]);

  // Detector & Display payload bandwidth accumulators (pure refs)
  const lastTxAtMsRef = useRef(-Infinity);
  const hadHandsLastTxRef = useRef(false);
  const faceMeshTxParityRef = useRef(0);
  const txWindowFramesRef = useRef(0);
  const txWindowBytesRef = useRef(0);
  const txLastFrameBytesRef = useRef(0);
  const txSmoothedKBpsRef = useRef(0);
  const txEffectiveCapRef = useRef<number>(30);
  const txWindowStartMsRef = useRef(performance.now());
  const txSmoothedFpsRef = useRef(0);
  const isIdleHeartbeatRef = useRef(false);

  const rxWindowBytesRef = useRef(0);
  const rxLastFrameBytesRef = useRef(0);
  const rxWindowStartMsRef = useRef(performance.now());
  const rxSmoothedKBpsRef = useRef(0);

  /**
   * Resolves which cameraId should feed Scene3D under AUTO (with ~250ms hysteresis) or MANUAL mode.
   */
  const resolveActiveCamera = useCallback((nowMs: number): string | null => {
    const selection = sourceSelectionRef.current;
    const map = streamsMapRef.current;

    if (selection.mode === 'MANUAL') {
      hysteresisRef.current.candidateId = null;
      activeCameraIdRef.current = selection.cameraId;
      return selection.cameraId;
    }

    // AUTO mode: select online camera detecting hands with highest average confidence
    let bestWithHandsId: string | null = null;
    let bestConfidence = -1;
    let fallbackOnlineId: string | null = null;

    map.forEach((rec, camId) => {
      const isFresh = nowMs - rec.entry.lastReceivedAt <= STALE_TIMEOUT_MS;
      if (!isFresh || rec.entry.status === 'STALE') return;

      if (!fallbackOnlineId) {
        fallbackOnlineId = camId;
      }

      if (rec.entry.handCount > 0 && rec.entry.avgConfidence > bestConfidence) {
        bestConfidence = rec.entry.avgConfidence;
        bestWithHandsId = camId;
      }
    });

    const currentId = activeCameraIdRef.current;
    const currentRec = currentId ? map.get(currentId) : undefined;
    const currentOnline =
      Boolean(currentRec) &&
      currentRec!.entry.status === 'ONLINE' &&
      nowMs - currentRec!.entry.lastReceivedAt <= STALE_TIMEOUT_MS;

    // If no active source yet or current source went offline/stale, switch immediately
    if (!currentId || !currentOnline) {
      const chosen = bestWithHandsId ?? fallbackOnlineId;
      activeCameraIdRef.current = chosen;
      hysteresisRef.current.candidateId = null;
      return chosen;
    }

    const desiredId = bestWithHandsId ?? currentId;
    if (desiredId === currentId) {
      hysteresisRef.current.candidateId = null;
      return currentId;
    }

    // If both current and candidate have hands, require a slight confidence edge (+0.02)
    if (
      currentRec!.entry.handCount > 0 &&
      bestConfidence <= currentRec!.entry.avgConfidence + 0.02
    ) {
      hysteresisRef.current.candidateId = null;
      return currentId;
    }

    // Apply ~250ms switch hysteresis to prevent camera flicker
    if (hysteresisRef.current.candidateId !== desiredId) {
      hysteresisRef.current = {
        candidateId: desiredId,
        sinceMs: nowMs,
      };
      return currentId;
    }

    if (nowMs - hysteresisRef.current.sinceMs >= AUTO_SWITCH_HYSTERESIS_MS) {
      activeCameraIdRef.current = desiredId;
      hysteresisRef.current.candidateId = null;
      return desiredId;
    }

    return currentId;
  }, []);

  const upsertDisplayStreamPacket = useCallback(
    (
      packet: RelayedHandFramePacket,
      meta: {
        isLocal: boolean;
        transport: StreamTransport;
        label: string;
        latencyMs: number;
      }
    ) => {
      const nowMs = performance.now();
      const map = streamsMapRef.current;
      const camId = packet.cameraId;
      const handCount = packet.hands.length;
      const avgConfidence = computeAvgConfidence(packet);

      const wallNowMs = Date.now();
      const offsetMs = temporalSyncRef.current.clockEstimator.getOffsetMs(camId);
      temporalSyncRef.current.pushFrame(camId, packet, wallNowMs);

      let rec = map.get(camId);
      if (!rec) {
        rec = {
          entry: {
            cameraId: camId,
            label: meta.label,
            isLocal: meta.isLocal,
            transport: meta.transport,
            status: 'ONLINE',
            fps: 0,
            latencyMs: meta.latencyMs,
            clockOffsetMs: Math.round(offsetMs),
            handCount,
            avgConfidence,
            lastReceivedAt: nowMs,
            lastPacket: packet,
          },
          frameCountWindow: 1,
          windowStartMs: nowMs,
        };
        map.set(camId, rec);
        streamEntriesRef.current.set(camId, rec.entry);
      } else {
        rec.frameCountWindow += 1;
        const elapsed = nowMs - rec.windowStartMs;
        if (elapsed >= 350) {
          const instantFps = (rec.frameCountWindow * 1000) / elapsed;
          rec.entry.fps =
            rec.entry.fps === 0
              ? Math.round(instantFps)
              : Math.round(rec.entry.fps * 0.6 + instantFps * 0.4);
          rec.frameCountWindow = 0;
          rec.windowStartMs = nowMs;
        }

        rec.entry.label = meta.label;
        rec.entry.transport = meta.transport;
        rec.entry.status = 'ONLINE';
        rec.entry.latencyMs = meta.latencyMs;
        rec.entry.clockOffsetMs = Math.round(offsetMs);
        rec.entry.handCount = handCount;
        rec.entry.avgConfidence = avgConfidence;
        rec.entry.lastReceivedAt = nowMs;
        rec.entry.lastPacket = packet;
      }

      const selectedCamId = resolveActiveCamera(nowMs);
      if (selectedCamId === camId) {
        // Normalize timestamp onto Display's monotonic performance.now() clock
        // so Scene3D's 150ms hand-loss timeout & One-Euro filter dt are clock-skew-immune.
        displayFrameStream.emit({
          ...packet,
          timestamp: nowMs,
        });
      }
    },
    [displayFrameStream, resolveActiveCamera]
  );

  const ingestLocalDisplayFrame = useCallback(
    (packet: HandFramePacket, isMirrored: boolean) => {
      if (roleRef.current !== 'DISPLAY') return;

      const localPacket: RelayedHandFramePacket = {
        ...packet,
        cameraId: LOCAL_DISPLAY_CAMERA_ID,
        isMirrored,
        clientLatencyMs: 0,
      };

      upsertDisplayStreamPacket(localPacket, {
        isLocal: true,
        transport: 'LOCAL',
        label: 'Local Display Camera',
        latencyMs: 0,
      });
    },
    [upsertDisplayStreamPacket]
  );

  const removeLocalDisplayStream = useCallback(() => {
    const map = streamsMapRef.current;
    if (!map.has(LOCAL_DISPLAY_CAMERA_ID)) return;
    map.delete(LOCAL_DISPLAY_CAMERA_ID);
    streamEntriesRef.current.delete(LOCAL_DISPLAY_CAMERA_ID);
    temporalSyncRef.current.removeCamera(LOCAL_DISPLAY_CAMERA_ID);

    if (activeCameraIdRef.current === LOCAL_DISPLAY_CAMERA_ID) {
      displayFrameStream.clear();
      const nextId = resolveActiveCamera(performance.now());
      const nextRec = nextId ? map.get(nextId) : undefined;
      if (nextRec?.entry.lastPacket && nextRec.entry.status === 'ONLINE') {
        displayFrameStream.emit({
          ...nextRec.entry.lastPacket,
          timestamp: performance.now(),
        });
      }
    }
  }, [displayFrameStream, resolveActiveCamera]);

  const ingestDetectorFrame = useCallback(
    (
      packet: HandFramePacket,
      isMirrored: boolean,
      dynamicRateCapHz?: number,
      sendFullFaceMesh = true
    ) => {
      if (roleRef.current !== 'DETECTOR') return;
      const conn = socketConnRef.current;
      if (!conn || !socketConnectedRef.current || !hasDisplayRef.current) {
        return;
      }

      const nowMs = performance.now();
      lastDetectorCameraIdRef.current = packet.cameraId || 'default';
      const rateCap = dynamicRateCapHz ?? streamRateHzRef.current;
      txEffectiveCapRef.current = rateCap;
      // Slight -1.5ms tolerance prevents rAF frame-interval aliasing (e.g. 33.1ms vs 33.3ms)
      const minIntervalMs = 1000 / rateCap - 1.5;
      const hasActiveData =
        packet.hands.length > 0 || Boolean(packet.pose) || Boolean(packet.face);

      let shouldTransmit = false;

      if (hasActiveData) {
        isIdleHeartbeatRef.current = false;
        if (nowMs - lastTxAtMsRef.current >= minIntervalMs) {
          shouldTransmit = true;
          hadHandsLastTxRef.current = true;
        }
      } else if (hadHandsLastTxRef.current) {
        // Send one immediate clearing packet as soon as hands/pose leave the frame
        shouldTransmit = true;
        hadHandsLastTxRef.current = false;
        isIdleHeartbeatRef.current = true;
      } else if (nowMs - lastTxAtMsRef.current >= IDLE_HEARTBEAT_INTERVAL_MS) {
        // 1 Hz keep-alive heartbeat while empty so Display knows stream is still ONLINE
        shouldTransmit = true;
        isIdleHeartbeatRef.current = true;
      }

      if (!shouldTransmit) return;

      lastTxAtMsRef.current = nowMs;

      const p2pSender = detectorSenderRef.current;
      const useP2PLatency =
        p2pSender?.isP2POpen() && p2pHalfRttMsRef.current !== null;
      const activeOneWayLatency = useP2PLatency
        ? p2pHalfRttMsRef.current!
        : halfRttMsRef.current;

      const outbound: RelayedHandFramePacket = {
        timestamp: packet.timestamp,
        cameraId: packet.cameraId,
        hands: packet.hands,
        pose: packet.pose,
        face: packet.face,
        clientLatencyMs: Number(activeOneWayLatency.toFixed(1)),
        isMirrored,
      };

      if (transportCodecRef.current === 'BINARY') {
        // Transmit full 478-point Int16 mesh on every 2nd packet when toggled ON
        faceMeshTxParityRef.current = (faceMeshTxParityRef.current + 1) % 2;
        const includeFaceMesh =
          sendFullFaceMesh && faceMeshTxParityRef.current === 0;
        const bin = encodeFrameBinary(outbound, { includeFaceMesh });

        // Phase 7: Prefer direct WebRTC DataChannel when open & !forceRelay;
        // otherwise fall back immediately to Socket.IO tracking:frame-bin with zero gap.
        const p2pResult = p2pSender?.trySendBinary(packet.cameraId, bin);
        if (p2pResult?.handledByP2P) {
          if (!p2pResult.droppedBackpressure) {
            txWindowFramesRef.current += 1;
            txLastFrameBytesRef.current = bin.byteLength;
            txWindowBytesRef.current += bin.byteLength;
          }
          return;
        }

        txWindowFramesRef.current += 1;
        txLastFrameBytesRef.current = bin.byteLength;
        txWindowBytesRef.current += bin.byteLength;
        conn.sendBinaryTrackingFrame(packet.cameraId, bin);
      } else {
        txWindowFramesRef.current += 1;
        const jsonBytes = new TextEncoder().encode(
          JSON.stringify(outbound)
        ).byteLength;
        txLastFrameBytesRef.current = jsonBytes;
        txWindowBytesRef.current += jsonBytes;
        conn.sendTrackingFrame(outbound);
      }
    },
    []
  );

  const setSourceSelection = useCallback(
    (next: SourceSelection) => {
      sourceSelectionRef.current = next;
      setSourceSelectionState(next);

      const nowMs = performance.now();
      const resolvedId = resolveActiveCamera(nowMs);
      setActiveSourceCameraId(resolvedId);

      if (!resolvedId) {
        displayFrameStream.clear();
        return;
      }

      const rec = streamsMapRef.current.get(resolvedId);
      if (
        rec?.entry.lastPacket &&
        rec.entry.status === 'ONLINE' &&
        nowMs - rec.entry.lastReceivedAt <= STALE_TIMEOUT_MS
      ) {
        displayFrameStream.emit({
          ...rec.entry.lastPacket,
          timestamp: nowMs,
        });
      } else {
        displayFrameStream.clear();
      }
    },
    [displayFrameStream, resolveActiveCamera]
  );

  const setStreamRateHz = useCallback((hz: StreamRateHz) => {
    streamRateHzRef.current = hz;
    txEffectiveCapRef.current = hz;
    setStreamRateHzState(hz);
  }, []);

  const setTransportCodec = useCallback((codec: TransportCodec) => {
    transportCodecRef.current = codec;
    setTransportCodecState(codec);
  }, []);

  const setForceRelay = useCallback((force: boolean) => {
    forceRelayRef.current = force;
    setForceRelayState(force);
    detectorSenderRef.current?.setForceRelay(force);
  }, []);

  const retryP2P = useCallback(() => {
    if (forceRelayRef.current) {
      forceRelayRef.current = false;
      setForceRelayState(false);
      detectorSenderRef.current?.setForceRelay(false);
    }
    detectorSenderRef.current?.manualRetry();
  }, []);

  // Detector-side WebRTC Offerer lifecycle
  useEffect(() => {
    if (role !== 'DETECTOR' || !socketConn) {
      detectorSenderRef.current?.dispose();
      detectorSenderRef.current = null;
      detectorTransportStateRef.current = 'RELAY';
      p2pRetriesExhaustedRef.current = false;
      p2pHalfRttMsRef.current = null;
      return;
    }

    const sender = new DetectorWebRtcSender(socketConn, {
      onStateChange: (state, exhausted) => {
        detectorTransportStateRef.current = state;
        p2pRetriesExhaustedRef.current = exhausted;
        if (state !== 'P2P') {
          p2pHalfRttMsRef.current = null;
        }
      },
      onP2PLatencySample: (sampleHalfRttMs) => {
        p2pHalfRttMsRef.current =
          p2pHalfRttMsRef.current === null
            ? sampleHalfRttMs
            : p2pHalfRttMsRef.current * 0.65 + sampleHalfRttMs * 0.35;
      },
    });
    sender.setForceRelay(forceRelayRef.current);
    detectorSenderRef.current = sender;

    return () => {
      sender.dispose();
      if (detectorSenderRef.current === sender) {
        detectorSenderRef.current = null;
      }
      detectorTransportStateRef.current = 'RELAY';
      p2pRetriesExhaustedRef.current = false;
      p2pHalfRttMsRef.current = null;
    };
  }, [role, socketConn]);

  // Subscribe Display receiver to incoming remote Socket.IO tracking frames & offline notifications
  useEffect(() => {
    if (role !== 'DISPLAY') {
      streamsMapRef.current.clear();
      streamEntriesRef.current.clear();
      activeCameraIdRef.current = null;
      displayFrameStream.clear();
      setStreamsSnapshot([]);
      setActiveSourceCameraId(null);
      return;
    }

    if (!socketConn) {
      // Preserve local Display camera stream in Solo Mode or during brief socket reconnects
      Array.from(streamsMapRef.current.keys()).forEach((camId) => {
        if (camId !== LOCAL_DISPLAY_CAMERA_ID) {
          streamsMapRef.current.delete(camId);
          streamEntriesRef.current.delete(camId);
        }
      });
      return;
    }

    const p2pReceiver = new DisplayWebRtcReceiver(socketConn, {
      onBinaryFrame: (envelope) => {
        try {
          const byteLen = envelope.bin.byteLength;
          rxLastFrameBytesRef.current = byteLen;
          rxWindowBytesRef.current += byteLen;

          const decoded = decodeFrameBinary(envelope.bin, envelope.cameraId);
          decoded.senderAccountId = envelope.senderAccountId;
          decoded.senderUsername = envelope.senderUsername;

          const p2pLatency = Number(
            (envelope.p2pLatencyMs ?? decoded.clientLatencyMs ?? 0).toFixed(1)
          );
          const label = envelope.senderUsername
            ? `${envelope.senderUsername} · Remote`
            : envelope.cameraId;

          upsertDisplayStreamPacket(decoded, {
            isLocal: false,
            transport: 'P2P',
            label,
            latencyMs: p2pLatency,
          });
        } catch {
          // Drop malformed binary packet
        }
      },
      onClockSample: (cameraId, t1Disp, t2Det, t3Disp) => {
        const off = temporalSyncRef.current.clockEstimator.recordSample(
          cameraId,
          t1Disp,
          t2Det,
          t3Disp
        );
        if (off !== null) {
          const rec = streamsMapRef.current.get(cameraId);
          if (rec) rec.entry.clockOffsetMs = Math.round(off);
        }
      },
    });
    displayReceiverRef.current = p2pReceiver;

    const unsubClock = socketConn.subscribeClockSync({
      onClockPong: ({ t1Disp, t2Det, cameraId, fromSocketId }) => {
        if (fromSocketId) {
          relaySocketIdByCameraRef.current.set(cameraId, fromSocketId);
        }
        const off = temporalSyncRef.current.clockEstimator.recordSample(
          cameraId,
          t1Disp,
          t2Det,
          Date.now()
        );
        if (off !== null) {
          const rec = streamsMapRef.current.get(cameraId);
          if (rec) rec.entry.clockOffsetMs = Math.round(off);
        }
      },
    });

    const relayClockTimer = window.setInterval(() => {
      const nowWall = Date.now();
      relaySocketIdByCameraRef.current.forEach((sockId, camId) => {
        const rec = streamsMapRef.current.get(camId);
        if (rec && rec.entry.transport === 'RELAY' && rec.entry.status === 'ONLINE') {
          socketConn.sendClockSyncPing(sockId, nowWall);
        }
      });
    }, 2500);

    const unsubscribe = socketConn.subscribeTrackingEvents({
      onBinaryFrame: (envelope) => {
        try {
          const byteLen = envelope.bin.byteLength;
          rxLastFrameBytesRef.current = byteLen;
          rxWindowBytesRef.current += byteLen;

          const decoded = decodeFrameBinary(envelope.bin, envelope.cameraId);
          decoded.senderAccountId = envelope.senderAccountId;
          decoded.senderUsername = envelope.senderUsername;

          const remoteLatency = Number(
            ((decoded.clientLatencyMs ?? 0) + halfRttMsRef.current).toFixed(1)
          );
          const label = envelope.senderUsername
            ? `${envelope.senderUsername} · Remote`
            : envelope.cameraId;

          upsertDisplayStreamPacket(decoded, {
            isLocal: false,
            transport: 'RELAY',
            label,
            latencyMs: remoteLatency,
          });
        } catch {
          // Drop malformed binary packet
        }
      },
      onFrame: (packet) => {
        const approxJsonBytes = new TextEncoder().encode(
          JSON.stringify(packet)
        ).byteLength;
        rxLastFrameBytesRef.current = approxJsonBytes;
        rxWindowBytesRef.current += approxJsonBytes;

        const remoteLatency = Number(
          ((packet.clientLatencyMs ?? 0) + halfRttMsRef.current).toFixed(1)
        );
        const label = packet.senderUsername
          ? `${packet.senderUsername} · Remote`
          : packet.cameraId;

        upsertDisplayStreamPacket(packet, {
          isLocal: false,
          transport: 'RELAY',
          label,
          latencyMs: remoteLatency,
        });
      },
      onCameraOffline: ({ cameraId, senderAccountId, fromSocketId }) => {
        p2pReceiver.removeCameraPeer({
          cameraId,
          senderAccountId,
          fromSocketId,
        });
        const map = streamsMapRef.current;
        map.delete(cameraId);
        streamEntriesRef.current.delete(cameraId);
        temporalSyncRef.current.removeCamera(cameraId);
        relaySocketIdByCameraRef.current.delete(cameraId);

        if (senderAccountId) {
          const prefix = `${senderAccountId}:`;
          Array.from(map.keys()).forEach((k) => {
            if (k.startsWith(prefix)) {
              map.delete(k);
              streamEntriesRef.current.delete(k);
              temporalSyncRef.current.removeCamera(k);
              relaySocketIdByCameraRef.current.delete(k);
            }
          });
        }

        if (
          activeCameraIdRef.current &&
          !map.has(activeCameraIdRef.current)
        ) {
          displayFrameStream.clear();
          resolveActiveCamera(performance.now());
        }
      },
    });

    return () => {
      window.clearInterval(relayClockTimer);
      unsubClock();
      unsubscribe();
      p2pReceiver.dispose();
      if (displayReceiverRef.current === p2pReceiver) {
        displayReceiverRef.current = null;
      }
    };
  }, [displayFrameStream, resolveActiveCamera, role, socketConn, upsertDisplayStreamPacket]);

  // Periodic RTT / 2 latency probe (~every 3s via tracking:ping)
  useEffect(() => {
    if (!socketConn || !socketConnected) {
      halfRttMsRef.current = 0;
      return;
    }

    let cancelled = false;

    const measure = async () => {
      const sample = await socketConn.pingLatency();
      if (cancelled || sample === null) return;
      halfRttMsRef.current =
        halfRttMsRef.current === 0
          ? sample
          : halfRttMsRef.current * 0.65 + sample * 0.35;
    };

    void measure();
    const timer = window.setInterval(() => {
      void measure();
    }, PING_INTERVAL_MS);

    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [socketConn, socketConnected]);

  // Throttled (~5 Hz) maintenance & HUD commit timer (stale checks + UI snapshot)
  useEffect(() => {
    const timer = window.setInterval(() => {
      const nowMs = performance.now();

      if (roleRef.current === 'DISPLAY') {
        const map = streamsMapRef.current;
        map.forEach((rec) => {
          if (nowMs - rec.entry.lastReceivedAt > STALE_TIMEOUT_MS) {
            rec.entry.status = 'STALE';
            rec.entry.fps = 0;
            rec.entry.handCount = 0;
            rec.entry.avgConfidence = 0;
          }
        });

        const resolvedId = resolveActiveCamera(nowMs);
        if (resolvedId) {
          const activeRec = map.get(resolvedId);
          if (!activeRec || activeRec.entry.status === 'STALE') {
            displayFrameStream.clear();
          }
        } else {
          displayFrameStream.clear();
        }

        const snapshot: CameraStreamEntry[] = Array.from(map.values()).map(
          (rec) => ({
            ...rec.entry,
          })
        );

        // Sort Local first, then ONLINE before STALE, then alphabetically
        snapshot.sort((a, b) => {
          if (a.isLocal !== b.isLocal) return a.isLocal ? -1 : 1;
          if (a.status !== b.status) return a.status === 'ONLINE' ? -1 : 1;
          return a.label.localeCompare(b.label);
        });

        setStreamsSnapshot(snapshot);
        setActiveSourceCameraId(resolvedId);

        const rxElapsed = nowMs - rxWindowStartMsRef.current;
        if (rxElapsed >= 450) {
          const instantKBps =
            (rxWindowBytesRef.current / 1024) / (rxElapsed / 1000);
          rxSmoothedKBpsRef.current =
            rxWindowBytesRef.current === 0
              ? 0
              : rxSmoothedKBpsRef.current === 0
                ? instantKBps
                : rxSmoothedKBpsRef.current * 0.55 + instantKBps * 0.45;
          rxWindowBytesRef.current = 0;
          rxWindowStartMsRef.current = nowMs;
        }

        setDisplayRxTelemetry({
          bytesPerFrame:
            rxSmoothedKBpsRef.current === 0 ? 0 : rxLastFrameBytesRef.current,
          bandwidthKBps: Number(rxSmoothedKBpsRef.current.toFixed(1)),
        });
      } else {
        // Compute Detector transmit FPS & KB/s over rolling window
        const elapsed = nowMs - txWindowStartMsRef.current;
        if (elapsed >= 400) {
          const instantTx = (txWindowFramesRef.current * 1000) / elapsed;
          const instantKBps =
            (txWindowBytesRef.current / 1024) / (elapsed / 1000);
          txSmoothedFpsRef.current =
            txWindowFramesRef.current === 0
              ? 0
              : txSmoothedFpsRef.current === 0
                ? instantTx
                : txSmoothedFpsRef.current * 0.55 + instantTx * 0.45;
          txSmoothedKBpsRef.current =
            txWindowBytesRef.current === 0
              ? 0
              : txSmoothedKBpsRef.current === 0
                ? instantKBps
                : txSmoothedKBpsRef.current * 0.55 + instantKBps * 0.45;
          txWindowFramesRef.current = 0;
          txWindowBytesRef.current = 0;
          txWindowStartMsRef.current = nowMs;
        }

        const effectiveTransportState: DetectorTransportState =
          transportCodecRef.current === 'JSON' || forceRelayRef.current
            ? 'RELAY'
            : detectorTransportStateRef.current;
        const p2pLat =
          p2pHalfRttMsRef.current !== null
            ? Number(p2pHalfRttMsRef.current.toFixed(1))
            : null;
        const relayLat = Number(halfRttMsRef.current.toFixed(1));
        const activeLat =
          effectiveTransportState === 'P2P' && p2pLat !== null
            ? p2pLat
            : relayLat;

        setDetectorMetrics({
          txFps: Math.round(txSmoothedFpsRef.current),
          latencyMs: activeLat,
          relayLatencyMs: relayLat,
          p2pLatencyMs: p2pLat,
          transportState: effectiveTransportState,
          p2pRetriesExhausted: p2pRetriesExhaustedRef.current,
          rateCapHz: txEffectiveCapRef.current,
          isIdleHeartbeat: isIdleHeartbeatRef.current,
          bytesPerFrame:
            txSmoothedFpsRef.current === 0 ? 0 : txLastFrameBytesRef.current,
          bandwidthKBps: Number(txSmoothedKBpsRef.current.toFixed(1)),
        });
      }
    }, HUD_COMMIT_INTERVAL_MS);

    return () => {
      window.clearInterval(timer);
    };
  }, [displayFrameStream, resolveActiveCamera]);

  // Detector-side responder for Socket.IO RELAY clock-sync pings
  useEffect(() => {
    if (role !== 'DETECTOR' || !socketConn) return;
    return socketConn.subscribeClockSync({
      onClockPing: ({ t1Disp }) => {
        socketConn.sendClockSyncPong(
          t1Disp,
          Date.now(),
          lastDetectorCameraIdRef.current
        );
      },
    });
  }, [role, socketConn]);

  return {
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
  };
}

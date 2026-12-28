import type {
  GroupSocketConnection,
  WebRtcOfferEnvelope,
} from './socketClient';
import type { DetectorTransportState } from '../types/stream';

export const DATA_CHANNEL_LABEL = 'tracking-bin';
export const MAX_DC_BUFFERED_AMOUNT = 16384; // 16 KB backpressure drop threshold

const PING_MARKER = 0xfe;
const PONG_MARKER = 0xfd;
const PROBE_BYTE_LENGTH = 9;
const CLOCK_PING_MARKER = 0xfc;
const CLOCK_PONG_MARKER = 0xfb;
const CLOCK_PING_LENGTH = 9;
const CLOCK_PONG_LENGTH = 17;
const CLOCK_PING_INTERVAL_MS = 2500;
const P2P_PING_INTERVAL_MS = 3000;
const HANDSHAKE_TIMEOUT_MS = 8000;
const RETRY_BACKOFF_MS = 5000;
const MAX_AUTO_RETRIES = 3;

const DEFAULT_ICE_SERVERS: RTCIceServer[] = [
  {
    urls: [
      'stun:stun.l.google.com:19302',
      'stun:stun1.l.google.com:19302',
    ],
  },
];

export function getIceConfiguration(): RTCConfiguration {
  const rawOverride = import.meta.env.VITE_ICE_SERVERS as string | undefined;
  if (rawOverride && rawOverride.trim().length > 0) {
    try {
      const parsed = JSON.parse(rawOverride) as RTCIceServer[];
      if (Array.isArray(parsed) && parsed.length > 0) {
        return { iceServers: parsed };
      }
    } catch {
      console.warn(
        '[WebRTC] Invalid VITE_ICE_SERVERS JSON, falling back to default STUN.'
      );
    }
  }
  return { iceServers: DEFAULT_ICE_SERVERS };
}

function buildPingBuffer(wallNowMs: number): ArrayBuffer {
  const buf = new ArrayBuffer(PROBE_BYTE_LENGTH);
  const view = new DataView(buf);
  view.setUint8(0, PING_MARKER);
  view.setFloat64(1, wallNowMs, true);
  return buf;
}

function buildPongFromPing(pingBuf: ArrayBuffer): ArrayBuffer {
  const pong = pingBuf.slice(0);
  new DataView(pong).setUint8(0, PONG_MARKER);
  return pong;
}

function buildClockPingBuffer(t1DispMs: number): ArrayBuffer {
  const buf = new ArrayBuffer(CLOCK_PING_LENGTH);
  const view = new DataView(buf);
  view.setUint8(0, CLOCK_PING_MARKER);
  view.setFloat64(1, t1DispMs, true);
  return buf;
}

function buildClockPongBuffer(t1DispMs: number, t2DetMs: number): ArrayBuffer {
  const buf = new ArrayBuffer(CLOCK_PONG_LENGTH);
  const view = new DataView(buf);
  view.setUint8(0, CLOCK_PONG_MARKER);
  view.setFloat64(1, t1DispMs, true);
  view.setFloat64(9, t2DetMs, true);
  return buf;
}

function normalizeMessageToArrayBuffer(
  data: unknown
): ArrayBuffer | null {
  if (data instanceof ArrayBuffer) {
    return data;
  }
  if (ArrayBuffer.isView(data)) {
    if (
      data.byteOffset === 0 &&
      data.byteLength === data.buffer.byteLength &&
      data.buffer instanceof ArrayBuffer
    ) {
      return data.buffer;
    }
    return data.buffer.slice(
      data.byteOffset,
      data.byteOffset + data.byteLength
    ) as ArrayBuffer;
  }
  return null;
}

/**
 * Handles 9-byte P2P RTT probes (`0xFE` ping -> `0xFD` echo) without touching `binaryCodec.ts`.
 * Returns true if the message was consumed as a probe.
 */
function handleProbePacket(
  buf: ArrayBuffer,
  dc: RTCDataChannel,
  onHalfRttMs: (halfRttMs: number) => void,
  onClockPong?: (t1DispMs: number, t2DetMs: number, t3DispMs: number) => void
): boolean {
  // Phase 13: NTP-lite clock ping (9 bytes: 0xFC + float64 t1Disp)
  if (buf.byteLength === CLOCK_PING_LENGTH) {
    const view = new DataView(buf);
    if (view.getUint8(0) === CLOCK_PING_MARKER) {
      if (
        dc.readyState === 'open' &&
        dc.bufferedAmount <= MAX_DC_BUFFERED_AMOUNT
      ) {
        try {
          const t1Disp = view.getFloat64(1, true);
          dc.send(buildClockPongBuffer(t1Disp, Date.now()));
        } catch {
          // Channel closing
        }
      }
      return true;
    }
  }

  // Phase 13: NTP-lite clock pong (17 bytes: 0xFB + float64 t1Disp + float64 t2Det)
  if (buf.byteLength === CLOCK_PONG_LENGTH) {
    const view = new DataView(buf);
    if (view.getUint8(0) === CLOCK_PONG_MARKER) {
      const t1Disp = view.getFloat64(1, true);
      const t2Det = view.getFloat64(9, true);
      onClockPong?.(t1Disp, t2Det, Date.now());
      return true;
    }
  }

  if (buf.byteLength !== PROBE_BYTE_LENGTH) return false;
  const view = new DataView(buf);
  const marker = view.getUint8(0);

  if (marker === PING_MARKER) {
    if (
      dc.readyState === 'open' &&
      dc.bufferedAmount <= MAX_DC_BUFFERED_AMOUNT
    ) {
      try {
        dc.send(buildPongFromPing(buf));
      } catch {
        // Channel closing
      }
    }
    return true;
  }

  if (marker === PONG_MARKER) {
    const sentAtMs = view.getFloat64(1, true);
    const rttMs = Date.now() - sentAtMs;
    if (Number.isFinite(rttMs) && rttMs >= 0 && rttMs < 10_000) {
      onHalfRttMs(rttMs * 0.5);
    }
    return true;
  }

  return false;
}

export interface DetectorP2PSendOutcome {
  /** True if P2P channel is active and handled (sent or backpressure-dropped) the frame */
  handledByP2P: boolean;
  /** True if frame was dropped due to dc.bufferedAmount > 16384 */
  droppedBackpressure: boolean;
}

export interface DetectorWebRtcSenderCallbacks {
  onStateChange?: (
    state: DetectorTransportState,
    retriesExhausted: boolean
  ) => void;
  onP2PLatencySample?: (halfRttMs: number) => void;
}

/**
 * Detector-side WebRTC Offerer managing a single unreliable/unordered RTCDataChannel
 * to the group's Display with ICE queueing, 16 KB backpressure guard, 3s P2P RTT probe,
 * and automatic 5s backoff retry (max 3 attempts).
 */
export class DetectorWebRtcSender {
  private readonly socketConn: GroupSocketConnection;
  private readonly callbacks: DetectorWebRtcSenderCallbacks;
  private readonly unsubscribeSignaling: () => void;

  private pc: RTCPeerConnection | null = null;
  private dc: RTCDataChannel | null = null;
  private remoteDescSet = false;
  private pendingIce: RTCIceCandidateInit[] = [];
  private targetDisplaySocketId: string | undefined = undefined;

  private currentCameraId: string | null = null;
  private handshakeSeq = 0;
  private handshakeTimeoutId: number | null = null;
  private retryTimerId: number | null = null;
  private pingTimerId: number | null = null;

  private retryCount = 0;
  private retriesExhausted = false;
  private forceRelay = false;
  private disposed = false;
  private transportState: DetectorTransportState = 'RELAY';

  constructor(
    socketConn: GroupSocketConnection,
    callbacks: DetectorWebRtcSenderCallbacks = {}
  ) {
    this.socketConn = socketConn;
    this.callbacks = callbacks;

    this.unsubscribeSignaling = socketConn.subscribeWebRtcSignaling({
      onAnswer: ({ fromSocketId, sdp }) => {
        void this.handleAnswer(fromSocketId, sdp);
      },
      onIce: ({ fromSocketId, candidate }) => {
        void this.handleRemoteIce(fromSocketId, candidate);
      },
      onDisplayReady: ({ displaySocketId }) => {
        this.targetDisplaySocketId = displaySocketId;
        if (!this.disposed && !this.forceRelay && this.currentCameraId) {
          this.retryCount = 0;
          this.retriesExhausted = false;
          this.clearRetryTimer();
          void this.startHandshake(this.currentCameraId);
        }
      },
    });
  }

  getState(): DetectorTransportState {
    return this.transportState;
  }

  isRetriesExhausted(): boolean {
    return this.retriesExhausted;
  }

  isP2POpen(): boolean {
    return (
      !this.forceRelay &&
      this.dc !== null &&
      this.dc.readyState === 'open'
    );
  }

  setForceRelay(force: boolean): void {
    if (this.forceRelay === force) return;
    this.forceRelay = force;

    if (force) {
      this.clearRetryTimer();
      this.retriesExhausted = false;
      this.teardownPeer();
      this.updateState('RELAY');
    } else {
      this.retryCount = 0;
      this.retriesExhausted = false;
      if (this.currentCameraId) {
        void this.startHandshake(this.currentCameraId);
      }
    }
  }

  manualRetry(): void {
    if (this.disposed || this.forceRelay) return;
    this.retryCount = 0;
    this.retriesExhausted = false;
    this.clearRetryTimer();
    const camId = this.currentCameraId || 'default';
    void this.startHandshake(camId);
  }

  /**
   * Attempts to transmit an encoded binary frame via RTCDataChannel.
   * Returns `{ handledByP2P: false }` whenever P2P is negotiating, disabled, or fallen back
   * so the caller immediately emits over Socket.IO `tracking:frame-bin` with zero gap.
   */
  trySendBinary(cameraId: string, bin: ArrayBuffer): DetectorP2PSendOutcome {
    if (this.disposed || typeof RTCPeerConnection === 'undefined') {
      return { handledByP2P: false, droppedBackpressure: false };
    }

    const cameraChanged =
      this.currentCameraId !== null && this.currentCameraId !== cameraId;
    this.currentCameraId = cameraId;

    if (this.forceRelay) {
      return { handledByP2P: false, droppedBackpressure: false };
    }

    // If camera device switched mid-session, renegotiate 1:1 cameraId mapping while Socket.IO bridges
    if (cameraChanged) {
      this.retryCount = 0;
      this.retriesExhausted = false;
      this.clearRetryTimer();
      void this.startHandshake(cameraId);
      return { handledByP2P: false, droppedBackpressure: false };
    }

    if (this.dc && this.dc.readyState === 'open') {
      if (this.dc.bufferedAmount > MAX_DC_BUFFERED_AMOUNT) {
        // Backpressure guard: drop frame instead of queueing stale latency
        return { handledByP2P: true, droppedBackpressure: true };
      }

      try {
        this.dc.send(bin);
        return { handledByP2P: true, droppedBackpressure: false };
      } catch {
        this.handlePeerFailure();
        return { handledByP2P: false, droppedBackpressure: false };
      }
    }

    // Lazily initiate P2P negotiation in background while Socket.IO carries frames immediately
    if (
      !this.pc &&
      this.retryTimerId === null &&
      !this.retriesExhausted &&
      this.socketConn.isConnected()
    ) {
      void this.startHandshake(cameraId);
    }

    return { handledByP2P: false, droppedBackpressure: false };
  }

  private async startHandshake(cameraId: string): Promise<void> {
    if (
      this.disposed ||
      this.forceRelay ||
      typeof RTCPeerConnection === 'undefined' ||
      !this.socketConn.isConnected()
    ) {
      return;
    }

    this.teardownPeer();
    const seq = ++this.handshakeSeq;
    this.updateState('CONNECTING');

    let pc: RTCPeerConnection;
    try {
      pc = new RTCPeerConnection(getIceConfiguration());
    } catch {
      this.handlePeerFailure();
      return;
    }

    this.pc = pc;
    this.remoteDescSet = false;
    this.pendingIce = [];

    const dc = pc.createDataChannel(DATA_CHANNEL_LABEL, {
      ordered: false,
      maxRetransmits: 0,
    });
    dc.binaryType = 'arraybuffer';
    this.dc = dc;

    this.handshakeTimeoutId = window.setTimeout(() => {
      if (this.handshakeSeq === seq && (!this.dc || this.dc.readyState !== 'open')) {
        this.handlePeerFailure();
      }
    }, HANDSHAKE_TIMEOUT_MS);

    pc.onicecandidate = (ev) => {
      if (this.disposed || this.handshakeSeq !== seq || !ev.candidate) return;
      this.socketConn.sendWebRtcIce(
        ev.candidate.toJSON(),
        this.targetDisplaySocketId
      );
    };

    pc.oniceconnectionstatechange = () => {
      if (this.disposed || this.handshakeSeq !== seq) return;
      const st = pc.iceConnectionState;
      if (st === 'failed' || st === 'disconnected' || st === 'closed') {
        this.handlePeerFailure();
      }
    };

    dc.onopen = () => {
      if (this.disposed || this.handshakeSeq !== seq) return;
      this.clearHandshakeTimeout();
      this.clearRetryTimer();
      this.retryCount = 0;
      this.retriesExhausted = false;
      this.updateState('P2P');
      this.startPingLoop(dc);
    };

    dc.onmessage = (ev) => {
      if (this.disposed || this.handshakeSeq !== seq) return;
      const buf = normalizeMessageToArrayBuffer(ev.data);
      if (!buf) return;
      handleProbePacket(buf, dc, (halfRttMs) => {
        this.callbacks.onP2PLatencySample?.(halfRttMs);
      });
    };

    dc.onerror = () => {
      if (this.disposed || this.handshakeSeq !== seq) return;
      this.handlePeerFailure();
    };

    dc.onclose = () => {
      if (this.disposed || this.handshakeSeq !== seq) return;
      this.handlePeerFailure();
    };

    try {
      const offer = await pc.createOffer();
      if (this.disposed || this.handshakeSeq !== seq) return;
      await pc.setLocalDescription(offer);
      if (this.disposed || this.handshakeSeq !== seq) return;
      this.socketConn.sendWebRtcOffer(cameraId, {
        type: 'offer',
        sdp: offer.sdp,
      });
    } catch {
      if (this.handshakeSeq === seq) {
        this.handlePeerFailure();
      }
    }
  }

  private async handleAnswer(
    fromSocketId: string,
    sdp: RTCSessionDescriptionInit
  ): Promise<void> {
    if (this.disposed || !this.pc || this.forceRelay) return;
    if (this.pc.signalingState !== 'have-local-offer') return;

    this.targetDisplaySocketId = fromSocketId;
    const activePc = this.pc;

    try {
      await activePc.setRemoteDescription(sdp);
      if (this.disposed || this.pc !== activePc) return;

      this.remoteDescSet = true;
      const queued = this.pendingIce.splice(0, this.pendingIce.length);
      for (const cand of queued) {
        try {
          await activePc.addIceCandidate(cand);
        } catch {
          // Ignore late/invalid candidate
        }
      }
    } catch {
      if (this.pc === activePc) {
        this.handlePeerFailure();
      }
    }
  }

  private async handleRemoteIce(
    fromSocketId: string,
    candidate: RTCIceCandidateInit | null
  ): Promise<void> {
    if (this.disposed || !this.pc || !candidate) return;
    if (
      this.targetDisplaySocketId &&
      fromSocketId !== this.targetDisplaySocketId
    ) {
      return;
    }

    if (!this.remoteDescSet) {
      this.pendingIce.push(candidate);
      return;
    }

    try {
      await this.pc.addIceCandidate(candidate);
    } catch {
      // Ignore candidate error on renegotiating peer
    }
  }

  private startPingLoop(dc: RTCDataChannel): void {
    this.clearPingTimer();
    const sendPing = () => {
      if (
        dc.readyState === 'open' &&
        dc.bufferedAmount <= MAX_DC_BUFFERED_AMOUNT
      ) {
        try {
          dc.send(buildPingBuffer(Date.now()));
        } catch {
          // Ignore
        }
      }
    };

    sendPing();
    this.pingTimerId = window.setInterval(sendPing, P2P_PING_INTERVAL_MS);
  }

  private handlePeerFailure(): void {
    if (this.disposed) return;
    this.teardownPeer();

    if (this.forceRelay) {
      this.updateState('RELAY');
      return;
    }

    if (this.retryCount < MAX_AUTO_RETRIES) {
      this.retryCount += 1;
      this.retriesExhausted = false;
      this.updateState('RELAY');
      this.clearRetryTimer();
      const delayMs = RETRY_BACKOFF_MS;
      this.retryTimerId = window.setTimeout(() => {
        this.retryTimerId = null;
        if (!this.disposed && !this.forceRelay && this.currentCameraId) {
          void this.startHandshake(this.currentCameraId);
        }
      }, delayMs);
    } else {
      this.retriesExhausted = true;
      this.updateState('RELAY');
    }
  }

  private updateState(next: DetectorTransportState): void {
    this.transportState = next;
    this.callbacks.onStateChange?.(next, this.retriesExhausted);
  }

  private clearHandshakeTimeout(): void {
    if (this.handshakeTimeoutId !== null) {
      window.clearTimeout(this.handshakeTimeoutId);
      this.handshakeTimeoutId = null;
    }
  }

  private clearRetryTimer(): void {
    if (this.retryTimerId !== null) {
      window.clearTimeout(this.retryTimerId);
      this.retryTimerId = null;
    }
  }

  private clearPingTimer(): void {
    if (this.pingTimerId !== null) {
      window.clearInterval(this.pingTimerId);
      this.pingTimerId = null;
    }
  }

  private teardownPeer(): void {
    this.handshakeSeq += 1;
    this.clearHandshakeTimeout();
    this.clearPingTimer();
    this.remoteDescSet = false;
    this.pendingIce = [];

    if (this.dc) {
      this.dc.onopen = null;
      this.dc.onmessage = null;
      this.dc.onerror = null;
      this.dc.onclose = null;
      try {
        this.dc.close();
      } catch {
        // Ignore
      }
      this.dc = null;
    }

    if (this.pc) {
      this.pc.onicecandidate = null;
      this.pc.oniceconnectionstatechange = null;
      try {
        this.pc.close();
      } catch {
        // Ignore
      }
      this.pc = null;
    }
  }

  dispose(): void {
    this.disposed = true;
    this.clearRetryTimer();
    this.teardownPeer();
    this.unsubscribeSignaling();
  }
}

export interface DisplayP2PFrameEnvelope {
  fromSocketId: string;
  senderAccountId: string;
  senderUsername: string;
  cameraId: string;
  bin: ArrayBuffer;
  p2pLatencyMs: number | null;
}

interface DisplayPeerEntry {
  detectorSocketId: string;
  pc: RTCPeerConnection;
  dc: RTCDataChannel | null;
  cameraId: string;
  senderAccountId: string;
  senderUsername: string;
  remoteDescSet: boolean;
  pendingIce: RTCIceCandidateInit[];
  p2pHalfRttMs: number | null;
  pingTimerId: number | null;
}

export interface DisplayWebRtcReceiverCallbacks {
  onBinaryFrame: (envelope: DisplayP2PFrameEnvelope) => void;
  onClockSample?: (
    cameraId: string,
    t1DispMs: number,
    t2DetMs: number,
    t3DispMs: number
  ) => void;
}

/**
 * Display-side WebRTC Answerer maintaining a `Map<detectorSocketId, DisplayPeerEntry>`
 * (1:1 with `cameraId`) and feeding zero-overhead `ArrayBuffer` frames into `decodeFrameBinary`.
 */
export class DisplayWebRtcReceiver {
  private readonly socketConn: GroupSocketConnection;
  private readonly callbacks: DisplayWebRtcReceiverCallbacks;
  private readonly unsubscribeSignaling: () => void;

  private readonly peers = new Map<string, DisplayPeerEntry>();
  private readonly preOfferIce = new Map<string, RTCIceCandidateInit[]>();
  private disposed = false;

  constructor(
    socketConn: GroupSocketConnection,
    callbacks: DisplayWebRtcReceiverCallbacks
  ) {
    this.socketConn = socketConn;
    this.callbacks = callbacks;

    this.unsubscribeSignaling = socketConn.subscribeWebRtcSignaling({
      onOffer: (envelope) => {
        void this.handleOffer(envelope);
      },
      onIce: ({ fromSocketId, candidate }) => {
        void this.handleRemoteIce(fromSocketId, candidate);
      },
    });
  }

  private async handleOffer(envelope: WebRtcOfferEnvelope): Promise<void> {
    if (this.disposed || typeof RTCPeerConnection === 'undefined') return;

    const { fromSocketId, senderAccountId, senderUsername, cameraId, sdp } =
      envelope;

    // Tear down any existing peer for this socketId or stale socket from the same accountId
    this.closePeer(fromSocketId);
    this.peers.forEach((entry, existingSocketId) => {
      if (
        existingSocketId !== fromSocketId &&
        entry.senderAccountId === senderAccountId
      ) {
        this.closePeer(existingSocketId);
      }
    });

    let pc: RTCPeerConnection;
    try {
      pc = new RTCPeerConnection(getIceConfiguration());
    } catch {
      return;
    }

    const earlyQueued = this.preOfferIce.get(fromSocketId) ?? [];
    this.preOfferIce.delete(fromSocketId);

    const peerEntry: DisplayPeerEntry = {
      detectorSocketId: fromSocketId,
      pc,
      dc: null,
      cameraId,
      senderAccountId,
      senderUsername,
      remoteDescSet: false,
      pendingIce: [...earlyQueued],
      p2pHalfRttMs: null,
      pingTimerId: null,
    };

    this.peers.set(fromSocketId, peerEntry);

    pc.onicecandidate = (ev) => {
      if (
        this.disposed ||
        this.peers.get(fromSocketId) !== peerEntry ||
        !ev.candidate
      ) {
        return;
      }
      this.socketConn.sendWebRtcIce(ev.candidate.toJSON(), fromSocketId);
    };

    pc.oniceconnectionstatechange = () => {
      if (this.disposed || this.peers.get(fromSocketId) !== peerEntry) return;
      const st = pc.iceConnectionState;
      if (st === 'failed' || st === 'closed') {
        this.closePeer(fromSocketId);
      }
    };

    pc.ondatachannel = (ev) => {
      if (this.disposed || this.peers.get(fromSocketId) !== peerEntry) return;
      const dc = ev.channel;
      dc.binaryType = 'arraybuffer';
      peerEntry.dc = dc;

      dc.onopen = () => {
        if (this.disposed || this.peers.get(fromSocketId) !== peerEntry) return;
        const sendPing = () => {
          if (
            dc.readyState === 'open' &&
            dc.bufferedAmount <= MAX_DC_BUFFERED_AMOUNT
          ) {
            try {
              dc.send(buildPingBuffer(Date.now()));
            } catch {
              // Ignore
            }
          }
        };
        const sendClockPing = () => {
          if (
            dc.readyState === 'open' &&
            dc.bufferedAmount <= MAX_DC_BUFFERED_AMOUNT
          ) {
            try {
              dc.send(buildClockPingBuffer(Date.now()));
            } catch {
              // Ignore
            }
          }
        };
        sendPing();
        sendClockPing();
        peerEntry.pingTimerId = window.setInterval(
          sendPing,
          P2P_PING_INTERVAL_MS
        );
        // Reuse clock ping inside a lightweight paired interval
        const clockTimer = window.setInterval(
          sendClockPing,
          CLOCK_PING_INTERVAL_MS
        );
        const origClose = dc.onclose;
        dc.onclose = (closeEv) => {
          window.clearInterval(clockTimer);
          origClose?.call(dc, closeEv);
        };
      };

      dc.onmessage = (msgEv) => {
        if (this.disposed || this.peers.get(fromSocketId) !== peerEntry) return;
        const buf = normalizeMessageToArrayBuffer(msgEv.data);
        if (!buf) return;

        // Check 9-byte RTT probe (`0xFE`/`0xFD`) & NTP-lite clock probe (`0xFC`/`0xFB`)
        const wasProbe = handleProbePacket(
          buf,
          dc,
          (halfRttMs) => {
            peerEntry.p2pHalfRttMs =
              peerEntry.p2pHalfRttMs === null
                ? halfRttMs
                : peerEntry.p2pHalfRttMs * 0.65 + halfRttMs * 0.35;
          },
          (t1Disp, t2Det, t3Disp) => {
            this.callbacks.onClockSample?.(
              peerEntry.cameraId,
              t1Disp,
              t2Det,
              t3Disp
            );
          }
        );
        if (wasProbe) return;

        this.callbacks.onBinaryFrame({
          fromSocketId,
          senderAccountId: peerEntry.senderAccountId,
          senderUsername: peerEntry.senderUsername,
          cameraId: peerEntry.cameraId,
          bin: buf,
          p2pLatencyMs: peerEntry.p2pHalfRttMs,
        });
      };

      dc.onclose = () => {
        if (this.peers.get(fromSocketId) === peerEntry) {
          this.closePeer(fromSocketId);
        }
      };

      dc.onerror = () => {
        if (this.peers.get(fromSocketId) === peerEntry) {
          this.closePeer(fromSocketId);
        }
      };
    };

    try {
      await pc.setRemoteDescription(sdp);
      if (this.disposed || this.peers.get(fromSocketId) !== peerEntry) return;

      peerEntry.remoteDescSet = true;
      const queued = peerEntry.pendingIce.splice(
        0,
        peerEntry.pendingIce.length
      );
      for (const cand of queued) {
        try {
          await pc.addIceCandidate(cand);
        } catch {
          // Ignore stale candidate
        }
      }

      const answer = await pc.createAnswer();
      if (this.disposed || this.peers.get(fromSocketId) !== peerEntry) return;

      await pc.setLocalDescription(answer);
      if (this.disposed || this.peers.get(fromSocketId) !== peerEntry) return;

      this.socketConn.sendWebRtcAnswer(fromSocketId, {
        type: 'answer',
        sdp: answer.sdp,
      });
    } catch {
      if (this.peers.get(fromSocketId) === peerEntry) {
        this.closePeer(fromSocketId);
      }
    }
  }

  private async handleRemoteIce(
    fromSocketId: string,
    candidate: RTCIceCandidateInit | null
  ): Promise<void> {
    if (this.disposed || !candidate) return;

    const peerEntry = this.peers.get(fromSocketId);
    if (!peerEntry) {
      // Buffer early ICE candidate arriving slightly ahead of `webrtc:offer`
      let list = this.preOfferIce.get(fromSocketId);
      if (!list) {
        list = [];
        this.preOfferIce.set(fromSocketId, list);
      }
      if (list.length < 32) {
        list.push(candidate);
      }
      return;
    }

    if (!peerEntry.remoteDescSet) {
      peerEntry.pendingIce.push(candidate);
      return;
    }

    try {
      await peerEntry.pc.addIceCandidate(candidate);
    } catch {
      // Ignore candidate error
    }
  }

  removeCameraPeer(payload: {
    cameraId: string;
    senderAccountId?: string;
    fromSocketId?: string;
  }): void {
    if (payload.fromSocketId && this.peers.has(payload.fromSocketId)) {
      this.closePeer(payload.fromSocketId);
    }

    Array.from(this.peers.entries()).forEach(([sockId, entry]) => {
      if (
        entry.cameraId === payload.cameraId ||
        (payload.senderAccountId &&
          entry.senderAccountId === payload.senderAccountId)
      ) {
        this.closePeer(sockId);
      }
    });
  }

  private closePeer(detectorSocketId: string): void {
    this.preOfferIce.delete(detectorSocketId);
    const entry = this.peers.get(detectorSocketId);
    if (!entry) return;
    this.peers.delete(detectorSocketId);

    if (entry.pingTimerId !== null) {
      window.clearInterval(entry.pingTimerId);
      entry.pingTimerId = null;
    }

    if (entry.dc) {
      entry.dc.onopen = null;
      entry.dc.onmessage = null;
      entry.dc.onclose = null;
      entry.dc.onerror = null;
      try {
        entry.dc.close();
      } catch {
        // Ignore
      }
      entry.dc = null;
    }

    entry.pc.onicecandidate = null;
    entry.pc.oniceconnectionstatechange = null;
    entry.pc.ondatachannel = null;
    try {
      entry.pc.close();
    } catch {
      // Ignore
    }
  }

  dispose(): void {
    this.disposed = true;
    this.unsubscribeSignaling();
    Array.from(this.peers.keys()).forEach((sockId) => {
      this.closePeer(sockId);
    });
    this.preOfferIce.clear();
  }
}

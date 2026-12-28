import { UPPER_BODY_JOINTS } from '../types/robot';
import type {
  ActuatorCommandPacket,
  HardwareBridgeSettings,
  HardwareBridgeSnapshot,
  HardwareFeedbackPacket,
  HardwareState,
  HardwareTransportMode,
  TelemetryHistorySample,
} from '../types/hardware';
import type { ActuatorMapper } from './actuatorMapper';
import type { FingerTendonActuator } from './fingerTendons';
import type { MuscleTensionSolver } from './muscleSolver';
import type { TendonRouter } from './tendonRouting';

const WATCHDOG_TIMEOUT_MS = 500;
const VIRTUAL_LATENCY_MS = 15;
const HISTORY_CAPACITY = 180;

// Minimal WebSerial DOM typing (keeps build green on strict TS without extra deps)
interface SerialPortLike {
  open(opts: { baudRate: number }): Promise<void>;
  close(): Promise<void>;
  readable: ReadableStream<Uint8Array> | null;
  writable: WritableStream<Uint8Array> | null;
}
interface NavigatorWithSerial {
  serial?: {
    requestPort(): Promise<SerialPortLike>;
  };
}

function xorChecksumHex(payload: string): string {
  let x = 0;
  for (let i = 0; i < payload.length; i++) {
    x ^= payload.charCodeAt(i);
  }
  return x.toString(16).toUpperCase().padStart(2, '0');
}

function isWebSerialSupported(): boolean {
  return typeof navigator !== 'undefined' && 'serial' in navigator;
}

/**
 * Zero-dependency Multi-Transport Hardware-in-the-Loop (HIL) Bridge:
 * - VIRTUAL_HIL: Built-in ESP32 + motor/load-cell loopback (15ms lag, noise, fault injection)
 * - WEBSERIAL: Direct browser -> ESP32/STM32 ASCII framed serial with XOR checksum
 * - ROS2_WS: Native WebSocket speaking standard `rosbridge_suite` JSON topics
 *
 * Strictly disarmed on startup, 1.5s soft-start ramp on ARM, latched hard E-Stop,
 * and 500ms RX watchdog.
 */
export class HardwareBridge {
  public state: HardwareState = 'DISCONNECTED';
  public transport: HardwareTransportMode = 'VIRTUAL_HIL';
  public estopLatched = false;
  public estopReason: string | null = null;
  public lastFeedback: HardwareFeedbackPacket | null = null;
  public readonly ghostQ = new Float32Array(UPPER_BODY_JOINTS.length);
  public readonly history: TelemetryHistorySample[] = [];

  private txSeq = 0;
  private txAccumulatorSec = 0;
  private txCounter = 0;
  private rxCounter = 0;
  private rateWindowStartMs = 0;
  private txHz = 0;
  private rxHz = 0;
  private rttMs = 0;
  private packetsDropped = 0;
  private lastRxMs = 0;
  private simVsRealRmsDeg = 0;
  private simVsRealTensionRmsN = 0;
  private busVoltageV = 24.0;
  private electricalPowerW = 0;

  // Virtual HIL loopback internal state
  private readonly virtEncRad = new Float32Array(UPPER_BODY_JOINTS.length);
  private virtLoadN: Float32Array;
  private virtFaultPending = false;
  private readonly virtQueue: Array<{
    deliverAtMs: number;
    cmd: ActuatorCommandPacket;
  }> = [];

  // WebSerial handles
  private serialPort: SerialPortLike | null = null;
  private serialWriter: WritableStreamDefaultWriter<Uint8Array> | null = null;
  private serialReaderCancel: (() => Promise<void>) | null = null;
  private readonly textEncoder = new TextEncoder();

  // ROS2 WebSocket handle
  private ws: WebSocket | null = null;

  constructor(private readonly mapper: ActuatorMapper) {
    this.virtLoadN = new Float32Array(mapper.totalChannels);
    for (let i = 0; i < UPPER_BODY_JOINTS.length; i++) {
      this.virtEncRad[i] = UPPER_BODY_JOINTS[i].standbyRad;
      this.ghostQ[i] = UPPER_BODY_JOINTS[i].standbyRad;
    }
  }

  public isWebSerialAvailable(): boolean {
    return isWebSerialSupported();
  }

  public async connect(settings: HardwareBridgeSettings): Promise<string | null> {
    await this.disconnect();
    this.transport = settings.transport;
    this.estopLatched = false;
    this.estopReason = null;
    this.packetsDropped = 0;
    this.txSeq = 0;
    this.txCounter = 0;
    this.rxCounter = 0;
    this.rateWindowStartMs = performance.now();
    this.lastRxMs = performance.now();

    if (settings.transport === 'VIRTUAL_HIL') {
      this.virtQueue.length = 0;
      this.virtFaultPending = false;
      this.state = 'CONNECTED_DISARMED';
      return null;
    }

    if (settings.transport === 'WEBSERIAL') {
      if (!isWebSerialSupported()) {
        return 'WebSerial is not supported in this browser (use Chrome/Edge desktop).';
      }
      try {
        const nav = navigator as unknown as NavigatorWithSerial;
        const port = await nav.serial!.requestPort();
        await port.open({ baudRate: settings.baudRate });
        this.serialPort = port;
        if (port.writable) {
          this.serialWriter = port.writable.getWriter();
        }
        if (port.readable) {
          void this.startSerialReadLoop(port.readable);
        }
        this.state = 'CONNECTED_DISARMED';
        return null;
      } catch (err) {
        this.state = 'DISCONNECTED';
        return err instanceof Error ? err.message : 'Failed to open serial port.';
      }
    }

    // ROS2_WS (rosbridge_suite)
    try {
      const socket = new WebSocket(settings.ros2Url);
      this.ws = socket;
      await new Promise<void>((resolve, reject) => {
        const timer = window.setTimeout(() => {
          reject(new Error('ROS 2 WebSocket connection timed out.'));
        }, 4000);
        socket.onopen = () => {
          window.clearTimeout(timer);
          resolve();
        };
        socket.onerror = () => {
          window.clearTimeout(timer);
          reject(new Error(`Unable to connect to ${settings.ros2Url}`));
        };
      });

      this.advertiseRos2Topics(socket);
      socket.onmessage = (ev) => this.handleRos2Message(ev.data);
      socket.onclose = () => {
        if (this.ws === socket) {
          this.ws = null;
          if (this.state !== 'DISCONNECTED') {
            this.triggerEStop('ROS2_DISCONNECTED');
            this.state = 'DISCONNECTED';
          }
        }
      };
      this.state = 'CONNECTED_DISARMED';
      return null;
    } catch (err) {
      await this.disconnect();
      return err instanceof Error ? err.message : 'ROS 2 WebSocket error.';
    }
  }

  public async disconnect(): Promise<void> {
    if (this.state === 'ARMED' || this.state === 'SOFT_START') {
      this.sendEStopFrame();
    }
    this.virtQueue.length = 0;

    if (this.serialReaderCancel) {
      await this.serialReaderCancel().catch(() => undefined);
      this.serialReaderCancel = null;
    }
    if (this.serialWriter) {
      await this.serialWriter.close().catch(() => undefined);
      this.serialWriter = null;
    }
    if (this.serialPort) {
      await this.serialPort.close().catch(() => undefined);
      this.serialPort = null;
    }
    if (this.ws) {
      this.ws.close();
      this.ws = null;
    }
    this.state = 'DISCONNECTED';
  }

  public arm(currentQ: Float32Array): void {
    if (this.state !== 'CONNECTED_DISARMED' || this.estopLatched) return;
    this.mapper.beginSoftStart(this.lastFeedback, currentQ);
    this.state = 'SOFT_START';
    this.lastRxMs = performance.now();
  }

  public disarm(): void {
    if (this.state === 'ARMED' || this.state === 'SOFT_START') {
      this.state = 'CONNECTED_DISARMED';
    }
  }

  public triggerEStop(reason: string): void {
    if (!this.estopLatched) {
      this.estopLatched = true;
      this.estopReason = reason;
    }
    this.state = this.state === 'DISCONNECTED' ? 'DISCONNECTED' : 'ESTOP';
    this.sendEStopFrame();
  }

  public clearEStop(): void {
    this.estopLatched = false;
    this.estopReason = null;
    this.virtFaultPending = false;
    this.lastRxMs = performance.now();
    if (this.state === 'ESTOP') {
      this.state = 'CONNECTED_DISARMED';
    }
  }

  public injectVirtualFault(): void {
    this.virtFaultPending = true;
  }

  public getSnapshot(): HardwareBridgeSnapshot {
    return {
      state: this.state,
      transport: this.transport,
      txHz: this.txHz,
      rxHz: this.rxHz,
      rttMs: this.rttMs,
      packetsDropped: this.packetsDropped,
      estopLatched: this.estopLatched,
      estopReason: this.estopReason,
      simVsRealRmsDeg: this.simVsRealRmsDeg,
      simVsRealTensionRmsN: this.simVsRealTensionRmsN,
      busVoltageV: this.busVoltageV,
      electricalPowerW: this.electricalPowerW,
      lastFeedback: this.lastFeedback,
    };
  }

  /**
   * Called once per animation frame (zero React re-renders).
   * Internally throttles hardware TX to `settings.txRateHz` (50/75/100 Hz).
   */
  public step(
    nowMs: number,
    dtSec: number,
    tendonRouter: TendonRouter,
    muscleSolver: MuscleTensionSolver,
    fingerTendons: FingerTendonActuator,
    simQ: Float32Array,
    peakTorqueNm: number,
    mechanicalPowerW: number,
    safetyCutActive: boolean,
    settings: HardwareBridgeSettings
  ): void {
    // Rate counter window (~1s)
    if (nowMs - this.rateWindowStartMs >= 1000) {
      const span = Math.max(0.25, (nowMs - this.rateWindowStartMs) * 0.001);
      this.txHz = Math.round(this.txCounter / span);
      this.rxHz = Math.round(this.rxCounter / span);
      this.txCounter = 0;
      this.rxCounter = 0;
      this.rateWindowStartMs = nowMs;
    }

    if (this.state === 'DISCONNECTED') return;

    // Auto E-Stop on Phase 19 withdrawal/thermal safety cut while armed
    if (
      safetyCutActive &&
      (this.state === 'ARMED' || this.state === 'SOFT_START')
    ) {
      this.triggerEStop('NEUROMOTOR_SAFETY_CUT');
    }

    // Drain Virtual HIL delayed loopback queue
    if (this.transport === 'VIRTUAL_HIL') {
      this.stepVirtualLoopback(nowMs, dtSec);
    }

    // RX Watchdog (> 500ms silence while armed)
    if (
      (this.state === 'ARMED' || this.state === 'SOFT_START') &&
      nowMs - this.lastRxMs > WATCHDOG_TIMEOUT_MS
    ) {
      this.triggerEStop('RX_WATCHDOG_TIMEOUT');
    }

    // Throttled TX accumulator (50-100 Hz)
    const txIntervalSec = 1 / settings.txRateHz;
    this.txAccumulatorSec += Math.min(0.05, Math.max(0.001, dtSec));
    if (this.txAccumulatorSec < txIntervalSec) return;
    const stepDt = this.txAccumulatorSec;
    this.txAccumulatorSec = 0;

    const armed = this.state === 'ARMED' || this.state === 'SOFT_START';
    const softStartActive = this.state === 'SOFT_START';
    const { packet, softStartComplete } = this.mapper.buildCommandPacket(
      ++this.txSeq,
      nowMs,
      stepDt,
      tendonRouter,
      muscleSolver,
      fingerTendons,
      simQ,
      armed,
      softStartActive,
      this.estopLatched,
      settings.maxSpeedScale,
      settings.maxTensionLimitN
    );

    if (softStartActive && softStartComplete && !this.estopLatched) {
      this.state = 'ARMED';
    }

    this.transmitCommand(packet);
    this.txCounter++;

    // Update Sim-vs-Real errors & rolling 180-sample telemetry buffer
    const errs = this.mapper.computeTrackingErrors(
      simQ,
      muscleSolver,
      fingerTendons,
      this.lastFeedback
    );
    this.simVsRealRmsDeg = errs.rmsDeg;
    this.simVsRealTensionRmsN = errs.tensionRmsN;

    if (this.lastFeedback) {
      this.busVoltageV = Number(this.lastFeedback.busVoltageV.toFixed(1));
      this.electricalPowerW = Number(
        (this.lastFeedback.busVoltageV * this.lastFeedback.totalCurrentA).toFixed(1)
      );
    }

    // Push rolling history at ~15-20 Hz (every 3rd TX tick @ 50Hz)
    if (this.txSeq % 3 === 0) {
      const peakT = muscleSolver.getTelemetry().topMuscles[0]?.tensionN ?? 0;
      const sample: TelemetryHistorySample = {
        timestampMs: nowMs,
        peakTendonTensionN: peakT,
        peakJointTorqueNm: peakTorqueNm,
        mechanicalPowerW,
        electricalPowerW: this.electricalPowerW,
        simVsRealRmsDeg: this.simVsRealRmsDeg,
      };
      if (this.history.length >= HISTORY_CAPACITY) {
        this.history.shift();
      }
      this.history.push(sample);
    }
  }

  public exportTelemetryCsv(): string {
    const header =
      'timestampMs,peakTendonTensionN,peakJointTorqueNm,mechanicalPowerW,electricalPowerW,simVsRealRmsDeg';
    const lines = this.history.map(
      (s) =>
        `${Math.round(s.timestampMs)},${s.peakTendonTensionN.toFixed(2)},${s.peakJointTorqueNm.toFixed(2)},${s.mechanicalPowerW.toFixed(2)},${s.electricalPowerW.toFixed(2)},${s.simVsRealRmsDeg.toFixed(2)}`
    );
    return [header, ...lines].join('\n');
  }

  private transmitCommand(cmd: ActuatorCommandPacket): void {
    if (this.transport === 'VIRTUAL_HIL') {
      if (this.virtQueue.length > 8) {
        this.virtQueue.shift();
        this.packetsDropped++;
      }
      this.virtQueue.push({
        deliverAtMs: cmd.timestampMs + VIRTUAL_LATENCY_MS,
        cmd,
      });
      return;
    }

    if (this.transport === 'WEBSERIAL' && this.serialWriter) {
      const body = `CMD,${cmd.seq},${cmd.armed ? 1 : 0},${cmd.spoolTargetDeg
        .map((v) => v.toFixed(1))
        .join(',')}`;
      const frame = `${body}*${xorChecksumHex(body)}\n`;
      this.serialWriter.write(this.textEncoder.encode(frame)).catch(() => {
        this.packetsDropped++;
      });
      return;
    }

    if (this.transport === 'ROS2_WS' && this.ws?.readyState === WebSocket.OPEN) {
      this.ws.send(
        JSON.stringify({
          op: 'publish',
          topic: '/humanoid/joint_commands',
          msg: {
            header: { frame_id: 'pelvis_link' },
            name: UPPER_BODY_JOINTS.map((j) => j.id),
            position: cmd.jointTargetRad,
          },
        })
      );
      this.ws.send(
        JSON.stringify({
          op: 'publish',
          topic: '/humanoid/tendon_targets',
          msg: {
            data: cmd.spoolTargetDeg,
          },
        })
      );
    }
  }

  private sendEStopFrame(): void {
    if (this.transport === 'WEBSERIAL' && this.serialWriter) {
      this.serialWriter.write(this.textEncoder.encode('ESTOP\n')).catch(() => undefined);
    } else if (
      this.transport === 'ROS2_WS' &&
      this.ws?.readyState === WebSocket.OPEN
    ) {
      this.ws.send(
        JSON.stringify({
          op: 'publish',
          topic: '/humanoid/estop',
          msg: { data: true },
        })
      );
    }
  }

  private stepVirtualLoopback(nowMs: number, dtSec: number): void {
    let latestCmd: ActuatorCommandPacket | null = null;
    while (this.virtQueue.length > 0 && this.virtQueue[0].deliverAtMs <= nowMs) {
      const item = this.virtQueue.shift()!;
      latestCmd = item.cmd;
    }

    const alpha = 1 - Math.exp(-Math.max(0.001, dtSec) / 0.085);
    let currentA = 0.65;
    if (latestCmd && latestCmd.armed && !latestCmd.estop && !this.virtFaultPending) {
      for (let i = 0; i < this.virtEncRad.length; i++) {
        const target = latestCmd.jointTargetRad[i] ?? this.virtEncRad[i];
        // Slight motor lag + realistic encoder quantization & noise
        const noise = (Math.random() - 0.5) * 0.006;
        this.virtEncRad[i] += (target - this.virtEncRad[i]) * alpha + noise * 0.15;
        currentA += Math.abs(target - this.virtEncRad[i]) * 2.4;
      }
      for (let i = 0; i < this.virtLoadN.length; i++) {
        const targetT = latestCmd.tensionLimitN[i] ?? 0;
        const noise = (Math.random() - 0.5) * 0.35;
        this.virtLoadN[i] += (targetT - this.virtLoadN[i]) * 0.25 + noise * 0.2;
      }
      this.rttMs = VIRTUAL_LATENCY_MS;
    }

    // Emit feedback at ~50Hz cadence when queue delivers or idle heartbeat
    if (latestCmd || nowMs - this.lastRxMs >= 40) {
      const fault = this.virtFaultPending;
      this.virtFaultPending = false;
      const fb: HardwareFeedbackPacket = {
        seq: latestCmd?.seq ?? this.txSeq,
        timestampMs: nowMs,
        encoderRad: Array.from(this.virtEncRad),
        loadCellN: Array.from(this.virtLoadN),
        busVoltageV: Math.max(21.5, 24.0 - currentA * 0.06),
        totalCurrentA: Math.min(28, currentA),
        mcuTempC: 39.2 + currentA * 0.45,
        hardwareFault: fault,
      };
      this.ingestFeedback(fb, nowMs);
    }
  }

  private ingestFeedback(fb: HardwareFeedbackPacket, nowMs: number): void {
    this.lastFeedback = fb;
    this.lastRxMs = nowMs;
    this.rxCounter++;
    const n = Math.min(this.ghostQ.length, fb.encoderRad.length);
    for (let i = 0; i < n; i++) {
      this.ghostQ[i] = fb.encoderRad[i];
    }
    if (fb.hardwareFault && (this.state === 'ARMED' || this.state === 'SOFT_START')) {
      this.triggerEStop('HARDWARE_FAULT');
    }
  }

  private async startSerialReadLoop(
    readable: ReadableStream<Uint8Array>
  ): Promise<void> {
    const decoder = new TextDecoderStream();
    const pipePromise = readable.pipeTo(
      decoder.writable as unknown as WritableStream<Uint8Array>
    );
    const reader = decoder.readable.getReader();
    let buffer = '';

    this.serialReaderCancel = async () => {
      await reader.cancel();
      await pipePromise.catch(() => undefined);
    };

    try {
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += value;
        const lines = buffer.split('\n');
        buffer = lines.pop() ?? '';
        for (const rawLine of lines) {
          const line = rawLine.trim();
          if (!line.startsWith('FB,')) continue;
          const parts = line.split(',');
          if (parts.length < 6) continue;
          const seq = Number(parts[1]) || 0;
          const busV = Number(parts[parts.length - 3]) || 24.0;
          const curA = Number(parts[parts.length - 2]) || 0;
          const mcuC = Number(parts[parts.length - 1]) || 40.0;
          const payload = parts.slice(2, parts.length - 3).map(Number);
          const half = Math.floor(payload.length / 2);
          const encoderRad = payload.slice(0, Math.min(this.ghostQ.length, half));
          const loadCellN = payload.slice(half);
          this.ingestFeedback(
            {
              seq,
              timestampMs: performance.now(),
              encoderRad,
              loadCellN,
              busVoltageV: busV,
              totalCurrentA: curA,
              mcuTempC: mcuC,
              hardwareFault: false,
            },
            performance.now()
          );
        }
      }
    } catch {
      // Closed gracefully
    }
  }

  private advertiseRos2Topics(socket: WebSocket): void {
    const advert = [
      { topic: '/humanoid/joint_commands', type: 'sensor_msgs/JointState' },
      { topic: '/humanoid/tendon_targets', type: 'std_msgs/Float32MultiArray' },
      { topic: '/humanoid/estop', type: 'std_msgs/Bool' },
    ];
    for (const a of advert) {
      socket.send(JSON.stringify({ op: 'advertise', ...a }));
    }
    socket.send(
      JSON.stringify({
        op: 'subscribe',
        topic: '/humanoid/joint_states',
        type: 'sensor_msgs/JointState',
      })
    );
    socket.send(
      JSON.stringify({
        op: 'subscribe',
        topic: '/humanoid/load_cells',
        type: 'std_msgs/Float32MultiArray',
      })
    );
  }

  private handleRos2Message(raw: string): void {
    try {
      const msg = JSON.parse(raw) as {
        topic?: string;
        msg?: { position?: number[]; data?: number[] };
      };
      const nowMs = performance.now();
      if (msg.topic === '/humanoid/joint_states' && Array.isArray(msg.msg?.position)) {
        const fb: HardwareFeedbackPacket = {
          seq: this.txSeq,
          timestampMs: nowMs,
          encoderRad: msg.msg.position,
          loadCellN: this.lastFeedback?.loadCellN ?? [],
          busVoltageV: this.lastFeedback?.busVoltageV ?? 24.0,
          totalCurrentA: this.lastFeedback?.totalCurrentA ?? 0.5,
          mcuTempC: this.lastFeedback?.mcuTempC ?? 38.0,
          hardwareFault: false,
        };
        this.ingestFeedback(fb, nowMs);
      } else if (msg.topic === '/humanoid/load_cells' && Array.isArray(msg.msg?.data)) {
        if (this.lastFeedback) {
          this.lastFeedback = {
            ...this.lastFeedback,
            loadCellN: msg.msg.data,
            timestampMs: nowMs,
          };
          this.lastRxMs = nowMs;
          this.rxCounter++;
        }
      }
    } catch {
      // Ignore malformed frames
    }
  }
}

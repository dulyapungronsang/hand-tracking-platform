import { useEffect, useState } from 'react';
import type {
  HardwareBridgeSettings,
  HardwareBridgeSnapshot,
  HardwareTransportMode,
  SpeedScalePreset,
  TelemetryHistorySample,
} from '../types/hardware';
import { getEsp32FirmwareStub } from '../robot/urdfExporter';
import { useI18n } from '../i18n/I18nContext';

export interface BiomechanicsTelemetryPanelProps {
  settings: HardwareBridgeSettings;
  onUpdateSettings: (next: HardwareBridgeSettings) => void;
  snapshot: HardwareBridgeSnapshot;
  history: TelemetryHistorySample[];
  webSerialSupported: boolean;
  onConnect: () => void;
  onDisconnect: () => void;
  onArm: () => void;
  onDisarm: () => void;
  onEStop: () => void;
  onClearEStop: () => void;
  onInjectFault: () => void;
  onExportUrdf: () => void;
  onExportSpecJson: () => void;
  onExportCsv: () => void;
  connectError: string | null;
  embedded?: boolean;
}

function Sparkline({
  label,
  unit,
  color,
  values,
  secondaryValues,
  secondaryColor,
}: {
  label: string;
  unit: string;
  color: string;
  values: number[];
  secondaryValues?: number[];
  secondaryColor?: string;
}) {
  const w = 128;
  const h = 30;
  const all = secondaryValues ? [...values, ...secondaryValues] : values;
  const maxVal = Math.max(1e-3, ...all);
  const toPath = (arr: number[]) =>
    arr
      .map((v, i) => {
        const x = arr.length > 1 ? (i / (arr.length - 1)) * w : 0;
        const y = h - 2 - (Math.max(0, v) / maxVal) * (h - 4);
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(' ');
  const latest = values.length > 0 ? values[values.length - 1] : 0;

  return (
    <div className="rounded border border-zinc-800/80 bg-zinc-900/70 p-1.5">
      <div className="mb-0.5 flex items-center justify-between text-[8px]">
        <span className="truncate text-zinc-400">{label}</span>
        <strong style={{ color }}>
          {latest.toFixed(1)} {unit}
        </strong>
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} className="h-7 w-full overflow-visible">
        <polyline
          fill="none"
          stroke={color}
          strokeWidth="1.4"
          points={values.length > 1 ? toPath(values) : `0,${h - 2} ${w},${h - 2}`}
        />
        {secondaryValues && secondaryValues.length > 1 && secondaryColor && (
          <polyline
            fill="none"
            stroke={secondaryColor}
            strokeWidth="1.1"
            strokeDasharray="3 2"
            points={toPath(secondaryValues)}
          />
        )}
      </svg>
    </div>
  );
}

export function BiomechanicsSparklineGrid({
  history,
  wide = false,
}: {
  history: TelemetryHistorySample[];
  wide?: boolean;
}) {
  return (
    <div className={wide ? 'grid grid-cols-2 gap-2 md:grid-cols-4' : 'grid grid-cols-2 gap-1.5'}>
      <Sparkline
        label="Peak Tendon"
        unit="N"
        color="#2dd4bf"
        values={history.map((s) => s.peakTendonTensionN)}
      />
      <Sparkline
        label="Peak Torque"
        unit="Nm"
        color="#fbbf24"
        values={history.map((s) => s.peakJointTorqueNm)}
      />
      <Sparkline
        label="Mech vs Elec"
        unit="W"
        color="#34d399"
        values={history.map((s) => s.mechanicalPowerW)}
        secondaryValues={history.map((s) => s.electricalPowerW)}
        secondaryColor="#a78bfa"
      />
      <Sparkline
        label="Sim-Real Err"
        unit="°"
        color="#fb7185"
        values={history.map((s) => s.simVsRealRmsDeg)}
      />
    </div>
  );
}

const STATE_BADGE: Record<HardwareBridgeSnapshot['state'], string> = {
  DISCONNECTED: 'border-zinc-700 bg-zinc-900 text-zinc-400',
  CONNECTED_DISARMED: 'border-sky-500/40 bg-sky-500/15 text-sky-300',
  SOFT_START: 'border-amber-500/50 bg-amber-500/20 text-amber-300',
  ARMED: 'border-emerald-500/50 bg-emerald-500/20 text-emerald-300',
  ESTOP: 'border-rose-500 bg-rose-500/25 text-rose-200',
};

export default function BiomechanicsTelemetryPanel({
  settings,
  onUpdateSettings,
  snapshot,
  history,
  webSerialSupported,
  onConnect,
  onDisconnect,
  onArm,
  onDisarm,
  onEStop,
  onClearEStop,
  onInjectFault,
  onExportUrdf,
  onExportSpecJson,
  onExportCsv,
  connectError,
  embedded = false,
}: BiomechanicsTelemetryPanelProps) {
  const { t } = useI18n();
  const [open, setOpen] = useState(true);
  const [showStubModal, setShowStubModal] = useState(false);
  const [copied, setCopied] = useState(false);

  const isConnected = snapshot.state !== 'DISCONNECTED';
  const isArmed = snapshot.state === 'ARMED' || snapshot.state === 'SOFT_START';

  // Escape shortcut triggers E-STOP whenever armed
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && isArmed) {
        onEStop();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [isArmed, onEStop]);

  const handleCopyStub = async () => {
    try {
      await navigator.clipboard.writeText(getEsp32FirmwareStub());
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1600);
    } catch {
      // Ignore clipboard error
    }
  };

  return (
    <>
      <div
        className={
          embedded
            ? 'w-full overflow-hidden font-mono'
            : 'pointer-events-auto w-72 overflow-hidden rounded border border-zinc-700/90 bg-zinc-950/92 font-mono shadow-xl backdrop-blur-md'
        }
      >
        <button
          type="button"
          onClick={() => setOpen((p) => !p)}
          className="flex w-full items-center justify-between px-3 py-1.5 text-[10px] font-semibold uppercase tracking-wider text-zinc-200 hover:bg-zinc-900"
        >
          <span>{open ? '▼' : '▶'} {t('hardware.panelTitle')}</span>
          <span
            className={`rounded border px-1.5 py-0.5 text-[8px] font-semibold ${STATE_BADGE[snapshot.state]}`}
          >
            {snapshot.state === 'CONNECTED_DISARMED' ? 'DISARMED' : snapshot.state}
          </span>
        </button>

        {open && (
          <div className="space-y-2 border-t border-zinc-800 p-2.5 text-[9px]">
            {/* Safety Header Bar */}
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={onEStop}
                className="flex-1 rounded border border-rose-500 bg-rose-600/85 px-2 py-1.5 text-[10px] font-bold tracking-wider text-white shadow hover:bg-rose-500"
              >
                E-STOP
              </button>
              {snapshot.estopLatched ? (
                <button
                  type="button"
                  onClick={onClearEStop}
                  className="flex-1 rounded border border-amber-500/60 bg-amber-500/20 px-2 py-1.5 font-semibold text-amber-200 hover:bg-amber-500/30"
                >
                  {t('topbar.clearEstop')}
                </button>
              ) : isArmed ? (
                <button
                  type="button"
                  onClick={onDisarm}
                  className="flex-1 rounded border border-zinc-600 bg-zinc-800 px-2 py-1.5 font-semibold text-zinc-100 hover:bg-zinc-700"
                >
                  {t('topbar.disarm')}
                </button>
              ) : (
                <button
                  type="button"
                  disabled={!isConnected}
                  onClick={onArm}
                  className="flex-1 rounded border border-emerald-500/50 bg-emerald-500/20 px-2 py-1.5 font-semibold text-emerald-200 hover:bg-emerald-500/30 disabled:cursor-not-allowed disabled:opacity-40"
                >
                  {t('topbar.arm')} (1.5s)
                </button>
              )}
            </div>

            {snapshot.estopReason && (
              <div className="rounded border border-rose-500/40 bg-rose-950/60 px-2 py-1 text-[8px] text-rose-200">
                Latched: <strong>{snapshot.estopReason}</strong>
              </div>
            )}

            {/* Speed Limit Switch */}
            <div className="flex items-center justify-between gap-1">
              <span className="text-zinc-500">{t('hardware.speedLimit')}</span>
              <div className="flex overflow-hidden rounded border border-zinc-700">
                {([0.2, 0.5, 1.0] as SpeedScalePreset[]).map((s) => (
                  <button
                    key={s}
                    type="button"
                    onClick={() =>
                      onUpdateSettings({ ...settings, maxSpeedScale: s })
                    }
                    className={`px-2 py-0.5 text-[8px] font-semibold ${
                      settings.maxSpeedScale === s
                        ? 'bg-cyan-500/25 text-cyan-200'
                        : 'bg-zinc-900 text-zinc-400 hover:text-zinc-200'
                    }`}
                  >
                    {Math.round(s * 100)}%
                  </button>
                ))}
              </div>
            </div>

            {/* Connection Strip */}
            <div className="space-y-1.5 rounded border border-zinc-800 bg-zinc-900/50 p-2">
              <div className="grid grid-cols-3 gap-1">
                {(['VIRTUAL_HIL', 'WEBSERIAL', 'ROS2_WS'] as HardwareTransportMode[]).map(
                  (t) => (
                    <button
                      key={t}
                      type="button"
                      disabled={isConnected}
                      onClick={() =>
                        onUpdateSettings({ ...settings, transport: t })
                      }
                      className={`rounded border px-1 py-0.5 text-[8px] font-semibold disabled:opacity-50 ${
                        settings.transport === t
                          ? 'border-cyan-500/50 bg-cyan-500/20 text-cyan-200'
                          : 'border-zinc-700 bg-zinc-950 text-zinc-400'
                      }`}
                    >
                      {t === 'VIRTUAL_HIL'
                        ? 'VIRTUAL'
                        : t === 'WEBSERIAL'
                          ? 'SERIAL'
                          : 'ROS 2'}
                    </button>
                  )
                )}
              </div>

              {settings.transport === 'WEBSERIAL' && !webSerialSupported && (
                <div className="text-[8px] text-amber-300">
                  WebSerial unavailable in this browser (use Chrome/Edge desktop).
                </div>
              )}

              {settings.transport === 'WEBSERIAL' && webSerialSupported && (
                <div className="flex items-center justify-between gap-1 text-[8px]">
                  <span className="text-zinc-500">BAUD</span>
                  <select
                    disabled={isConnected}
                    value={settings.baudRate}
                    onChange={(e) =>
                      onUpdateSettings({
                        ...settings,
                        baudRate: Number(e.target.value) as 115200 | 921600,
                      })
                    }
                    className="rounded border border-zinc-700 bg-zinc-950 px-1.5 py-0.5 text-zinc-200"
                  >
                    <option value={115200}>115200</option>
                    <option value={921600}>921600</option>
                  </select>
                </div>
              )}

              {settings.transport === 'ROS2_WS' && (
                <input
                  type="text"
                  disabled={isConnected}
                  value={settings.ros2Url}
                  onChange={(e) =>
                    onUpdateSettings({ ...settings, ros2Url: e.target.value })
                  }
                  className="w-full rounded border border-zinc-700 bg-zinc-950 px-2 py-0.5 text-[8px] text-zinc-200"
                  placeholder="ws://localhost:9090"
                />
              )}

              <div className="flex gap-1">
                {isConnected ? (
                  <button
                    type="button"
                    onClick={onDisconnect}
                    className="flex-1 rounded border border-zinc-600 bg-zinc-800 py-1 font-semibold text-zinc-200 hover:bg-zinc-700"
                  >
                    {t('hardware.disconnect')}
                  </button>
                ) : (
                  <button
                    type="button"
                    onClick={onConnect}
                    className="flex-1 rounded border border-cyan-500/50 bg-cyan-500/20 py-1 font-semibold text-cyan-200 hover:bg-cyan-500/30"
                  >
                    {t('hardware.connect')}
                  </button>
                )}
                <button
                  type="button"
                  onClick={() =>
                    onUpdateSettings({
                      ...settings,
                      hilOverlayEnabled: !settings.hilOverlayEnabled,
                    })
                  }
                  className={`rounded border px-2 py-1 text-[9px] font-semibold ${
                    settings.hilOverlayEnabled
                      ? 'border-amber-500/50 bg-amber-500/20 text-amber-300'
                      : 'border-zinc-700 bg-zinc-950 text-zinc-400'
                  }`}
                >
                  {t('hardware.ghost')}
                </button>
                {settings.transport === 'VIRTUAL_HIL' && isConnected && (
                  <button
                    type="button"
                    onClick={onInjectFault}
                    className="rounded border border-rose-500/40 bg-rose-500/15 px-1.5 py-1 text-[9px] font-semibold text-rose-300 hover:bg-rose-500/25"
                  >
                    {t('hardware.fault')}
                  </button>
                )}
              </div>

              {connectError && (
                <div className="text-[8px] text-rose-300">{connectError}</div>
              )}

              <div className="grid grid-cols-3 gap-1 text-[8px] text-zinc-400">
                <span>TX {snapshot.txHz}Hz</span>
                <span>RX {snapshot.rxHz}Hz</span>
                <span>RTT {snapshot.rttMs}ms</span>
                <span>{snapshot.busVoltageV.toFixed(1)}V</span>
                <span>{snapshot.electricalPowerW.toFixed(1)}W</span>
                <span>Err {snapshot.simVsRealRmsDeg.toFixed(1)}°</span>
              </div>
            </div>

            {/* 4 Live Inline SVG Sparkline Charts */}
            <div className="grid grid-cols-2 gap-1.5">
              <Sparkline
                label="Peak Tendon"
                unit="N"
                color="#2dd4bf"
                values={history.map((s) => s.peakTendonTensionN)}
              />
              <Sparkline
                label="Peak Torque"
                unit="Nm"
                color="#fbbf24"
                values={history.map((s) => s.peakJointTorqueNm)}
              />
              <Sparkline
                label="Mech vs Elec"
                unit="W"
                color="#34d399"
                values={history.map((s) => s.mechanicalPowerW)}
                secondaryValues={history.map((s) => s.electricalPowerW)}
                secondaryColor="#a78bfa"
              />
              <Sparkline
                label="Sim-Real Err"
                unit="°"
                color="#fb7185"
                values={history.map((s) => s.simVsRealRmsDeg)}
              />
            </div>

            {/* Export Actions Row */}
            <div className="grid grid-cols-4 gap-1 text-[8px]">
              <button
                type="button"
                onClick={onExportUrdf}
                className="rounded border border-zinc-700 bg-zinc-900 py-1 font-semibold text-zinc-200 hover:bg-zinc-800"
              >
                .URDF
              </button>
              <button
                type="button"
                onClick={onExportSpecJson}
                className="rounded border border-zinc-700 bg-zinc-900 py-1 font-semibold text-zinc-200 hover:bg-zinc-800"
              >
                .JSON
              </button>
              <button
                type="button"
                onClick={onExportCsv}
                className="rounded border border-zinc-700 bg-zinc-900 py-1 font-semibold text-zinc-200 hover:bg-zinc-800"
              >
                .CSV
              </button>
              <button
                type="button"
                onClick={() => setShowStubModal(true)}
                className="rounded border border-cyan-500/40 bg-cyan-500/15 py-1 font-semibold text-cyan-200 hover:bg-cyan-500/25"
              >
                ESP32
              </button>
            </div>
          </div>
        )}
      </div>

      {showStubModal && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 font-mono">
          <div className="flex max-h-[82vh] w-full max-w-2xl flex-col overflow-hidden rounded border border-zinc-700 bg-zinc-950 shadow-2xl">
            <div className="flex items-center justify-between border-b border-zinc-800 px-3 py-2">
              <span className="text-xs font-semibold text-cyan-300">
                {t('hardware.esp32Title')}
              </span>
              <div className="flex gap-2">
                <button
                  type="button"
                  onClick={handleCopyStub}
                  className="rounded border border-emerald-500/50 bg-emerald-500/20 px-2 py-0.5 text-[10px] font-semibold text-emerald-200"
                >
                  {copied ? t('common.copied') : t('common.copy')}
                </button>
                <button
                  type="button"
                  onClick={() => setShowStubModal(false)}
                  className="rounded border border-zinc-700 px-2 py-0.5 text-[10px] text-zinc-300"
                >
                  {t('common.close')}
                </button>
              </div>
            </div>
            <pre className="overflow-auto p-3 text-[10px] leading-relaxed text-zinc-300">
              {getEsp32FirmwareStub()}
            </pre>
          </div>
        </div>
      )}
    </>
  );
}

import { useState } from 'react';
import type {
  RobotControlSettings,
  RobotTwinTelemetry,
} from '../types/robot';

export interface RobotControlPanelProps {
  settings: RobotControlSettings;
  onUpdateSettings: (next: RobotControlSettings) => void;
  telemetry: RobotTwinTelemetry;
  onResetStandby: () => void;
}

export default function RobotControlPanel({
  settings,
  onUpdateSettings,
  telemetry,
  onResetStandby,
}: RobotControlPanelProps) {
  const [open, setOpen] = useState(true);

  return (
    <div className="pointer-events-auto w-72 overflow-hidden rounded border border-zinc-700/90 bg-zinc-950/90 font-mono shadow-xl backdrop-blur-md">
      <button
        type="button"
        onClick={() => setOpen((p) => !p)}
        className="flex w-full items-center justify-between px-3 py-1.5 text-[10px] font-semibold uppercase tracking-wider text-zinc-200 hover:bg-zinc-900"
      >
        <span>{open ? '▼' : '▶'} Robot Twin (44 DOF PD)</span>
        <span className="text-[9px] text-cyan-300">240 Hz</span>
      </button>

      {open && (
        <div className="space-y-2.5 border-t border-zinc-800 p-2.5 text-[10px]">
          {/* Telemetry Grid */}
          <div className="grid grid-cols-2 gap-1.5 text-[9px]">
            <div className="rounded bg-zinc-900 px-2 py-1">
              <div className="text-zinc-500">ACTIVE DOF</div>
              <div className="text-zinc-100 font-semibold">{telemetry.activeDof}</div>
            </div>
            <div className="rounded bg-zinc-900 px-2 py-1">
              <div className="text-zinc-500">RMS ERROR</div>
              <div className="text-cyan-300 font-semibold">
                {telemetry.rmsTrackingErrorDeg.toFixed(1)}°
              </div>
            </div>
            <div className="rounded bg-zinc-900 px-2 py-1">
              <div className="text-zinc-500">PEAK TORQUE</div>
              <div className="truncate text-amber-300 font-semibold">
                {telemetry.peakTorqueNm.toFixed(1)} Nm
              </div>
            </div>
            <div className="rounded bg-zinc-900 px-2 py-1">
              <div className="text-zinc-500">POWER</div>
              <div className="text-emerald-300 font-semibold">
                {telemetry.totalPowerWatts.toFixed(1)} W
              </div>
            </div>
          </div>

          <div className="truncate text-[9px] text-zinc-400">
            Peak Joint: <strong className="text-zinc-200">{telemetry.peakJointId}</strong>
          </div>

          {/* Status Badges */}
          <div className="flex flex-wrap gap-1 text-[8px] font-semibold">
            {telemetry.anySaturated && (
              <span className="rounded border border-amber-500/50 bg-amber-500/20 px-1.5 py-0.5 text-amber-300">
                SATURATED
              </span>
            )}
            {telemetry.anyLimitHit && (
              <span className="rounded border border-rose-500/50 bg-rose-500/20 px-1.5 py-0.5 text-rose-300">
                LIMIT
              </span>
            )}
            {telemetry.selfCollisionActive && (
              <span className="rounded border border-fuchsia-500/50 bg-fuchsia-500/20 px-1.5 py-0.5 text-fuchsia-300">
                COLLISION
              </span>
            )}
          </div>

          {/* Kp / Kd Sliders */}
          <div className="space-y-1.5">
            <div>
              <div className="flex justify-between text-[9px] text-zinc-400">
                <span>Kp Stiffness</span>
                <strong className="text-zinc-200">{settings.kpScale.toFixed(1)}x</strong>
              </div>
              <input
                type="range"
                min={0.2}
                max={2.0}
                step={0.1}
                value={settings.kpScale}
                onChange={(e) =>
                  onUpdateSettings({ ...settings, kpScale: Number(e.target.value) })
                }
                className="w-full accent-cyan-400"
              />
            </div>
            <div>
              <div className="flex justify-between text-[9px] text-zinc-400">
                <span>Kd Damping</span>
                <strong className="text-zinc-200">{settings.kdScale.toFixed(1)}x</strong>
              </div>
              <input
                type="range"
                min={0.2}
                max={2.0}
                step={0.1}
                value={settings.kdScale}
                onChange={(e) =>
                  onUpdateSettings({ ...settings, kdScale: Number(e.target.value) })
                }
                className="w-full accent-sky-400"
              />
            </div>
          </div>

          {/* Toggles */}
          <div className="grid grid-cols-3 gap-1">
            <button
              type="button"
              onClick={() =>
                onUpdateSettings({
                  ...settings,
                  gravityCompEnabled: !settings.gravityCompEnabled,
                })
              }
              className={`rounded border px-1.5 py-1 text-[8px] font-semibold ${
                settings.gravityCompEnabled
                  ? 'border-emerald-500/50 bg-emerald-500/15 text-emerald-300'
                  : 'border-zinc-700 bg-zinc-900 text-zinc-400'
              }`}
            >
              GRAV: {settings.gravityCompEnabled ? 'ON' : 'OFF'}
            </button>
            <button
              type="button"
              onClick={() =>
                onUpdateSettings({
                  ...settings,
                  selfCollisionEnabled: !settings.selfCollisionEnabled,
                })
              }
              className={`rounded border px-1.5 py-1 text-[8px] font-semibold ${
                settings.selfCollisionEnabled
                  ? 'border-sky-500/50 bg-sky-500/15 text-sky-300'
                  : 'border-zinc-700 bg-zinc-900 text-zinc-400'
              }`}
            >
              COLL: {settings.selfCollisionEnabled ? 'ON' : 'OFF'}
            </button>
            <button
              type="button"
              onClick={() =>
                onUpdateSettings({
                  ...settings,
                  showTargetGhost: !settings.showTargetGhost,
                })
              }
              className={`rounded border px-1.5 py-1 text-[8px] font-semibold ${
                settings.showTargetGhost
                  ? 'border-cyan-500/50 bg-cyan-500/15 text-cyan-300'
                  : 'border-zinc-700 bg-zinc-900 text-zinc-400'
              }`}
            >
              GHOST: {settings.showTargetGhost ? 'ON' : 'OFF'}
            </button>
          </div>

          <button
            type="button"
            onClick={onResetStandby}
            className="w-full rounded border border-zinc-700 bg-zinc-900 px-2 py-1 text-[9px] text-zinc-200 hover:bg-zinc-800"
          >
            RESET TO STANDBY
          </button>
        </div>
      )}
    </div>
  );
}

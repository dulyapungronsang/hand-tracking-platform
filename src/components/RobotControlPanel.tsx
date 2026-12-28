import { useState } from 'react';
import type {
  RobotControlSettings,
  RobotTwinTelemetry,
} from '../types/robot';
import type {
  MuscleControlSettings,
  MusculoskeletalTelemetry,
} from '../types/muscles';
import type {
  TactileControlSettings,
  TactileGraspTelemetry,
} from '../types/tactile';
import type {
  GazeMode,
  NeuromotorSettings,
  NeuromotorTelemetry,
} from '../types/neuromotor';
import type {
  GlbLoadStatus,
  HumanoidDriveStatus,
  HumanoidFramingMode,
} from '../robot/glbHumanoidModel';
import { useI18n } from '../i18n/I18nContext';

export interface RobotControlPanelProps {
  settings: RobotControlSettings;
  onUpdateSettings: (next: RobotControlSettings) => void;
  telemetry: RobotTwinTelemetry;
  muscleSettings?: MuscleControlSettings;
  onUpdateMuscleSettings?: (next: MuscleControlSettings) => void;
  muscleTelemetry?: MusculoskeletalTelemetry;
  tactileSettings?: TactileControlSettings;
  onUpdateTactileSettings?: (next: TactileControlSettings) => void;
  tactileTelemetry?: TactileGraspTelemetry;
  neuromotorSettings?: NeuromotorSettings;
  onUpdateNeuromotorSettings?: (next: NeuromotorSettings) => void;
  neuromotorTelemetry?: NeuromotorTelemetry;
  onCoolAllMuscles?: () => void;
  onTestImpact?: (side: 'L' | 'R') => void;
  onResetTableObjects?: () => void;
  onResetStandby: () => void;
  embedded?: boolean;
  glbStatus?: GlbLoadStatus;
  framingMode?: HumanoidFramingMode;
  onChangeFramingMode?: (mode: HumanoidFramingMode) => void;
  onUploadGlbFile?: (file: File) => void;
  onLoadXbot?: () => void;
  testWaveEnabled?: boolean;
  onToggleTestWave?: () => void;
  posePtsCount?: number;
  handCount?: number;
  driveStatus?: HumanoidDriveStatus;
  mirrorMode?: boolean;
  onToggleMirrorMode?: () => void;
  onZeroRestPose?: () => void;
}

export default function RobotControlPanel({
  settings,
  onUpdateSettings,
  telemetry,
  muscleSettings,
  onUpdateMuscleSettings,
  muscleTelemetry,
  tactileSettings,
  onUpdateTactileSettings,
  tactileTelemetry,
  neuromotorSettings,
  onUpdateNeuromotorSettings,
  neuromotorTelemetry,
  onCoolAllMuscles,
  onTestImpact,
  onResetTableObjects,
  onResetStandby,
  embedded = false,
  glbStatus,
  framingMode = 'FULL_BODY',
  onChangeFramingMode,
  onUploadGlbFile,
  onLoadXbot,
  testWaveEnabled = false,
  onToggleTestWave,
  posePtsCount = 0,
  handCount = 0,
  driveStatus = 'STANDBY',
  mirrorMode = true,
  onToggleMirrorMode,
  onZeroRestPose,
}: RobotControlPanelProps) {
  const { t } = useI18n();
  const [open, setOpen] = useState(true);
  const [muscleOpen, setMuscleOpen] = useState(false);
  const [tactileOpen, setTactileOpen] = useState(false);
  const [neuroOpen, setNeuroOpen] = useState(false);

  return (
    <div
      className={
        embedded
          ? 'w-full overflow-hidden font-mono'
          : 'pointer-events-auto w-72 overflow-hidden rounded border border-zinc-700/90 bg-zinc-950/90 font-mono shadow-xl backdrop-blur-md'
      }
    >
      <button
        type="button"
        onClick={() => setOpen((p) => !p)}
        className="flex w-full items-center justify-between px-3 py-1.5 text-[10px] font-semibold uppercase tracking-wider text-zinc-200 hover:bg-zinc-900"
      >
        <span>{open ? '▼' : '▶'} {t('robot.panelTitle')}</span>
        <span className="text-[9px] text-cyan-300">240 Hz</span>
      </button>

      {open && (
        <div className="space-y-2.5 border-t border-zinc-800 p-2.5 text-[10px]">
          {/* 3D Humanoid Model (.GLB) Card */}
          {glbStatus && (
            <div className="space-y-1.5 rounded border border-zinc-800 bg-zinc-900/70 p-2 text-[9px]">
              <div className="flex items-center justify-between">
                <span className="font-semibold text-cyan-300">
                  {t('robot.glbTitle')}
                </span>
                <span
                  className={
                    glbStatus.state === 'LOADED'
                      ? 'text-emerald-300'
                      : glbStatus.state === 'ERROR'
                        ? 'text-amber-300'
                        : 'text-zinc-400'
                  }
                >
                  {glbStatus.state}
                </span>
              </div>
              <div className="truncate rounded bg-zinc-950/80 px-1.5 py-1 font-mono text-[9.5px] tabular-nums text-zinc-300">
                Model:{' '}
                <strong className="text-zinc-100">
                  {glbStatus.state === 'LOADED'
                    ? glbStatus.sourceName
                    : 'FALLBACK'}
                </strong>{' '}
                | Bones: {glbStatus.mappedBones}/{glbStatus.totalBones} |
                PosePts: {posePtsCount} | Hands: {handCount} | Drive:{' '}
                <strong
                  className={
                    driveStatus === 'POSE+HANDS'
                      ? 'text-emerald-300'
                      : driveStatus === 'HANDS_IK' ||
                          driveStatus === 'TEST_CYCLE'
                        ? 'text-cyan-300'
                        : 'text-zinc-400'
                  }
                >
                  {driveStatus}
                </strong>
              </div>
              {glbStatus.state === 'ERROR' && glbStatus.errorMessage && (
                <div className="truncate text-[9px] text-amber-300">
                  {glbStatus.errorMessage}
                </div>
              )}
              <div className="flex gap-1">
                <label className="flex-1 cursor-pointer rounded border border-cyan-500/40 bg-cyan-500/15 py-1.5 text-center font-semibold text-cyan-200 hover:bg-cyan-500/25">
                  {t('robot.uploadGlb')}
                  <input
                    type="file"
                    accept=".glb,.gltf"
                    className="hidden"
                    onChange={(e) => {
                      const f = e.target.files?.[0];
                      if (f) onUploadGlbFile?.(f);
                      e.target.value = '';
                    }}
                  />
                </label>
                <button
                  type="button"
                  onClick={onLoadXbot}
                  className="flex-1 rounded border border-zinc-700 bg-zinc-950 py-1.5 font-semibold text-zinc-200 hover:bg-zinc-800"
                >
                  {t('robot.loadXbot')}
                </button>
                {onToggleTestWave && (
                  <button
                    type="button"
                    onClick={onToggleTestWave}
                    className={`flex-1 rounded border py-1.5 font-semibold ${
                      testWaveEnabled
                        ? 'border-emerald-500/60 bg-emerald-500/25 text-emerald-200'
                        : 'border-zinc-700 bg-zinc-950 text-zinc-300 hover:bg-zinc-800'
                    }`}
                  >
                    {testWaveEnabled ? t('robot.stopWave') : t('robot.testWave')}
                  </button>
                )}
              </div>
              {onChangeFramingMode && (
                <div className="grid grid-cols-2 gap-1">
                  {(['FULL_BODY', 'UPPER_BODY'] as const).map((fm) => (
                    <button
                      key={fm}
                      type="button"
                      onClick={() => onChangeFramingMode(fm)}
                      className={`rounded border py-1 text-[10px] font-semibold ${
                        framingMode === fm
                          ? 'border-emerald-500/50 bg-emerald-500/15 text-emerald-300'
                          : 'border-zinc-700 bg-zinc-950 text-zinc-400'
                      }`}
                    >
                      {fm === 'FULL_BODY' ? t('robot.fullBody') : t('robot.upperBody')}
                    </button>
                  ))}
                </div>
              )}
              {(onToggleMirrorMode || onZeroRestPose) && (
                <div className="grid grid-cols-2 gap-1">
                  {onToggleMirrorMode && (
                    <button
                      type="button"
                      onClick={onToggleMirrorMode}
                      className={`rounded border py-1 text-[10px] font-semibold ${
                        mirrorMode
                          ? 'border-cyan-500/50 bg-cyan-500/15 text-cyan-200'
                          : 'border-zinc-700 bg-zinc-950 text-zinc-400'
                      }`}
                    >
                      {mirrorMode ? t('robot.mirrorOn') : t('robot.mirrorOff')}
                    </button>
                  )}
                  {onZeroRestPose && (
                    <button
                      type="button"
                      onClick={onZeroRestPose}
                      className="rounded border border-zinc-700 bg-zinc-950 py-1 text-[10px] font-semibold text-zinc-200 hover:bg-zinc-800"
                    >
                      {t('robot.zeroRestPose')}
                    </button>
                  )}
                </div>
              )}
              <div className="text-[9px] text-zinc-500">
                {t('robot.dropHint')}
              </div>
            </div>
          )}

          {/* Telemetry Grid */}
          <div className="grid grid-cols-2 gap-1.5 text-[9px]">
            <div className="rounded bg-zinc-900 px-2 py-1">
              <div className="text-zinc-500">{t('robot.activeDof')}</div>
              <div className="text-zinc-100 font-semibold">{telemetry.activeDof}</div>
            </div>
            <div className="rounded bg-zinc-900 px-2 py-1">
              <div className="text-zinc-500">{t('robot.rmsError')}</div>
              <div className="text-cyan-300 font-semibold">
                {telemetry.rmsTrackingErrorDeg.toFixed(1)}°
              </div>
            </div>
            <div className="rounded bg-zinc-900 px-2 py-1">
              <div className="text-zinc-500">{t('robot.peakTorque')}</div>
              <div className="truncate text-amber-300 font-semibold">
                {telemetry.peakTorqueNm.toFixed(1)} Nm
              </div>
            </div>
            <div className="rounded bg-zinc-900 px-2 py-1">
              <div className="text-zinc-500">{t('robot.power')}</div>
              <div className="text-emerald-300 font-semibold">
                {telemetry.totalPowerWatts.toFixed(1)} W
              </div>
            </div>
          </div>

          <div className="truncate text-[10px] text-zinc-400">
            {t('robot.peakJoint')}: <strong className="text-zinc-200">{telemetry.peakJointId}</strong>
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

          {/* Phase 17: Collapsible Muscles & Tendons */}
          {muscleSettings && onUpdateMuscleSettings && (
            <div className="border-t border-zinc-800 pt-2">
              <button
                type="button"
                onClick={() => setMuscleOpen((p) => !p)}
                className="flex w-full items-center justify-between text-[9px] font-semibold uppercase tracking-wider text-zinc-300"
              >
                <span>{muscleOpen ? '▼' : '▶'} Muscles &amp; Tendons (Ph 17)</span>
                <span className="text-teal-300">
                  {muscleSettings.driveMode === 'TENDON_MUSCLE' ? 'TENDON' : 'PD'}
                </span>
              </button>

              {muscleOpen && (
                <div className="mt-2 space-y-2">
                  <div className="grid grid-cols-2 gap-1">
                    {(['TENDON_MUSCLE', 'IDEAL_PD'] as const).map((dm) => (
                      <button
                        key={dm}
                        type="button"
                        onClick={() =>
                          onUpdateMuscleSettings({ ...muscleSettings, driveMode: dm })
                        }
                        className={`rounded border px-1.5 py-1 text-[8px] font-semibold ${
                          muscleSettings.driveMode === dm
                            ? 'border-teal-500/50 bg-teal-500/20 text-teal-200'
                            : 'border-zinc-700 bg-zinc-900 text-zinc-400'
                        }`}
                      >
                        {dm === 'TENDON_MUSCLE' ? 'TENDON MUSCLE' : 'IDEAL PD'}
                      </button>
                    ))}
                  </div>

                  <div>
                    <div className="flex justify-between text-[9px] text-zinc-400">
                      <span>Muscle Strength</span>
                      <strong className="text-zinc-200">
                        {muscleSettings.strengthScale.toFixed(1)}x
                      </strong>
                    </div>
                    <input
                      type="range"
                      min={0.3}
                      max={2.0}
                      step={0.1}
                      value={muscleSettings.strengthScale}
                      onChange={(e) =>
                        onUpdateMuscleSettings({
                          ...muscleSettings,
                          strengthScale: Number(e.target.value),
                        })
                      }
                      className="w-full accent-teal-400"
                    />
                  </div>

                  <div className="grid grid-cols-2 gap-1 text-[8px] font-semibold">
                    <button
                      type="button"
                      onClick={() =>
                        onUpdateMuscleSettings({
                          ...muscleSettings,
                          showMuscles: !muscleSettings.showMuscles,
                        })
                      }
                      className={`rounded border px-1 py-1 ${
                        muscleSettings.showMuscles
                          ? 'border-cyan-500/50 bg-cyan-500/15 text-cyan-300'
                          : 'border-zinc-700 bg-zinc-900 text-zinc-400'
                      }`}
                    >
                      MUSCLES: {muscleSettings.showMuscles ? 'ON' : 'OFF'}
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        onUpdateMuscleSettings({
                          ...muscleSettings,
                          showPulleys: !muscleSettings.showPulleys,
                        })
                      }
                      className={`rounded border px-1 py-1 ${
                        muscleSettings.showPulleys
                          ? 'border-sky-500/50 bg-sky-500/15 text-sky-300'
                          : 'border-zinc-700 bg-zinc-900 text-zinc-400'
                      }`}
                    >
                      PULLEYS: {muscleSettings.showPulleys ? 'ON' : 'OFF'}
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        onUpdateMuscleSettings({
                          ...muscleSettings,
                          xrayChassis: !muscleSettings.xrayChassis,
                        })
                      }
                      className={`rounded border px-1 py-1 ${
                        muscleSettings.xrayChassis
                          ? 'border-amber-500/50 bg-amber-500/15 text-amber-300'
                          : 'border-zinc-700 bg-zinc-900 text-zinc-400'
                      }`}
                    >
                      X-RAY: {muscleSettings.xrayChassis ? 'ON' : 'OFF'}
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        onUpdateMuscleSettings({
                          ...muscleSettings,
                          forceVelocityEnabled:
                            !muscleSettings.forceVelocityEnabled,
                        })
                      }
                      className={`rounded border px-1 py-1 ${
                        muscleSettings.forceVelocityEnabled
                          ? 'border-emerald-500/50 bg-emerald-500/15 text-emerald-300'
                          : 'border-zinc-700 bg-zinc-900 text-zinc-400'
                      }`}
                    >
                      HILL F-V: {muscleSettings.forceVelocityEnabled ? 'ON' : 'OFF'}
                    </button>
                  </div>

                  {muscleTelemetry && (
                    <div className="space-y-1.5 rounded bg-zinc-900/70 p-2 text-[9px]">
                      <div className="flex justify-between">
                        <span className="text-zinc-500">TOTAL TENSION</span>
                        <strong className="text-teal-300">
                          {muscleTelemetry.totalTensionN} N
                        </strong>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-zinc-500">TORQUE RESIDUAL</span>
                        <strong className="text-amber-300">
                          {muscleTelemetry.torqueResidualRmsNm.toFixed(2)} Nm
                        </strong>
                      </div>
                      <div className="space-y-1 pt-1">
                        {muscleTelemetry.topMuscles.map((m) => (
                          <div key={m.id}>
                            <div className="flex justify-between text-[8px]">
                              <span className="truncate text-zinc-300">
                                {m.label}
                              </span>
                              <span className="text-zinc-400">
                                {Math.round(m.loadRatio * 100)}% ·{' '}
                                {Math.round(m.tensionN)}N
                              </span>
                            </div>
                            <div className="h-1 w-full overflow-hidden rounded bg-zinc-800">
                              <div
                                className="h-full transition-all duration-75"
                                style={{
                                  width: `${Math.min(100, Math.round(m.loadRatio * 100))}%`,
                                  backgroundColor:
                                    m.loadRatio > 0.8
                                      ? '#f43f5e'
                                      : m.loadRatio > 0.5
                                        ? '#f59e0b'
                                        : '#14b8a6',
                                }}
                              />
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              )}
            </div>
          )}

          {/* Phase 18: Collapsible Tendon Hand & Tactile Grasp */}
          {tactileSettings && onUpdateTactileSettings && (
            <div className="border-t border-zinc-800 pt-2">
              <button
                type="button"
                onClick={() => setTactileOpen((p) => !p)}
                className="flex w-full items-center justify-between text-[9px] font-semibold uppercase tracking-wider text-zinc-300"
              >
                <span>{tactileOpen ? '▼' : '▶'} {t('robot.tactileTitle')}</span>
                <span
                  className={
                    tactileTelemetry?.fragileCupCrushed
                      ? 'text-rose-400'
                      : 'text-emerald-300'
                  }
                >
                  {tactileTelemetry?.fragileCupCrushed ? 'CRUSHED' : 'INTACT'}
                </span>
              </button>

              {tactileOpen && (
                <div className="mt-2 space-y-2">
                  <div className="grid grid-cols-2 gap-1">
                    {(['ADAPTIVE_COMPLIANCE', 'RAW'] as const).map((cm) => (
                      <button
                        key={cm}
                        type="button"
                        onClick={() =>
                          onUpdateTactileSettings({
                            ...tactileSettings,
                            complianceMode: cm,
                          })
                        }
                        className={`rounded border px-1.5 py-1 text-[8px] font-semibold ${
                          tactileSettings.complianceMode === cm
                            ? 'border-emerald-500/50 bg-emerald-500/20 text-emerald-200'
                            : 'border-zinc-700 bg-zinc-900 text-zinc-400'
                        }`}
                      >
                        {cm === 'ADAPTIVE_COMPLIANCE' ? 'COMPLIANT' : 'RAW'}
                      </button>
                    ))}
                  </div>

                  <div className="space-y-1">
                    <div className="flex justify-between text-[9px] text-zinc-400">
                      <span>Friction (mu)</span>
                      <strong className="text-zinc-200">
                        {tactileSettings.frictionMuScale.toFixed(1)}x
                      </strong>
                    </div>
                    <input
                      type="range"
                      min={0.4}
                      max={1.4}
                      step={0.1}
                      value={tactileSettings.frictionMuScale}
                      onChange={(e) =>
                        onUpdateTactileSettings({
                          ...tactileSettings,
                          frictionMuScale: Number(e.target.value),
                        })
                      }
                      className="w-full accent-emerald-400"
                    />
                    <div className="flex justify-between text-[9px] text-zinc-400">
                      <span>Compliance Softness</span>
                      <strong className="text-zinc-200">
                        {tactileSettings.complianceSoftness.toFixed(1)}x
                      </strong>
                    </div>
                    <input
                      type="range"
                      min={0.2}
                      max={1.5}
                      step={0.1}
                      value={tactileSettings.complianceSoftness}
                      onChange={(e) =>
                        onUpdateTactileSettings({
                          ...tactileSettings,
                          complianceSoftness: Number(e.target.value),
                        })
                      }
                      className="w-full accent-cyan-400"
                    />
                  </div>

                  <div className="grid grid-cols-3 gap-1 text-[8px] font-semibold">
                    <button
                      type="button"
                      onClick={() =>
                        onUpdateTactileSettings({
                          ...tactileSettings,
                          showFingerTendons: !tactileSettings.showFingerTendons,
                        })
                      }
                      className={`rounded border px-1 py-1 ${
                        tactileSettings.showFingerTendons
                          ? 'border-cyan-500/50 bg-cyan-500/15 text-cyan-300'
                          : 'border-zinc-700 bg-zinc-900 text-zinc-400'
                      }`}
                    >
                      TENDONS
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        onUpdateTactileSettings({
                          ...tactileSettings,
                          showContactForces: !tactileSettings.showContactForces,
                        })
                      }
                      className={`rounded border px-1 py-1 ${
                        tactileSettings.showContactForces
                          ? 'border-amber-500/50 bg-amber-500/15 text-amber-300'
                          : 'border-zinc-700 bg-zinc-900 text-zinc-400'
                      }`}
                    >
                      FORCES
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        onUpdateTactileSettings({
                          ...tactileSettings,
                          syncRealProp: !tactileSettings.syncRealProp,
                        })
                      }
                      className={`rounded border px-1 py-1 ${
                        tactileSettings.syncRealProp
                          ? 'border-sky-500/50 bg-sky-500/15 text-sky-300'
                          : 'border-zinc-700 bg-zinc-900 text-zinc-400'
                      }`}
                    >
                      REAL PROP
                    </button>
                  </div>

                  {tactileTelemetry && (
                    <div className="space-y-1.5 rounded bg-zinc-900/70 p-2 text-[9px]">
                      <div className="flex justify-between">
                        <span className="text-zinc-500">TOTAL GRIP</span>
                        <strong className="text-emerald-300">
                          {tactileTelemetry.totalGripForceN.toFixed(1)} N
                        </strong>
                      </div>
                      <div className="flex items-center justify-between">
                        <span className="text-zinc-500">CUP / SLIP</span>
                        <span className="flex gap-1 text-[8px] font-semibold">
                          <span
                            className={
                              tactileTelemetry.fragileCupCrushed
                                ? 'text-rose-400'
                                : 'text-sky-300'
                            }
                          >
                            {tactileTelemetry.fragileCupCrushed
                              ? 'CRUSHED'
                              : 'INTACT'}
                          </span>
                          {tactileTelemetry.activeSlipCount > 0 && (
                            <span className="text-fuchsia-400">
                              SLIP×{tactileTelemetry.activeSlipCount}
                            </span>
                          )}
                        </span>
                      </div>
                      {/* Compact 12-taxel L/R matrix */}
                      <div className="grid grid-cols-6 gap-1 pt-1">
                        {tactileTelemetry.taxels.map((tx) => (
                          <div
                            key={tx.id}
                            title={`${tx.id}: ${tx.normalForceN.toFixed(1)}N`}
                            className={`rounded px-0.5 py-0.5 text-center text-[7px] font-semibold ${
                              tx.slipping
                                ? 'bg-fuchsia-500/40 text-fuchsia-100'
                                : tx.loadRatio > 0.5
                                  ? 'bg-amber-500/40 text-amber-100'
                                  : tx.normalForceN > 0.1
                                    ? 'bg-emerald-500/40 text-emerald-100'
                                    : 'bg-zinc-800 text-zinc-500'
                            }`}
                          >
                            {tx.side}
                            {tx.id.split('_')[1][0]}
                          </div>
                        ))}
                      </div>
                    </div>
                  )}

                  <button
                    type="button"
                    onClick={onResetTableObjects}
                    className="w-full rounded border border-zinc-700 bg-zinc-900 px-2 py-1 text-[9px] text-zinc-200 hover:bg-zinc-800"
                  >
                    RESET TABLE OBJECTS
                  </button>
                </div>
              )}
            </div>
          )}

          {/* Phase 19: Collapsible Neuromotor, Fatigue & Reflex */}
          {neuromotorSettings && onUpdateNeuromotorSettings && (
            <div className="border-t border-zinc-800 pt-2">
              <button
                type="button"
                onClick={() => setNeuroOpen((p) => !p)}
                className="flex w-full items-center justify-between text-[9px] font-semibold uppercase tracking-wider text-zinc-300"
              >
                <span>{neuroOpen ? '▼' : '▶'} Neuromotor &amp; Reflex (Ph 19)</span>
                <span className="text-amber-300">
                  {neuromotorTelemetry
                    ? `${neuromotorTelemetry.maxTempC.toFixed(1)}°C`
                    : '36.5°C'}
                </span>
              </button>

              {neuroOpen && (
                <div className="mt-2 space-y-2">
                  {/* Co-contraction AUTO/MANUAL + Slider */}
                  <div className="space-y-1">
                    <div className="flex items-center justify-between text-[9px] text-zinc-400">
                      <span>
                        Co-Contract:{' '}
                        <strong className="text-zinc-200">
                          {Math.round(
                            (neuromotorTelemetry?.coContractionLevel ?? 0) * 100
                          )}
                          %
                        </strong>
                      </span>
                      <button
                        type="button"
                        onClick={() =>
                          onUpdateNeuromotorSettings({
                            ...neuromotorSettings,
                            coContractionMode:
                              neuromotorSettings.coContractionMode === 'AUTO'
                                ? 'MANUAL'
                                : 'AUTO',
                          })
                        }
                        className="rounded border border-zinc-700 px-1.5 py-0.5 text-[8px] text-cyan-300"
                      >
                        {neuromotorSettings.coContractionMode}
                      </button>
                    </div>
                    {neuromotorSettings.coContractionMode === 'MANUAL' && (
                      <input
                        type="range"
                        min={0}
                        max={1}
                        step={0.05}
                        value={neuromotorSettings.manualCoContraction}
                        onChange={(e) =>
                          onUpdateNeuromotorSettings({
                            ...neuromotorSettings,
                            manualCoContraction: Number(e.target.value),
                          })
                        }
                        className="w-full accent-cyan-400"
                      />
                    )}
                  </div>

                  {/* Fatigue / Thermal / Reflex Toggles */}
                  <div className="grid grid-cols-3 gap-1 text-[8px] font-semibold">
                    <button
                      type="button"
                      onClick={() =>
                        onUpdateNeuromotorSettings({
                          ...neuromotorSettings,
                          fatigueEnabled: !neuromotorSettings.fatigueEnabled,
                        })
                      }
                      className={`rounded border px-1 py-1 ${
                        neuromotorSettings.fatigueEnabled
                          ? 'border-amber-500/50 bg-amber-500/15 text-amber-300'
                          : 'border-zinc-700 bg-zinc-900 text-zinc-400'
                      }`}
                    >
                      FATIGUE
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        onUpdateNeuromotorSettings({
                          ...neuromotorSettings,
                          fatigueRate:
                            neuromotorSettings.fatigueRate === 1 ? 5 : 1,
                        })
                      }
                      className="rounded border border-zinc-700 bg-zinc-900 px-1 py-1 text-zinc-200"
                    >
                      {neuromotorSettings.fatigueRate}x RATE
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        onUpdateNeuromotorSettings({
                          ...neuromotorSettings,
                          thermalViewEnabled:
                            !neuromotorSettings.thermalViewEnabled,
                        })
                      }
                      className={`rounded border px-1 py-1 ${
                        neuromotorSettings.thermalViewEnabled
                          ? 'border-rose-500/50 bg-rose-500/20 text-rose-300'
                          : 'border-zinc-700 bg-zinc-900 text-zinc-400'
                      }`}
                    >
                      THERMAL
                    </button>
                  </div>

                  {/* Reflex & Impact Test */}
                  <div className="grid grid-cols-3 gap-1 text-[8px] font-semibold">
                    <button
                      type="button"
                      onClick={() =>
                        onUpdateNeuromotorSettings({
                          ...neuromotorSettings,
                          reflexEnabled: !neuromotorSettings.reflexEnabled,
                        })
                      }
                      className={`rounded border px-1 py-1 ${
                        neuromotorSettings.reflexEnabled
                          ? 'border-emerald-500/50 bg-emerald-500/15 text-emerald-300'
                          : 'border-zinc-700 bg-zinc-900 text-zinc-400'
                      }`}
                    >
                      REFLEX
                    </button>
                    <button
                      type="button"
                      onClick={() => onTestImpact?.('L')}
                      className="rounded border border-rose-500/40 bg-rose-500/10 px-1 py-1 text-rose-300 hover:bg-rose-500/20"
                    >
                      IMPACT L
                    </button>
                    <button
                      type="button"
                      onClick={() => onTestImpact?.('R')}
                      className="rounded border border-rose-500/40 bg-rose-500/10 px-1 py-1 text-rose-300 hover:bg-rose-500/20"
                    >
                      IMPACT R
                    </button>
                  </div>

                  {/* Gaze Coupling Selector */}
                  <div className="grid grid-cols-3 gap-1 text-[7px] font-semibold">
                    {(['USER_GAZE', 'TRACK_OBJECT', 'TRACK_HAND'] as GazeMode[]).map(
                      (gm) => (
                        <button
                          key={gm}
                          type="button"
                          onClick={() =>
                            onUpdateNeuromotorSettings({
                              ...neuromotorSettings,
                              gazeMode: gm,
                            })
                          }
                          className={`rounded border px-1 py-1 ${
                            neuromotorSettings.gazeMode === gm
                              ? 'border-sky-500/50 bg-sky-500/20 text-sky-200'
                              : 'border-zinc-700 bg-zinc-900 text-zinc-400'
                          }`}
                        >
                          {gm === 'USER_GAZE'
                            ? 'USER EYE'
                            : gm === 'TRACK_OBJECT'
                              ? 'OBJECT'
                              : 'HAND'}
                        </button>
                      )
                    )}
                  </div>

                  {neuromotorTelemetry && (
                    <div className="grid grid-cols-2 gap-1 rounded bg-zinc-900/70 p-2 text-[8px]">
                      <div>
                        <span className="text-zinc-500">AVG FATIGUE:</span>{' '}
                        <strong className="text-amber-300">
                          {Math.round(neuromotorTelemetry.avgFatigue * 100)}%
                        </strong>
                      </div>
                      <div>
                        <span className="text-zinc-500">TREMOR:</span>{' '}
                        <strong className="text-cyan-300">
                          {neuromotorTelemetry.tremorRms.toFixed(3)}
                        </strong>
                      </div>
                      <div>
                        <span className="text-zinc-500">L REFLEX:</span>{' '}
                        <strong
                          className={
                            neuromotorTelemetry.leftReflex.phase === 'WITHDRAWING'
                              ? 'text-rose-400'
                              : 'text-emerald-300'
                          }
                        >
                          {neuromotorTelemetry.leftReflex.phase}
                        </strong>
                      </div>
                      <div>
                        <span className="text-zinc-500">R REFLEX:</span>{' '}
                        <strong
                          className={
                            neuromotorTelemetry.rightReflex.phase === 'WITHDRAWING'
                              ? 'text-rose-400'
                              : 'text-emerald-300'
                          }
                        >
                          {neuromotorTelemetry.rightReflex.phase}
                        </strong>
                      </div>
                    </div>
                  )}

                  <button
                    type="button"
                    onClick={onCoolAllMuscles}
                    className="w-full rounded border border-zinc-700 bg-zinc-900 px-2 py-1 text-[9px] text-sky-300 hover:bg-zinc-800"
                  >
                    COOL / REST ALL MUSCLES
                  </button>
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

import { useEffect, useState } from 'react';
import {
  WORKSTATION_PRESETS,
  type PresetId,
} from '../config/workstationPresets';
import type { CameraStreamEntry } from '../types/stream';
import { getArucoMarkerSvg } from '../vision/arucoDetector';
import type { BoneCaptureStatus, BodyBoneProfile } from '../vision/boneCalibration';
import { getCharucoBoardSvg } from '../vision/charucoDetector';
import type { CameraCalibration } from '../vision/calibration';
import { useI18n } from '../i18n/I18nContext';

export interface SetupWizardModalProps {
  open: boolean;
  onClose: () => void;
  /** True when Hardware HIL is armed — Escape must trigger E-Stop instead of closing! */
  hardwareArmed: boolean;
  streams: CameraStreamEntry[];
  localCamActive: boolean;
  onEnableLocalCam: () => void;
  calibrations: Map<string, CameraCalibration>;
  onTriggerArUcoScan: () => void;
  onTriggerCharucoBaScan: () => void;
  boneProfile: BodyBoneProfile;
  boneCaptureStatus: BoneCaptureStatus | null;
  onStartTPoseCapture: () => void;
  onResetBoneProfile: () => void;
  activePresetId: PresetId;
  onLaunchPreset: (presetId: PresetId) => void;
}

type WizardStep = 0 | 1 | 2 | 3;

const STEP_LABELS = [
  '1. Cameras',
  '2. Calibration',
  '3. T-Pose',
  '4. Launch',
] as const;

/**
 * 60-Second Guided Setup Wizard (Phase 22).
 * Single source of truth: delegates all scans/timers to existing App.tsx triggers.
 * Escape closes the modal ONLY when Hardware HIL is NOT armed.
 */
export default function SetupWizardModal({
  open,
  onClose,
  hardwareArmed,
  streams,
  localCamActive,
  onEnableLocalCam,
  calibrations,
  onTriggerArUcoScan,
  onTriggerCharucoBaScan,
  boneProfile,
  boneCaptureStatus,
  onStartTPoseCapture,
  onResetBoneProfile,
  activePresetId,
  onLaunchPreset,
}: SetupWizardModalProps) {
  const { t } = useI18n();
  const camerasReady = streams.length >= 2;
  const calibratedCount = calibrations.size;
  const calibrationDone = calibratedCount > 0;
  const boneDone = boneProfile.sampleCount > 0;

  const [step, setStep] = useState<WizardStep>(0);
  const [selectedPreset, setSelectedPreset] = useState<PresetId>(activePresetId);
  const [boardPreview, setBoardPreview] = useState<'NONE' | 'CHARUCO' | 'ARUCO'>('NONE');
  const [scanNotice, setScanNotice] = useState<string | null>(null);

  // Auto-open on the first incomplete step whenever opened
  useEffect(() => {
    if (!open) return;
    setSelectedPreset(activePresetId);
    setScanNotice(null);
    if (!camerasReady && streams.length === 0) setStep(0);
    else if (!calibrationDone) setStep(1);
    else if (!boneDone) setStep(2);
    else setStep(3);
  }, [open, activePresetId, camerasReady, streams.length, calibrationDone, boneDone]);

  // Safety guard: Escape closes modal ONLY when Hardware HIL is NOT armed
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && !hardwareArmed) {
        onClose();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, hardwareArmed, onClose]);

  if (!open) return null;

  const stepDone = [streams.length >= 1, calibrationDone, boneDone, false];
  const recommendedPresetId: PresetId =
    streams.length >= 2 ? 'PRECISION_MOCAP' : 'QUICK_DEMO';
  const capturingPose =
    boneCaptureStatus?.phase === 'COUNTDOWN' ||
    boneCaptureStatus?.phase === 'CAPTURING';

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 font-mono">
      <div
        className="hud-panel flex w-full max-w-[640px] flex-col overflow-hidden shadow-2xl"
        style={{ backgroundColor: 'var(--bg-chassis)' }}
      >
        {/* Modal Header */}
        <div
          className="flex items-center justify-between px-4 py-2.5"
          style={{ borderBottom: '1px solid var(--line-default)' }}
        >
          <div className="flex items-center gap-2">
            <span className="text-xs font-semibold tracking-wider text-[var(--ink-primary)]">
              {t('wizard.title')}
            </span>
            <span className="hud-badge-signal">
              {camerasReady && calibrationDone && boneDone ? 'ALL READY' : 'WIZARD'}
            </span>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="hud-btn px-2 py-1 text-[10px]"
            title="Close Setup Wizard"
          >
            ✕
          </button>
        </div>

        {/* Auto-Detecting Stepper Bar */}
        <div
          className="grid grid-cols-4 text-[10px]"
          style={{
            backgroundColor: 'var(--bg-panel)',
            borderBottom: '1px solid var(--line-subtle)',
          }}
        >
          {STEP_LABELS.map((label, idx) => {
            const s = idx as WizardStep;
            const active = step === s;
            const done = stepDone[idx];
            return (
              <button
                key={label}
                type="button"
                onClick={() => setStep(s)}
                className="flex items-center justify-center gap-1.5 py-2 font-semibold transition-colors duration-75"
                style={{
                  borderLeft: idx > 0 ? '1px solid var(--line-subtle)' : 'none',
                  borderBottom: active
                    ? '2px solid var(--sig-cyan)'
                    : '2px solid transparent',
                  color: active
                    ? 'var(--sig-cyan)'
                    : done
                      ? 'var(--sig-nominal)'
                      : 'var(--ink-muted)',
                }}
              >
                {done && !active ? '✓' : null}
                <span>{label}</span>
              </button>
            );
          })}
        </div>

        {/* Step Body */}
        <div className="hud-scroll max-h-[65vh] overflow-y-auto p-4 text-[11px]">
          {step === 0 && (
            <div className="space-y-3">
              <div className="flex items-center justify-between">
                <div>
                  <div className="font-semibold text-[var(--ink-primary)]">
                    Cameras &amp; Transport (~10s)
                  </div>
                  <div className="text-[10px] text-[var(--ink-secondary)]">
                    Use 2+ cameras for true 3D depth triangulation, or 1 camera for quick monocular mode.
                  </div>
                </div>
                {!localCamActive && (
                  <button
                    type="button"
                    onClick={onEnableLocalCam}
                    className="hud-btn hud-btn-active shrink-0 px-3 py-1.5"
                  >
                    Enable Local Camera
                  </button>
                )}
              </div>

              <div className="overflow-hidden rounded border border-[var(--line-default)] bg-[var(--bg-panel)]">
                {streams.length === 0 ? (
                  <div className="px-3 py-5 text-center text-[10px] text-[var(--ink-muted)]">
                    No camera streams online yet. Click &quot;Enable Local Camera&quot; or connect a phone Detector.
                  </div>
                ) : (
                  <table className="w-full text-left text-[10px]">
                    <thead className="border-b border-[var(--line-subtle)] text-[9px] text-[var(--ink-muted)]">
                      <tr>
                        <th className="px-3 py-1.5">CAMERA</th>
                        <th className="px-2 py-1.5">LINK</th>
                        <th className="px-2 py-1.5">FPS</th>
                        <th className="px-2 py-1.5">RTT</th>
                        <th className="px-2 py-1.5">STATUS</th>
                      </tr>
                    </thead>
                    <tbody>
                      {streams.map((st) => (
                        <tr
                          key={st.cameraId}
                          className="border-t border-[var(--line-subtle)] text-[var(--ink-primary)]"
                        >
                          <td className="px-3 py-1.5 font-semibold">{st.label}</td>
                          <td className="px-2 py-1.5 text-[var(--ink-secondary)]">
                            {st.isLocal ? 'LOCAL' : st.transport ?? 'RELAY'}
                          </td>
                          <td className="hud-value px-2 py-1.5">{st.fps}</td>
                          <td className="hud-value px-2 py-1.5">
                            {st.isLocal ? '0ms' : `${Math.round(st.latencyMs)}ms`}
                          </td>
                          <td className="px-2 py-1.5">
                            <span
                              className={
                                st.status === 'ONLINE'
                                  ? 'hud-badge-nominal'
                                  : 'hud-badge-caution'
                              }
                            >
                              {st.status}
                            </span>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
              </div>

              {streams.length === 1 && (
                <div className="rounded border border-amber-500/40 bg-amber-500/10 px-3 py-2 text-[10px] text-amber-200">
                  1 camera detected — monocular depth estimation active. Add a phone Detector for full multi-view triangulation.
                </div>
              )}
              {camerasReady && (
                <div className="rounded border border-emerald-500/40 bg-emerald-500/10 px-3 py-2 text-[10px] text-emerald-200">
                  READY — {streams.length} synchronized camera streams detected.
                </div>
              )}
            </div>
          )}

          {step === 1 && (
            <div className="space-y-3">
              <div className="flex items-center justify-between gap-2">
                <div>
                  <div className="font-semibold text-[var(--ink-primary)]">
                    Space &amp; Lens Calibration (~25s)
                  </div>
                  <div className="text-[10px] text-[var(--ink-secondary)]">
                    Delegates directly to the existing Phase 8 ArUco &amp; Phase 12 ChArUco BA engines.
                  </div>
                </div>
                <button
                  type="button"
                  onClick={() =>
                    setBoardPreview((p) =>
                      p === 'CHARUCO' ? 'ARUCO' : p === 'ARUCO' ? 'NONE' : 'CHARUCO'
                    )
                  }
                  className="hud-btn shrink-0 px-2.5 py-1.5"
                >
                  {boardPreview === 'NONE'
                    ? 'Show / Print Board'
                    : boardPreview === 'CHARUCO'
                      ? 'Show ArUco ID 0'
                      : 'Hide Board'}
                </button>
              </div>

              {/* Per-Camera Calibration Badges */}
              <div className="flex flex-wrap gap-1.5">
                {streams.map((st) => {
                  const cal = calibrations.get(st.cameraId);
                  return (
                    <span
                      key={st.cameraId}
                      className={
                        cal ? 'hud-badge-nominal' : 'hud-badge-caution'
                      }
                    >
                      {st.label}:{' '}
                      {cal
                        ? `${cal.method ?? 'CAL'} ±${(
                            cal.residualErrorMeters * 100
                          ).toFixed(1)}cm`
                        : 'UNCALIBRATED'}
                    </span>
                  );
                })}
                {streams.length === 0 && (
                  <span className="hud-badge-caution">No online cameras</span>
                )}
              </div>

              {/* 3 Action Cards */}
              <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
                <button
                  type="button"
                  onClick={() => {
                    onTriggerCharucoBaScan();
                    setScanNotice('Triggered ChArUco Multi-Cam BA scan (4s). Check Cameras tab for live progress.');
                  }}
                  className="flex flex-col gap-1 rounded border border-[var(--sig-cyan)]/50 bg-[var(--bg-panel)] p-3 text-left hover:bg-[var(--bg-elevated)]"
                >
                  <span className="text-[10px] font-bold text-[var(--sig-cyan)]">
                    ChArUco BA (4s)
                  </span>
                  <span className="text-[9px] text-[var(--ink-secondary)]">
                    Recommended for 2+ cameras. Jointly refines extrinsics &amp; lens distortion.
                  </span>
                </button>

                <button
                  type="button"
                  onClick={() => {
                    onTriggerArUcoScan();
                    setScanNotice('Triggered Quick Table ArUco scan (2s). Place Marker ID 0 flat on the table.');
                  }}
                  className="flex flex-col gap-1 rounded border border-[var(--line-default)] bg-[var(--bg-panel)] p-3 text-left hover:bg-[var(--bg-elevated)]"
                >
                  <span className="text-[10px] font-bold text-[var(--ink-primary)]">
                    Quick ArUco (2s)
                  </span>
                  <span className="text-[9px] text-[var(--ink-secondary)]">
                    Fast single-marker table alignment using DICT_4X4_50 ID 0.
                  </span>
                </button>

                <button
                  type="button"
                  onClick={() => setStep(2)}
                  className="flex flex-col gap-1 rounded border border-[var(--line-default)] bg-[var(--bg-panel)] p-3 text-left hover:bg-[var(--bg-elevated)]"
                >
                  <span className="text-[10px] font-bold text-[var(--ink-secondary)]">
                    Skip / Use Cached
                  </span>
                  <span className="text-[9px] text-[var(--ink-muted)]">
                    Advance immediately using cached or default workspace coordinates.
                  </span>
                </button>
              </div>

              {scanNotice && (
                <div className="rounded border border-cyan-500/40 bg-cyan-500/10 px-3 py-1.5 text-[10px] text-cyan-200">
                  {scanNotice}
                </div>
              )}

              {boardPreview !== 'NONE' && (
                <div className="flex flex-col items-center rounded border border-[var(--line-default)] bg-white p-3">
                  <div
                    className="max-h-56 w-auto"
                    dangerouslySetInnerHTML={{
                      __html:
                        boardPreview === 'CHARUCO'
                          ? getCharucoBoardSvg(5, 7)
                          : getArucoMarkerSvg(0),
                    }}
                  />
                  <div className="mt-1 text-[9px] text-zinc-700">
                    {boardPreview === 'CHARUCO'
                      ? 'ChArUco 5×7 Board (4×6 corners, 17 markers)'
                      : 'DICT_4X4_50 Marker ID 0'}
                  </div>
                </div>
              )}
            </div>
          )}

          {step === 2 && (
            <div className="space-y-3">
              <div>
                <div className="font-semibold text-[var(--ink-primary)]">
                  Body Proportions / T-Pose (~15s)
                </div>
                <div className="text-[10px] text-[var(--ink-secondary)]">
                  Locks real bone lengths and auto-measures your floor plane below table height.
                </div>
              </div>

              {capturingPose && boneCaptureStatus ? (
                /* Distance-Readable Countdown View (legible from 2m away) */
                <div className="flex flex-col items-center gap-3 rounded border border-[var(--sig-cyan)]/60 bg-[var(--bg-panel)] py-6 text-center">
                  <div className="hud-label">
                    {boneCaptureStatus.phase === 'COUNTDOWN'
                      ? t('wizard.tposeReady')
                      : t('wizard.tposeHold')}
                  </div>
                  <div
                    className="hud-value text-5xl font-bold"
                    style={{ color: 'var(--sig-cyan)' }}
                  >
                    {boneCaptureStatus.phase === 'COUNTDOWN'
                      ? Math.max(1, Math.ceil(boneCaptureStatus.remainingSec))
                      : `${boneCaptureStatus.collectedSamples}/${boneCaptureStatus.targetSamples}`}
                  </div>
                  <div className="h-2.5 w-64 overflow-hidden rounded bg-[var(--bg-control)]">
                    <div
                      className="h-full transition-all duration-75"
                      style={{
                        width: `${Math.min(
                          100,
                          boneCaptureStatus.phase === 'COUNTDOWN'
                            ? ((3 - boneCaptureStatus.remainingSec) / 3) * 100
                            : (boneCaptureStatus.collectedSamples /
                                Math.max(1, boneCaptureStatus.targetSamples)) *
                              100
                        )}%`,
                        backgroundColor: 'var(--sig-nominal)',
                      }}
                    />
                  </div>
                </div>
              ) : (
                <>
                  <div className="grid grid-cols-3 gap-2">
                    <div className="rounded border border-[var(--line-default)] bg-[var(--bg-panel)] p-2.5">
                      <div className="hud-label">Upper Arm</div>
                      <div className="hud-kpi mt-1">
                        {(boneProfile.upperArm * 100).toFixed(1)} cm
                      </div>
                    </div>
                    <div className="rounded border border-[var(--line-default)] bg-[var(--bg-panel)] p-2.5">
                      <div className="hud-label">Thigh + Shin</div>
                      <div className="hud-kpi mt-1">
                        {((boneProfile.thigh + boneProfile.shin) * 100).toFixed(1)} cm
                      </div>
                    </div>
                    <div className="rounded border border-[var(--line-default)] bg-[var(--bg-panel)] p-2.5">
                      <div className="hud-label">Floor Y</div>
                      <div className="hud-kpi mt-1">
                        {boneProfile.calibratedFloorY.toFixed(2)} m
                      </div>
                    </div>
                  </div>

                  <div className="flex flex-wrap gap-2">
                    <button
                      type="button"
                      onClick={onStartTPoseCapture}
                      className="hud-btn hud-btn-active flex-1 py-2 text-[11px]"
                    >
                      {t('wizard.startTpose')}
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        onResetBoneProfile();
                        setStep(3);
                      }}
                      className="hud-btn py-2 text-[10px]"
                    >
                      {t('wizard.useDefault')}
                    </button>
                  </div>
                </>
              )}
            </div>
          )}

          {step === 3 && (
            <div className="space-y-3">
              <div>
                <div className="font-semibold text-[var(--ink-primary)]">
                  Pick Operating Mode &amp; Launch (~10s)
                </div>
                <div className="text-[10px] text-[var(--ink-secondary)]">
                  Launching applies the preset atomically. Hardware HIL stays safely DISARMED.
                </div>
              </div>

              <div className="grid grid-cols-2 gap-2">
                {WORKSTATION_PRESETS.map((preset) => {
                  const selected = selectedPreset === preset.id;
                  const bestFit = preset.id === recommendedPresetId;
                  return (
                    <button
                      key={preset.id}
                      type="button"
                      onClick={() => setSelectedPreset(preset.id)}
                      className="flex flex-col gap-1 rounded p-3 text-left transition-colors duration-75"
                      style={{
                        backgroundColor: selected
                          ? 'rgba(34, 211, 238, 0.12)'
                          : 'var(--bg-panel)',
                        border: selected
                          ? '1px solid rgba(34, 211, 238, 0.65)'
                          : '1px solid var(--line-default)',
                      }}
                    >
                      <div className="flex items-center justify-between gap-1">
                        <span className="text-[11px] font-bold text-[var(--ink-primary)]">
                          {preset.label}
                        </span>
                        {bestFit && (
                          <span className="hud-badge-nominal">BEST FIT</span>
                        )}
                      </div>
                      <div className="text-[9px] text-[var(--ink-secondary)]">
                        {preset.summary}
                      </div>
                      <div className="mt-0.5 text-[8px] text-[var(--ink-muted)]">
                        {preset.recommendedCams} · {preset.badge}
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>
          )}
        </div>

        {/* Modal Footer */}
        <div
          className="flex items-center justify-between px-4 py-2.5"
          style={{
            backgroundColor: 'var(--bg-panel)',
            borderTop: '1px solid var(--line-default)',
          }}
        >
          <button
            type="button"
            disabled={step === 0}
            onClick={() => setStep((s) => Math.max(0, s - 1) as WizardStep)}
            className="hud-btn px-3 py-1.5"
          >
            ← {t('common.back')}
          </button>
          <div className="flex items-center gap-2">
            {step < 3 ? (
              <button
                type="button"
                onClick={() => setStep((s) => Math.min(3, s + 1) as WizardStep)}
                className="hud-btn hud-btn-active px-3 py-1.5"
              >
                {t('common.next')} →
              </button>
            ) : (
              <button
                type="button"
                onClick={() => {
                  onLaunchPreset(selectedPreset);
                  onClose();
                }}
                className="hud-btn hud-btn-active px-4 py-1.5 text-[11px]"
              >
                {t('wizard.launch')}
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}

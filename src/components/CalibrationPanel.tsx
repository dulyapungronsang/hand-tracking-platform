import { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { HandWorkspaceMapper } from '../scene/handMapping';
import type { CameraStreamEntry, SourceSelection } from '../types/stream';
import {
  CALIBRATION_DURATION_MS,
  CALIBRATION_MIN_VALID_SAMPLES,
  CALIBRATION_TARGET_SAMPLES,
  computeSampleRigidTransform,
  createReferenceCalibration,
  extractOpenPalmFrameFromPacket,
  solveAverageCalibration,
  ZERO_CALIBRATION_TRIM,
  type CalibrationSamplePair,
  type CameraCalibration,
  type ManualCalibrationTrim,
} from '../vision/calibration';

export interface CalibrationPanelProps {
  streams: CameraStreamEntry[];
  streamEntriesRef: React.MutableRefObject<Map<string, CameraStreamEntry>>;
  referenceCameraId: string | null;
  onChangeReferenceCamera: (cameraId: string) => void;
  calibrations: Map<string, CameraCalibration>;
  contributingCameras: string[];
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
  sourceSelection,
  onSelectSource,
  debugOverlay,
  onToggleDebugOverlay,
  videoAspect,
  onSaveCalibrations,
  onUpdateCameraTrim,
  onResetCameraCalibration,
  onClearAllCalibrations,
}: CalibrationPanelProps) {
  const [expanded, setExpanded] = useState(true);
  const [tuningCameraId, setTuningCameraId] = useState<string | null>(null);
  const [capturing, setCapturing] = useState(false);
  const [progress, setProgress] = useState<CaptureProgress>({
    remainingSec: 3.0,
    collectedSamples: 0,
    targetSamples: CALIBRATION_TARGET_SAMPLES,
  });
  const [statusMessage, setStatusMessage] = useState<string | null>(null);

  const captureTimerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (captureTimerRef.current !== null) {
        window.clearInterval(captureTimerRef.current);
      }
    };
  }, []);

  const startCalibrationCapture = () => {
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

            // Ensure we sample distinct frames rather than duplicate rAF ticks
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

      // Compute UI sample progress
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
                Math.round((elapsedMs / CALIBRATION_DURATION_MS) * CALIBRATION_TARGET_SAMPLES)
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
            `Calibrated ${calibratedTargets} secondary camera(s) to World Space. Switched to FUSED mode.`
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

  return (
    <section className="rounded border border-zinc-800 bg-zinc-900/50 font-mono">
      {/* Collapsible Header */}
      <div className="flex items-center justify-between border-b border-zinc-800 px-3.5 py-2.5">
        <button
          type="button"
          onClick={() => setExpanded((prev) => !prev)}
          aria-expanded={expanded}
          className="flex items-center gap-2 text-[11px] font-semibold uppercase tracking-wider text-zinc-300 hover:text-zinc-100"
        >
          <span className="text-zinc-500">{expanded ? '▼' : '▶'}</span>
          <span>Calibration & 3D Fusion</span>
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

          {/* Reference Camera Selector */}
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

          {/* 3-Second Calibrate All & Clear Actions */}
          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={capturing || streams.length === 0}
              onClick={startCalibrationCapture}
              className="flex-1 rounded border border-emerald-500/50 bg-emerald-500/15 px-3 py-1.5 text-[11px] font-semibold text-emerald-300 transition-colors hover:bg-emerald-500/25 disabled:opacity-50"
            >
              {capturing
                ? `CALIBRATING (${progress.remainingSec.toFixed(1)}s)...`
                : hasCalibrated
                  ? 'RECALIBRATE ALL (3s)'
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

          {/* Progress Bar & Prompt During Capture */}
          {capturing && (
            <div className="space-y-1.5 rounded border border-amber-500/40 bg-amber-950/20 p-2.5 text-[10px]">
              <div className="flex justify-between text-amber-200">
                <span>Hold one open palm steady in shared view</span>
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
                const isRef = stream.cameraId === referenceCameraId;
                const cal = calibrations.get(stream.cameraId);
                const isAlignedToRef =
                  !isRef &&
                  Boolean(
                    cal &&
                      (!referenceCameraId ||
                        cal.referenceCameraId === referenceCameraId)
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
                        {isRef ? (
                          <span className="rounded border border-amber-500/40 bg-amber-500/15 px-1.5 py-0.5 text-[9px] font-semibold text-amber-300">
                            REF
                          </span>
                        ) : isAlignedToRef && cal ? (
                          <span className="rounded border border-emerald-500/40 bg-emerald-500/15 px-1.5 py-0.5 text-[9px] font-semibold text-emerald-300">
                            CALIBRATED ±{(cal.residualErrorMeters * 100).toFixed(1)}cm
                          </span>
                        ) : (
                          <span className="rounded border border-zinc-700 bg-zinc-900 px-1.5 py-0.5 text-[9px] text-zinc-400">
                            UNCALIBRATED
                          </span>
                        )}

                        {isAlignedToRef && cal && (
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
                    {isTuning && isAlignedToRef && cal && (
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
        </div>
      )}
    </section>
  );
}

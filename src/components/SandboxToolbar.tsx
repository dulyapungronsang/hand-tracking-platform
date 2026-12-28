import { useState } from 'react';
import {
  AIR_BRUSH_COLORS,
  MAX_BRUSH_RADIUS,
  MIN_BRUSH_RADIUS,
  type InteractionMode,
  type SandboxHudTelemetry,
  type SandboxObjectKind,
} from '../types/sandbox';
import { useI18n } from '../i18n/I18nContext';

export interface SandboxToolbarProps {
  interactionMode: InteractionMode;
  onChangeInteractionMode: (mode: InteractionMode) => void;
  onSpawnObject: (kind: SandboxObjectKind) => void;
  onToggleZeroG: () => void;
  onResetScene: () => void;
  brushColor: string;
  onChangeBrushColor: (color: string) => void;
  brushRadius: number;
  onChangeBrushRadius: (radius: number) => void;
  pinchToDraw: boolean;
  onTogglePinchToDraw: () => void;
  onUndoStroke: () => void;
  onClearStrokes: () => void;
  telemetry: SandboxHudTelemetry;
  embedded?: boolean;
}

export default function SandboxToolbar({
  interactionMode,
  onChangeInteractionMode,
  onSpawnObject,
  onToggleZeroG,
  onResetScene,
  brushColor,
  onChangeBrushColor,
  brushRadius,
  onChangeBrushRadius,
  pinchToDraw,
  onTogglePinchToDraw,
  onUndoStroke,
  onClearStrokes,
  telemetry,
  embedded = false,
}: SandboxToolbarProps) {
  const { t } = useI18n();
  const [collapsed, setCollapsed] = useState(false);

  const zeroGActive = !telemetry.gravityEnabled;
  const showDrawControls =
    interactionMode === 'DRAW' || interactionMode === 'HYBRID';

  return (
    <div
      className={
        embedded
          ? 'w-full font-mono text-[10px] text-zinc-200'
          : 'pointer-events-auto absolute right-3 top-3 z-10 w-64 rounded border border-zinc-800 bg-zinc-950/90 font-mono text-[10px] text-zinc-200 shadow-xl backdrop-blur'
      }
    >
      {/* Header Bar */}
      <div className="flex items-center justify-between border-b border-zinc-800 px-2.5 py-1.5">
        <div className="flex items-center gap-1.5">
          <span className="font-semibold text-zinc-200">
            {t('sandbox.title', { count: telemetry.objectCount })}
          </span>
          {telemetry.activeTwoHandScale !== null && (
            <span className="rounded border border-emerald-500/50 bg-emerald-500/20 px-1.5 py-0.2 text-[9px] font-bold text-emerald-300">
              2H {telemetry.activeTwoHandScale.toFixed(2)}×
            </span>
          )}
        </div>
        <button
          type="button"
          onClick={() => setCollapsed((p) => !p)}
          className="rounded border border-zinc-700 bg-zinc-900 px-1.5 py-0.5 text-[9px] text-zinc-300 hover:border-zinc-500"
        >
          {collapsed ? 'EXPAND' : 'MIN'}
        </button>
      </div>

      {!collapsed && (
        <div className="space-y-2.5 p-2.5">
          {/* Interaction Mode Switch */}
          <div className="grid grid-cols-3 gap-1 rounded border border-zinc-800 bg-zinc-900/90 p-0.5">
            {(['INTERACT', 'HYBRID', 'DRAW'] as const).map((m) => (
              <button
                key={m}
                type="button"
                onClick={() => onChangeInteractionMode(m)}
                className={`rounded py-1 text-[9px] font-semibold transition-colors ${
                  interactionMode === m
                    ? m === 'DRAW'
                      ? 'bg-pink-500/25 text-pink-300'
                      : m === 'HYBRID'
                        ? 'bg-emerald-500/20 text-emerald-300'
                        : 'bg-cyan-500/20 text-cyan-300'
                    : 'text-zinc-400 hover:text-zinc-200'
                }`}
              >
                {m}
              </button>
            ))}
          </div>

          {/* Spawn & Physics Quick Actions */}
          <div className="space-y-1.5">
            <div className="grid grid-cols-3 gap-1">
              <button
                type="button"
                onClick={() => onSpawnObject('CUBE')}
                className="rounded border border-zinc-700 bg-zinc-900 py-1 font-semibold text-cyan-300 hover:border-cyan-500/50 hover:bg-zinc-800"
              >
                + CUBE
              </button>
              <button
                type="button"
                onClick={() => onSpawnObject('SPHERE')}
                className="rounded border border-zinc-700 bg-zinc-900 py-1 font-semibold text-emerald-300 hover:border-emerald-500/50 hover:bg-zinc-800"
              >
                + SPHERE
              </button>
              <button
                type="button"
                onClick={() => onSpawnObject('BLOCK')}
                className="rounded border border-zinc-700 bg-zinc-900 py-1 font-semibold text-amber-300 hover:border-amber-500/50 hover:bg-zinc-800"
              >
                + BLOCK
              </button>
            </div>

            <div className="grid grid-cols-2 gap-1">
              <button
                type="button"
                onClick={onToggleZeroG}
                aria-pressed={zeroGActive}
                className={`rounded border py-1 font-semibold transition-colors ${
                  zeroGActive
                    ? 'border-violet-500/60 bg-violet-500/20 text-violet-300'
                    : 'border-zinc-700 bg-zinc-900 text-zinc-300 hover:border-zinc-500'
                }`}
              >
                ZERO-G: {zeroGActive ? 'ON' : 'OFF'}
              </button>
              <button
                type="button"
                onClick={onResetScene}
                className="rounded border border-zinc-700 bg-zinc-900 py-1 text-zinc-300 hover:border-rose-500/50 hover:text-rose-300"
              >
                RESET SCENE
              </button>
            </div>
          </div>

          {/* 3D Air Drawing Palette */}
          {showDrawControls && (
            <div className="space-y-2 border-t border-zinc-800 pt-2">
              <div className="flex items-center justify-between">
                <span className="text-[9px] text-zinc-400">
                  AIR BRUSH ({telemetry.strokeCount}/30)
                </span>
                <div className="flex items-center gap-1.5">
                  {AIR_BRUSH_COLORS.map((hex) => (
                    <button
                      key={hex}
                      type="button"
                      title={`Brush ${hex}`}
                      onClick={() => onChangeBrushColor(hex)}
                      style={{ backgroundColor: hex }}
                      className={`h-3.5 w-3.5 rounded-full transition-transform ${
                        brushColor === hex
                          ? 'scale-125 ring-2 ring-white'
                          : 'opacity-75 hover:opacity-100'
                      }`}
                    />
                  ))}
                </div>
              </div>

              <div className="grid grid-cols-[52px_1fr_36px] items-center gap-1.5">
                <span className="text-[9px] text-zinc-400">RADIUS</span>
                <input
                  type="range"
                  min={MIN_BRUSH_RADIUS}
                  max={MAX_BRUSH_RADIUS}
                  step={0.001}
                  value={brushRadius}
                  onChange={(e) => onChangeBrushRadius(Number(e.target.value))}
                  className="h-1 accent-pink-400"
                />
                <span className="text-right text-[9px] text-zinc-300">
                  {(brushRadius * 1000).toFixed(0)}mm
                </span>
              </div>

              <div className="flex items-center gap-1">
                {interactionMode === 'DRAW' && (
                  <button
                    type="button"
                    onClick={onTogglePinchToDraw}
                    className={`rounded border px-1.5 py-1 text-[9px] ${
                      pinchToDraw
                        ? 'border-pink-500/50 bg-pink-500/15 text-pink-300'
                        : 'border-zinc-700 bg-zinc-900 text-zinc-400'
                    }`}
                  >
                    {pinchToDraw ? 'POINT/PINCH' : 'POINT ONLY'}
                  </button>
                )}
                <button
                  type="button"
                  disabled={telemetry.strokeCount === 0}
                  onClick={onUndoStroke}
                  className="flex-1 rounded border border-zinc-700 bg-zinc-900 py-1 text-zinc-300 hover:border-zinc-500 disabled:opacity-40"
                >
                  UNDO
                </button>
                <button
                  type="button"
                  disabled={telemetry.strokeCount === 0}
                  onClick={onClearStrokes}
                  className="flex-1 rounded border border-zinc-700 bg-zinc-900 py-1 text-zinc-300 hover:border-rose-500/40 hover:text-rose-300 disabled:opacity-40"
                >
                  CLEAR
                </button>
              </div>
            </div>
          )}

          {/* Live Gesture, Hold Charge Bar & Two-Hand Scale Readout */}
          <div className="space-y-1.5 border-t border-zinc-800 pt-2">
            <div className="grid grid-cols-2 gap-1.5 text-[9px]">
              <div className="flex items-center justify-between rounded border border-zinc-800/90 bg-zinc-900/70 px-1.5 py-1">
                <span className="text-zinc-500">L</span>
                <span className="font-semibold text-zinc-200">
                  {telemetry.leftGesture}
                </span>
              </div>
              <div className="flex items-center justify-between rounded border border-zinc-800/90 bg-zinc-900/70 px-1.5 py-1">
                <span className="text-zinc-500">R</span>
                <span className="font-semibold text-zinc-200">
                  {telemetry.rightGesture}
                </span>
              </div>
            </div>

            {telemetry.holdProgress > 0 && telemetry.holdCommandLabel && (
              <div className="space-y-1 rounded border border-amber-500/40 bg-amber-950/30 px-2 py-1">
                <div className="flex justify-between text-[9px] text-amber-200">
                  <span>{telemetry.holdCommandLabel}</span>
                  <span>{Math.round(telemetry.holdProgress * 100)}%</span>
                </div>
                <div className="h-1 w-full overflow-hidden rounded bg-zinc-800">
                  <div
                    className="h-full bg-amber-400 transition-all duration-75"
                    style={{
                      width: `${Math.min(100, telemetry.holdProgress * 100)}%`,
                    }}
                  />
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}

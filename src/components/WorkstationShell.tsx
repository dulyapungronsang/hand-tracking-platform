import { useEffect, useState, type ReactNode } from 'react';
import type { HardwareState } from '../types/hardware';
import type { RobotViewMode } from '../types/robot';
import {
  loadWorkstationLayout,
  saveWorkstationLayout,
  type BottomDockTab,
  type InspectorTab,
  type WorkstationLayoutState,
  type ZenBackdropMode,
} from '../types/workstation';
import { useI18n } from '../i18n/I18nContext';
import QrPairPopover from './QrPairPopover';
import HealthDoctorPopover from './HealthDoctorPopover';
import WorkspaceBackupPopover from './WorkspaceBackupPopover';
import type {
  HealthFixActionId,
  HealthReport,
} from '../utils/systemHealthDoctor';
import type { WorkspaceBackupV1 } from '../utils/workspaceBackup';
import CommandPalette, {
  HotkeyCheatsheetModal,
  type CommandPaletteItem,
} from './CommandPalette';
import { useWorkstationHotkeys } from '../hooks/useWorkstationHotkeys';

export interface WorkstationShellProps {
  /** Top Command Bar (Zone A) */
  groupCode: string;
  isSoloMode: boolean;
  cameraCount: number;
  transportLabel: string;
  latencyMs: number;
  localCamActive: boolean;
  onToggleLocalCam: () => void;
  onLeaveOrSwitchMode: () => void;

  /** View Mode Switch (Center of Zone A) */
  viewMode: RobotViewMode;
  onChangeViewMode: (mode: RobotViewMode) => void;

  /** Persistent Robot Safety Cluster (Right of Zone A) */
  hardwareState: HardwareState;
  onArmToggle: () => void;
  onEStop: () => void;

  /** Primary 3D Viewport (Zone B) — mounted ONCE, never unmounts on tab/dock toggles */
  viewport: ReactNode;
  viewportToolbar?: ReactNode;
  pipSlot?: ReactNode;

  /** Right Inspector Drawer Tabs (Zone C) */
  inspectorContent: Record<InspectorTab, ReactNode>;

  /** Bottom Telemetry Dock Content (Zone D) */
  dockContent: Record<BottomDockTab, ReactNode>;

  /** Optional insecure-context banner above Zone A */
  topBanner?: ReactNode;

  /** Phase 22 Preset Selector, Setup Wizard Trigger & First-Run Banner */
  presetSlot?: ReactNode;
  wizardButtonSlot?: ReactNode;
  viewportBanner?: ReactNode;

  /** Phase 24 Command Palette & Unified Hotkeys */
  commands?: CommandPaletteItem[];
  onToggleGhost?: () => void;
  onToggleXRayOrZeroG?: () => void;
  onResetScene?: () => void;
  onToggleReplay?: () => void;

  /** Phase 25 Health Doctor, Workspace Backup & Zen Broadcast Mode */
  healthReport?: HealthReport;
  onExecuteHealthFix?: (actionId: HealthFixActionId) => void;
  onBackupRestored?: (data: WorkspaceBackupV1) => void;
  onBackupResetAll?: () => void;
  onZenBackdropChange?: (mode: ZenBackdropMode, hideGrid: boolean) => void;
}

const RAIL_TABS: ReadonlyArray<{
  id: InspectorTab;
  short: string;
  title: string;
  icon: ReactNode;
}> = [
  {
    id: 'CAMERAS',
    short: 'CAM',
    title: 'Cameras & Calibration',
    icon: (
      <svg className="h-3.5 w-3.5" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8">
        <path d="M15 10l4.553-2.276A1 1 0 0121 8.618v6.764a1 1 0 01-1.447.894L15 14M5 18h8a2 2 0 002-2V8a2 2 0 00-2-2H5a2 2 0 00-2 2v8a2 2 0 002 2z" />
      </svg>
    ),
  },
  {
    id: 'SANDBOX',
    short: 'SBX',
    title: 'Sandbox & Shared Room',
    icon: (
      <svg className="h-3.5 w-3.5" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8">
        <path d="M21 16V8a2 2 0 00-1-1.73l-7-4a2 2 0 00-2 0l-7 4A2 2 0 003 8v8a2 2 0 001 1.73l7 4a2 2 0 002 0l7-4A2 2 0 0021 16z" />
      </svg>
    ),
  },
  {
    id: 'ROBOT',
    short: 'BOT',
    title: 'Robot Twin, Muscles & Neuromotor',
    icon: (
      <svg className="h-3.5 w-3.5" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8">
        <rect x="6" y="7" width="12" height="10" rx="1" />
        <path d="M9 11h.01M15 11h.01M12 7V3M2 12h4M18 12h4" />
      </svg>
    ),
  },
  {
    id: 'HARDWARE',
    short: 'HIL',
    title: 'HIL Bridge, Safety & URDF Export',
    icon: (
      <svg className="h-3.5 w-3.5" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8">
        <path d="M13 2L3 14h7l-1 8 10-12h-7l1-8z" />
      </svg>
    ),
  },
];

/**
 * Phase 21: Zero-Scroll 4-Zone Robotics Engineering Workstation (`100vw x 100vh`).
 * Zone A: Top Command Bar (44px)
 * Zone B: Primary 3D Viewport (flex-1, ResizeObserver-safe)
 * Zone C: Collapsible Right Inspector Drawer (340px) + Vertical Icon Rail (40px)
 * Zone D: Collapsible Bottom Telemetry Dock (196px, collapsed by default)
 */
export default function WorkstationShell({
  groupCode,
  isSoloMode,
  cameraCount,
  transportLabel,
  latencyMs,
  localCamActive,
  onToggleLocalCam,
  onLeaveOrSwitchMode,
  viewMode,
  onChangeViewMode,
  hardwareState,
  onArmToggle,
  onEStop,
  viewport,
  viewportToolbar,
  pipSlot,
  inspectorContent,
  dockContent,
  topBanner,
  presetSlot,
  wizardButtonSlot,
  viewportBanner,
  commands = [],
  onToggleGhost,
  onToggleXRayOrZeroG,
  onResetScene,
  onToggleReplay,
  healthReport,
  onExecuteHealthFix,
  onBackupRestored,
  onBackupResetAll,
  onZenBackdropChange,
}: WorkstationShellProps) {
  const { locale, setLocale, t } = useI18n();
  const [layout, setLayout] = useState<WorkstationLayoutState>(() =>
    loadWorkstationLayout()
  );
  const [copiedCode, setCopiedCode] = useState(false);
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [cheatsheetOpen, setCheatsheetOpen] = useState(false);
  const [moreOpen, setMoreOpen] = useState(false);

  useEffect(() => {
    const effectiveHide =
      layout.zenMode && layout.zenBackdrop === 'CHROMA_GREEN'
        ? true
        : layout.zenHideGrid;
    onZenBackdropChange?.(
      layout.zenMode ? layout.zenBackdrop : 'STUDIO_MATTE',
      layout.zenMode ? effectiveHide : false
    );
  }, [layout.zenMode, layout.zenBackdrop, layout.zenHideGrid, onZenBackdropChange]);

  useEffect(() => {
    saveWorkstationLayout(layout);
  }, [layout]);

  // Context auto-switch when switching between SANDBOX and ROBOT_TWIN / SIDE_BY_SIDE
  useEffect(() => {
    setLayout((prev) => {
      if (viewMode !== 'SANDBOX' && prev.activeTab === 'SANDBOX') {
        return { ...prev, activeTab: 'ROBOT' };
      }
      if (
        viewMode === 'SANDBOX' &&
        (prev.activeTab === 'ROBOT' || prev.activeTab === 'HARDWARE')
      ) {
        return { ...prev, activeTab: 'SANDBOX' };
      }
      return prev;
    });
  }, [viewMode]);

  const showSafetyCluster =
    viewMode !== 'SANDBOX' || hardwareState !== 'DISCONNECTED';
  const isArmed = hardwareState === 'ARMED' || hardwareState === 'SOFT_START';
  const isConnected = hardwareState !== 'DISCONNECTED';

  useWorkstationHotkeys({
    hardwareArmed: isArmed,
    paletteOpen,
    onTriggerEStop: onEStop,
    onCloseTopModal: () => {
      if (paletteOpen) setPaletteOpen(false);
      else if (cheatsheetOpen) setCheatsheetOpen(false);
    },
    onTogglePalette: () => setPaletteOpen((p) => !p),
    onToggleCheatsheet: () => setCheatsheetOpen((p) => !p),
    onSetViewMode: onChangeViewMode,
    onToggleCleanViewport: () => {
      setLayout((prev) => ({ ...prev, zenMode: !prev.zenMode }));
    },
    onToggleBottomDock: () =>
      setLayout((prev) => ({ ...prev, bottomDockOpen: !prev.bottomDockOpen })),
    onToggleGhost: () => onToggleGhost?.(),
    onToggleXRayOrZeroG: () => onToggleXRayOrZeroG?.(),
    onResetScene: () => onResetScene?.(),
    onToggleReplay,
  });

  const handleRailClick = (tab: InspectorTab) => {
    setLayout((prev) => {
      if (prev.activeTab === tab) {
        return { ...prev, inspectorOpen: !prev.inspectorOpen };
      }
      return { ...prev, activeTab: tab, inspectorOpen: true };
    });
  };

  const handleCopyCode = async () => {
    try {
      await navigator.clipboard.writeText(groupCode);
      setCopiedCode(true);
      window.setTimeout(() => setCopiedCode(false), 1200);
    } catch {
      // Clipboard blocked
    }
  };

  const isTabDimmed = (tab: InspectorTab): boolean => {
    if (viewMode === 'SANDBOX') return tab === 'ROBOT' || tab === 'HARDWARE';
    return tab === 'SANDBOX';
  };

  return (
    <div
      className="flex h-screen w-screen flex-col overflow-hidden"
      style={{
        backgroundColor: 'var(--bg-void)',
        color: 'var(--ink-primary)',
      }}
    >
      {topBanner}

      {/* Zone A — Clean h-12 Top Command Bar (max 5 primary controls + More menu) */}
      {!layout.zenMode && (
      <header
        className="flex h-12 shrink-0 items-center justify-between gap-3 px-3.5"
        style={{
          backgroundColor: 'var(--bg-chassis)',
          borderBottom: '1px solid var(--line-default)',
        }}
      >
        {/* Left: Brand + Group Code + Live Stream Pill */}
        <div className="flex min-w-0 items-center gap-2">
          <span className="hud-label hidden sm:inline" style={{ color: 'var(--ink-primary)' }}>
            DulyaIndustry
          </span>

          <div
            className="flex items-center overflow-hidden"
            style={{
              backgroundColor: 'var(--bg-panel)',
              border: '1px solid var(--line-default)',
              borderRadius: '2px',
            }}
          >
            <span className="hud-value px-2 py-1 text-[10px] tracking-wider">
              {isSoloMode ? 'SOLO' : groupCode}
            </span>
            {!isSoloMode && (
              <button
                type="button"
                onClick={() => void handleCopyCode()}
                className="px-1.5 py-1 font-mono text-[9px] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                style={{ borderLeft: '1px solid var(--line-subtle)' }}
                title="Copy Group Code"
              >
                {copiedCode ? 'OK' : 'CPY'}
              </button>
            )}
          </div>

          {!isSoloMode && <QrPairPopover groupCode={groupCode} />}

          <span
            className={
              cameraCount > 0 ? 'hud-badge-nominal' : 'hud-badge-caution'
            }
          >
            <span
              className="inline-block h-1.5 w-1.5 rounded-full"
              style={{
                backgroundColor:
                  cameraCount > 0 ? 'var(--sig-nominal)' : 'var(--sig-caution)',
              }}
            />
            {cameraCount} CAM · {transportLabel} · {Math.round(latencyMs)}ms
          </span>

          <button
            type="button"
            onClick={onLeaveOrSwitchMode}
            className="hud-btn hidden md:inline-flex"
            title={isSoloMode ? 'Connect Multi-Camera / Group' : 'Leave Group'}
          >
            {isSoloMode ? 'MULTI-CAM →' : 'LEAVE'}
          </button>
        </div>

        {/* Center: Segmented View Mode Switch */}
        <div
          className="flex shrink-0 items-center overflow-hidden"
          style={{
            backgroundColor: 'var(--bg-panel)',
            border: '1px solid var(--line-default)',
            borderRadius: '2px',
          }}
        >
          {(
            [
              { id: 'SANDBOX', label: t('topbar.sandbox') },
              { id: 'ROBOT_TWIN', label: t('topbar.robotTwin') },
              { id: 'SIDE_BY_SIDE', label: t('topbar.sideBySide') },
            ] as const
          ).map((vm, i) => (
            <button
              key={vm.id}
              type="button"
              onClick={() => onChangeViewMode(vm.id)}
              className="px-2.5 py-1.5 font-mono text-[10px] font-semibold tracking-wide transition-colors duration-75"
              style={{
                borderLeft: i > 0 ? '1px solid var(--line-subtle)' : 'none',
                backgroundColor:
                  viewMode === vm.id
                    ? 'rgba(34, 211, 238, 0.16)'
                    : 'transparent',
                color:
                  viewMode === vm.id
                    ? 'var(--sig-cyan)'
                    : 'var(--ink-secondary)',
              }}
            >
              {vm.label}
            </button>
          ))}
        </div>

        {/* Right: Primary Controls (Preset, Local Cam, TH|EN, More ⋯, and E-STOP when active) */}
        <div className="flex shrink-0 items-center gap-2">
          {presetSlot}
          <div
            className="flex shrink-0 items-center overflow-hidden rounded border border-[var(--line-default)] bg-[var(--bg-panel)] text-[10px] font-semibold"
            title="Switch Language (TH / EN)"
          >
            {(['th', 'en'] as const).map((lng) => (
              <button
                key={lng}
                type="button"
                onClick={() => setLocale(lng)}
                className="px-2 py-1.5 uppercase transition-colors duration-75"
                style={{
                  backgroundColor:
                    locale === lng ? 'rgba(34, 211, 238, 0.16)' : 'transparent',
                  color:
                    locale === lng ? 'var(--sig-cyan)' : 'var(--ink-muted)',
                }}
              >
                {lng}
              </button>
            ))}
          </div>
          <button
            type="button"
            onClick={onToggleLocalCam}
            className={`hud-btn ${localCamActive ? 'hud-btn-active' : ''}`}
          >
            {localCamActive ? t('topbar.camOn') : t('topbar.camOff')}
          </button>

          {/* Compact More (⋯) Popover housing secondary utilities */}
          <div className="relative">
            <button
              type="button"
              onClick={() => setMoreOpen((p) => !p)}
              className={`hud-btn px-2.5 ${moreOpen ? 'hud-btn-active' : ''}`}
              title="More tools (Setup Wizard, Health, Backup, Hotkeys, Dock, Zen)"
            >
              ⋯
            </button>
            {moreOpen && (
              <div
                className="hud-panel absolute right-0 top-10 z-50 flex w-64 flex-col gap-2 p-3 shadow-2xl"
                style={{ backgroundColor: 'var(--bg-chassis)' }}
              >
                <div className="flex items-center justify-between border-b border-[var(--line-subtle)] pb-1.5">
                  <span className="hud-label">{t('topbar.utilities')}</span>
                  <button
                    type="button"
                    onClick={() => setMoreOpen(false)}
                    className="text-xs text-[var(--ink-muted)] hover:text-[var(--ink-primary)]"
                  >
                    ✕
                  </button>
                </div>
                <div className="flex flex-wrap items-center gap-1.5">
                  {healthReport && onExecuteHealthFix && (
                    <HealthDoctorPopover
                      report={healthReport}
                      onExecuteFix={(id) => {
                        setMoreOpen(false);
                        onExecuteHealthFix(id);
                      }}
                    />
                  )}
                  {wizardButtonSlot}
                  {onBackupRestored && onBackupResetAll && (
                    <WorkspaceBackupPopover
                      onRestored={onBackupRestored}
                      onResetAll={onBackupResetAll}
                    />
                  )}
                </div>
                <div className="grid grid-cols-2 gap-1.5 border-t border-[var(--line-subtle)] pt-2">
                  <button
                    type="button"
                    onClick={() => {
                      setMoreOpen(false);
                      setPaletteOpen(true);
                    }}
                    className="hud-btn"
                  >
                    {t('topbar.commands')}
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setMoreOpen(false);
                      setCheatsheetOpen(true);
                    }}
                    className="hud-btn"
                  >
                    {t('topbar.hotkeys')}
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setMoreOpen(false);
                      setLayout((prev) => ({
                        ...prev,
                        bottomDockOpen: !prev.bottomDockOpen,
                      }));
                    }}
                    className={`hud-btn ${layout.bottomDockOpen ? 'hud-btn-active' : ''}`}
                  >
                    {layout.bottomDockOpen ? t('topbar.hideDock') : t('topbar.showDock')}
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setMoreOpen(false);
                      setLayout((prev) => ({ ...prev, zenMode: !prev.zenMode }));
                    }}
                    className="hud-btn"
                  >
                    {t('topbar.zenMode')}
                  </button>
                </div>
              </div>
            )}
          </div>

          {showSafetyCluster && (
            <div
              className="flex items-center gap-1.5 pl-2"
              style={{ borderLeft: '1px solid var(--line-default)' }}
            >
              <button
                type="button"
                disabled={!isConnected}
                onClick={onArmToggle}
                className={`hud-btn ${
                  isArmed
                    ? 'hud-badge-nominal'
                    : hardwareState === 'ESTOP'
                      ? 'hud-badge-caution'
                      : ''
                }`}
              >
                {hardwareState === 'ESTOP'
                  ? t('topbar.clearEstop')
                  : isArmed
                    ? t('topbar.disarm')
                    : t('topbar.arm')}
              </button>
              <button
                type="button"
                onClick={onEStop}
                className="hud-estop"
                title="Emergency Stop (Escape when armed)"
              >
                {t('topbar.estop')}
              </button>
            </div>
          )}
        </div>
      </header>
      )}

      {/* Main Workspace Area: (Zone B + Zone D) | Zone C */}
      <div className="flex min-h-0 flex-1 overflow-hidden">
        {/* Left Column: Primary 3D Viewport (Zone B) + Bottom Telemetry Dock (Zone D) */}
        <div className="flex min-w-0 flex-1 flex-col overflow-hidden">
          {/* Zone B — Primary 3D Viewport (NEVER unmounts) */}
          <main className="relative min-h-0 min-w-0 flex-1 overflow-hidden">
            {viewport}

            {/* Non-blocking First-Run Banner at top of Zone B */}
            {!layout.zenMode && viewportBanner && (
              <div className="pointer-events-auto absolute left-1/2 top-3 z-20 -translate-x-1/2">
                {viewportBanner}
              </div>
            )}

            {/* Context-Aware Floating Mini-Toolbar (top-left) */}
            {!layout.zenMode && viewportToolbar && (
              <div className="pointer-events-auto absolute left-3 top-3 z-10 flex flex-wrap items-center gap-1.5">
                {viewportToolbar}
              </div>
            )}

            {/* Zen / Broadcast Mode minimal top-right pill (keeps E-STOP visible if armed!) */}
            {layout.zenMode && (
              <div className="pointer-events-auto absolute right-3 top-3 z-40 flex items-center gap-1.5">
                {isArmed && (
                  <button
                    type="button"
                    onClick={onEStop}
                    className="hud-estop"
                    title="Emergency Stop (Escape)"
                  >
                    E-STOP [ESC]
                  </button>
                )}
                <div className="hud-overlay flex items-center gap-1 px-1.5 py-1 opacity-35 transition-opacity duration-150 hover:opacity-100">
                  {(
                    [
                      { id: 'STUDIO_MATTE', label: t('zen.matte') },
                      { id: 'CHROMA_GREEN', label: t('zen.obsGreen') },
                      { id: 'PURE_BLACK', label: t('zen.black') },
                    ] as const
                  ).map((bm) => (
                    <button
                      key={bm.id}
                      type="button"
                      onClick={() =>
                        setLayout((prev) => ({
                          ...prev,
                          zenBackdrop: bm.id,
                        }))
                      }
                      className={`hud-btn py-0.5 text-[9px] ${
                        layout.zenBackdrop === bm.id ? 'hud-btn-active' : ''
                      }`}
                    >
                      {bm.label}
                    </button>
                  ))}
                  <button
                    type="button"
                    disabled={layout.zenBackdrop === 'CHROMA_GREEN'}
                    onClick={() =>
                      setLayout((prev) => ({
                        ...prev,
                        zenHideGrid: !prev.zenHideGrid,
                      }))
                    }
                    className={`hud-btn py-0.5 text-[9px] ${
                      !layout.zenHideGrid &&
                      layout.zenBackdrop !== 'CHROMA_GREEN'
                        ? 'hud-btn-active'
                        : ''
                    }`}
                  >
                    {t('zen.grid')}
                  </button>
                  <button
                    type="button"
                    onClick={() =>
                      setLayout((prev) => ({ ...prev, zenMode: false }))
                    }
                    className="hud-btn py-0.5 text-[9px]"
                  >
                    {t('topbar.exitZen')}
                  </button>
                </div>
              </div>
            )}

            {/* Collapsible Local Camera PiP Slot (bottom-left, clean framed card) */}
            {!layout.zenMode && pipSlot && (
              <div className="pointer-events-auto absolute bottom-4 left-4 z-10">
                {layout.pipVisible ? (
                  <div className="overflow-hidden rounded-md border border-[var(--line-default)] bg-[var(--bg-chassis)] shadow-lg">
                    <div className="flex items-center justify-between gap-3 border-b border-[var(--line-subtle)] px-2.5 py-1.5 font-mono text-[11px] text-[var(--ink-secondary)]">
                      <span className="flex items-center gap-1.5">
                        <span
                          className="inline-block h-1.5 w-1.5 rounded-full"
                          style={{
                            backgroundColor: localCamActive
                              ? 'var(--sig-nominal)'
                              : 'var(--ink-muted)',
                          }}
                        />
                        {t('topbar.localCam')}
                      </span>
                      <button
                        type="button"
                        onClick={() =>
                          setLayout((prev) => ({ ...prev, pipVisible: false }))
                        }
                        className="rounded px-1.5 py-0.5 text-[10px] text-[var(--ink-muted)] hover:bg-[var(--bg-control)] hover:text-[var(--ink-primary)]"
                        title="Collapse Camera PiP"
                      >
                        −
                      </button>
                    </div>
                    {pipSlot}
                  </div>
                ) : (
                  <button
                    type="button"
                    onClick={() =>
                      setLayout((prev) => ({ ...prev, pipVisible: true }))
                    }
                    className="hud-overlay px-3 py-1.5 font-mono text-xs text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                  >
                    {t('topbar.showLocalCam')}
                  </button>
                )}
              </div>
            )}
          </main>

          {/* Zone D — Collapsible Bottom Telemetry Dock (hidden in Zen Mode) */}
          {!layout.zenMode && (
          <section
            className="flex shrink-0 flex-col overflow-hidden"
            style={{
              height: layout.bottomDockOpen ? '196px' : '28px',
              backgroundColor: 'var(--bg-chassis)',
              borderTop: '1px solid var(--line-default)',
            }}
          >
            <div
              className="flex h-7 shrink-0 items-center justify-between px-2.5"
              style={{
                borderBottom: layout.bottomDockOpen
                  ? '1px solid var(--line-subtle)'
                  : 'none',
              }}
            >
              <div className="flex items-center gap-1">
                {(
                  [
                    {
                      id: 'BENCHMARK',
                      label: t('topbar.dockBench'),
                    },
                    {
                      id: 'BIOMECHANICS',
                      label: t('topbar.dockBio'),
                    },
                  ] as const
                ).map((dt) => (
                  <button
                    key={dt.id}
                    type="button"
                    onClick={() =>
                      setLayout((prev) => ({
                        ...prev,
                        bottomDockTab: dt.id,
                        bottomDockOpen: true,
                      }))
                    }
                    className="px-2 py-0.5 font-mono text-[9px] font-semibold uppercase tracking-wider transition-colors duration-75"
                    style={{
                      borderRadius: '2px',
                      backgroundColor:
                        layout.bottomDockOpen && layout.bottomDockTab === dt.id
                          ? 'rgba(34, 211, 238, 0.14)'
                          : 'transparent',
                      color:
                        layout.bottomDockOpen && layout.bottomDockTab === dt.id
                          ? 'var(--sig-cyan)'
                          : 'var(--ink-muted)',
                    }}
                  >
                    {dt.label}
                  </button>
                ))}
              </div>
              <button
                type="button"
                onClick={() =>
                  setLayout((prev) => ({
                    ...prev,
                    bottomDockOpen: !prev.bottomDockOpen,
                  }))
                }
                className="font-mono text-[10px] text-[var(--ink-secondary)] hover:text-[var(--ink-primary)]"
                title={layout.bottomDockOpen ? 'Collapse Dock' : 'Expand Dock'}
              >
                {layout.bottomDockOpen ? '▼' : '▲'}
              </button>
            </div>

            {layout.bottomDockOpen && (
              <div className="hud-scroll min-h-0 flex-1 overflow-auto p-2">
                {dockContent[layout.bottomDockTab]}
              </div>
            )}
          </section>
          )}
        </div>

        {/* Zone C — Right Inspector Drawer (hidden in Zen Mode) */}
        {!layout.zenMode && (
        <aside
          className="flex shrink-0 overflow-hidden"
          style={{
            borderLeft: '1px solid var(--line-default)',
            backgroundColor: 'var(--bg-chassis)',
          }}
        >
          {layout.inspectorOpen && (
            <div
              className="hud-scroll flex w-[340px] flex-col gap-2 overflow-y-auto p-2"
              style={{ backgroundColor: 'var(--bg-panel)' }}
            >
              <div
                className="flex items-center justify-between pb-1.5"
                style={{ borderBottom: '1px solid var(--line-subtle)' }}
              >
                <span className="hud-label" style={{ color: 'var(--sig-cyan)' }}>
                  {layout.activeTab === 'CAMERAS'
                    ? t('topbar.tabCameras')
                    : layout.activeTab === 'SANDBOX'
                      ? t('topbar.tabSandbox')
                      : layout.activeTab === 'ROBOT'
                        ? t('topbar.tabRobot')
                        : t('topbar.tabHardware')}
                </span>
                <button
                  type="button"
                  onClick={() =>
                    setLayout((prev) => ({ ...prev, inspectorOpen: false }))
                  }
                  className="font-mono text-[10px] text-[var(--ink-muted)] hover:text-[var(--ink-primary)]"
                  title="Collapse Inspector"
                >
                  ×
                </button>
              </div>
              <div className="flex flex-col gap-2">
                {inspectorContent[layout.activeTab]}
              </div>
            </div>
          )}

          {/* Rightmost Vertical Icon Rail (40px fixed) */}
          <nav
            className="flex w-10 shrink-0 flex-col items-center gap-1 py-1.5"
            style={{
              backgroundColor: 'var(--bg-chassis)',
              borderLeft: layout.inspectorOpen
                ? '1px solid var(--line-subtle)'
                : 'none',
            }}
          >
            {RAIL_TABS.map((tab) => {
              const active = layout.inspectorOpen && layout.activeTab === tab.id;
              const dimmed = isTabDimmed(tab.id);
              return (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => handleRailClick(tab.id)}
                  title={tab.title}
                  className="relative flex w-full flex-col items-center gap-0.5 py-2 font-mono text-[8px] font-semibold tracking-wider transition-colors duration-75"
                  style={{
                    color: active
                      ? 'var(--sig-cyan)'
                      : dimmed
                        ? 'var(--ink-muted)'
                        : 'var(--ink-secondary)',
                    opacity: dimmed && !active ? 0.5 : 1,
                    backgroundColor: active
                      ? 'rgba(34, 211, 238, 0.08)'
                      : 'transparent',
                  }}
                >
                  {active && (
                    <span
                      className="absolute bottom-1 left-0 top-1 w-0.5"
                      style={{ backgroundColor: 'var(--sig-cyan)' }}
                    />
                  )}
                  {tab.icon}
                  <span>
                    {tab.id === 'CAMERAS'
                      ? t('rail.cam')
                      : tab.id === 'SANDBOX'
                        ? t('rail.sbx')
                        : tab.id === 'ROBOT'
                          ? t('rail.bot')
                          : t('rail.hil')}
                  </span>
                </button>
              );
            })}
          </nav>
        </aside>
        )}
      </div>

      <CommandPalette
        open={paletteOpen}
        onClose={() => setPaletteOpen(false)}
        items={commands}
      />
      <HotkeyCheatsheetModal
        open={cheatsheetOpen}
        onClose={() => setCheatsheetOpen(false)}
      />
    </div>
  );
}

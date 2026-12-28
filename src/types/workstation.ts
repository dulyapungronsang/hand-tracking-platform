export type InspectorTab = 'CAMERAS' | 'SANDBOX' | 'ROBOT' | 'HARDWARE';
export type BottomDockTab = 'BENCHMARK' | 'BIOMECHANICS';
export type ZenBackdropMode = 'STUDIO_MATTE' | 'CHROMA_GREEN' | 'PURE_BLACK';

export interface WorkstationLayoutState {
  inspectorOpen: boolean;
  activeTab: InspectorTab;
  bottomDockOpen: boolean;
  bottomDockTab: BottomDockTab;
  pipVisible: boolean;
  wristMenuEnabled: boolean;
  wristMenuHand: 'Left' | 'Right';
  zenMode: boolean;
  zenBackdrop: ZenBackdropMode;
  zenHideGrid: boolean;
}

export const WORKSTATION_LAYOUT_KEY = 'workstation:layout:v1';

export const DEFAULT_WORKSTATION_LAYOUT: WorkstationLayoutState = {
  inspectorOpen: true,
  activeTab: 'CAMERAS',
  bottomDockOpen: false,
  bottomDockTab: 'BIOMECHANICS',
  pipVisible: true,
  wristMenuEnabled: true,
  wristMenuHand: 'Left',
  zenMode: false,
  zenBackdrop: 'STUDIO_MATTE',
  zenHideGrid: false,
};

export function loadWorkstationLayout(): WorkstationLayoutState {
  try {
    const raw = window.localStorage.getItem(WORKSTATION_LAYOUT_KEY);
    if (!raw) return { ...DEFAULT_WORKSTATION_LAYOUT };
    const p = JSON.parse(raw) as Partial<WorkstationLayoutState>;
    const validTab =
      p.activeTab === 'CAMERAS' ||
      p.activeTab === 'SANDBOX' ||
      p.activeTab === 'ROBOT' ||
      p.activeTab === 'HARDWARE';
    const validDock =
      p.bottomDockTab === 'BENCHMARK' || p.bottomDockTab === 'BIOMECHANICS';
    return {
      inspectorOpen:
        typeof p.inspectorOpen === 'boolean'
          ? p.inspectorOpen
          : DEFAULT_WORKSTATION_LAYOUT.inspectorOpen,
      activeTab: validTab ? p.activeTab! : DEFAULT_WORKSTATION_LAYOUT.activeTab,
      bottomDockOpen:
        typeof p.bottomDockOpen === 'boolean'
          ? p.bottomDockOpen
          : DEFAULT_WORKSTATION_LAYOUT.bottomDockOpen,
      bottomDockTab: validDock
        ? p.bottomDockTab!
        : DEFAULT_WORKSTATION_LAYOUT.bottomDockTab,
      pipVisible:
        typeof p.pipVisible === 'boolean'
          ? p.pipVisible
          : DEFAULT_WORKSTATION_LAYOUT.pipVisible,
      wristMenuEnabled:
        typeof p.wristMenuEnabled === 'boolean'
          ? p.wristMenuEnabled
          : DEFAULT_WORKSTATION_LAYOUT.wristMenuEnabled,
      wristMenuHand:
        p.wristMenuHand === 'Right' || p.wristMenuHand === 'Left'
          ? p.wristMenuHand
          : DEFAULT_WORKSTATION_LAYOUT.wristMenuHand,
      zenMode:
        typeof p.zenMode === 'boolean'
          ? p.zenMode
          : DEFAULT_WORKSTATION_LAYOUT.zenMode,
      zenBackdrop:
        p.zenBackdrop === 'CHROMA_GREEN' ||
        p.zenBackdrop === 'PURE_BLACK' ||
        p.zenBackdrop === 'STUDIO_MATTE'
          ? p.zenBackdrop
          : DEFAULT_WORKSTATION_LAYOUT.zenBackdrop,
      zenHideGrid:
        typeof p.zenHideGrid === 'boolean'
          ? p.zenHideGrid
          : DEFAULT_WORKSTATION_LAYOUT.zenHideGrid,
    };
  } catch {
    return { ...DEFAULT_WORKSTATION_LAYOUT };
  }
}

export function saveWorkstationLayout(state: WorkstationLayoutState): void {
  try {
    window.localStorage.setItem(WORKSTATION_LAYOUT_KEY, JSON.stringify(state));
  } catch {
    // Storage unavailable
  }
}

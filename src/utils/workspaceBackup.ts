import {
  PRESET_STORAGE_KEY,
  type PresetId,
} from '../config/workstationPresets';
import {
  WORKSTATION_LAYOUT_KEY,
  type WorkstationLayoutState,
} from '../types/workstation';

export interface WorkspaceBackupV1 {
  schemaVersion: 1;
  exportedAt: string;
  app: 'humanoid-workstation';
  payload: {
    lensProfiles: Record<string, unknown>;
    cameraCalibrations: Record<string, unknown>;
    bodyBoneProfile: unknown | null;
    tendonSpoolMappings: unknown[] | null;
    presetId: PresetId | null;
    layout: WorkstationLayoutState | null;
  };
}

const BONE_PROFILE_KEY = 'ht_phase14_bone_profile_v1';
const LENS_KEY_PREFIX = 'ht_phase12_lens_';
const CALIB_KEY_PREFIX = 'ht_phase5_calib_';

/**
 * Collects all saved calibrations, T-Pose bone profile, preset, and layout
 * preferences into a single versioned JSON snapshot (never includes `armed` flag).
 */
export function collectWorkspaceBackup(): WorkspaceBackupV1 {
  const lensProfiles: Record<string, unknown> = {};
  const cameraCalibrations: Record<string, unknown> = {};

  try {
    for (let i = 0; i < window.localStorage.length; i++) {
      const k = window.localStorage.key(i);
      if (!k) continue;
      const raw = window.localStorage.getItem(k);
      if (!raw) continue;
      if (k.startsWith(LENS_KEY_PREFIX)) {
        lensProfiles[k] = JSON.parse(raw);
      } else if (k.startsWith(CALIB_KEY_PREFIX)) {
        cameraCalibrations[k] = JSON.parse(raw);
      }
    }
  } catch {
    // Ignore storage read errors
  }

  let bodyBoneProfile: unknown | null = null;
  let presetId: PresetId | null = null;
  let layout: WorkstationLayoutState | null = null;

  try {
    const bp = window.localStorage.getItem(BONE_PROFILE_KEY);
    if (bp) bodyBoneProfile = JSON.parse(bp);
    const pr = window.localStorage.getItem(PRESET_STORAGE_KEY);
    if (
      pr === 'QUICK_DEMO' ||
      pr === 'PRECISION_MOCAP' ||
      pr === 'ROBOT_TWIN_LAB' ||
      pr === 'LOW_POWER'
    ) {
      presetId = pr;
    }
    const ly = window.localStorage.getItem(WORKSTATION_LAYOUT_KEY);
    if (ly) layout = JSON.parse(ly) as WorkstationLayoutState;
  } catch {
    // Ignore parse errors
  }

  return {
    schemaVersion: 1,
    exportedAt: new Date().toISOString(),
    app: 'humanoid-workstation',
    payload: {
      lensProfiles,
      cameraCalibrations,
      bodyBoneProfile,
      tendonSpoolMappings: null,
      presetId,
      layout,
    },
  };
}

export function downloadWorkspaceBackup(): void {
  const data = collectWorkspaceBackup();
  const stamp = new Date().toISOString().slice(0, 10).replace(/-/g, '');
  const blob = new Blob([JSON.stringify(data, null, 2)], {
    type: 'application/json;charset=utf-8',
  });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `humanoid-workstation-profile-${stamp}.json`;
  a.click();
  URL.revokeObjectURL(url);
}

/**
 * Strictly validates imported backup JSON BEFORE touching `localStorage`.
 */
export function parseAndValidateWorkspaceBackup(
  rawJson: string
): { ok: true; data: WorkspaceBackupV1; summary: string } | { ok: false; error: string } {
  let parsed: unknown;
  try {
    parsed = JSON.parse(rawJson);
  } catch {
    return { ok: false, error: 'Invalid JSON syntax — import aborted.' };
  }

  if (!parsed || typeof parsed !== 'object') {
    return { ok: false, error: 'Backup root must be a JSON object.' };
  }

  const obj = parsed as Partial<WorkspaceBackupV1>;
  if (obj.schemaVersion !== 1 || obj.app !== 'humanoid-workstation') {
    return {
      ok: false,
      error: 'Unsupported backup schema or app identifier (expected v1).',
    };
  }
  if (!obj.payload || typeof obj.payload !== 'object') {
    return { ok: false, error: 'Missing payload object in backup.' };
  }

  const p = obj.payload;
  if (
    typeof p.lensProfiles !== 'object' ||
    p.lensProfiles === null ||
    typeof p.cameraCalibrations !== 'object' ||
    p.cameraCalibrations === null
  ) {
    return {
      ok: false,
      error: 'Corrupt lensProfiles or cameraCalibrations map.',
    };
  }

  const lensCount = Object.keys(p.lensProfiles).length;
  const calibCount = Object.keys(p.cameraCalibrations).length;
  const parts: string[] = [];
  if (lensCount > 0) parts.push(`${lensCount} Lens`);
  if (calibCount > 0) parts.push(`${calibCount} Calib`);
  if (p.bodyBoneProfile) parts.push('1 T-Pose');
  if (p.presetId) parts.push(`Preset ${p.presetId}`);
  if (p.layout) parts.push('Layout');

  return {
    ok: true,
    data: obj as WorkspaceBackupV1,
    summary:
      parts.length > 0
        ? `Restored: ${parts.join(', ')}`
        : 'Restored empty profile cleanly.',
  };
}

export function applyWorkspaceBackup(data: WorkspaceBackupV1): void {
  const { payload } = data;
  try {
    for (const [k, v] of Object.entries(payload.lensProfiles)) {
      if (k.startsWith(LENS_KEY_PREFIX)) {
        window.localStorage.setItem(k, JSON.stringify(v));
      }
    }
    for (const [k, v] of Object.entries(payload.cameraCalibrations)) {
      if (k.startsWith(CALIB_KEY_PREFIX)) {
        window.localStorage.setItem(k, JSON.stringify(v));
      }
    }
    if (payload.bodyBoneProfile) {
      window.localStorage.setItem(
        BONE_PROFILE_KEY,
        JSON.stringify(payload.bodyBoneProfile)
      );
    }
    if (payload.presetId) {
      window.localStorage.setItem(PRESET_STORAGE_KEY, payload.presetId);
    }
    if (payload.layout) {
      window.localStorage.setItem(
        WORKSTATION_LAYOUT_KEY,
        JSON.stringify(payload.layout)
      );
    }
  } catch {
    // Storage write error
  }
}

export function resetAllWorkspaceData(): void {
  try {
    const toRemove: string[] = [];
    for (let i = 0; i < window.localStorage.length; i++) {
      const k = window.localStorage.key(i);
      if (!k) continue;
      if (
        k.startsWith('workstation:') ||
        k.startsWith('ht_phase')
      ) {
        toRemove.push(k);
      }
    }
    for (const k of toRemove) window.localStorage.removeItem(k);
  } catch {
    // Storage unavailable
  }
}

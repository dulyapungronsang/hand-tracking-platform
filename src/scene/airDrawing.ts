import * as THREE from 'three';
import {
  AIR_BRUSH_COLORS,
  DEFAULT_BRUSH_RADIUS,
  MAX_BRUSH_RADIUS,
  MIN_BRUSH_RADIUS,
  type AirStrokeSnapshot,
  type HandGesture,
  type InteractionMode,
} from '../types/sandbox';
import type { RemoteStrokeEvent } from '../types/sharedRoom';
import type { Handedness } from '../types/tracking';
import { OneEuroFilter3D } from '../utils/oneEuroFilter';
import type { MappedHand3D } from './handMapping';

export const MIN_STROKE_POINT_DIST = 0.012;
export const MAX_POINTS_PER_STROKE = 400;
export const MAX_AIR_STROKES = 30;
const PEN_UP_GRACE_MS = 95;

interface ActiveStrokeRecord {
  id: string;
  color: string;
  radius: number;
  points: THREE.Vector3[];
  mesh: THREE.Mesh;
  material: THREE.MeshStandardMaterial;
}

interface HandCursorState {
  filter: OneEuroFilter3D;
  cursorGroup: THREE.Group;
  coreMat: THREE.MeshBasicMaterial;
  haloMat: THREE.MeshBasicMaterial;
  activeStroke: ActiveStrokeRecord | null;
  lastDrawingMs: number;
}

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

export interface AirDrawingCallbacks {
  onStrokeStart?: (
    strokeId: string,
    color: string,
    radius: number,
    firstPoint: [number, number, number]
  ) => void;
  onStrokePoint?: (
    strokeId: string,
    point: [number, number, number]
  ) => void;
  onStrokeEnd?: (strokeId: string) => void;
  onStrokeUndo?: (strokeId?: string) => void;
  onStrokesClear?: () => void;
}

export class AirDrawingEngine {
  private readonly rootGroup: THREE.Group;
  private readonly strokesGroup: THREE.Group;
  private readonly strokes: ActiveStrokeRecord[] = [];
  private readonly strokesById = new Map<string, ActiveStrokeRecord>();
  private readonly remoteActiveStrokes = new Map<string, ActiveStrokeRecord>();
  private nextStrokeSeq = 1;
  private readonly idPrefix: string;
  private callbacks: AirDrawingCallbacks;

  private brushColor: string = AIR_BRUSH_COLORS[0];
  private brushRadius: number = DEFAULT_BRUSH_RADIUS;
  private pinchToDraw = false;

  private readonly cursorCoreGeo: THREE.SphereGeometry;
  private readonly cursorHaloGeo: THREE.SphereGeometry;
  private readonly singlePointGeo: THREE.SphereGeometry;
  private readonly handStates: Record<Handedness, HandCursorState>;
  private readonly smoothedTipTmp = new THREE.Vector3();

  constructor(scene: THREE.Scene, callbacks: AirDrawingCallbacks = {}) {
    this.callbacks = callbacks;
    this.idPrefix = `st_${Math.random().toString(36).slice(2, 6)}_`;
    this.rootGroup = new THREE.Group();
    this.strokesGroup = new THREE.Group();
    this.rootGroup.add(this.strokesGroup);
    scene.add(this.rootGroup);

    this.cursorCoreGeo = new THREE.SphereGeometry(1, 14, 12);
    this.cursorHaloGeo = new THREE.SphereGeometry(1.65, 14, 12);
    this.singlePointGeo = new THREE.SphereGeometry(1, 10, 8);

    this.handStates = {
      Left: this.createHandCursorState(),
      Right: this.createHandCursorState(),
    };
  }

  private createHandCursorState(): HandCursorState {
    const cursorGroup = new THREE.Group();
    cursorGroup.visible = false;
    this.rootGroup.add(cursorGroup);

    const coreMat = new THREE.MeshBasicMaterial({
      color: this.brushColor,
    });
    const haloMat = new THREE.MeshBasicMaterial({
      color: this.brushColor,
      transparent: true,
      opacity: 0.28,
      depthWrite: false,
    });

    const coreMesh = new THREE.Mesh(this.cursorCoreGeo, coreMat);
    const haloMesh = new THREE.Mesh(this.cursorHaloGeo, haloMat);
    cursorGroup.add(coreMesh, haloMesh);

    return {
      filter: new OneEuroFilter3D({
        minCutoff: 1.6,
        beta: 4.5,
        dCutoff: 1.0,
      }),
      cursorGroup,
      coreMat,
      haloMat,
      activeStroke: null,
      lastDrawingMs: -Infinity,
    };
  }

  setCallbacks(callbacks: AirDrawingCallbacks): void {
    this.callbacks = callbacks;
  }

  setBrushColor(color: string): void {
    this.brushColor = color;
    for (const side of ['Left', 'Right'] as const) {
      this.handStates[side].coreMat.color.set(color);
      this.handStates[side].haloMat.color.set(color);
    }
  }

  setBrushRadius(radius: number): void {
    this.brushRadius = clamp(radius, MIN_BRUSH_RADIUS, MAX_BRUSH_RADIUS);
  }

  setPinchToDraw(enabled: boolean): void {
    this.pinchToDraw = enabled;
  }

  getStrokeCount(): number {
    return this.strokes.length;
  }

  /**
   * Updates 3D fingertip cursors and appends/rebuilds memory-safe volumetric TubeGeometry
   * strokes ONLY when fingertip `#8` advances by >= 0.012m.
   */
  update(
    hands: readonly MappedHand3D[],
    gestures: Record<Handedness, HandGesture>,
    interactionMode: InteractionMode,
    anyHandGrabbing: boolean,
    nowMs: number
  ): void {
    const drawingAllowed =
      interactionMode === 'DRAW' ||
      (interactionMode === 'HYBRID' && !anyHandGrabbing);

    const seenSides = new Set<Handedness>();

    for (const hand of hands) {
      if (hand.joints.length < 9) continue;
      const side = hand.handedness;
      seenSides.add(side);
      const state = this.handStates[side];

      if (!drawingAllowed) {
        state.cursorGroup.visible = false;
        this.finishActiveStroke(state);
        continue;
      }

      const rawTip = hand.joints[8];
      const smoothedTip = state.filter.filterInto(
        rawTip.x,
        rawTip.y,
        rawTip.z,
        nowMs * 0.001,
        this.smoothedTipTmp
      );

      state.cursorGroup.visible = true;
      state.cursorGroup.position.copy(smoothedTip);
      state.cursorGroup.scale.setScalar(this.brushRadius);

      const gesture = gestures[side];
      const wantsDraw =
        interactionMode === 'DRAW'
          ? gesture === 'POINT' || (this.pinchToDraw && gesture === 'PINCH')
          : gesture === 'POINT' && !anyHandGrabbing;

      if (wantsDraw) {
        state.lastDrawingMs = nowMs;
        state.haloMat.opacity = 0.52;
        this.appendPointToHandStroke(state, smoothedTip);
      } else {
        state.haloMat.opacity = 0.22;
        if (
          state.activeStroke !== null &&
          nowMs - state.lastDrawingMs > PEN_UP_GRACE_MS
        ) {
          this.finishActiveStroke(state);
        }
      }
    }

    // Hide cursors and finalize strokes for hands that left view
    for (const side of ['Left', 'Right'] as const) {
      if (!seenSides.has(side)) {
        const state = this.handStates[side];
        state.cursorGroup.visible = false;
        state.filter.reset();
        if (
          state.activeStroke !== null &&
          nowMs - state.lastDrawingMs > PEN_UP_GRACE_MS
        ) {
          this.finishActiveStroke(state);
        }
      }
    }
  }

  private appendPointToHandStroke(
    state: HandCursorState,
    point: THREE.Vector3
  ): void {
    let stroke = state.activeStroke;

    if (!stroke) {
      stroke = this.createNewStroke(point);
      state.activeStroke = stroke;
      return;
    }

    const lastPt = stroke.points[stroke.points.length - 1];
    if (lastPt.distanceTo(point) < MIN_STROKE_POINT_DIST) {
      return;
    }

    stroke.points.push(point.clone());
    this.rebuildStrokeGeometry(stroke);
    this.callbacks.onStrokePoint?.(stroke.id, [
      Number(point.x.toFixed(4)),
      Number(point.y.toFixed(4)),
      Number(point.z.toFixed(4)),
    ]);

    // Cap at 400 points/stroke; seamlessly chain into a new stroke if user keeps drawing
    if (stroke.points.length >= MAX_POINTS_PER_STROKE) {
      this.callbacks.onStrokeEnd?.(stroke.id);
      state.activeStroke = this.createNewStroke(point);
    }
  }

  private createNewStroke(
    firstPoint: THREE.Vector3,
    explicitMeta?: { id: string; color: string; radius: number },
    isRemote = false
  ): ActiveStrokeRecord {
    // Cap total stored strokes at 30 with full GPU geometry/material disposal
    while (this.strokes.length >= MAX_AIR_STROKES) {
      const oldest = this.strokes.shift();
      if (oldest) {
        for (const side of ['Left', 'Right'] as const) {
          if (this.handStates[side].activeStroke === oldest) {
            this.handStates[side].activeStroke = null;
          }
        }
        this.disposeStrokeRecord(oldest);
      }
    }

    const id = explicitMeta?.id ?? `${this.idPrefix}${this.nextStrokeSeq++}`;
    const color = explicitMeta?.color ?? this.brushColor;
    const radius = explicitMeta?.radius ?? this.brushRadius;
    const material = new THREE.MeshStandardMaterial({
      color,
      emissive: color,
      emissiveIntensity: 0.42,
      roughness: 0.3,
      metalness: 0.1,
    });

    const dotGeo = this.singlePointGeo.clone();
    dotGeo.scale(radius, radius, radius);
    dotGeo.translate(firstPoint.x, firstPoint.y, firstPoint.z);

    const mesh = new THREE.Mesh(dotGeo, material);
    mesh.castShadow = true;
    this.strokesGroup.add(mesh);

    const rec: ActiveStrokeRecord = {
      id,
      color,
      radius,
      points: [firstPoint.clone()],
      mesh,
      material,
    };

    this.strokes.push(rec);
    this.strokesById.set(id, rec);

    if (!isRemote) {
      this.callbacks.onStrokeStart?.(id, color, radius, [
        Number(firstPoint.x.toFixed(4)),
        Number(firstPoint.y.toFixed(4)),
        Number(firstPoint.z.toFixed(4)),
      ]);
    }

    return rec;
  }

  private rebuildStrokeGeometry(stroke: ActiveStrokeRecord): void {
    if (stroke.points.length < 2) return;

    const curve = new THREE.CatmullRomCurve3(
      stroke.points,
      false,
      'centripetal',
      0.5
    );
    const tubularSegments = Math.min(
      Math.max(4, (stroke.points.length - 1) * 2),
      320
    );
    const nextGeo = new THREE.TubeGeometry(
      curve,
      tubularSegments,
      stroke.radius,
      8,
      false
    );

    // Immediately dispose the replaced geometry so zero GPU buffers leak
    const prevGeo = stroke.mesh.geometry;
    stroke.mesh.geometry = nextGeo;
    prevGeo.dispose();
  }

  private finishActiveStroke(state: HandCursorState): void {
    if (state.activeStroke) {
      this.callbacks.onStrokeEnd?.(state.activeStroke.id);
      state.activeStroke = null;
    }
  }

  undoStroke(emitRemote = true, targetStrokeId?: string): boolean {
    let target: ActiveStrokeRecord | undefined;

    if (targetStrokeId) {
      const idx = this.strokes.findIndex((s) => s.id === targetStrokeId);
      if (idx !== -1) {
        target = this.strokes.splice(idx, 1)[0];
      }
    } else {
      target = this.strokes.pop();
    }

    if (!target) return false;

    for (const side of ['Left', 'Right'] as const) {
      if (this.handStates[side].activeStroke === target) {
        this.handStates[side].activeStroke = null;
      }
    }
    this.remoteActiveStrokes.delete(target.id);
    this.disposeStrokeRecord(target);

    if (emitRemote) {
      this.callbacks.onStrokeUndo?.(target.id);
    }
    return true;
  }

  clearStrokes(emitRemote = true): void {
    for (const side of ['Left', 'Right'] as const) {
      this.handStates[side].activeStroke = null;
    }
    this.remoteActiveStrokes.clear();
    for (const stroke of this.strokes) {
      this.disposeStrokeRecord(stroke);
    }
    this.strokes.length = 0;
    this.strokesById.clear();

    if (emitRemote) {
      this.callbacks.onStrokesClear?.();
    }
  }

  /**
   * Hydrates strokes cleanly from a Host `AirStrokeSnapshot[]` (late joiner sync).
   */
  hydrateStrokes(snapshots: readonly AirStrokeSnapshot[]): void {
    this.clearStrokes(false);
    for (const snap of snapshots.slice(0, MAX_AIR_STROKES)) {
      if (!snap.points || snap.points.length === 0) continue;
      const first = new THREE.Vector3(
        snap.points[0][0],
        snap.points[0][1],
        snap.points[0][2]
      );
      const rec = this.createNewStroke(
        first,
        { id: snap.id, color: snap.color, radius: snap.radius },
        true
      );
      for (let i = 1; i < Math.min(snap.points.length, MAX_POINTS_PER_STROKE); i++) {
        const pt = snap.points[i];
        rec.points.push(new THREE.Vector3(pt[0], pt[1], pt[2]));
      }
      if (rec.points.length >= 2) {
        this.rebuildStrokeGeometry(rec);
      }
    }
  }

  /**
   * Applies an incremental remote `shared:stroke-event` without leaking geometries.
   */
  applyRemoteStrokeEvent(event: RemoteStrokeEvent): void {
    switch (event.type) {
      case 'START': {
        if (!event.strokeId || !event.points || event.points.length === 0) {
          return;
        }
        const p0 = event.points[0];
        const rec = this.createNewStroke(
          new THREE.Vector3(p0[0], p0[1], p0[2]),
          {
            id: event.strokeId,
            color: event.color ?? AIR_BRUSH_COLORS[0],
            radius: event.radius ?? DEFAULT_BRUSH_RADIUS,
          },
          true
        );
        this.remoteActiveStrokes.set(event.strokeId, rec);
        break;
      }
      case 'POINTS': {
        if (!event.strokeId || !event.points || event.points.length === 0) {
          return;
        }
        const rec =
          this.remoteActiveStrokes.get(event.strokeId) ??
          this.strokesById.get(event.strokeId);
        if (!rec) return;

        let added = false;
        for (const p of event.points) {
          if (rec.points.length >= MAX_POINTS_PER_STROKE) break;
          rec.points.push(new THREE.Vector3(p[0], p[1], p[2]));
          added = true;
        }
        if (added && rec.points.length >= 2) {
          this.rebuildStrokeGeometry(rec);
        }
        break;
      }
      case 'END': {
        if (event.strokeId) {
          this.remoteActiveStrokes.delete(event.strokeId);
        }
        break;
      }
      case 'UNDO': {
        this.undoStroke(false, event.strokeId);
        break;
      }
      case 'CLEAR': {
        this.clearStrokes(false);
        break;
      }
    }
  }

  getStrokesSnapshot(): AirStrokeSnapshot[] {
    return this.strokes.map((s) => ({
      id: s.id,
      color: s.color,
      radius: Number(s.radius.toFixed(4)),
      points: s.points.map((p) => [
        Number(p.x.toFixed(4)),
        Number(p.y.toFixed(4)),
        Number(p.z.toFixed(4)),
      ]),
    }));
  }

  private disposeStrokeRecord(stroke: ActiveStrokeRecord): void {
    this.strokesById.delete(stroke.id);
    this.remoteActiveStrokes.delete(stroke.id);
    stroke.mesh.removeFromParent();
    stroke.mesh.geometry.dispose();
    stroke.material.dispose();
  }

  dispose(): void {
    this.clearStrokes(false);
    for (const side of ['Left', 'Right'] as const) {
      this.handStates[side].coreMat.dispose();
      this.handStates[side].haloMat.dispose();
    }
    this.cursorCoreGeo.dispose();
    this.cursorHaloGeo.dispose();
    this.singlePointGeo.dispose();
    this.rootGroup.removeFromParent();
  }
}

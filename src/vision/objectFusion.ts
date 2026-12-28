import * as THREE from 'three';
import type { CameraStreamEntry } from '../types/stream';
import type { DetectedObject2D } from '../types/tracking';
import type { CameraIntrinsics } from './arucoDetector';
import {
  composeEffectiveWorldMatrix,
  type CameraCalibration,
} from './calibration';
import {
  computeSampsonEpipolarErrorPx,
  EpipolarGeometryCache,
  toUndistortedNormalizedCoord,
} from './epipolarFilter';
import type { DistortionCoeffs } from './lensCalibration';
import { getObjectClassName } from './objectTracker';
import { triangulatePoint3D, type RayObservation2D } from './triangulation';

export interface TrackedObject3D {
  id: string;
  classId: number;
  label: string;
  position: [number, number, number];
  radius: number;
  confidence: number;
  cameraCount: number;
}

interface SmoothedObjectTrack {
  id: string;
  classId: number;
  pos: THREE.Vector3;
  radius: number;
  confidence: number;
  cameraCount: number;
  lastSeenMs: number;
}

interface CameraObjObs {
  cameraId: string;
  obj: DetectedObject2D;
  extrinsic: THREE.Matrix4;
  intrinsics: CameraIntrinsics;
  distortion?: DistortionCoeffs;
  normX: number;
  normY: number;
}

const OBJECT_EPIPOLAR_THRESHOLD_PX = 25;
const OBJECT_HOLD_MS = 350;
const DEFAULT_MONO_DEPTH_M = 0.65;
const MIN_RADIUS_M = 0.03;
const MAX_RADIUS_M = 0.40;

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

/**
 * Multi-Camera 3D Object Triangulation & Temporal Smoothing Engine.
 * Matches 2D YOLO detections across calibrated cameras sharing the same `classId`
 * using Phase 13's Sampson epipolar check (`< 25px`), triangulates 3D center,
 * estimates approximate physical radius, and holds tracks for up to 350ms.
 */
export class ObjectFusionEngine {
  private readonly tracks = new Map<string, SmoothedObjectTrack>();
  private readonly epipolarCache = new EpipolarGeometryCache();
  private readonly tmpWorldMat = new THREE.Matrix4();
  private readonly tmpOrigin = new THREE.Vector3();
  private readonly tmpDir = new THREE.Vector3();
  private readonly tmpPoint = new THREE.Vector3();

  public fuseObjects(
    streams: ReadonlyMap<string, CameraStreamEntry>,
    calibrations: ReadonlyMap<string, CameraCalibration>,
    nowMs: number,
    undistortEnabled = true,
    customClasses?: readonly string[]
  ): TrackedObject3D[] {
    if (calibrations.size >= 2) {
      this.epipolarCache.updateFromCalibrations(calibrations);
    }

    // Group all 2D detections by classId
    const byClass = new Map<number, CameraObjObs[]>();
    streams.forEach((entry, camId) => {
      if (entry.status !== 'ONLINE' || !entry.lastPacket?.objects?.length) return;
      const cal = calibrations.get(camId);
      if (!cal?.intrinsics) return;

      composeEffectiveWorldMatrix(cal, this.tmpWorldMat);
      const ext = this.tmpWorldMat.clone();
      for (const obj of entry.lastPacket.objects) {
        const norm = toUndistortedNormalizedCoord(
          obj.cx,
          obj.cy,
          cal.intrinsics,
          cal.distortion,
          undistortEnabled
        );
        const obs: CameraObjObs = {
          cameraId: camId,
          obj,
          extrinsic: ext,
          intrinsics: cal.intrinsics,
          distortion: cal.distortion,
          normX: norm.xNorm,
          normY: norm.yNorm,
        };
        let list = byClass.get(obj.classId);
        if (!list) {
          list = [];
          byClass.set(obj.classId, list);
        }
        list.push(obs);
      }
    });

    const seenIds = new Set<string>();
    const tmpOut = new THREE.Vector3();

    for (const [classId, obsList] of byClass.entries()) {
      const used = new Uint8Array(obsList.length);
      let trackIdx = 0;

      for (let i = 0; i < obsList.length; i++) {
        if (used[i]) continue;
        used[i] = 1;
        const group: CameraObjObs[] = [obsList[i]];

        // Greedily match compatible detections from OTHER cameras (< 25px epipolar)
        for (let j = i + 1; j < obsList.length; j++) {
          if (used[j] || obsList[j].cameraId === obsList[i].cameraId) continue;
          const E = this.epipolarCache.getEssentialMatrix(
            obsList[i].cameraId,
            obsList[j].cameraId
          );
          if (!E) continue;
          const avgF =
            0.5 *
            (0.5 * (obsList[i].intrinsics.fx + obsList[i].intrinsics.fy) +
              0.5 * (obsList[j].intrinsics.fx + obsList[j].intrinsics.fy));
          const errPx = computeSampsonEpipolarErrorPx(
            obsList[i].normX,
            obsList[i].normY,
            obsList[j].normX,
            obsList[j].normY,
            E,
            avgF
          );
          if (errPx < OBJECT_EPIPOLAR_THRESHOLD_PX) {
            used[j] = 1;
            group.push(obsList[j]);
          }
        }

        let solvedPos: THREE.Vector3 | null = null;
        if (group.length >= 2) {
          const rays: RayObservation2D[] = group.map((g) => ({
            cameraId: g.cameraId,
            uNorm: g.obj.cx,
            vNorm: g.obj.cy,
            weight: g.obj.score,
            extrinsic: g.extrinsic,
            intrinsics: g.intrinsics,
            distortion: g.distortion,
            undistortEnabled,
          }));
          const tri = triangulatePoint3D(rays, tmpOut);
          if (tri) {
            solvedPos = tri.point.clone();
          }
        }

        // Monocular calibrated ray fallback
        if (!solvedPos) {
          const primary = group[0];
          this.tmpOrigin.setFromMatrixPosition(primary.extrinsic);
          this.tmpDir
            .set(primary.normX, primary.normY, 1)
            .normalize()
            .transformDirection(primary.extrinsic);
          // Intersect tabletop y=0.05 if ray points downward within reach; else default depth
          let depth = DEFAULT_MONO_DEPTH_M;
          if (this.tmpDir.y < -0.15) {
            const tPlane = (0.05 - this.tmpOrigin.y) / this.tmpDir.y;
            if (tPlane > 0.15 && tPlane < 2.2) depth = tPlane;
          }
          solvedPos = this.tmpPoint
            .copy(this.tmpOrigin)
            .addScaledVector(this.tmpDir, depth)
            .clone();
        }

        // Estimate physical radius in meters from bbox width & camera depth
        let radSum = 0;
        let confSum = 0;
        for (const g of group) {
          this.tmpOrigin.setFromMatrixPosition(g.extrinsic);
          const depth = Math.max(0.15, solvedPos.distanceTo(this.tmpOrigin));
          const r = (g.obj.w * g.intrinsics.width * depth) / g.intrinsics.fx * 0.5;
          radSum += clamp(r, MIN_RADIUS_M, MAX_RADIUS_M);
          confSum += g.obj.score;
        }
        const estRadius = radSum / group.length;
        const avgConf = confSum / group.length;

        const id = `obj_${classId}_${trackIdx++}`;
        seenIds.add(id);

        const prev = this.tracks.get(id);
        if (!prev) {
          this.tracks.set(id, {
            id,
            classId,
            pos: solvedPos,
            radius: estRadius,
            confidence: avgConf,
            cameraCount: group.length,
            lastSeenMs: nowMs,
          });
        } else {
          prev.pos.lerp(solvedPos, 0.35);
          prev.radius += (estRadius - prev.radius) * 0.25;
          prev.confidence = avgConf;
          prev.cameraCount = group.length;
          prev.lastSeenMs = nowMs;
        }
      }
    }

    // Expire tracks missing beyond 350ms
    const out: TrackedObject3D[] = [];
    this.tracks.forEach((tr, id) => {
      if (!seenIds.has(id) && nowMs - tr.lastSeenMs > OBJECT_HOLD_MS) {
        this.tracks.delete(id);
        return;
      }
      out.push({
        id: tr.id,
        classId: tr.classId,
        label: getObjectClassName(tr.classId, customClasses),
        position: [tr.pos.x, tr.pos.y, tr.pos.z],
        radius: tr.radius,
        confidence: tr.confidence,
        cameraCount: tr.cameraCount,
      });
    });

    return out;
  }

  public reset(): void {
    this.tracks.clear();
  }
}

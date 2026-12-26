import * as THREE from 'three';
import type { Point3D } from '../types/tracking';

export interface OneEuroConfig {
  minCutoff: number;
  beta: number;
  dCutoff: number;
}

export const DEFAULT_ONE_EURO_CONFIG: OneEuroConfig = {
  minCutoff: 1.35,
  beta: 6.0,
  dCutoff: 1.0,
};

function computeAlpha(cutoffHz: number, dtSec: number): number {
  const tau = 1.0 / (2.0 * Math.PI * Math.max(1e-4, cutoffHz));
  return 1.0 / (1.0 + tau / dtSec);
}

/**
 * Scalar One-Euro Filter (Casiez et al., CHI 2012).
 * Minimizes jitter at low speed while eliminating lag during rapid motion.
 */
export class OneEuroFilter {
  private minCutoff: number;
  private beta: number;
  private dCutoff: number;

  private xPrev = 0;
  private dxPrev = 0;
  private tPrev = -1;
  private initialized = false;

  constructor(config: Partial<OneEuroConfig> = {}) {
    this.minCutoff = config.minCutoff ?? DEFAULT_ONE_EURO_CONFIG.minCutoff;
    this.beta = config.beta ?? DEFAULT_ONE_EURO_CONFIG.beta;
    this.dCutoff = config.dCutoff ?? DEFAULT_ONE_EURO_CONFIG.dCutoff;
  }

  filter(value: number, timestampSec: number): number {
    if (!this.initialized) {
      this.initialized = true;
      this.xPrev = value;
      this.dxPrev = 0;
      this.tPrev = timestampSec;
      return value;
    }

    const dt = timestampSec - this.tPrev;
    if (dt <= 1e-5) {
      return this.xPrev;
    }

    // Reset after long tracking gaps so hand re-entry does not glide from stale coordinates
    if (dt > 0.5) {
      this.xPrev = value;
      this.dxPrev = 0;
      this.tPrev = timestampSec;
      return value;
    }

    const dx = (value - this.xPrev) / dt;
    const alphaD = computeAlpha(this.dCutoff, dt);
    const edx = this.dxPrev + alphaD * (dx - this.dxPrev);

    const cutoff = this.minCutoff + this.beta * Math.abs(edx);
    const alpha = computeAlpha(cutoff, dt);
    const xHat = this.xPrev + alpha * (value - this.xPrev);

    this.xPrev = xHat;
    this.dxPrev = edx;
    this.tPrev = timestampSec;
    return xHat;
  }

  reset(): void {
    this.initialized = false;
    this.xPrev = 0;
    this.dxPrev = 0;
    this.tPrev = -1;
  }
}

/**
 * 3D One-Euro Filter operating independently on (x, y, z) coordinates.
 */
export class OneEuroFilter3D {
  private readonly fx: OneEuroFilter;
  private readonly fy: OneEuroFilter;
  private readonly fz: OneEuroFilter;

  constructor(config: Partial<OneEuroConfig> = {}) {
    this.fx = new OneEuroFilter(config);
    this.fy = new OneEuroFilter(config);
    this.fz = new OneEuroFilter(config);
  }

  filter(point: Point3D, timestampSec: number): Point3D {
    return {
      x: this.fx.filter(point.x, timestampSec),
      y: this.fy.filter(point.y, timestampSec),
      z: this.fz.filter(point.z, timestampSec),
    };
  }

  filterInto(
    x: number,
    y: number,
    z: number,
    timestampSec: number,
    out: THREE.Vector3
  ): THREE.Vector3 {
    return out.set(
      this.fx.filter(x, timestampSec),
      this.fy.filter(y, timestampSec),
      this.fz.filter(z, timestampSec)
    );
  }

  reset(): void {
    this.fx.reset();
    this.fy.reset();
    this.fz.reset();
  }
}

/**
 * Pre-allocated bank of 21 3D landmark filters + depth anchor filter for one tracked hand.
 */
export class HandLandmarkFilterBank {
  readonly joints: OneEuroFilter3D[];
  readonly depthFilter: OneEuroFilter;

  constructor(config: Partial<OneEuroConfig> = {}) {
    this.joints = Array.from({ length: 21 }, () => new OneEuroFilter3D(config));
    this.depthFilter = new OneEuroFilter({
      minCutoff: 1.0,
      beta: 3.5,
      dCutoff: 1.0,
    });
  }

  reset(): void {
    for (let i = 0; i < this.joints.length; i++) {
      this.joints[i].reset();
    }
    this.depthFilter.reset();
  }
}

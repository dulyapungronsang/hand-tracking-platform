import { UPPER_BODY_MUSCLES } from './tendonRouting';

const AMBIENT_TEMP_C = 36.5;
const MAX_TEMP_C = 70.0;
const OVERHEAT_TEMP_C = 58.0;
const THERMAL_DERATE_START_C = 55.0;

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

/**
 * Zero-GC Muscle Fatigue, Thermal Load & Physiological Tremor (8–12 Hz) Engine.
 * Tracks all 32 core muscles using flat `Float32Array` buffers.
 */
export class MuscleFatigueModel {
  public readonly count = UPPER_BODY_MUSCLES.length;
  public readonly fatigue = new Float32Array(this.count);
  public readonly tempC = new Float32Array(this.count);
  public readonly capacityFactor = new Float32Array(this.count);
  public readonly tremorOffset = new Float32Array(this.count);
  public readonly phases = new Float32Array(this.count);

  public maxTempC = AMBIENT_TEMP_C;
  public hottestMuscleId = '—';
  public avgFatigue = 0;
  public tremorRms = 0;

  constructor() {
    for (let i = 0; i < this.count; i++) {
      this.tempC[i] = AMBIENT_TEMP_C;
      this.capacityFactor[i] = 1.0;
      this.phases[i] = i * 1.13;
    }
  }

  public coolAndRestAll(): void {
    this.fatigue.fill(0);
    this.tempC.fill(AMBIENT_TEMP_C);
    this.capacityFactor.fill(1.0);
    this.tremorOffset.fill(0);
    this.maxTempC = AMBIENT_TEMP_C;
    this.hottestMuscleId = '—';
    this.avgFatigue = 0;
    this.tremorRms = 0;
  }

  public step(
    activations: Float32Array,
    loadRatios: Float32Array,
    dtSec: number,
    nowSec: number,
    enabled: boolean,
    fatigueRate: 1 | 5
  ): void {
    if (!enabled) {
      this.coolAndRestAll();
      return;
    }

    const dt = Math.max(1e-4, dtSec);
    let maxT = AMBIENT_TEMP_C;
    let hotId = '—';
    let fatSum = 0;
    let tremSqSum = 0;

    for (let i = 0; i < this.count; i++) {
      const load = loadRatios[i];
      const act = activations[i];
      let f = this.fatigue[i];

      // Fatigue accumulation above 45% load (accelerating sharply above 80%)
      if (load > 0.45) {
        const excess = load - 0.45;
        const boost = load > 0.8 ? 2.4 : 1.0;
        f += excess * excess * 0.18 * boost * fatigueRate * dt;
      } else if (load < 0.35) {
        f -= f * 0.12 * dt;
      }
      f = clamp(f, 0, 1);
      this.fatigue[i] = f;
      fatSum += f;

      // Thermal heating & Newtonian cooling
      let tC = this.tempC[i];
      const heat = 2.6 * act * act * fatigueRate * dt;
      const cool = 0.08 * (tC - AMBIENT_TEMP_C) * dt;
      tC = clamp(tC + heat - cool, AMBIENT_TEMP_C, MAX_TEMP_C);
      this.tempC[i] = tC;

      if (tC > maxT) {
        maxT = tC;
        hotId = UPPER_BODY_MUSCLES[i].id;
      }

      // Capacity derating from combined fatigue + high temperature
      const thermalPenalty =
        0.25 * Math.max(0, (tC - THERMAL_DERATE_START_C) / 15.0);
      this.capacityFactor[i] = clamp(1.0 - 0.55 * f - thermalPenalty, 0.35, 1.0);

      // Physiological 8–12 Hz dual-sine tremor when fatigue > 0.55
      let trem = 0;
      if (f > 0.55) {
        const ex = f - 0.55;
        const amp = ex * ex * 0.55;
        trem =
          amp *
          (Math.sin(2 * Math.PI * 9.5 * nowSec + this.phases[i]) +
            0.5 * Math.sin(2 * Math.PI * 11.7 * nowSec + this.phases[i] * 0.7));
      }
      this.tremorOffset[i] = trem;
      tremSqSum += trem * trem;
    }

    this.maxTempC = Number(maxT.toFixed(1));
    this.hottestMuscleId = hotId;
    this.avgFatigue = Number((fatSum / this.count).toFixed(2));
    this.tremorRms = Number(Math.sqrt(tremSqSum / this.count).toFixed(3));
  }

  public isOverheated(idx: number): boolean {
    return this.tempC[idx] >= OVERHEAT_TEMP_C;
  }

  public isCriticalThermal(side: 'L' | 'R'): boolean {
    for (let i = 0; i < this.count; i++) {
      if (UPPER_BODY_MUSCLES[i].side === side && this.tempC[i] >= 66.0) {
        return true;
      }
    }
    return false;
  }
}

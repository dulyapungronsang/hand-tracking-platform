import type { NeuromotorSettings } from '../types/neuromotor';
import type { TactileGraspTelemetry } from '../types/tactile';

function clamp(v: number, min: number, max: number): number {
  return v < min ? min : v > max ? max : v;
}

/**
 * Antagonistic Co-Contraction Controller:
 * Raises the lower tension bound `T_min_eff` INSIDE the projected coordinate-descent
 * solver so net joint torque `J_m^T * T = tau_desired` stays exact (zero drift!)
 * while genuinely stiffening joints during heavy lifts or fine precision holds.
 */
export class CoContractionController {
  public level = 0.08;
  public floorRatio = 0.015;
  public effectiveKpScale = 1.0;
  public effectiveKdScale = 1.0;

  public update(
    tactileTelemetry: TactileGraspTelemetry | null,
    qDot: Float32Array,
    settings: NeuromotorSettings,
    dtSec: number
  ): void {
    let targetLevel = settings.manualCoContraction;

    if (settings.coContractionMode === 'AUTO') {
      const gripN = tactileTelemetry?.totalGripForceN ?? 0;
      const liftedHeavy =
        tactileTelemetry?.objects.some(
          (o) => o.lifted && o.kind === 'RIGID_BLOCK'
        ) ?? false;
      const anyContact =
        tactileTelemetry?.objects.some((o) => o.contactCount > 0) ?? false;

      // Measure approximate arm velocity magnitude for fine precision-hold detection
      let armVelSq = 0;
      for (let i = 6; i < 20 && i < qDot.length; i++) {
        armVelSq += qDot[i] * qDot[i];
      }
      const armVel = Math.sqrt(armVelSq);

      const loadDrive = clamp(gripN / 18.0, 0, 0.75);
      const liftDrive = liftedHeavy ? 0.25 : 0;
      const precisionDrive = anyContact && armVel < 0.25 ? 0.2 : 0;
      targetLevel = clamp(0.05 + loadDrive + liftDrive + precisionDrive, 0.05, 1.0);
    }

    const tau = targetLevel >= this.level ? 0.08 : 0.45;
    const alpha = 1 - Math.exp(-Math.max(1e-4, dtSec) / tau);
    this.level += (targetLevel - this.level) * alpha;

    // Zero-drift lower bound ratio passed into muscleSolver & fingerTendons
    this.floorRatio = 0.015 + this.level * 0.28;
    // Joint stiffness / damping modulation (1.0x -> 1.85x)
    this.effectiveKpScale = 1.0 + this.level * 0.85;
    this.effectiveKdScale = 1.0 + this.level * 0.65;
  }

  public reset(): void {
    this.level = 0.08;
    this.floorRatio = 0.015;
    this.effectiveKpScale = 1.0;
    this.effectiveKdScale = 1.0;
  }
}

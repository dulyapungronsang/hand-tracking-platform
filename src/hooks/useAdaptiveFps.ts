import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { StreamRateHz } from '../types/stream';

const HIGH_LATENCY_THRESHOLD_MS = 45;
const HIGH_LATENCY_HOLD_MS = 2000; // Step down if > 45ms for 2s
const LOW_LATENCY_THRESHOLD_MS = 25;
const LOW_LATENCY_HOLD_MS = 5000; // Step back up if < 25ms for 5s

const FULL_RATE_LADDER: readonly StreamRateHz[] = [30, 20, 12];

interface WakeLockSentinelLike {
  released: boolean;
  release: () => Promise<void>;
  addEventListener?: (type: string, listener: () => void) => void;
}

interface NavigatorWithWakeLock {
  wakeLock?: {
    request: (type: 'screen') => Promise<WakeLockSentinelLike>;
  };
}

export interface UseAdaptiveFpsResult {
  /** Current effective target FPS/transmit rate (30, 20, 15, or 12 Hz) */
  effectiveHz: StreamRateHz;
  /** Live ref read directly inside rAF loop with zero React re-renders */
  effectiveHzRef: React.MutableRefObject<StreamRateHz>;
  /** True when adaptive throttling stepped down below the user's preferred rate */
  isAutoThrottled: boolean;
  /** True when Screen Wake Lock is actively held */
  wakeLockActive: boolean;
  /** Gates rAF inference cadence to effectiveHz so overloaded mobile GPUs cool down */
  shouldRunInference: (nowMs: number) => boolean;
  /** Records per-frame inference duration in ms inside rAF loop */
  recordInferenceLatency: (latencyMs: number, nowMs: number) => void;
}

/**
 * Adaptive mobile inference/transmit rate controller + Screen Wake Lock manager.
 * Steps down target rate (30 -> 20 -> 12 Hz) if rolling inference > 45ms for 2s,
 * and steps back up once rolling inference < 25ms for 5s.
 */
export function useAdaptiveFps(
  preferredRateHz: StreamRateHz,
  isStreamingActive: boolean
): UseAdaptiveFpsResult {
  const ladder = useMemo<StreamRateHz[]>(() => {
    const filtered = FULL_RATE_LADDER.filter((hz) => hz <= preferredRateHz);
    if (filtered.length === 0 || filtered[0] !== preferredRateHz) {
      return [preferredRateHz, ...filtered];
    }
    return filtered;
  }, [preferredRateHz]);

  const ladderRef = useRef<StreamRateHz[]>(ladder);
  ladderRef.current = ladder;

  const [effectiveHz, setEffectiveHz] = useState<StreamRateHz>(preferredRateHz);
  const effectiveHzRef = useRef<StreamRateHz>(preferredRateHz);
  const tierIdxRef = useRef(0);

  const avgLatencyRef = useRef(0);
  const highSinceMsRef = useRef<number | null>(null);
  const lowSinceMsRef = useRef<number | null>(null);
  const lastInferenceAtMsRef = useRef(-Infinity);

  // Reset ladder ceiling whenever user changes preferred rate or restarts stream
  useEffect(() => {
    tierIdxRef.current = 0;
    effectiveHzRef.current = ladder[0];
    setEffectiveHz(ladder[0]);
    avgLatencyRef.current = 0;
    highSinceMsRef.current = null;
    lowSinceMsRef.current = null;
    lastInferenceAtMsRef.current = -Infinity;
  }, [ladder, isStreamingActive]);

  const shouldRunInference = useCallback((nowMs: number): boolean => {
    const targetHz = effectiveHzRef.current;
    // Allow 1.5ms rAF jitter tolerance so 30 Hz doesn't alias on 60 Hz screens
    const minIntervalMs = 1000 / targetHz - 1.5;
    if (nowMs - lastInferenceAtMsRef.current < minIntervalMs) {
      return false;
    }
    lastInferenceAtMsRef.current = nowMs;
    return true;
  }, []);

  const recordInferenceLatency = useCallback(
    (latencyMs: number, nowMs: number): void => {
      avgLatencyRef.current =
        avgLatencyRef.current === 0
          ? latencyMs
          : avgLatencyRef.current * 0.82 + latencyMs * 0.18;

      const avg = avgLatencyRef.current;
      const tiers = ladderRef.current;
      const currentIdx = tierIdxRef.current;

      // 1. Overload step-down check (> 45ms continuously for 2 seconds)
      if (avg > HIGH_LATENCY_THRESHOLD_MS && currentIdx < tiers.length - 1) {
        lowSinceMsRef.current = null;
        if (highSinceMsRef.current === null) {
          highSinceMsRef.current = nowMs;
        } else if (nowMs - highSinceMsRef.current >= HIGH_LATENCY_HOLD_MS) {
          const nextIdx = currentIdx + 1;
          tierIdxRef.current = nextIdx;
          const nextHz = tiers[nextIdx];
          effectiveHzRef.current = nextHz;
          setEffectiveHz(nextHz);
          highSinceMsRef.current = nowMs;
        }
        return;
      }
      highSinceMsRef.current = null;

      // 2. Recovery step-up check (< 25ms continuously for 5 seconds)
      if (currentIdx > 0 && avg < LOW_LATENCY_THRESHOLD_MS) {
        if (lowSinceMsRef.current === null) {
          lowSinceMsRef.current = nowMs;
        } else if (nowMs - lowSinceMsRef.current >= LOW_LATENCY_HOLD_MS) {
          const prevIdx = currentIdx - 1;
          tierIdxRef.current = prevIdx;
          const nextHz = tiers[prevIdx];
          effectiveHzRef.current = nextHz;
          setEffectiveHz(nextHz);
          lowSinceMsRef.current = nowMs;
        }
      } else {
        lowSinceMsRef.current = null;
      }
    },
    []
  );

  // Screen Wake Lock lifecycle while camera is actively streaming
  const [wakeLockActive, setWakeLockActive] = useState(false);

  useEffect(() => {
    if (!isStreamingActive) {
      setWakeLockActive(false);
      return;
    }

    let cancelled = false;
    let sentinel: WakeLockSentinelLike | null = null;

    const acquireWakeLock = async () => {
      const nav = navigator as unknown as NavigatorWithWakeLock;
      if (!nav.wakeLock?.request || cancelled) return;
      if (document.visibilityState !== 'visible') return;

      try {
        sentinel = await nav.wakeLock.request('screen');
        if (cancelled) {
          await sentinel.release();
          sentinel = null;
          return;
        }
        setWakeLockActive(true);
        sentinel.addEventListener?.('release', () => {
          if (!cancelled) {
            setWakeLockActive(false);
          }
        });
      } catch {
        // Ignore unsupported browser, battery-saver rejection, or permission error
        if (!cancelled) {
          setWakeLockActive(false);
        }
      }
    };

    const handleVisibilityChange = () => {
      if (document.visibilityState === 'visible' && !cancelled) {
        void acquireWakeLock();
      }
    };

    void acquireWakeLock();
    document.addEventListener('visibilitychange', handleVisibilityChange);

    return () => {
      cancelled = true;
      document.removeEventListener('visibilitychange', handleVisibilityChange);
      if (sentinel && !sentinel.released) {
        void sentinel.release().catch(() => {});
      }
      setWakeLockActive(false);
    };
  }, [isStreamingActive]);

  return {
    effectiveHz,
    effectiveHzRef,
    isAutoThrottled: effectiveHz < preferredRateHz,
    wakeLockActive,
    shouldRunInference,
    recordInferenceLatency,
  };
}

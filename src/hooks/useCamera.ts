import { useCallback, useEffect, useRef, useState } from 'react';
import {
  RESOLUTION_PRESETS,
  type CameraDevice,
  type ResolutionPresetId,
} from '../types/tracking';

export interface UseCameraResult {
  videoRef: React.RefObject<HTMLVideoElement>;
  devices: CameraDevice[];
  selectedDeviceId: string;
  activeCameraId: string;
  resolution: ResolutionPresetId;
  activeDimensions: { width: number; height: number } | null;
  isRunning: boolean;
  isStarting: boolean;
  isMirrored: boolean;
  error: string | null;
  startCamera: (overrideDeviceId?: string, overrideRes?: ResolutionPresetId) => Promise<void>;
  stopCamera: () => void;
  toggleCamera: () => void;
  selectDevice: (deviceId: string) => void;
  selectResolution: (preset: ResolutionPresetId) => void;
  toggleMirror: () => void;
  refreshDevices: () => Promise<void>;
}

function formatMediaError(err: unknown): string {
  if (!(err instanceof DOMException) && !(err instanceof Error)) {
    return 'Unable to access camera stream.';
  }

  switch (err.name) {
    case 'NotAllowedError':
    case 'PermissionDeniedError':
    case 'SecurityError':
      return 'Camera permission denied. Grant camera access in your browser site settings and retry.';
    case 'NotFoundError':
    case 'DevicesNotFoundError':
      return 'No camera detected. Connect a video input device and retry.';
    case 'NotReadableError':
    case 'TrackStartError':
      return 'Camera hardware is busy or in use by another application.';
    case 'OverconstrainedError':
      return 'Selected camera does not support the requested resolution.';
    default:
      return err.message || 'Unexpected camera initialization failure.';
  }
}

export function useCamera(): UseCameraResult {
  const videoRef = useRef<HTMLVideoElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const requestSeqRef = useRef(0);
  const mountedRef = useRef(true);

  const [devices, setDevices] = useState<CameraDevice[]>([]);
  const [selectedDeviceId, setSelectedDeviceId] = useState<string>('');
  const [activeCameraId, setActiveCameraId] = useState<string>('default');
  const [resolution, setResolution] = useState<ResolutionPresetId>('640x480');
  const [activeDimensions, setActiveDimensions] = useState<{
    width: number;
    height: number;
  } | null>(null);
  const [isRunning, setIsRunning] = useState(false);
  const [isStarting, setIsStarting] = useState(false);
  const [isMirrored, setIsMirrored] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const releaseStream = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.pause();
      videoRef.current.srcObject = null;
    }
  }, []);

  const refreshDevices = useCallback(async () => {
    if (!navigator.mediaDevices?.enumerateDevices) return;

    try {
      const allDevices = await navigator.mediaDevices.enumerateDevices();
      if (!mountedRef.current) return;

      const videoInputs: CameraDevice[] = allDevices
        .filter((d) => d.kind === 'videoinput')
        .map((d, idx) => ({
          deviceId: d.deviceId,
          label: d.label.trim() || `Camera ${idx + 1}`,
        }));

      setDevices(videoInputs);
      setSelectedDeviceId((prev) => {
        if (prev && videoInputs.some((d) => d.deviceId === prev)) {
          return prev;
        }
        return videoInputs[0]?.deviceId ?? '';
      });
    } catch {
      // Ignore enumeration errors prior to permission grant
    }
  }, []);

  const stopCamera = useCallback(() => {
    requestSeqRef.current += 1;
    releaseStream();
    setIsStarting(false);
    setIsRunning(false);
    setActiveDimensions(null);
  }, [releaseStream]);

  const startCamera = useCallback(
    async (
      overrideDeviceId?: string,
      overrideResolution?: ResolutionPresetId
    ) => {
      if (!navigator.mediaDevices?.getUserMedia) {
        setError(
          'MediaDevices API unavailable. Ensure the app is served over HTTPS or localhost.'
        );
        return;
      }

      const seq = ++requestSeqRef.current;
      const targetDeviceId = overrideDeviceId ?? selectedDeviceId;
      const targetPreset =
        RESOLUTION_PRESETS[overrideResolution ?? resolution];

      setError(null);
      setIsStarting(true);
      releaseStream();

      try {
        const videoConstraints: MediaTrackConstraints = {
          width: { ideal: targetPreset.width },
          height: { ideal: targetPreset.height },
          frameRate: { ideal: 60, min: 15 },
        };

        if (targetDeviceId) {
          videoConstraints.deviceId = { exact: targetDeviceId };
        } else {
          videoConstraints.facingMode = 'user';
        }

        let stream: MediaStream;
        try {
          stream = await navigator.mediaDevices.getUserMedia({
            video: videoConstraints,
            audio: false,
          });
        } catch (primaryErr) {
          // If stored deviceId became stale or exact constraint failed, fallback gracefully
          if (
            targetDeviceId &&
            primaryErr instanceof DOMException &&
            (primaryErr.name === 'OverconstrainedError' ||
              primaryErr.name === 'NotFoundError')
          ) {
            stream = await navigator.mediaDevices.getUserMedia({
              video: {
                width: { ideal: targetPreset.width },
                height: { ideal: targetPreset.height },
              },
              audio: false,
            });
          } else {
            throw primaryErr;
          }
        }

        if (!mountedRef.current || seq !== requestSeqRef.current) {
          stream.getTracks().forEach((track) => track.stop());
          return;
        }

        streamRef.current = stream;
        const [videoTrack] = stream.getVideoTracks();
        const settings = videoTrack?.getSettings();
        const resolvedId = settings?.deviceId || targetDeviceId || 'default';

        setActiveCameraId(resolvedId);
        if (settings?.deviceId) {
          setSelectedDeviceId(settings.deviceId);
        }

        const videoEl = videoRef.current;
        if (videoEl) {
          videoEl.srcObject = stream;
          await new Promise<void>((resolve) => {
            if (videoEl.readyState >= HTMLMediaElement.HAVE_METADATA) {
              resolve();
              return;
            }
            const onLoaded = () => {
              videoEl.removeEventListener('loadedmetadata', onLoaded);
              resolve();
            };
            videoEl.addEventListener('loadedmetadata', onLoaded);
          });

          if (!mountedRef.current || seq !== requestSeqRef.current) {
            releaseStream();
            return;
          }

          await videoEl.play();
          setActiveDimensions({
            width: videoEl.videoWidth || settings?.width || targetPreset.width,
            height:
              videoEl.videoHeight || settings?.height || targetPreset.height,
          });
        }

        await refreshDevices();
        if (!mountedRef.current || seq !== requestSeqRef.current) return;

        setIsStarting(false);
        setIsRunning(true);
      } catch (err) {
        if (!mountedRef.current || seq !== requestSeqRef.current) return;
        releaseStream();
        setIsStarting(false);
        setIsRunning(false);
        setActiveDimensions(null);
        setError(formatMediaError(err));
        await refreshDevices();
      }
    },
    [releaseStream, refreshDevices, resolution, selectedDeviceId]
  );

  const toggleCamera = useCallback(() => {
    if (isRunning || isStarting) {
      stopCamera();
    } else {
      void startCamera();
    }
  }, [isRunning, isStarting, startCamera, stopCamera]);

  const selectDevice = useCallback(
    (deviceId: string) => {
      setSelectedDeviceId(deviceId);
      if (isRunning) {
        void startCamera(deviceId, resolution);
      }
    },
    [isRunning, resolution, startCamera]
  );

  const selectResolution = useCallback(
    (preset: ResolutionPresetId) => {
      setResolution(preset);
      if (isRunning) {
        void startCamera(selectedDeviceId, preset);
      }
    },
    [isRunning, selectedDeviceId, startCamera]
  );

  const toggleMirror = useCallback(() => {
    setIsMirrored((prev) => !prev);
  }, []);

  useEffect(() => {
    mountedRef.current = true;
    void refreshDevices();

    const mediaDevices = navigator.mediaDevices;
    const handleDeviceChange = () => {
      void refreshDevices();
    };

    mediaDevices?.addEventListener?.('devicechange', handleDeviceChange);

    return () => {
      mountedRef.current = false;
      requestSeqRef.current += 1;
      mediaDevices?.removeEventListener?.('devicechange', handleDeviceChange);
      releaseStream();
    };
  }, [refreshDevices, releaseStream]);

  return {
    videoRef,
    devices,
    selectedDeviceId,
    activeCameraId,
    resolution,
    activeDimensions,
    isRunning,
    isStarting,
    isMirrored,
    error,
    startCamera,
    stopCamera,
    toggleCamera,
    selectDevice,
    selectResolution,
    toggleMirror,
    refreshDevices,
  };
}

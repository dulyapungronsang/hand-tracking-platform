import { useEffect, useRef } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { GrabController, type GrabState } from '../scene/grabController';
import {
  HandWorkspaceMapper,
  type MappedHand3D,
} from '../scene/handMapping';
import { HandModelManager } from '../scene/handModel';
import { PhysicsWorld } from '../scene/physicsWorld';
import { PoseModelManager } from '../scene/poseModel';
import type {
  CameraStreamEntry,
  RelayedHandFramePacket,
} from '../types/stream';
import type { HandFrameStream } from '../types/tracking';
import type { CameraCalibration } from '../vision/calibration';
import {
  MultiCameraFusionEngine,
  type FusedHandFrame,
} from '../vision/multiCameraFusion';

export interface Scene3DProps {
  frameStream: HandFrameStream;
  streamEntriesRef?: React.MutableRefObject<Map<string, CameraStreamEntry>>;
  calibrationsRef?: React.MutableRefObject<Map<string, CameraCalibration>>;
  referenceCameraId?: string | null;
  sourceMode?: 'FUSED' | 'AUTO' | 'MANUAL';
  debugCalibrationOverlay?: boolean;
  showBodyPose?: boolean;
  fusedFrameRef?: React.MutableRefObject<FusedHandFrame | null>;
  isMirrored: boolean;
  videoAspect: number;
  smoothingEnabled: boolean;
  resetSignal: number;
  onGrabStateChange?: (state: GrabState) => void;
}

export default function Scene3D({
  frameStream,
  streamEntriesRef,
  calibrationsRef,
  referenceCameraId = null,
  sourceMode = 'AUTO',
  debugCalibrationOverlay = false,
  showBodyPose = true,
  fusedFrameRef,
  isMirrored,
  videoAspect,
  smoothingEnabled,
  resetSignal,
  onGrabStateChange,
}: Scene3DProps) {
  const containerRef = useRef<HTMLDivElement>(null);

  // Live refs so the rAF loop reads latest settings without React re-mounts
  const isMirroredRef = useRef(isMirrored);
  const videoAspectRef = useRef(videoAspect);
  const smoothingRef = useRef(smoothingEnabled);
  const sourceModeRef = useRef(sourceMode);
  const referenceCamRef = useRef(referenceCameraId);
  const debugOverlayRef = useRef(debugCalibrationOverlay);
  const showBodyPoseRef = useRef(showBodyPose);
  const onGrabStateChangeRef = useRef(onGrabStateChange);
  const resetHandlerRef = useRef<(() => void) | null>(null);

  isMirroredRef.current = isMirrored;
  videoAspectRef.current = videoAspect;
  smoothingRef.current = smoothingEnabled;
  sourceModeRef.current = sourceMode;
  referenceCamRef.current = referenceCameraId;
  debugOverlayRef.current = debugCalibrationOverlay;
  showBodyPoseRef.current = showBodyPose;
  onGrabStateChangeRef.current = onGrabStateChange;

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    // 1. Scene, Camera, Renderer
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x09090b);
    scene.fog = new THREE.FogExp2(0x09090b, 0.14);

    const width = Math.max(1, container.clientWidth);
    const height = Math.max(1, container.clientHeight);

    const camera = new THREE.PerspectiveCamera(46, width / height, 0.05, 25);
    camera.position.set(0, 1.08, 1.82);

    const renderer = new THREE.WebGLRenderer({
      antialias: true,
      powerPreference: 'high-performance',
    });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(width, height);
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.08;
    container.appendChild(renderer.domElement);

    // 2. OrbitControls
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.target.set(0, 0.36, 0);
    controls.minDistance = 0.7;
    controls.maxDistance = 4.5;
    controls.maxPolarAngle = Math.PI * 0.49;
    controls.update();

    // 3. Studio Lighting
    const hemiLight = new THREE.HemisphereLight(0xe4e4e7, 0x18181b, 0.75);
    scene.add(hemiLight);

    const keyLight = new THREE.DirectionalLight(0xffffff, 1.65);
    keyLight.position.set(1.3, 2.6, 1.5);
    keyLight.castShadow = true;
    keyLight.shadow.mapSize.set(2048, 2048);
    keyLight.shadow.camera.near = 0.4;
    keyLight.shadow.camera.far = 6.5;
    keyLight.shadow.camera.left = -1.6;
    keyLight.shadow.camera.right = 1.6;
    keyLight.shadow.camera.top = 1.6;
    keyLight.shadow.camera.bottom = -1.6;
    keyLight.shadow.bias = -0.0005;
    scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight(0x38bdf8, 0.55);
    rimLight.position.set(-1.6, 1.4, -1.5);
    scene.add(rimLight);

    // 4. Domain subsystems
    const physicsWorld = new PhysicsWorld(scene);
    const handModels = new HandModelManager(scene);
    const poseModel = new PoseModelManager(scene);
    const handMapper = new HandWorkspaceMapper();
    const fusionEngine = new MultiCameraFusionEngine();
    const grabController = new GrabController();

    let latestMappedHands: MappedHand3D[] = [];
    let lastProcessedPacketTs = -1;
    let lastGrabState: GrabState = 'IDLE';
    let lastMode = sourceModeRef.current;

    resetHandlerRef.current = () => {
      grabController.forceCancelGrab(physicsWorld);
      physicsWorld.resetCube();
      if (lastGrabState !== 'IDLE') {
        lastGrabState = 'IDLE';
        onGrabStateChangeRef.current?.('IDLE');
      }
    };

    // Resize handling
    const resizeObserver = new ResizeObserver(() => {
      const w = container.clientWidth;
      const h = container.clientHeight;
      if (w <= 0 || h <= 0) return;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    });
    resizeObserver.observe(container);

    // 5. Strict ref-driven rAF simulation & render loop
    let rafId = 0;
    let prevFrameMs = performance.now();

    const animate = () => {
      const nowMs = performance.now();
      const dtSec = Math.min((nowMs - prevFrameMs) * 0.001, 0.05);
      prevFrameMs = nowMs;

      const mode = sourceModeRef.current;
      if (mode !== lastMode) {
        lastMode = mode;
        fusionEngine.reset();
        grabController.clearMotionHistory();
        lastProcessedPacketTs = -1;
      }

      if (
        mode === 'FUSED' &&
        streamEntriesRef?.current &&
        calibrationsRef?.current
      ) {
        // Phase 5: Drive handModel & grabController directly from World-Space FusedHandFrame
        const { fusedFrame, worldHands, debugPoses, debugGhosts } =
          fusionEngine.fuseFrame(
            streamEntriesRef.current,
            calibrationsRef.current,
            referenceCamRef.current,
            nowMs,
            dtSec,
            videoAspectRef.current,
            smoothingRef.current,
            debugOverlayRef.current
          );

        if (fusedFrameRef) {
          fusedFrameRef.current = fusedFrame;
        }

        latestMappedHands = worldHands;
        if (worldHands.length > 0) {
          grabController.ingestMappedHands(worldHands, nowMs);
          handModels.ingestPacketHands(worldHands, nowMs);
        }

        if (showBodyPoseRef.current && fusedFrame.pose3D) {
          poseModel.ingestPose(fusedFrame.pose3D, nowMs);
        }

        handModels.updateDebugCalibration(
          debugOverlayRef.current,
          debugPoses,
          debugGhosts
        );
      } else {
        // Phase 4 Fallback: Single-camera AUTO / MANUAL mode
        const packet = frameStream.latestRef.current as RelayedHandFramePacket | null;
        if (packet && packet.timestamp !== lastProcessedPacketTs) {
          lastProcessedPacketTs = packet.timestamp;
          const packetMirrored =
            typeof packet.isMirrored === 'boolean'
              ? packet.isMirrored
              : isMirroredRef.current;
          latestMappedHands = handMapper.mapPacket(
            packet,
            packetMirrored,
            videoAspectRef.current,
            smoothingRef.current
          );
          grabController.ingestMappedHands(latestMappedHands, packet.timestamp);
          handModels.ingestPacketHands(latestMappedHands, packet.timestamp);

          if (showBodyPoseRef.current && packet.pose) {
            const singlePose3D = fusionEngine.mapSingleCameraPose(
              packet,
              latestMappedHands,
              packetMirrored,
              videoAspectRef.current,
              nowMs,
              smoothingRef.current
            );
            poseModel.ingestPose(singlePose3D, nowMs);
          }
        } else if (!packet) {
          latestMappedHands = [];
        }

        if (
          debugOverlayRef.current &&
          streamEntriesRef?.current &&
          calibrationsRef?.current
        ) {
          const { debugPoses, debugGhosts } = fusionEngine.fuseFrame(
            streamEntriesRef.current,
            calibrationsRef.current,
            referenceCamRef.current,
            nowMs,
            dtSec,
            videoAspectRef.current,
            smoothingRef.current,
            true
          );
          handModels.updateDebugCalibration(true, debugPoses, debugGhosts);
        } else {
          handModels.updateDebugCalibration(false, [], []);
        }
      }

      // Note: Packet timestamps come from performance.now() in HandTracker,
      // so `nowMs` shares the same monotonic clock for 150ms timeout checks.
      const { grabState, handModes } = grabController.update(
        latestMappedHands,
        nowMs,
        dtSec,
        physicsWorld
      );

      handModels.updateFrameState(nowMs, handModes);
      poseModel.updateVisibility(nowMs, showBodyPoseRef.current);
      physicsWorld.step(dtSec);
      controls.update();
      renderer.render(scene, camera);

      // Notify HUD strictly on discrete state transitions
      if (grabState !== lastGrabState) {
        lastGrabState = grabState;
        onGrabStateChangeRef.current?.(grabState);
      }

      rafId = requestAnimationFrame(animate);
    };

    rafId = requestAnimationFrame(animate);

    return () => {
      cancelAnimationFrame(rafId);
      resetHandlerRef.current = null;
      resizeObserver.disconnect();
      controls.dispose();
      handModels.dispose();
      poseModel.dispose();
      physicsWorld.dispose();
      renderer.dispose();
      renderer.domElement.remove();
    };
  }, [frameStream]);

  // Imperative cube reset triggered by button click counter
  const initialMountRef = useRef(true);
  useEffect(() => {
    if (initialMountRef.current) {
      initialMountRef.current = false;
      return;
    }
    resetHandlerRef.current?.();
  }, [resetSignal]);

  return (
    <div
      ref={containerRef}
      className="relative h-full w-full select-none overflow-hidden"
    />
  );
}

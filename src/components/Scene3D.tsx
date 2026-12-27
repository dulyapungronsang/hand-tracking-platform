import { useCallback, useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import type { SharedRoomBridge } from '../hooks/useSharedRoom';
import { AirDrawingEngine } from '../scene/airDrawing';
import { GestureRecognizer } from '../scene/gestureRecognizer';
import { GrabController, type GrabState } from '../scene/grabController';
import {
  HandWorkspaceMapper,
  type MappedHand3D,
} from '../scene/handMapping';
import { HandModelManager } from '../scene/handModel';
import { PhysicsWorld } from '../scene/physicsWorld';
import { PoseModelManager } from '../scene/poseModel';
import { RemoteHandsManager } from '../scene/remoteHands';
import { SandboxObjectManager } from '../scene/sandboxObjects';
import {
  AIR_BRUSH_COLORS,
  DEFAULT_BRUSH_RADIUS,
  type InteractionMode,
  type SandboxHudTelemetry,
  type SandboxObjectKind,
  type SandboxSceneSnapshot,
} from '../types/sandbox';
import type {
  CameraStreamEntry,
  RelayedHandFramePacket,
} from '../types/stream';
import type { HandFrameStream } from '../types/tracking';
import type { CameraCalibration } from '../vision/calibration';
import {
  applyHandIK,
  resetDefaultHandIKStates,
} from '../vision/handIK';
import {
  MultiCameraFusionEngine,
  type FusedHandFrame,
} from '../vision/multiCameraFusion';
import SandboxToolbar from './SandboxToolbar';

const SANDBOX_HUD_INTERVAL_MS = 180; // ~5.5 Hz HUD throttle
const SPAWN_CYCLE_KINDS: readonly SandboxObjectKind[] = [
  'CUBE',
  'SPHERE',
  'BLOCK',
];

export interface Scene3DProps {
  frameStream: HandFrameStream;
  streamEntriesRef?: React.MutableRefObject<Map<string, CameraStreamEntry>>;
  calibrationsRef?: React.MutableRefObject<Map<string, CameraCalibration>>;
  referenceCameraId?: string | null;
  sourceMode?: 'FUSED' | 'AUTO' | 'MANUAL';
  debugCalibrationOverlay?: boolean;
  showBodyPose?: boolean;
  triangulationEnabled?: boolean;
  ikEnabled?: boolean;
  fusedFrameRef?: React.MutableRefObject<FusedHandFrame | null>;
  sandboxSnapshotGetterRef?: React.MutableRefObject<
    (() => SandboxSceneSnapshot) | null
  >;
  sharedBridge?: SharedRoomBridge;
  isMirrored: boolean;
  videoAspect: number;
  smoothingEnabled: boolean;
  resetSignal: number;
  onGrabStateChange?: (state: GrabState) => void;
}

interface ImperativeSandboxActions {
  spawnObject: (kind: SandboxObjectKind) => void;
  toggleZeroG: () => void;
  resetScene: () => void;
  setBrushColor: (color: string) => void;
  setBrushRadius: (radius: number) => void;
  setPinchToDraw: (enabled: boolean) => void;
  undoStroke: () => void;
  clearStrokes: () => void;
  getSnapshot: () => SandboxSceneSnapshot;
}

export default function Scene3D({
  frameStream,
  streamEntriesRef,
  calibrationsRef,
  referenceCameraId = null,
  sourceMode = 'AUTO',
  debugCalibrationOverlay = false,
  showBodyPose = true,
  triangulationEnabled = true,
  ikEnabled = true,
  fusedFrameRef,
  sandboxSnapshotGetterRef,
  sharedBridge,
  isMirrored,
  videoAspect,
  smoothingEnabled,
  resetSignal,
  onGrabStateChange,
}: Scene3DProps) {
  const containerRef = useRef<HTMLDivElement>(null);

  // Phase 9 Sandbox UI controls (synced into live refs for zero-rerender rAF reads)
  const [interactionMode, setInteractionMode] =
    useState<InteractionMode>('HYBRID');
  const [brushColor, setBrushColorState] = useState<string>(
    AIR_BRUSH_COLORS[0]
  );
  const [brushRadius, setBrushRadiusState] = useState<number>(
    DEFAULT_BRUSH_RADIUS
  );
  const [pinchToDraw, setPinchToDrawState] = useState<boolean>(false);
  const [sandboxTelemetry, setSandboxTelemetry] = useState<SandboxHudTelemetry>(
    {
      leftGesture: 'NONE',
      rightGesture: 'NONE',
      holdCommandLabel: null,
      holdProgress: 0,
      activeTwoHandScale: null,
      objectCount: 3,
      strokeCount: 0,
      gravityEnabled: true,
    }
  );

  // Live refs so the rAF loop reads latest settings without React re-mounts
  const interactionModeRef = useRef(interactionMode);
  const isMirroredRef = useRef(isMirrored);
  const videoAspectRef = useRef(videoAspect);
  const smoothingRef = useRef(smoothingEnabled);
  const sourceModeRef = useRef(sourceMode);
  const referenceCamRef = useRef(referenceCameraId);
  const debugOverlayRef = useRef(debugCalibrationOverlay);
  const showBodyPoseRef = useRef(showBodyPose);
  const triangulationRef = useRef(triangulationEnabled);
  const ikRef = useRef(ikEnabled);
  const onGrabStateChangeRef = useRef(onGrabStateChange);
  const sharedBridgeRef = useRef<SharedRoomBridge | undefined>(sharedBridge);
  const actionsRef = useRef<ImperativeSandboxActions | null>(null);

  interactionModeRef.current = interactionMode;
  isMirroredRef.current = isMirrored;
  videoAspectRef.current = videoAspect;
  smoothingRef.current = smoothingEnabled;
  sourceModeRef.current = sourceMode;
  referenceCamRef.current = referenceCameraId;
  debugOverlayRef.current = debugCalibrationOverlay;
  showBodyPoseRef.current = showBodyPose;
  triangulationRef.current = triangulationEnabled;
  ikRef.current = ikEnabled;
  onGrabStateChangeRef.current = onGrabStateChange;
  sharedBridgeRef.current = sharedBridge;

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

    // 4. Domain subsystems (Multi-Object Sandbox, Gestures, Air Drawing, Hands & Pose)
    const physicsWorld = new PhysicsWorld(scene);
    const sandboxObjects = new SandboxObjectManager(physicsWorld);
    const airDrawing = new AirDrawingEngine(scene);
    const gestureRecognizer = new GestureRecognizer();
    const handModels = new HandModelManager(scene);
    const remoteHands = new RemoteHandsManager(scene);
    const poseModel = new PoseModelManager(scene);
    const handMapper = new HandWorkspaceMapper();
    const fusionEngine = new MultiCameraFusionEngine();
    const grabController = new GrabController();

    const triggerSpawn = (kind: SandboxObjectKind) => {
      const bridge = sharedBridgeRef.current;
      if (bridge && bridge.authorityRef.current !== 'SOLO') {
        bridge.requestSharedAction('SPAWN_OBJECT', { kind });
      } else {
        sandboxObjects.spawnObject(kind);
      }
    };

    const triggerToggleGravity = () => {
      const bridge = sharedBridgeRef.current;
      if (bridge && bridge.authorityRef.current !== 'SOLO') {
        bridge.requestSharedAction('TOGGLE_GRAVITY');
      } else {
        sandboxObjects.setGravityEnabled(!sandboxObjects.isGravityEnabled());
      }
    };

    const triggerResetScene = () => {
      const bridge = sharedBridgeRef.current;
      if (bridge && bridge.authorityRef.current !== 'SOLO') {
        bridge.requestSharedAction('RESET_SCENE');
      } else {
        grabController.forceCancelGrab(sandboxObjects);
        sandboxObjects.setGravityEnabled(true);
        sandboxObjects.resetScene();
        airDrawing.clearStrokes(false);
        gestureRecognizer.reset();
        if (lastGrabState !== 'IDLE') {
          lastGrabState = 'IDLE';
          onGrabStateChangeRef.current?.('IDLE');
        }
      }
    };

    sandboxObjects.setCallbacks({
      onObjectSpawned: () => {
        if (sharedBridgeRef.current?.authorityRef.current !== 'SOLO') {
          sharedBridgeRef.current?.requestSharedAction('SPAWN_OBJECT', {
            kind: 'BLOCK',
          });
        }
      },
      onGravityToggled: () => {
        if (sharedBridgeRef.current?.authorityRef.current !== 'SOLO') {
          sharedBridgeRef.current?.requestSharedAction('TOGGLE_GRAVITY');
        }
      },
    });

    airDrawing.setCallbacks({
      onStrokeStart: (id, color, radius, firstPt) =>
        sharedBridgeRef.current?.notifyLocalStrokeStart(
          id,
          color,
          radius,
          firstPt
        ),
      onStrokePoint: (id, pt) =>
        sharedBridgeRef.current?.queueLocalStrokePoint(id, pt),
      onStrokeEnd: (id) => sharedBridgeRef.current?.notifyLocalStrokeEnd(id),
      onStrokeUndo: (id) => sharedBridgeRef.current?.notifyLocalStrokeUndo(id),
      onStrokesClear: () => sharedBridgeRef.current?.notifyLocalStrokesClear(),
    });

    const unregisterSharedHandlers =
      sharedBridgeRef.current?.registerSceneHandlers({
        getFullSnapshot: () => ({
          timestamp: Date.now(),
          gravityEnabled: sandboxObjects.isGravityEnabled(),
          objects: sandboxObjects.getSnapshots(),
          strokes: airDrawing.getStrokesSnapshot(),
        }),
        onHydrateFullSnapshot: (snap) => {
          const bridge = sharedBridgeRef.current;
          sandboxObjects.setAuthority(bridge?.authorityRef.current ?? 'GUEST');
          sandboxObjects.hydrateFromSnapshot(
            snap.objects,
            snap.gravityEnabled,
            snap.objectLocks,
            (accId) => bridge?.participantsRef.current.get(accId)?.color ?? null,
            bridge?.myAccountIdRef.current ?? null
          );
          airDrawing.hydrateStrokes(snap.strokes);
        },
        onRemoteObjectMove: (ev) => {
          sandboxObjects.applyRemoteOwnedTransform(
            ev.objectId,
            ev.position,
            ev.quaternion,
            ev.scale
          );
        },
        onRemoteGrabRelease: (ev) => {
          sandboxObjects.releaseRemoteOwnedObject(
            ev.objectId,
            ev.position,
            ev.quaternion,
            ev.scale,
            ev.velocity
          );
        },
        onGrabLockChanged: (objectId, ownerAccountId, ownerColor) => {
          const myId = sharedBridgeRef.current?.myAccountIdRef.current;
          if (ownerAccountId && ownerAccountId === myId) {
            return;
          }
          sandboxObjects.setRemoteLockVisual(
            objectId,
            ownerAccountId,
            ownerColor
          );
        },
        onSharedAction: (ev, authority) => {
          if (ev.type === 'SPAWN_OBJECT') {
            if (authority === 'HOST' || authority === 'SOLO') {
              sandboxObjects.spawnObject(ev.payload?.kind ?? 'CUBE');
              sharedBridgeRef.current?.publishHostObjectsState(
                sandboxObjects,
                performance.now(),
                true
              );
            }
          } else if (ev.type === 'TOGGLE_GRAVITY') {
            if (authority === 'HOST' || authority === 'SOLO') {
              sandboxObjects.setGravityEnabled(
                !sandboxObjects.isGravityEnabled()
              );
              sharedBridgeRef.current?.publishHostObjectsState(
                sandboxObjects,
                performance.now(),
                true
              );
            }
          } else if (ev.type === 'RESET_SCENE') {
            grabController.forceCancelGrab(sandboxObjects);
            airDrawing.clearStrokes(false);
            gestureRecognizer.reset();
            if (authority === 'HOST' || authority === 'SOLO') {
              sandboxObjects.setGravityEnabled(true);
              sandboxObjects.resetScene();
              sharedBridgeRef.current?.publishHostObjectsState(
                sandboxObjects,
                performance.now(),
                true
              );
            }
          }
        },
        onRemoteStrokeEvent: (ev) => {
          airDrawing.applyRemoteStrokeEvent(ev);
        },
        onAuthorityChanged: (nextAuth) => {
          sandboxObjects.setAuthority(nextAuth);
        },
      });

    let latestMappedHands: MappedHand3D[] = [];
    let lastProcessedPacketTs = -1;
    let lastGrabState: GrabState = 'IDLE';
    let lastMode = sourceModeRef.current;
    let lastHudCommitMs = 0;
    let peaceSpawnCycle = 0;

    const getSnapshot = (): SandboxSceneSnapshot => ({
      timestamp: Date.now(),
      gravityEnabled: sandboxObjects.isGravityEnabled(),
      objects: sandboxObjects.getSnapshots(),
      strokes: airDrawing.getStrokesSnapshot(),
    });

    actionsRef.current = {
      spawnObject: (kind) => triggerSpawn(kind),
      toggleZeroG: () => triggerToggleGravity(),
      resetScene: () => triggerResetScene(),
      setBrushColor: (c) => airDrawing.setBrushColor(c),
      setBrushRadius: (r) => airDrawing.setBrushRadius(r),
      setPinchToDraw: (en) => airDrawing.setPinchToDraw(en),
      undoStroke: () => {
        airDrawing.undoStroke();
      },
      clearStrokes: () => {
        airDrawing.clearStrokes();
      },
      getSnapshot,
    };

    if (sandboxSnapshotGetterRef) {
      sandboxSnapshotGetterRef.current = getSnapshot;
    }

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
        resetDefaultHandIKStates();
        grabController.clearMotionHistory();
        gestureRecognizer.reset();
        lastProcessedPacketTs = -1;
      }

      if (
        mode === 'FUSED' &&
        streamEntriesRef?.current &&
        calibrationsRef?.current
      ) {
        const { fusedFrame, worldHands, debugPoses, debugGhosts } =
          fusionEngine.fuseFrame(
            streamEntriesRef.current,
            calibrationsRef.current,
            referenceCamRef.current,
            nowMs,
            dtSec,
            videoAspectRef.current,
            smoothingRef.current,
            debugOverlayRef.current,
            triangulationRef.current,
            ikRef.current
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
          if (ikRef.current) {
            for (const mh of latestMappedHands) {
              applyHandIK(mh.joints, mh.handedness, undefined, mh.joints);
              mh.pinchMidpoint
                .addVectors(mh.joints[4], mh.joints[8])
                .multiplyScalar(0.5);
            }
          }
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
            true,
            triangulationRef.current,
            ikRef.current
          );
          handModels.updateDebugCalibration(true, debugPoses, debugGhosts);
        } else {
          handModels.updateDebugCalibration(false, [], []);
        }
      }

      const bridge = sharedBridgeRef.current;
      const liveAuth = bridge?.authorityRef.current ?? 'SOLO';
      if (sandboxObjects.getAuthority() !== liveAuth) {
        sandboxObjects.setAuthority(liveAuth);
      }

      const activeInteractionMode = interactionModeRef.current;
      const grabAllowed = activeInteractionMode !== 'DRAW';

      // A. Multi-object single/two-hand grab, scale, rotate & hand-off (+ Phase 10 atomic locks)
      const { grabState, handModes, anyHandGrabbing, activeTwoHandScale } =
        grabController.update(
          latestMappedHands,
          nowMs,
          dtSec,
          sandboxObjects,
          grabAllowed,
          bridge
        );

      // B. Scale-invariant gesture classification + 600ms debounced commands
      const gestureEval = gestureRecognizer.evaluate(
        latestMappedHands,
        nowMs,
        anyHandGrabbing,
        activeInteractionMode
      );

      if (gestureEval.triggeredCommand === 'SPAWN_OBJECT') {
        const nextKind =
          SPAWN_CYCLE_KINDS[peaceSpawnCycle++ % SPAWN_CYCLE_KINDS.length];
        triggerSpawn(nextKind);
      } else if (gestureEval.triggeredCommand === 'UNDO_STROKE') {
        airDrawing.undoStroke();
      } else if (gestureEval.triggeredCommand === 'TOGGLE_GRAVITY') {
        triggerToggleGravity();
      }

      // C. 3D Air Drawing (volumetric TubeGeometry strokes + glowing fingertip #8 cursor)
      airDrawing.update(
        latestMappedHands,
        {
          Left: gestureEval.leftGesture,
          Right: gestureEval.rightGesture,
        },
        activeInteractionMode,
        anyHandGrabbing,
        nowMs
      );

      // D. Apply Host snapshots (GUEST mode), step physics world (SOLO/HOST), and sync desk controls
      if (bridge && liveAuth === 'GUEST' && bridge.hostObjectsStateRef.current) {
        const latestHostSnap = bridge.hostObjectsStateRef.current;
        sandboxObjects.ingestHostObjectsState(
          latestHostSnap.objects,
          latestHostSnap.gravityEnabled
        );
      } else {
        physicsWorld.step(dtSec);
      }

      sandboxObjects.update(
        latestMappedHands,
        nowMs,
        dtSec,
        anyHandGrabbing || activeInteractionMode === 'DRAW'
      );

      // E. Publish outgoing Shared 3D Room packets (22 Hz hands, 20 Hz Host objects) & render remote hands
      if (bridge && liveAuth !== 'SOLO') {
        bridge.publishLocalHands(latestMappedHands, nowMs);
        if (liveAuth === 'HOST') {
          bridge.publishHostObjectsState(sandboxObjects, nowMs);
        }
        remoteHands.update(
          bridge.remoteHandsRef.current,
          bridge.participantsRef.current,
          bridge.myAccountIdRef.current,
          nowMs,
          dtSec
        );
      } else {
        remoteHands.update(
          new Map(),
          new Map(),
          null,
          nowMs,
          dtSec
        );
      }

      handModels.updateFrameState(nowMs, handModes);
      poseModel.updateVisibility(nowMs, showBodyPoseRef.current);
      controls.update();
      renderer.render(scene, camera);

      // Notify parent HUD strictly on discrete grab transitions
      if (grabState !== lastGrabState) {
        lastGrabState = grabState;
        onGrabStateChangeRef.current?.(grabState);
      }

      // Throttle SandboxToolbar React HUD commits to ~5.5 Hz
      if (nowMs - lastHudCommitMs >= SANDBOX_HUD_INTERVAL_MS) {
        lastHudCommitMs = nowMs;
        setSandboxTelemetry({
          leftGesture: gestureEval.leftGesture,
          rightGesture: gestureEval.rightGesture,
          holdCommandLabel: gestureEval.holdCommandLabel,
          holdProgress: gestureEval.holdProgress,
          activeTwoHandScale,
          objectCount: sandboxObjects.getObjects().length,
          strokeCount: airDrawing.getStrokeCount(),
          gravityEnabled: sandboxObjects.isGravityEnabled(),
        });
      }

      rafId = requestAnimationFrame(animate);
    };

    rafId = requestAnimationFrame(animate);

    return () => {
      cancelAnimationFrame(rafId);
      unregisterSharedHandlers?.();
      actionsRef.current = null;
      if (sandboxSnapshotGetterRef) {
        sandboxSnapshotGetterRef.current = null;
      }
      resizeObserver.disconnect();
      controls.dispose();
      remoteHands.dispose();
      airDrawing.dispose();
      handModels.dispose();
      poseModel.dispose();
      sandboxObjects.dispose();
      physicsWorld.dispose();
      renderer.dispose();
      renderer.domElement.remove();
    };
  }, [frameStream, sandboxSnapshotGetterRef]);

  // Imperative scene reset triggered by external header button click counter
  const initialMountRef = useRef(true);
  useEffect(() => {
    if (initialMountRef.current) {
      initialMountRef.current = false;
      return;
    }
    actionsRef.current?.resetScene();
  }, [resetSignal]);

  const handleBrushColor = useCallback((color: string) => {
    setBrushColorState(color);
    actionsRef.current?.setBrushColor(color);
  }, []);

  const handleBrushRadius = useCallback((radius: number) => {
    setBrushRadiusState(radius);
    actionsRef.current?.setBrushRadius(radius);
  }, []);

  const handleTogglePinchToDraw = useCallback(() => {
    setPinchToDrawState((prev) => {
      const next = !prev;
      actionsRef.current?.setPinchToDraw(next);
      return next;
    });
  }, []);

  return (
    <div className="relative h-full w-full select-none overflow-hidden">
      <div ref={containerRef} className="h-full w-full" />
      <SandboxToolbar
        interactionMode={interactionMode}
        onChangeInteractionMode={setInteractionMode}
        onSpawnObject={(kind) => actionsRef.current?.spawnObject(kind)}
        onToggleZeroG={() => actionsRef.current?.toggleZeroG()}
        onResetScene={() => actionsRef.current?.resetScene()}
        brushColor={brushColor}
        onChangeBrushColor={handleBrushColor}
        brushRadius={brushRadius}
        onChangeBrushRadius={handleBrushRadius}
        pinchToDraw={pinchToDraw}
        onTogglePinchToDraw={handleTogglePinchToDraw}
        onUndoStroke={() => actionsRef.current?.undoStroke()}
        onClearStrokes={() => actionsRef.current?.clearStrokes()}
        telemetry={sandboxTelemetry}
      />
    </div>
  );
}

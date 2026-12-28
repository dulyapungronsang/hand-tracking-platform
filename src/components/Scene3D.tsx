import { useCallback, useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import {
  THREEJS_XBOT_URL,
  type GlbLoadStatus,
  type HumanoidDriveStatus,
  type HumanoidFramingMode,
} from '../robot/glbHumanoidModel';
import type { SharedRoomBridge } from '../hooks/useSharedRoom';
import { AirDrawingEngine } from '../scene/airDrawing';
import { FaceModelManager } from '../scene/faceModel';
import { GestureRecognizer } from '../scene/gestureRecognizer';
import { GrabController, type GrabState } from '../scene/grabController';
import {
  HandWorkspaceMapper,
  type MappedHand3D,
} from '../scene/handMapping';
import { HandModelManager } from '../scene/handModel';
import { PhysicsWorld } from '../scene/physicsWorld';
import { PoseModelManager } from '../scene/poseModel';
import { TrackedObjectsModelManager } from '../scene/trackedObjectsModel';
import { PdTorqueController } from '../robot/pdTorqueController';
import { RobotModelManager } from '../robot/robotModel';
import { MuscleModelManager } from '../robot/muscleModel';
import { TactileVisualsManager } from '../robot/tactileVisuals';
import type {
  MuscleControlSettings,
  MusculoskeletalTelemetry,
} from '../types/muscles';
import type {
  TactileControlSettings,
  TactileGraspTelemetry,
} from '../types/tactile';
import type {
  NeuromotorSettings,
  NeuromotorTelemetry,
} from '../types/neuromotor';
import {
  DEFAULT_HARDWARE_SETTINGS,
  type HardwareBridgeSettings,
  type HardwareBridgeSnapshot,
  type TelemetryHistorySample,
} from '../types/hardware';
import {
  downloadTextFile,
  exportRobotSpecJSON,
  exportRobotURDF,
} from '../robot/urdfExporter';
import BiomechanicsTelemetryPanel, {
  BiomechanicsSparklineGrid,
} from './BiomechanicsTelemetryPanel';
import WorkstationShell from './WorkstationShell';
import {
  PRESET_BY_ID,
  WORKSTATION_PRESETS,
  evaluatePresetDiff,
  type PresetId,
  type WorkstationPresetConfig,
} from '../config/workstationPresets';
import PresetSelector from './PresetSelector';
import SetupWizardModal from './SetupWizardModal';
import { WristMenu3D } from '../scene/wristMenu3D';
import type { CommandPaletteItem } from './CommandPalette';
import {
  evaluateSystemHealth,
  type HealthFixActionId,
  type HealthReport,
} from '../utils/systemHealthDoctor';
import type { ZenBackdropMode } from '../types/workstation';
import type { WorkspaceBackupV1 } from '../utils/workspaceBackup';
import type {
  RobotControlSettings,
  RobotTwinTelemetry,
  RobotViewMode,
} from '../types/robot';
import { AccuracyBenchmarkSuite } from '../vision/benchmarkSuite';
import BenchmarkPanel from './BenchmarkPanel';
import RobotControlPanel from './RobotControlPanel';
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
  Phase13SyncSettings,
  RelayedHandFramePacket,
} from '../types/stream';
import type { TemporalSyncBuffer } from '../vision/temporalSync';
import type {
  BodyBoneProfile,
  BoneCalibrationController,
} from '../vision/boneCalibration';
import type { GroundingMode } from '../vision/footGrounding';

export interface Phase14Settings {
  wholeBodyIKEnabled: boolean;
  wristStitchEnabled: boolean;
  groundingMode: GroundingMode;
  boneProfile: BodyBoneProfile;
}
import type {
  FaceMode,
  HandFrameStream,
} from '../types/tracking';
import { ARKIT_BLENDSHAPE_NAMES } from '../types/tracking';
import type { CameraCalibration } from '../vision/calibration';
import {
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
  undistortEnabled?: boolean;
  temporalSyncRef?: React.MutableRefObject<TemporalSyncBuffer>;
  phase13Settings?: Phase13SyncSettings;
  phase14Settings?: Phase14Settings;
  boneCalibratorRef?: React.MutableRefObject<BoneCalibrationController>;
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
  workstationConfig?: WorkstationShellConfig;
  presetApplySignal?: { seq: number; presetId: PresetId } | null;
}

export interface WorkstationShellConfig {
  groupCode: string;
  isSoloMode: boolean;
  cameraCount: number;
  transportLabel: string;
  latencyMs: number;
  localCamActive: boolean;
  onToggleLocalCam: () => void;
  onLeaveOrSwitchMode: () => void;
  topBanner?: React.ReactNode;
  camerasInspector: React.ReactNode;
  sharedRoomInspector?: React.ReactNode;
  viewportOverlay?: React.ReactNode;
  pipSlot?: React.ReactNode;
  /** Phase 22 Preset & Setup Wizard bridge */
  activePresetId?: PresetId;
  onSelectPreset?: (presetId: PresetId) => void;
  appPresetSlice?: Partial<WorkstationPresetConfig>;
  wizardReady?: boolean;
  wizardOpen?: boolean;
  onOpenWizard?: () => void;
  onCloseWizard?: () => void;
  showFirstRunBanner?: boolean;
  onDismissFirstRunBanner?: () => void;
  streams?: CameraStreamEntry[];
  calibrations?: Map<string, CameraCalibration>;
  onTriggerArUcoScan?: () => void;
  onTriggerCharucoBaScan?: () => void;
  boneProfile?: BodyBoneProfile;
  boneCaptureStatus?: import('../vision/boneCalibration').BoneCaptureStatus | null;
  onStartTPoseCapture?: () => void;
  onResetBoneProfile?: () => void;
  onBackupRestored?: (data: WorkspaceBackupV1) => void;
  onBackupResetAll?: () => void;
  onRetryP2P?: () => void;
  onEnableTemporalSync?: () => void;
  onSwitchKalman3D?: () => void;
  onOpenCalibrationStep?: () => void;
  onEnsureFullBodyTracking?: () => void;
  filterMode?: import('../types/stream').FilterMode;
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
  undistortEnabled = true,
  temporalSyncRef,
  phase13Settings,
  phase14Settings,
  boneCalibratorRef,
  fusedFrameRef,
  sandboxSnapshotGetterRef,
  sharedBridge,
  isMirrored,
  videoAspect,
  smoothingEnabled,
  resetSignal,
  onGrabStateChange,
  workstationConfig,
  presetApplySignal,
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
  const [faceMode, setFaceMode] = useState<FaceMode>('BOTH');
  const [showRealProps, setShowRealProps] = useState<boolean>(true);
  const [propColliders, setPropColliders] = useState<boolean>(false);
  const [wristMenuEnabled, setWristMenuEnabled] = useState<boolean>(true);
  const wristMenuEnabledRef = useRef(wristMenuEnabled);
  wristMenuEnabledRef.current = wristMenuEnabled;
  const zenBackdropRef = useRef<ZenBackdropMode>('STUDIO_MATTE');
  const zenHideGridRef = useRef<boolean>(false);
  const handleZenBackdropChange = useCallback(
    (mode: ZenBackdropMode, hideGrid: boolean) => {
      zenBackdropRef.current = mode;
      zenHideGridRef.current = hideGrid;
    },
    []
  );
  const [healthReport, setHealthReport] = useState<HealthReport>(() =>
    evaluateSystemHealth({
      cameraCount: 0,
      hasRelayRemote: false,
      maxRttMs: 0,
      calibratedCount: 0,
      epipolarErrorPx: 0,
      jitterRmsMm: 0,
      filterMode: 'KALMAN_3D',
      displayFps: 60,
      anyThrottled: false,
      yoloSlowWasm: false,
      viewMode: 'SANDBOX',
      hilConnected: false,
      estopLatched: false,
      maxMuscleTempC: 36.5,
      tPoseCalibrated: false,
    })
  );
  const lastHealthEvalMsRef = useRef(0);
  const showRealPropsRef = useRef(showRealProps);
  showRealPropsRef.current = showRealProps;
  const propCollidersRef = useRef(propColliders);
  propCollidersRef.current = propColliders;
  const benchmarkSuiteRef = useRef<AccuracyBenchmarkSuite>(
    new AccuracyBenchmarkSuite()
  );
  // Phase 16 Upper-Body Humanoid Robot Digital Twin state
  const [robotViewMode, setRobotViewMode] = useState<RobotViewMode>('SANDBOX');
  const robotViewModeRef = useRef<RobotViewMode>(robotViewMode);
  robotViewModeRef.current = robotViewMode;
  const [robotSettings, setRobotSettings] = useState<RobotControlSettings>({
    kpScale: 1.0,
    kdScale: 1.0,
    gravityCompEnabled: true,
    selfCollisionEnabled: true,
    showTargetGhost: false,
  });
  const robotSettingsRef = useRef<RobotControlSettings>(robotSettings);
  robotSettingsRef.current = robotSettings;
  const robotControllerRef = useRef<PdTorqueController | null>(null);
  const robotModelRef = useRef<RobotModelManager | null>(null);
  const [glbStatus, setGlbStatus] = useState<GlbLoadStatus>({
    state: 'IDLE',
    sourceName: 'Fallback Mannequin',
    mappedBones: 0,
    totalBones: 0,
    errorMessage: null,
  });
  const [framingMode, setFramingMode] =
    useState<HumanoidFramingMode>('FULL_BODY');
  const [testWaveEnabled, setTestWaveEnabled] = useState(false);
  const testWaveEnabledRef = useRef(testWaveEnabled);
  testWaveEnabledRef.current = testWaveEnabled;
  const [glbMirrorMode, setGlbMirrorMode] = useState(true);
  const [robotDiag, setRobotDiag] = useState<{
    posePts: number;
    handCount: number;
    drive: HumanoidDriveStatus;
  }>({
    posePts: 0,
    handCount: 0,
    drive: 'STANDBY',
  });
  const robotDiagRef = useRef(robotDiag);
  const onEnsureFullBodyTrackingRef = useRef(
    workstationConfig?.onEnsureFullBodyTracking
  );
  onEnsureFullBodyTrackingRef.current =
    workstationConfig?.onEnsureFullBodyTracking;

  // Auto-ensure full upper-body Holistic/Pose tracking when entering Robot Twin / Side-by-Side
  useEffect(() => {
    if (robotViewMode === 'ROBOT_TWIN' || robotViewMode === 'SIDE_BY_SIDE') {
      onEnsureFullBodyTrackingRef.current?.();
    }
  }, [robotViewMode]);
  const [robotTelemetry, setRobotTelemetry] = useState<RobotTwinTelemetry>({
    activeDof: 44,
    peakTorqueNm: 0,
    peakJointId: '—',
    rmsTrackingErrorDeg: 0,
    totalPowerWatts: 0,
    selfCollisionActive: false,
    anySaturated: false,
    anyLimitHit: false,
  });
  // Phase 17 Musculoskeletal settings & throttled telemetry
  const [muscleSettings, setMuscleSettings] = useState<MuscleControlSettings>({
    driveMode: 'IDEAL_PD',
    strengthScale: 1.0,
    forceVelocityEnabled: true,
    showMuscles: false,
    showPulleys: true,
    xrayChassis: false,
  });
  const muscleSettingsRef = useRef<MuscleControlSettings>(muscleSettings);
  muscleSettingsRef.current = muscleSettings;
  const [muscleTelemetry, setMuscleTelemetry] =
    useState<MusculoskeletalTelemetry>({
      driveMode: 'TENDON_MUSCLE',
      totalTensionN: 0,
      peakMuscleId: '—',
      peakLoadRatio: 0,
      torqueResidualRmsNm: 0,
      topMuscles: [],
    });
  // Phase 18 Tactile Grasp settings & throttled telemetry
  const [tactileSettings, setTactileSettings] = useState<TactileControlSettings>({
    complianceMode: 'ADAPTIVE_COMPLIANCE',
    frictionMuScale: 1.0,
    complianceSoftness: 1.0,
    showFingerTendons: true,
    showContactForces: false,
    syncRealProp: false,
  });
  const tactileSettingsRef = useRef<TactileControlSettings>(tactileSettings);
  tactileSettingsRef.current = tactileSettings;
  const [tactileTelemetry, setTactileTelemetry] =
    useState<TactileGraspTelemetry>({
      totalGripForceN: 0,
      activeSlipCount: 0,
      complianceMode: 'ADAPTIVE_COMPLIANCE',
      fragileCupCrushed: false,
      taxels: [],
      objects: [],
    });
  // Phase 19 Neuromotor settings & throttled telemetry
  const [neuromotorSettings, setNeuromotorSettings] =
    useState<NeuromotorSettings>({
      coContractionMode: 'AUTO',
      manualCoContraction: 0.25,
      fatigueEnabled: true,
      fatigueRate: 5,
      thermalViewEnabled: false,
      reflexEnabled: true,
      gazeMode: 'USER_GAZE',
    });
  const neuromotorSettingsRef = useRef<NeuromotorSettings>(neuromotorSettings);
  neuromotorSettingsRef.current = neuromotorSettings;
  const [neuromotorTelemetry, setNeuromotorTelemetry] =
    useState<NeuromotorTelemetry>({
      coContractionLevel: 0.08,
      effectiveStiffnessScale: 1.0,
      maxTempC: 36.5,
      hottestMuscleId: '—',
      avgFatigue: 0,
      tremorRms: 0,
      leftReflex: {
        side: 'L',
        phase: 'NORMAL',
        trigger: 'NONE',
        timerMs: 0,
        peakImpactN: 0,
      },
      rightReflex: {
        side: 'R',
        phase: 'NORMAL',
        trigger: 'NONE',
        timerMs: 0,
        peakImpactN: 0,
      },
      gazeYawRad: 0,
      gazePitchRad: 0,
      gazeMode: 'USER_GAZE',
      safetyCutActive: false,
    });
  // Phase 20 HIL Bridge settings & throttled snapshot
  const [hardwareSettings, setHardwareSettings] =
    useState<HardwareBridgeSettings>(DEFAULT_HARDWARE_SETTINGS);
  const hardwareSettingsRef = useRef<HardwareBridgeSettings>(hardwareSettings);
  hardwareSettingsRef.current = hardwareSettings;
  const [hardwareSnapshot, setHardwareSnapshot] =
    useState<HardwareBridgeSnapshot>({
      state: 'DISCONNECTED',
      transport: 'VIRTUAL_HIL',
      txHz: 0,
      rxHz: 0,
      rttMs: 0,
      packetsDropped: 0,
      estopLatched: false,
      estopReason: null,
      simVsRealRmsDeg: 0,
      simVsRealTensionRmsN: 0,
      busVoltageV: 24.0,
      electricalPowerW: 0,
      lastFeedback: null,
    });
  const [hardwareHistory, setHardwareHistory] = useState<
    TelemetryHistorySample[]
  >([]);
  const [hardwareConnectError, setHardwareConnectError] = useState<
    string | null
  >(null);
  const [bsPanelOpen, setBsPanelOpen] = useState<boolean>(false);
  const [topBlendshapes, setTopBlendshapes] = useState<
    Array<{ name: string; value: number }>
  >([]);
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
  const faceModeRef = useRef<FaceMode>(faceMode);
  const triangulationRef = useRef(triangulationEnabled);
  const ikRef = useRef(ikEnabled);
  const undistortRef = useRef(undistortEnabled);
  const phase13SettingsRef = useRef(phase13Settings);
  phase13SettingsRef.current = phase13Settings;
  const phase14SettingsRef = useRef(phase14Settings);
  phase14SettingsRef.current = phase14Settings;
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
  faceModeRef.current = faceMode;
  triangulationRef.current = triangulationEnabled;
  ikRef.current = ikEnabled;
  undistortRef.current = undistortEnabled;
  onGrabStateChangeRef.current = onGrabStateChange;
  sharedBridgeRef.current = sharedBridge;

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    // 1. Scene, Camera, Renderer
    const scene = new THREE.Scene();
    const defaultBgColor = new THREE.Color(0x161a22);
    const chromaBgColor = new THREE.Color(0x00b140);
    const blackBgColor = new THREE.Color(0x000000);
    const defaultFog = new THREE.FogExp2(0x161a22, 0.09);
    scene.background = defaultBgColor;
    scene.fog = defaultFog;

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
    renderer.toneMappingExposure = 1.15;
    container.appendChild(renderer.domElement);

    // Studio IBL Environment Map so dark/metallic PBR shaders reflect clean studio light
    const pmremGenerator = new THREE.PMREMGenerator(renderer);
    const roomEnv = new RoomEnvironment();
    const envTarget = pmremGenerator.fromScene(roomEnv, 0.04);
    scene.environment = envTarget.texture;
    roomEnv.dispose();
    pmremGenerator.dispose();

    const handleContextLost = (ev: Event) => {
      ev.preventDefault();
      console.warn('[Scene3D] WebGL context lost — awaiting restore.');
    };
    const handleContextRestored = () => {
      console.info('[Scene3D] WebGL context restored.');
      const w = Math.max(1, container.clientWidth);
      const h = Math.max(1, container.clientHeight);
      renderer.setSize(w, h);
    };
    const handlePreventBrowserAction = (ev: Event) => {
      ev.preventDefault();
    };
    const handleMiddleMouseDown = (ev: MouseEvent) => {
      if (ev.button === 1) {
        ev.preventDefault();
      }
    };
    renderer.domElement.style.touchAction = 'none';
    renderer.domElement.style.userSelect = 'none';
    renderer.domElement.addEventListener('webglcontextlost', handleContextLost, false);
    renderer.domElement.addEventListener('webglcontextrestored', handleContextRestored, false);
    renderer.domElement.addEventListener('auxclick', handlePreventBrowserAction, false);
    renderer.domElement.addEventListener('contextmenu', handlePreventBrowserAction, false);
    renderer.domElement.addEventListener('dragstart', handlePreventBrowserAction, false);
    renderer.domElement.addEventListener('mousedown', handleMiddleMouseDown, false);

    // 2. OrbitControls
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.target.set(0, 0.36, 0);
    controls.minDistance = 0.7;
    controls.maxDistance = 4.5;
    controls.maxPolarAngle = Math.PI * 0.49;
    controls.update();

    // 3. Studio 3-Point Lighting
    const hemiLight = new THREE.HemisphereLight(0xdbeafe, 0x1e222d, 0.65);
    scene.add(hemiLight);

    const keyLight = new THREE.DirectionalLight(0xfff5e8, 1.8);
    keyLight.position.set(1.5, 2.9, 1.8);
    keyLight.castShadow = true;
    keyLight.shadow.mapSize.set(2048, 2048);
    keyLight.shadow.camera.near = 0.4;
    keyLight.shadow.camera.far = 6.5;
    keyLight.shadow.camera.left = -1.8;
    keyLight.shadow.camera.right = 1.8;
    keyLight.shadow.camera.top = 2.0;
    keyLight.shadow.camera.bottom = -1.6;
    keyLight.shadow.bias = -0.0005;
    scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight(0x93c5fd, 0.9);
    rimLight.position.set(-1.6, 2.2, -1.8);
    scene.add(rimLight);

    // 4. Domain subsystems (Multi-Object Sandbox, Gestures, Air Drawing, Hands & Pose)
    const physicsWorld = new PhysicsWorld(scene);
    const sandboxObjects = new SandboxObjectManager(physicsWorld);
    const airDrawing = new AirDrawingEngine(scene);
    const gestureRecognizer = new GestureRecognizer();
    const handModels = new HandModelManager(scene);
    const remoteHands = new RemoteHandsManager(scene);
    const poseModel = new PoseModelManager(scene);
    const faceModel = new FaceModelManager(scene);
    const trackedPropsModel = new TrackedObjectsModelManager(
      scene,
      physicsWorld.world
    );
    const robotController = new PdTorqueController();
    robotControllerRef.current = robotController;
    const wristMenu = new WristMenu3D(scene);
    const robotModel = new RobotModelManager(scene, setGlbStatus);
    robotModelRef.current = robotModel;
    // Load official Three.js Xbot.glb directly (skips missing /models/humanoid.glb 404 HTML fallback)
    void robotModel.glbHumanoid.loadFromUrl(THREEJS_XBOT_URL, 'Xbot.glb');

    // Drag-and-drop any rigged .glb/.gltf directly onto the 3D viewport
    const handleDragOver = (ev: DragEvent) => {
      ev.preventDefault();
    };
    const handleDrop = (ev: DragEvent) => {
      ev.preventDefault();
      const file = ev.dataTransfer?.files?.[0];
      if (!file) return;
      const lower = file.name.toLowerCase();
      if (lower.endsWith('.glb') || lower.endsWith('.gltf')) {
        void robotModel.glbHumanoid.loadFromFile(file);
        setRobotViewMode('ROBOT_TWIN');
      }
    };
    container.addEventListener('dragover', handleDragOver);
    container.addEventListener('drop', handleDrop);
    const muscleModel = new MuscleModelManager(scene);
    const tactileVisuals = new TactileVisualsManager(
      scene,
      robotController.tactileGrasp
    );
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
    let lastSinglePacketArrivedMs = -Infinity;
    let lastSingleRobotFrame: FusedHandFrame | null = null;
    let latestUpstreamMirrored = isMirroredRef.current;
    let lastGrabState: GrabState = 'IDLE';
    let lastMode = sourceModeRef.current;
    let lastCameraViewMode: RobotViewMode = robotViewModeRef.current;
    let lastHudCommitMs = 0;
    let peaceSpawnCycle = 0;
    let latestBlendshapesRef: number[] | null = null;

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
        const suite = benchmarkSuiteRef.current;
        const replayStreams = suite.buildReplayStreams(nowMs);
        const activeStreams = replayStreams ?? streamEntriesRef.current;
        if (!replayStreams) {
          suite.captureLiveStreamsIfRecording(activeStreams, nowMs);
        }

        const { fusedFrame, worldHands, debugPoses, debugGhosts } =
          fusionEngine.fuseFrame(
            activeStreams,
            calibrationsRef.current,
            referenceCamRef.current,
            nowMs,
            dtSec,
            videoAspectRef.current,
            smoothingRef.current,
            debugOverlayRef.current,
            triangulationRef.current,
            ikRef.current,
            undistortRef.current,
            {
              temporalSync: temporalSyncRef?.current ?? null,
              temporalSyncEnabled:
                phase13SettingsRef.current?.temporalSyncEnabled ?? true,
              epipolarFilterEnabled:
                phase13SettingsRef.current?.epipolarFilterEnabled ?? true,
              filterMode:
                phase13SettingsRef.current?.filterMode ?? 'KALMAN_3D',
              syncDelayMode:
                phase13SettingsRef.current?.syncDelayMode ?? 'AUTO',
              syncDelayManualMs:
                phase13SettingsRef.current?.syncDelayManualMs ?? 30,
              epipolarThresholdPx:
                phase13SettingsRef.current?.epipolarThresholdPx ?? 15,
            },
            phase14SettingsRef.current
              ? {
                  wholeBodyIKEnabled:
                    phase14SettingsRef.current.wholeBodyIKEnabled,
                  wristStitchEnabled:
                    phase14SettingsRef.current.wristStitchEnabled,
                  groundingMode: phase14SettingsRef.current.groundingMode,
                  boneProfile: phase14SettingsRef.current.boneProfile,
                  boneCalibrator: boneCalibratorRef?.current ?? null,
                }
              : undefined
          );

        if (fusedFrameRef) {
          fusedFrameRef.current = fusedFrame;
        }
        benchmarkSuiteRef.current.pushFrame(fusedFrame, dtSec * 1000);
        trackedPropsModel.update(
          fusedFrame.trackedObjects3D,
          showRealPropsRef.current,
          propCollidersRef.current
        );

        latestMappedHands = worldHands;
        if (worldHands.length > 0) {
          grabController.ingestMappedHands(worldHands, nowMs);
          handModels.ingestPacketHands(worldHands, nowMs);
        }

        if (showBodyPoseRef.current && fusedFrame.pose3D) {
          poseModel.ingestPose(
            fusedFrame.pose3D,
            nowMs,
            fusedFrame.solvedBody
          );
        }

        if (fusedFrame.face3D) {
          faceModel.ingestFace(
            fusedFrame.face3D,
            fusedFrame.pose3D,
            nowMs,
            fusedFrame.solvedBody
          );
          latestBlendshapesRef = fusedFrame.face3D.blendshapes;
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
          lastSinglePacketArrivedMs = nowMs;
          const packetMirrored =
            typeof packet.isMirrored === 'boolean'
              ? packet.isMirrored
              : isMirroredRef.current;
          latestUpstreamMirrored = packetMirrored;
          latestMappedHands = handMapper.mapPacket(
            packet,
            packetMirrored,
            videoAspectRef.current,
            smoothingRef.current
          );
          // Benchmark winner for single-camera mode: ONE_EURO (2D image + 3D world fused)
          // achieves 44% lower jitter (7.08mm vs 12.73mm) and 69% better pinch precision
          // (3.29mm vs 10.64mm) than single-camera applyHandIK clamping.
          grabController.ingestMappedHands(latestMappedHands, packet.timestamp);
          handModels.ingestPacketHands(latestMappedHands, packet.timestamp);

          let singlePose3D = undefined;
          if (
            (showBodyPoseRef.current || robotViewModeRef.current !== 'SANDBOX') &&
            packet.pose
          ) {
            singlePose3D = fusionEngine.mapSingleCameraPose(
              packet,
              latestMappedHands,
              packetMirrored,
              videoAspectRef.current,
              nowMs,
              smoothingRef.current
            );
            poseModel.ingestPose(singlePose3D, nowMs);
          }

          let singleFace3D = undefined;
          if (packet.face) {
            singleFace3D = fusionEngine.mapSingleCameraFace(
              packet.face,
              singlePose3D,
              nowMs,
              smoothingRef.current,
              packet.cameraId
            );
            if (singleFace3D) {
              faceModel.ingestFace(singleFace3D, singlePose3D, nowMs);
              latestBlendshapesRef = singleFace3D.blendshapes;
            }
          }

          const singleFrame: FusedHandFrame = {
            timestamp: nowMs,
            activeCameraCount: 1,
            hands: latestMappedHands.map((mh) => ({
              handedness: mh.handedness,
              confidence: mh.score,
              contributingCameras: ['local'],
              pinchDistance: mh.metricPinchDistance,
              landmarks3D: mh.joints.map((p) => ({
                x: p.x,
                y: p.y,
                z: p.z,
              })),
            })),
            ...(singlePose3D ? { pose3D: singlePose3D } : {}),
            ...(singleFace3D ? { face3D: singleFace3D } : {}),
          };
          lastSingleRobotFrame = singleFrame;
          if (fusedFrameRef) {
            fusedFrameRef.current = singleFrame;
          }
        } else if (!packet || nowMs - lastSinglePacketArrivedMs > 450) {
          latestMappedHands = [];
          lastSingleRobotFrame = null;
          if (fusedFrameRef) {
            fusedFrameRef.current = null;
          }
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
            ikRef.current,
            undistortRef.current,
            {
              temporalSync: temporalSyncRef?.current ?? null,
              temporalSyncEnabled:
                phase13SettingsRef.current?.temporalSyncEnabled ?? true,
              epipolarFilterEnabled:
                phase13SettingsRef.current?.epipolarFilterEnabled ?? true,
              filterMode:
                phase13SettingsRef.current?.filterMode ?? 'KALMAN_3D',
              syncDelayMode:
                phase13SettingsRef.current?.syncDelayMode ?? 'AUTO',
              syncDelayManualMs:
                phase13SettingsRef.current?.syncDelayManualMs ?? 30,
              epipolarThresholdPx:
                phase13SettingsRef.current?.epipolarThresholdPx ?? 15,
            },
            phase14SettingsRef.current
              ? {
                  wholeBodyIKEnabled:
                    phase14SettingsRef.current.wholeBodyIKEnabled,
                  wristStitchEnabled:
                    phase14SettingsRef.current.wristStitchEnabled,
                  groundingMode: phase14SettingsRef.current.groundingMode,
                  boneProfile: phase14SettingsRef.current.boneProfile,
                  boneCalibrator: boneCalibratorRef?.current ?? null,
                }
              : undefined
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

      // C. 3D Air Drawing (suppressed while poking the 3D Wrist Menu!)
      airDrawing.update(
        latestMappedHands,
        {
          Left: gestureEval.leftGesture,
          Right: gestureEval.rightGesture,
        },
        activeInteractionMode,
        anyHandGrabbing || wristMenu.isInteracting,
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

      // Phase 16: 240 Hz Upper-Body Robot Digital Twin dynamics + strict scene separation
      const rMode = robotViewModeRef.current;
      if (rMode !== lastCameraViewMode) {
        lastCameraViewMode = rMode;
        if (rMode === 'ROBOT_TWIN') {
          camera.position.set(0, 1.38, 2.38);
          controls.target.set(0, 1.04, 0.08);
          controls.update();
        } else if (rMode === 'SIDE_BY_SIDE') {
          camera.position.set(0, 1.35, 3.15);
          controls.target.set(0, 0.85, 0);
          controls.update();
        } else {
          camera.position.set(0, 1.08, 1.82);
          controls.target.set(0, 0.36, 0);
          controls.update();
        }
      }

      const showRobot = rMode === 'ROBOT_TWIN' || rMode === 'SIDE_BY_SIDE';
      const showSandbox = rMode === 'SANDBOX' || rMode === 'SIDE_BY_SIDE';
      const zbNow = zenBackdropRef.current;
      const allowGrid = !zenHideGridRef.current && zbNow !== 'CHROMA_GREEN';

      // Strict visual isolation: SANDBOX (0), ROBOT_TWIN (0), SIDE_BY_SIDE (-0.90 / +0.90)
      const sandboxOffsetX = rMode === 'SIDE_BY_SIDE' ? -0.9 : 0.0;
      physicsWorld.rootGroup.position.x = sandboxOffsetX;
      airDrawing.rootGroup.visible = showSandbox;
      airDrawing.rootGroup.position.x = sandboxOffsetX;
      physicsWorld.rootGroup.visible = showSandbox && allowGrid;

      handModels.setPlacement(sandboxOffsetX, showSandbox);
      handModels.updateFrameState(nowMs, handModes);
      poseModel.setOffsetX(sandboxOffsetX);
      poseModel.updateVisibility(nowMs, showSandbox && showBodyPoseRef.current);
      faceModel.setOffsetX(sandboxOffsetX);
      faceModel.updateFrameState(nowMs, showSandbox ? faceModeRef.current : 'OFF');

      if (showRobot) {
        robotController.kinematics.applyBoneProfile(
          phase14SettingsRef.current?.boneProfile ?? null
        );
        const liveRobotFrame: FusedHandFrame | null =
          fusedFrameRef?.current ?? lastSingleRobotFrame;
        const poseCount =
          liveRobotFrame?.solvedBody?.landmarks3D?.length ??
          liveRobotFrame?.pose3D?.landmarks3D?.length ??
          0;
        const handCount = liveRobotFrame?.hands?.length ?? 0;
        const baseX = rMode === 'SIDE_BY_SIDE' ? 0.9 : 0.0;
        robotController.step(
          liveRobotFrame,
          nowMs,
          dtSec,
          robotSettingsRef.current,
          muscleSettingsRef.current,
          tactileSettingsRef.current,
          baseX,
          neuromotorSettingsRef.current,
          hardwareSettingsRef.current,
          testWaveEnabledRef.current
        );
        robotModel.setXRayChassis(muscleSettingsRef.current.xrayChassis);
        const driveStatus = robotModel.syncFromController(
          robotController,
          true,
          robotSettingsRef.current.showTargetGhost,
          baseX,
          0.62,
          0.0,
          hardwareSettingsRef.current.hilOverlayEnabled,
          liveRobotFrame,
          dtSec,
          testWaveEnabledRef.current,
          mode === 'FUSED' ? isMirroredRef.current : latestUpstreamMirrored,
          nowMs,
          allowGrid
        );
        robotDiagRef.current = {
          posePts: poseCount,
          handCount,
          drive: driveStatus,
        };
        muscleModel.sync(
          robotController.tendonRouter,
          robotController.muscleSolver,
          muscleSettingsRef.current.showMuscles,
          muscleSettingsRef.current.showPulleys,
          neuromotorSettingsRef.current.thermalViewEnabled,
          robotController.fatigueModel.tempC
        );
        const showProceduralTaxels =
          rMode !== 'ROBOT_TWIN' &&
          (!robotModel.glbHumanoid.loaded ||
            muscleSettingsRef.current.driveMode === 'TENDON_MUSCLE' ||
            tactileSettingsRef.current.showContactForces);
        tactileVisuals.sync(
          robotController.tactileGrasp,
          robotController.fingerTendons,
          true,
          showProceduralTaxels && tactileSettingsRef.current.showFingerTendons,
          rMode !== 'ROBOT_TWIN' && tactileSettingsRef.current.showContactForces,
          baseX,
          robotController.kinematics.linkWorldMatrices,
          showProceduralTaxels
        );
      } else {
        robotModel.syncFromController(robotController, false, false, 0, 0.62, 0);
        muscleModel.sync(
          robotController.tendonRouter,
          robotController.muscleSolver,
          false,
          false
        );
        tactileVisuals.sync(
          robotController.tactileGrasp,
          robotController.fingerTendons,
          false,
          false,
          false,
          0,
          robotController.kinematics.linkWorldMatrices
        );
      }
      // Phase 24: Zero-GC 3D Spatial Wrist Menu
      const wristFrame: FusedHandFrame | null =
        fusedFrameRef?.current ??
        (latestMappedHands.length > 0
          ? {
              timestamp: nowMs,
              activeCameraCount: 1,
              hands: latestMappedHands.map((mh) => ({
                handedness: mh.handedness,
                confidence: mh.score,
                contributingCameras: ['local'],
                pinchDistance: mh.metricPinchDistance,
                landmarks3D: mh.joints.map((p) => ({
                  x: p.x,
                  y: p.y,
                  z: p.z,
                })),
              })),
            }
          : null);
      wristMenu.update(
        dtSec,
        camera,
        wristFrame,
        robotController.kinematics.linkWorldMatrices,
        {
          enabled: wristMenuEnabledRef.current,
          anchorHand: 'Left',
          viewMode: robotViewModeRef.current,
          isAnchorHandGrabbing: grabState !== 'IDLE',
          recordingActive: benchmarkSuiteRef.current.isRecording(),
          zeroGActive: !sandboxObjects.isGravityEnabled(),
          xrayActive: muscleSettingsRef.current.xrayChassis,
          hardwareConnected:
            robotController.hardwareBridge.state !== 'DISCONNECTED',
          hardwareArmed:
            robotController.hardwareBridge.state === 'ARMED' ||
            robotController.hardwareBridge.state === 'SOFT_START',
        },
        (actionId) => {
          if (actionId === 'MODE') {
            setRobotViewMode((m) =>
              m === 'SANDBOX'
                ? 'ROBOT_TWIN'
                : m === 'ROBOT_TWIN'
                  ? 'SIDE_BY_SIDE'
                  : 'SANDBOX'
            );
          } else if (actionId === 'RESET') {
            if (robotViewModeRef.current === 'SANDBOX') {
              actionsRef.current?.resetScene();
            } else {
              robotController.resetTableObjects(
                robotViewModeRef.current === 'SIDE_BY_SIDE' ? 0.58 : 0.0
              );
            }
          } else if (actionId === 'TPOSE') {
            boneCalibratorRef?.current.startCapture(performance.now());
          } else if (actionId === 'RECORD') {
            if (benchmarkSuiteRef.current.isRecording()) {
              benchmarkSuiteRef.current.stopRecording(nowMs);
            } else {
              benchmarkSuiteRef.current.startRecording(
                calibrationsRef?.current ?? new Map(),
                nowMs
              );
            }
          } else if (actionId === 'TOGGLE_ZX') {
            if (robotViewModeRef.current === 'SANDBOX') {
              actionsRef.current?.toggleZeroG();
            } else {
              setMuscleSettings((s) => ({
                ...s,
                xrayChassis: !s.xrayChassis,
              }));
            }
          } else if (actionId === 'SAFE_STOP') {
            const hs = robotController.hardwareBridge.state;
            if (hs === 'ARMED' || hs === 'SOFT_START') {
              robotController.hardwareBridge.triggerEStop('WRIST_MENU_ESTOP');
            } else if (hs === 'CONNECTED_DISARMED') {
              robotController.hardwareBridge.disarm();
            } else {
              actionsRef.current?.undoStroke();
            }
          }
        }
      );

      // Phase 25: OBS Chroma-Key Cleanliness (disable fog & hide floor grid in CHROMA_GREEN)
      const zb = zenBackdropRef.current;
      if (zb === 'CHROMA_GREEN') {
        if (scene.background !== chromaBgColor) scene.background = chromaBgColor;
        if (scene.fog !== null) scene.fog = null;
      } else if (zb === 'PURE_BLACK') {
        if (scene.background !== blackBgColor) scene.background = blackBgColor;
        if (scene.fog !== null) scene.fog = null;
      } else {
        if (scene.background !== defaultBgColor) scene.background = defaultBgColor;
        if (scene.fog !== defaultFog) scene.fog = defaultFog;
      }
      // Keep floor visibility strictly honoring both Zen chroma-key and Robot/Sandbox separation
      physicsWorld.rootGroup.visible =
        showSandbox && !zenHideGridRef.current && zb !== 'CHROMA_GREEN';

      // Phase 25: 1 Hz System Health Doctor evaluation (zero per-frame React churn)
      if (nowMs - lastHealthEvalMsRef.current >= 1000) {
        lastHealthEvalMsRef.current = nowMs;
        const stArr = Array.from(streamEntriesRef?.current?.values() ?? []);
        const maxRtt = stArr.reduce(
          (m, s) => (!s.isLocal && s.latencyMs > m ? s.latencyMs : m),
          0
        );
        const hasRelay = stArr.some((s) => !s.isLocal && s.transport === 'RELAY');
        const hw = robotController.getHardwareSnapshot();
        setHealthReport(
          evaluateSystemHealth({
            cameraCount: stArr.length,
            hasRelayRemote: hasRelay,
            maxRttMs: maxRtt,
            calibratedCount: calibrationsRef?.current?.size ?? 0,
            epipolarErrorPx: 0,
            jitterRmsMm: 0,
            filterMode: 'KALMAN_3D',
            displayFps: dtSec > 0 ? Math.min(60, Math.round(1 / dtSec)) : 60,
            anyThrottled: false,
            yoloSlowWasm: false,
            viewMode: robotViewModeRef.current,
            hilConnected: hw.state !== 'DISCONNECTED',
            estopLatched: hw.estopLatched,
            maxMuscleTempC: robotController.fatigueModel.maxTempC,
            tPoseCalibrated:
              (phase14SettingsRef.current?.boneProfile?.sampleCount ?? 0) > 0,
          })
        );
      }

      controls.update();
      renderer.render(scene, camera);

      // Notify parent HUD strictly on discrete grab transitions
      if (grabState !== lastGrabState) {
        lastGrabState = grabState;
        onGrabStateChangeRef.current?.(grabState);
      }

      // Throttle SandboxToolbar & Blendshapes Live Meter React commits to ~5.5 Hz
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
        if (robotViewModeRef.current !== 'SANDBOX') {
          setRobotTelemetry(robotController.getTelemetry());
          setMuscleTelemetry(robotController.getMuscleTelemetry());
          setTactileTelemetry(robotController.getTactileTelemetry());
          setNeuromotorTelemetry(
            robotController.getNeuromotorTelemetry(
              neuromotorSettingsRef.current.gazeMode
            )
          );
          setHardwareSnapshot(robotController.getHardwareSnapshot());
          setHardwareHistory([...robotController.hardwareBridge.history]);
          setRobotDiag(robotDiagRef.current);
        }

        if (latestBlendshapesRef && latestBlendshapesRef.length >= 52) {
          const ranked = latestBlendshapesRef
            .map((value, idx) => ({
              name: ARKIT_BLENDSHAPE_NAMES[idx],
              value,
            }))
            .sort((a, b) => b.value - a.value)
            .slice(0, 6);
          setTopBlendshapes(ranked);
        }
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
      faceModel.dispose();
      trackedPropsModel.dispose();
      robotModel.dispose();
      robotModelRef.current = null;
      muscleModel.dispose();
      tactileVisuals.dispose();
      wristMenu.dispose();
      container.removeEventListener('dragover', handleDragOver);
      container.removeEventListener('drop', handleDrop);
      envTarget.dispose();
      void robotController.hardwareBridge.disconnect();
      robotControllerRef.current = null;
      renderer.domElement.removeEventListener('webglcontextlost', handleContextLost);
      renderer.domElement.removeEventListener('webglcontextrestored', handleContextRestored);
      renderer.domElement.removeEventListener('auxclick', handlePreventBrowserAction);
      renderer.domElement.removeEventListener('contextmenu', handlePreventBrowserAction);
      renderer.domElement.removeEventListener('dragstart', handlePreventBrowserAction);
      renderer.domElement.removeEventListener('mousedown', handleMiddleMouseDown);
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

  // Phase 22: Apply scene-side portion of preset atomically (never auto-arms HIL!)
  useEffect(() => {
    if (!presetApplySignal) return;
    const cfg = PRESET_BY_ID[presetApplySignal.presetId].config;
    setRobotViewMode(cfg.viewMode);
    setInteractionMode(cfg.sandboxMode);
    setFaceMode(cfg.streamFaceMesh478 ? 'BOTH' : 'HEAD');
    setMuscleSettings((prev) => ({ ...prev, driveMode: cfg.driveMode }));
    setTactileSettings((prev) => ({
      ...prev,
      complianceMode: cfg.complianceMode,
    }));
    setNeuromotorSettings((prev) => ({
      ...prev,
      coContractionMode: cfg.coContractionMode,
      fatigueEnabled: cfg.fatigueEnabled,
      fatigueRate: cfg.fatigueRate,
      reflexEnabled: cfg.reflexEnabled,
      gazeMode: cfg.gazeMode,
    }));
  }, [presetApplySignal]);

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

  if (workstationConfig) {
    const hardwarePanelProps = {
      settings: hardwareSettings,
      onUpdateSettings: setHardwareSettings,
      snapshot: hardwareSnapshot,
      history: hardwareHistory,
      webSerialSupported:
        typeof navigator !== 'undefined' && 'serial' in navigator,
      connectError: hardwareConnectError,
      onConnect: () => {
        const ctrl = robotControllerRef.current;
        if (!ctrl) return;
        setHardwareConnectError(null);
        void ctrl.hardwareBridge
          .connect(hardwareSettingsRef.current)
          .then((err) => {
            if (err) setHardwareConnectError(err);
            setHardwareSnapshot(ctrl.getHardwareSnapshot());
          });
      },
      onDisconnect: () => {
        const ctrl = robotControllerRef.current;
        if (!ctrl) return;
        void ctrl.hardwareBridge.disconnect().then(() => {
          setHardwareSnapshot(ctrl.getHardwareSnapshot());
        });
      },
      onArm: () => {
        const ctrl = robotControllerRef.current;
        if (!ctrl) return;
        ctrl.hardwareBridge.arm(ctrl.q);
        setHardwareSnapshot(ctrl.getHardwareSnapshot());
      },
      onDisarm: () => {
        const ctrl = robotControllerRef.current;
        if (!ctrl) return;
        ctrl.hardwareBridge.disarm();
        setHardwareSnapshot(ctrl.getHardwareSnapshot());
      },
      onEStop: () => {
        const ctrl = robotControllerRef.current;
        if (!ctrl) return;
        ctrl.hardwareBridge.triggerEStop('USER_ESTOP');
        setHardwareSnapshot(ctrl.getHardwareSnapshot());
      },
      onClearEStop: () => {
        const ctrl = robotControllerRef.current;
        if (!ctrl) return;
        ctrl.hardwareBridge.clearEStop();
        setHardwareSnapshot(ctrl.getHardwareSnapshot());
      },
      onInjectFault: () => {
        robotControllerRef.current?.hardwareBridge.injectVirtualFault();
      },
      onExportUrdf: () => {
        const ctrl = robotControllerRef.current;
        if (!ctrl) return;
        downloadTextFile(
          'dulya_humanoid_upper_body.urdf',
          exportRobotURDF(ctrl.kinematics),
          'application/xml;charset=utf-8'
        );
      },
      onExportSpecJson: () => {
        const ctrl = robotControllerRef.current;
        if (!ctrl) return;
        downloadTextFile(
          'dulya_humanoid_spec.json',
          exportRobotSpecJSON(ctrl.actuatorMapper.channels),
          'application/json;charset=utf-8'
        );
      },
      onExportCsv: () => {
        const ctrl = robotControllerRef.current;
        if (!ctrl) return;
        downloadTextFile(
          'dulya_biomechanics_telemetry.csv',
          ctrl.hardwareBridge.exportTelemetryCsv(),
          'text/csv;charset=utf-8'
        );
      },
    };

    const viewportToolbar = (
      <div className="hud-overlay flex flex-wrap items-center gap-1 px-1.5 py-1">
        {robotViewMode === 'SANDBOX' ? (
          <>
            {(['INTERACT', 'DRAW', 'HYBRID'] as const).map((m) => (
              <button
                key={m}
                type="button"
                onClick={() => setInteractionMode(m)}
                className={`hud-btn py-1 text-[9px] ${
                  interactionMode === m ? 'hud-btn-active' : ''
                }`}
              >
                {m}
              </button>
            ))}
            <button
              type="button"
              onClick={() => actionsRef.current?.toggleZeroG()}
              className={`hud-btn py-1 text-[9px] ${
                !sandboxTelemetry.gravityEnabled ? 'hud-badge-caution' : ''
              }`}
            >
              ZERO-G
            </button>
            <button
              type="button"
              onClick={() => setShowRealProps((p) => !p)}
              className={`hud-btn py-1 text-[9px] ${
                showRealProps ? 'hud-btn-active' : ''
              }`}
            >
              PROPS
            </button>
            <button
              type="button"
              onClick={() => setPropColliders((p) => !p)}
              className={`hud-btn py-1 text-[9px] ${
                propColliders ? 'hud-badge-caution' : ''
              }`}
            >
              COLLIDERS
            </button>
          </>
        ) : (
          <>
            <button
              type="button"
              onClick={() =>
                setMuscleSettings((s) => ({
                  ...s,
                  driveMode:
                    s.driveMode === 'TENDON_MUSCLE'
                      ? 'IDEAL_PD'
                      : 'TENDON_MUSCLE',
                }))
              }
              className={`hud-btn py-1 text-[9px] ${
                muscleSettings.driveMode === 'TENDON_MUSCLE'
                  ? 'hud-btn-active'
                  : ''
              }`}
            >
              {muscleSettings.driveMode === 'TENDON_MUSCLE' ? 'TENDON' : 'PD'}
            </button>
            <button
              type="button"
              onClick={() =>
                setMuscleSettings((s) => ({ ...s, xrayChassis: !s.xrayChassis }))
              }
              className={`hud-btn py-1 text-[9px] ${
                muscleSettings.xrayChassis ? 'hud-badge-caution' : ''
              }`}
            >
              X-RAY
            </button>
            <button
              type="button"
              onClick={() =>
                setNeuromotorSettings((s) => ({
                  ...s,
                  thermalViewEnabled: !s.thermalViewEnabled,
                }))
              }
              className={`hud-btn py-1 text-[9px] ${
                neuromotorSettings.thermalViewEnabled ? 'hud-badge-critical' : ''
              }`}
            >
              THERMAL
            </button>
            <button
              type="button"
              onClick={() =>
                setRobotSettings((s) => ({
                  ...s,
                  showTargetGhost: !s.showTargetGhost,
                }))
              }
              className={`hud-btn py-1 text-[9px] ${
                robotSettings.showTargetGhost ? 'hud-btn-active' : ''
              }`}
            >
              GHOST
            </button>
            <button
              type="button"
              onClick={() =>
                robotControllerRef.current?.resetTableObjects(
                  robotViewModeRef.current === 'SIDE_BY_SIDE' ? 0.58 : 0.0
                )
              }
              className="hud-btn py-1 text-[9px]"
            >
              RESET TBL
            </button>
          </>
        )}
      </div>
    );

    const handleArmToggle = () => {
      if (hardwareSnapshot.state === 'ESTOP') {
        hardwarePanelProps.onClearEStop();
      } else if (
        hardwareSnapshot.state === 'ARMED' ||
        hardwareSnapshot.state === 'SOFT_START'
      ) {
        hardwarePanelProps.onDisarm();
      } else {
        hardwarePanelProps.onArm();
      }
    };

    const activePresetId = workstationConfig.activePresetId ?? 'QUICK_DEMO';
    const currentCombinedConfig: WorkstationPresetConfig = {
      ...PRESET_BY_ID[activePresetId].config,
      ...workstationConfig.appPresetSlice,
      viewMode: robotViewMode,
      sandboxMode: interactionMode,
      streamFaceMesh478: faceMode === 'MESH_478' || faceMode === 'BOTH',
      driveMode: muscleSettings.driveMode,
      complianceMode: tactileSettings.complianceMode,
      coContractionMode: neuromotorSettings.coContractionMode,
      fatigueEnabled: neuromotorSettings.fatigueEnabled,
      fatigueRate: neuromotorSettings.fatigueRate,
      reflexEnabled: neuromotorSettings.reflexEnabled,
      gazeMode: neuromotorSettings.gazeMode,
    };
    const presetDiff = evaluatePresetDiff(
      currentCombinedConfig,
      activePresetId
    );
    const hardwareArmed =
      hardwareSnapshot.state === 'ARMED' ||
      hardwareSnapshot.state === 'SOFT_START';

    const commands: CommandPaletteItem[] = [
      ...WORKSTATION_PRESETS.map((p) => ({
        id: `preset:${p.id}`,
        group: 'PRESETS' as const,
        label: `Apply Preset: ${p.label}`,
        stateBadge: activePresetId === p.id ? 'ACTIVE' : undefined,
        onExecute: () => workstationConfig.onSelectPreset?.(p.id),
      })),
      {
        id: 'ws:sandbox',
        group: 'WORKSPACES',
        label: 'Switch to SANDBOX',
        shortcut: '1',
        stateBadge: robotViewMode === 'SANDBOX' ? 'ON' : undefined,
        onExecute: () => setRobotViewMode('SANDBOX'),
      },
      {
        id: 'ws:robot',
        group: 'WORKSPACES',
        label: 'Switch to ROBOT TWIN',
        shortcut: '2',
        stateBadge: robotViewMode === 'ROBOT_TWIN' ? 'ON' : undefined,
        onExecute: () => setRobotViewMode('ROBOT_TWIN'),
      },
      {
        id: 'ws:split',
        group: 'WORKSPACES',
        label: 'Switch to SIDE-BY-SIDE',
        shortcut: '3',
        stateBadge: robotViewMode === 'SIDE_BY_SIDE' ? 'ON' : undefined,
        onExecute: () => setRobotViewMode('SIDE_BY_SIDE'),
      },
      {
        id: 'cal:wizard',
        group: 'CALIBRATION & SETUP',
        label: 'Open 60s Setup Wizard',
        onExecute: () => workstationConfig.onOpenWizard?.(),
      },
      {
        id: 'cal:tpose',
        group: 'CALIBRATION & SETUP',
        label: 'Start T-Pose Calibration (3s + 2s)',
        onExecute: () => workstationConfig.onStartTPoseCapture?.(),
      },
      {
        id: 'cal:charuco',
        group: 'CALIBRATION & SETUP',
        label: 'Run 4s ChArUco Multi-Cam BA',
        onExecute: () => workstationConfig.onTriggerCharucoBaScan?.(),
      },
      {
        id: 'cal:aruco',
        group: 'CALIBRATION & SETUP',
        label: 'Quick Table ArUco Scan (2s)',
        onExecute: () => workstationConfig.onTriggerArUcoScan?.(),
      },
      {
        id: 'rob:estop',
        group: 'ROBOT & SAFETY',
        label: 'Trigger Hard E-STOP',
        shortcut: 'ESC',
        danger: true,
        stateBadge: hardwareSnapshot.estopLatched ? 'LATCHED' : undefined,
        onExecute: hardwarePanelProps.onEStop,
      },
      {
        id: 'rob:arm',
        group: 'ROBOT & SAFETY',
        label: hardwareArmed ? 'DISARM Hardware HIL' : 'ARM Hardware HIL (1.5s)',
        stateBadge: hardwareSnapshot.state,
        onExecute: handleArmToggle,
      },
      {
        id: 'rob:drive',
        group: 'ROBOT & SAFETY',
        label: 'Toggle Tendon vs Ideal PD',
        stateBadge: muscleSettings.driveMode === 'TENDON_MUSCLE' ? 'TENDON' : 'PD',
        onExecute: () =>
          setMuscleSettings((s) => ({
            ...s,
            driveMode:
              s.driveMode === 'TENDON_MUSCLE' ? 'IDEAL_PD' : 'TENDON_MUSCLE',
          })),
      },
      {
        id: 'rob:xray',
        group: 'ROBOT & SAFETY',
        label: 'Toggle X-Ray Chassis',
        shortcut: 'X',
        stateBadge: muscleSettings.xrayChassis ? 'ON' : 'OFF',
        onExecute: () =>
          setMuscleSettings((s) => ({ ...s, xrayChassis: !s.xrayChassis })),
      },
      {
        id: 'rob:thermal',
        group: 'ROBOT & SAFETY',
        label: 'Toggle Thermal Muscle View',
        stateBadge: neuromotorSettings.thermalViewEnabled ? 'ON' : 'OFF',
        onExecute: () =>
          setNeuromotorSettings((s) => ({
            ...s,
            thermalViewEnabled: !s.thermalViewEnabled,
          })),
      },
      {
        id: 'rob:cool',
        group: 'ROBOT & SAFETY',
        label: 'Cool / Rest All Muscles',
        onExecute: () =>
          robotControllerRef.current?.fatigueModel.coolAndRestAll(),
      },
      {
        id: 'rob:reset-table',
        group: 'ROBOT & SAFETY',
        label: 'Reset Table Objects',
        shortcut: 'R',
        onExecute: () =>
          robotControllerRef.current?.resetTableObjects(
            robotViewModeRef.current === 'SIDE_BY_SIDE' ? 0.58 : 0.0
          ),
      },
      {
        id: 'sbx:zerog',
        group: 'SANDBOX & TOOLS',
        label: 'Toggle Zero-G Gravity',
        stateBadge: sandboxTelemetry.gravityEnabled ? 'OFF' : 'ON',
        onExecute: () => actionsRef.current?.toggleZeroG(),
      },
      {
        id: 'sbx:draw',
        group: 'SANDBOX & TOOLS',
        label: 'Toggle Air Draw Mode',
        stateBadge: interactionMode === 'DRAW' ? 'ON' : 'OFF',
        onExecute: () =>
          setInteractionMode((m) => (m === 'DRAW' ? 'HYBRID' : 'DRAW')),
      },
      {
        id: 'sbx:wrist',
        group: 'SANDBOX & TOOLS',
        label: 'Toggle 3D Spatial Wrist Menu',
        stateBadge: wristMenuEnabled ? 'ON' : 'OFF',
        onExecute: () => setWristMenuEnabled((p) => !p),
      },
      {
        id: 'sbx:urdf',
        group: 'SANDBOX & TOOLS',
        label: 'Export Robot .URDF',
        onExecute: hardwarePanelProps.onExportUrdf,
      },
    ];

    const handleHealthFix = (actionId: HealthFixActionId) => {
      if (actionId === 'ENABLE_LOCAL_CAM') {
        workstationConfig.onToggleLocalCam();
      } else if (actionId === 'OPEN_CALIBRATION_STEP') {
        workstationConfig.onOpenWizard?.();
      } else if (actionId === 'APPLY_LOW_POWER') {
        workstationConfig.onSelectPreset?.('LOW_POWER');
      } else if (actionId === 'DISABLE_478_MESH') {
        setFaceMode('HEAD');
      } else if (actionId === 'COOL_ALL_MUSCLES') {
        robotControllerRef.current?.fatigueModel.coolAndRestAll();
      } else if (actionId === 'CLEAR_ESTOP') {
        hardwarePanelProps.onClearEStop();
      } else if (actionId === 'START_TPOSE') {
        workstationConfig.onStartTPoseCapture?.();
      } else if (actionId === 'RETRY_P2P') {
        workstationConfig.onRetryP2P?.();
      } else if (actionId === 'ENABLE_TEMPORAL_SYNC') {
        workstationConfig.onEnableTemporalSync?.();
      } else if (actionId === 'SWITCH_KALMAN_3D') {
        workstationConfig.onSwitchKalman3D?.();
      }
    };

    return (
      <>
      <WorkstationShell
        healthReport={healthReport}
        onExecuteHealthFix={handleHealthFix}
        onBackupRestored={workstationConfig.onBackupRestored}
        onBackupResetAll={workstationConfig.onBackupResetAll}
        onZenBackdropChange={handleZenBackdropChange}
        commands={commands}
        onToggleGhost={() =>
          setRobotSettings((s) => ({ ...s, showTargetGhost: !s.showTargetGhost }))
        }
        onToggleXRayOrZeroG={() => {
          if (robotViewModeRef.current === 'SANDBOX') {
            actionsRef.current?.toggleZeroG();
          } else {
            setMuscleSettings((s) => ({ ...s, xrayChassis: !s.xrayChassis }));
          }
        }}
        onResetScene={() => {
          if (robotViewModeRef.current === 'SANDBOX') {
            actionsRef.current?.resetScene();
          } else {
            robotControllerRef.current?.resetTableObjects(
              robotViewModeRef.current === 'SIDE_BY_SIDE' ? 0.58 : 0.0
            );
          }
        }}
        groupCode={workstationConfig.groupCode}
        isSoloMode={workstationConfig.isSoloMode}
        cameraCount={workstationConfig.cameraCount}
        transportLabel={workstationConfig.transportLabel}
        latencyMs={workstationConfig.latencyMs}
        localCamActive={workstationConfig.localCamActive}
        onToggleLocalCam={workstationConfig.onToggleLocalCam}
        onLeaveOrSwitchMode={workstationConfig.onLeaveOrSwitchMode}
        topBanner={workstationConfig.topBanner}
        presetSlot={
          workstationConfig.onSelectPreset ? (
            <PresetSelector
              activePresetId={activePresetId}
              isCustom={presetDiff.isCustom}
              diffCount={presetDiff.diffCount}
              onSelectPreset={workstationConfig.onSelectPreset}
            />
          ) : undefined
        }
        wizardButtonSlot={
          workstationConfig.onOpenWizard ? (
            <button
              type="button"
              onClick={workstationConfig.onOpenWizard}
              className="hud-btn h-7 gap-1.5 px-2 text-[9px] uppercase tracking-wider"
              title="Open 60-Second Guided Setup Wizard"
            >
              <span
                className="inline-block h-1.5 w-1.5 rounded-full"
                style={{
                  backgroundColor: workstationConfig.wizardReady
                    ? 'var(--sig-nominal)'
                    : 'var(--sig-caution)',
                }}
              />
              Setup Wizard
            </button>
          ) : undefined
        }
        viewportBanner={
          workstationConfig.showFirstRunBanner &&
          workstationConfig.onOpenWizard ? (
            <div className="hud-overlay flex items-center gap-2.5 px-3 py-1.5 font-mono text-[10px]">
              <span style={{ color: 'var(--sig-caution)' }}>●</span>
              <span className="text-[var(--ink-primary)]">
                Uncalibrated workspace — Run 60s Guided Setup
              </span>
              <button
                type="button"
                onClick={workstationConfig.onOpenWizard}
                className="hud-btn hud-btn-active py-0.5 text-[9px]"
              >
                Start Setup
              </button>
              <button
                type="button"
                onClick={workstationConfig.onDismissFirstRunBanner}
                className="text-[var(--ink-muted)] hover:text-[var(--ink-primary)]"
                title="Dismiss"
              >
                Dismiss
              </button>
            </div>
          ) : undefined
        }
        viewMode={robotViewMode}
        onChangeViewMode={setRobotViewMode}
        hardwareState={hardwareSnapshot.state}
        onArmToggle={handleArmToggle}
        onEStop={hardwarePanelProps.onEStop}
        viewport={
          <div className="relative h-full w-full select-none overflow-hidden">
            <div ref={containerRef} className="h-full w-full" />
            {workstationConfig.viewportOverlay}
          </div>
        }
        viewportToolbar={viewportToolbar}
        pipSlot={workstationConfig.pipSlot}
        inspectorContent={{
          CAMERAS: workstationConfig.camerasInspector,
          SANDBOX: (
            <>
              <SandboxToolbar
                embedded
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
              {workstationConfig.sharedRoomInspector}
            </>
          ),
          ROBOT: (
            <RobotControlPanel
              embedded
              glbStatus={glbStatus}
              framingMode={framingMode}
              onChangeFramingMode={(mode) => {
                setFramingMode(mode);
                robotModelRef.current?.setFramingMode(mode);
              }}
              onUploadGlbFile={(file) => {
                void robotModelRef.current?.glbHumanoid.loadFromFile(file);
              }}
              onLoadXbot={() => {
                void robotModelRef.current?.glbHumanoid.loadFromUrl(
                  THREEJS_XBOT_URL,
                  'Xbot.glb'
                );
              }}
              testWaveEnabled={testWaveEnabled}
              onToggleTestWave={() => setTestWaveEnabled((p) => !p)}
              posePtsCount={robotDiag.posePts}
              handCount={robotDiag.handCount}
              driveStatus={robotDiag.drive}
              mirrorMode={glbMirrorMode}
              onToggleMirrorMode={() =>
                setGlbMirrorMode((prev) => {
                  const next = !prev;
                  robotModelRef.current?.glbHumanoid.setMirrorMode(next);
                  return next;
                })
              }
              onZeroRestPose={() =>
                robotModelRef.current?.glbHumanoid.captureNeutralRestPose()
              }
              settings={robotSettings}
              onUpdateSettings={setRobotSettings}
              telemetry={robotTelemetry}
              muscleSettings={muscleSettings}
              onUpdateMuscleSettings={setMuscleSettings}
              muscleTelemetry={muscleTelemetry}
              tactileSettings={tactileSettings}
              onUpdateTactileSettings={setTactileSettings}
              tactileTelemetry={tactileTelemetry}
              neuromotorSettings={neuromotorSettings}
              onUpdateNeuromotorSettings={setNeuromotorSettings}
              neuromotorTelemetry={neuromotorTelemetry}
              onCoolAllMuscles={() =>
                robotControllerRef.current?.fatigueModel.coolAndRestAll()
              }
              onTestImpact={(side) =>
                robotControllerRef.current?.reflexController.injectImpactPulse(
                  side
                )
              }
              onResetTableObjects={() =>
                robotControllerRef.current?.resetTableObjects(
                  robotViewModeRef.current === 'SIDE_BY_SIDE' ? 0.58 : 0.0
                )
              }
              onResetStandby={() => robotControllerRef.current?.resetToStandby()}
            />
          ),
          HARDWARE: <BiomechanicsTelemetryPanel embedded {...hardwarePanelProps} />,
        }}
        dockContent={{
          BENCHMARK: calibrationsRef ? (
            <BenchmarkPanel
              embedded
              suiteRef={benchmarkSuiteRef}
              calibrationsRef={calibrationsRef}
            />
          ) : (
            <div className="hud-label p-2">
              Calibration reference unavailable in this session.
            </div>
          ),
          BIOMECHANICS: (
            <div className="space-y-2">
              <BiomechanicsSparklineGrid wide history={hardwareHistory} />
              <div className="flex flex-wrap items-center gap-3 font-mono text-[9px] text-[var(--ink-secondary)]">
                <span>
                  STATE:{' '}
                  <strong className="text-[var(--ink-primary)]">
                    {hardwareSnapshot.state}
                  </strong>
                </span>
                <span>TX {hardwareSnapshot.txHz} Hz</span>
                <span>RX {hardwareSnapshot.rxHz} Hz</span>
                <span>RTT {hardwareSnapshot.rttMs} ms</span>
                <span>BUS {hardwareSnapshot.busVoltageV.toFixed(1)} V</span>
                <span>PWR {hardwareSnapshot.electricalPowerW.toFixed(1)} W</span>
                <span>ERR {hardwareSnapshot.simVsRealRmsDeg.toFixed(2)}°</span>
              </div>
            </div>
          ),
        }}
      />
      {workstationConfig.onCloseWizard &&
        workstationConfig.onSelectPreset &&
        workstationConfig.boneProfile && (
          <SetupWizardModal
            open={Boolean(workstationConfig.wizardOpen)}
            onClose={workstationConfig.onCloseWizard}
            hardwareArmed={hardwareArmed}
            streams={workstationConfig.streams ?? []}
            localCamActive={workstationConfig.localCamActive}
            onEnableLocalCam={workstationConfig.onToggleLocalCam}
            calibrations={workstationConfig.calibrations ?? new Map()}
            onTriggerArUcoScan={() => workstationConfig.onTriggerArUcoScan?.()}
            onTriggerCharucoBaScan={() =>
              workstationConfig.onTriggerCharucoBaScan?.()
            }
            boneProfile={workstationConfig.boneProfile}
            boneCaptureStatus={workstationConfig.boneCaptureStatus ?? null}
            onStartTPoseCapture={() =>
              workstationConfig.onStartTPoseCapture?.()
            }
            onResetBoneProfile={() => workstationConfig.onResetBoneProfile?.()}
            activePresetId={activePresetId}
            onLaunchPreset={workstationConfig.onSelectPreset}
          />
        )}
      </>
    );
  }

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

      {/* Phase 15 Real Props & Colliders Pills + Phase 16 Workspace View Mode Switch */}
      <div className="pointer-events-auto absolute left-3 top-12 z-10 flex flex-wrap items-center gap-1.5 font-mono text-[9px]">
        <div className="flex items-center overflow-hidden rounded border border-zinc-700 bg-zinc-950/85 backdrop-blur">
          {(['SANDBOX', 'ROBOT_TWIN', 'SIDE_BY_SIDE'] as const).map((vm) => (
            <button
              key={vm}
              type="button"
              onClick={() => setRobotViewMode(vm)}
              className={`px-2 py-1 font-semibold transition-colors ${
                robotViewMode === vm
                  ? 'bg-cyan-500/25 text-cyan-300'
                  : 'text-zinc-400 hover:text-zinc-200'
              }`}
            >
              {vm === 'ROBOT_TWIN'
                ? 'ROBOT TWIN'
                : vm === 'SIDE_BY_SIDE'
                  ? 'SIDE BY SIDE'
                  : 'SANDBOX'}
            </button>
          ))}
        </div>
        <button
          type="button"
          onClick={() => setShowRealProps((p) => !p)}
          className={`rounded border px-2 py-1 font-semibold backdrop-blur ${
            showRealProps
              ? 'border-cyan-500/50 bg-cyan-950/70 text-cyan-300'
              : 'border-zinc-700 bg-zinc-950/80 text-zinc-400'
          }`}
        >
          PROPS: {showRealProps ? 'ON' : 'OFF'}
        </button>
        <button
          type="button"
          onClick={() => setPropColliders((p) => !p)}
          className={`rounded border px-2 py-1 font-semibold backdrop-blur ${
            propColliders
              ? 'border-amber-500/50 bg-amber-950/70 text-amber-300'
              : 'border-zinc-700 bg-zinc-950/80 text-zinc-400'
          }`}
        >
          COLLIDERS: {propColliders ? 'ON' : 'OFF'}
        </button>
      </div>

      {/* Right-Bottom Stacked Panels: Robot Twin (when active) + Benchmark + FACE 52 BS */}
      <div className="pointer-events-none absolute bottom-3 right-3 z-10 flex flex-col-reverse items-end gap-2">
        {robotViewMode !== 'SANDBOX' && (
          <BiomechanicsTelemetryPanel
            settings={hardwareSettings}
            onUpdateSettings={setHardwareSettings}
            snapshot={hardwareSnapshot}
            history={hardwareHistory}
            webSerialSupported={
              typeof navigator !== 'undefined' && 'serial' in navigator
            }
            connectError={hardwareConnectError}
            onConnect={() => {
              const ctrl = robotControllerRef.current;
              if (!ctrl) return;
              setHardwareConnectError(null);
              void ctrl.hardwareBridge
                .connect(hardwareSettingsRef.current)
                .then((err) => {
                  if (err) setHardwareConnectError(err);
                  setHardwareSnapshot(ctrl.getHardwareSnapshot());
                });
            }}
            onDisconnect={() => {
              const ctrl = robotControllerRef.current;
              if (!ctrl) return;
              void ctrl.hardwareBridge.disconnect().then(() => {
                setHardwareSnapshot(ctrl.getHardwareSnapshot());
              });
            }}
            onArm={() => {
              const ctrl = robotControllerRef.current;
              if (!ctrl) return;
              ctrl.hardwareBridge.arm(ctrl.q);
              setHardwareSnapshot(ctrl.getHardwareSnapshot());
            }}
            onDisarm={() => {
              const ctrl = robotControllerRef.current;
              if (!ctrl) return;
              ctrl.hardwareBridge.disarm();
              setHardwareSnapshot(ctrl.getHardwareSnapshot());
            }}
            onEStop={() => {
              const ctrl = robotControllerRef.current;
              if (!ctrl) return;
              ctrl.hardwareBridge.triggerEStop('USER_ESTOP');
              setHardwareSnapshot(ctrl.getHardwareSnapshot());
            }}
            onClearEStop={() => {
              const ctrl = robotControllerRef.current;
              if (!ctrl) return;
              ctrl.hardwareBridge.clearEStop();
              setHardwareSnapshot(ctrl.getHardwareSnapshot());
            }}
            onInjectFault={() => {
              robotControllerRef.current?.hardwareBridge.injectVirtualFault();
            }}
            onExportUrdf={() => {
              const ctrl = robotControllerRef.current;
              if (!ctrl) return;
              downloadTextFile(
                'dulya_humanoid_upper_body.urdf',
                exportRobotURDF(ctrl.kinematics),
                'application/xml;charset=utf-8'
              );
            }}
            onExportSpecJson={() => {
              const ctrl = robotControllerRef.current;
              if (!ctrl) return;
              downloadTextFile(
                'dulya_humanoid_spec.json',
                exportRobotSpecJSON(ctrl.actuatorMapper.channels),
                'application/json;charset=utf-8'
              );
            }}
            onExportCsv={() => {
              const ctrl = robotControllerRef.current;
              if (!ctrl) return;
              downloadTextFile(
                'dulya_biomechanics_telemetry.csv',
                ctrl.hardwareBridge.exportTelemetryCsv(),
                'text/csv;charset=utf-8'
              );
            }}
          />
        )}
        {robotViewMode !== 'SANDBOX' && (
          <RobotControlPanel
            settings={robotSettings}
            onUpdateSettings={setRobotSettings}
            telemetry={robotTelemetry}
            muscleSettings={muscleSettings}
            onUpdateMuscleSettings={setMuscleSettings}
            muscleTelemetry={muscleTelemetry}
            tactileSettings={tactileSettings}
            onUpdateTactileSettings={setTactileSettings}
            tactileTelemetry={tactileTelemetry}
            neuromotorSettings={neuromotorSettings}
            onUpdateNeuromotorSettings={setNeuromotorSettings}
            neuromotorTelemetry={neuromotorTelemetry}
            onCoolAllMuscles={() =>
              robotControllerRef.current?.fatigueModel.coolAndRestAll()
            }
            onTestImpact={(side) =>
              robotControllerRef.current?.reflexController.injectImpactPulse(
                side
              )
            }
            onResetTableObjects={() =>
              robotControllerRef.current?.resetTableObjects(
                robotViewModeRef.current === 'SIDE_BY_SIDE' ? 0.58 : 0.0
              )
            }
            onResetStandby={() => robotControllerRef.current?.resetToStandby()}
          />
        )}
        {calibrationsRef && (
          <BenchmarkPanel
            suiteRef={benchmarkSuiteRef}
            calibrationsRef={calibrationsRef}
          />
        )}

        {/* Phase 11 Face Mode Switch & Collapsible Blendshapes Live Meter */}
        <div className="pointer-events-auto w-60 rounded border border-zinc-800 bg-zinc-950/90 font-mono text-[10px] text-zinc-200 shadow-xl backdrop-blur">
        <div className="flex items-center justify-between gap-1 border-b border-zinc-800 px-2.5 py-1.5">
          <button
            type="button"
            onClick={() => setBsPanelOpen((p) => !p)}
            className="flex items-center gap-1.5 text-[10px] font-semibold tracking-wider text-zinc-300 hover:text-zinc-100"
          >
            <span className="text-zinc-500">{bsPanelOpen ? '▼' : '▶'}</span>
            <span>FACE 52 BS</span>
          </button>

          <div className="flex items-center gap-0.5">
            {(['OFF', 'HEAD', 'MESH_478', 'BOTH'] as const).map((fm) => (
              <button
                key={fm}
                type="button"
                onClick={() => setFaceMode(fm)}
                className={`rounded px-1.5 py-0.5 text-[9px] font-semibold transition-colors ${
                  faceMode === fm
                    ? 'bg-cyan-500/25 text-cyan-300'
                    : 'text-zinc-500 hover:text-zinc-200'
                }`}
              >
                {fm === 'MESH_478' ? 'MESH' : fm}
              </button>
            ))}
          </div>
        </div>

        {bsPanelOpen && (
          <div className="space-y-1.5 p-2.5">
            {topBlendshapes.length === 0 ? (
              <div className="text-[9px] text-zinc-500">
                No face blendshapes received yet (enable HOLISTIC 543).
              </div>
            ) : (
              topBlendshapes.map((item) => (
                <div key={item.name} className="space-y-0.5">
                  <div className="flex justify-between text-[9px]">
                    <span className="truncate text-zinc-300">{item.name}</span>
                    <span className="text-cyan-300">
                      {Math.round(item.value * 100)}%
                    </span>
                  </div>
                  <div className="h-1 w-full overflow-hidden rounded bg-zinc-800">
                    <div
                      className="h-full bg-cyan-400 transition-all duration-75"
                      style={{
                        width: `${Math.min(100, Math.round(item.value * 100))}%`,
                      }}
                    />
                  </div>
                </div>
              ))
            )}
          </div>
        )}
        </div>
      </div>
    </div>
  );
}

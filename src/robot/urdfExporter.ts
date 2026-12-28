import { UPPER_BODY_JOINTS } from '../types/robot';
import type { TendonChannelMapping } from '../types/hardware';
import type { RobotKinematicsTree } from './robotKinematics';
import { UPPER_BODY_MUSCLES } from './tendonRouting';

function f(n: number): string {
  return n.toFixed(4);
}

/**
 * Generates a valid, well-formed URDF XML file containing all 44 upper-body
 * links and revolute joints ready for ROS 2 / RViz / Gazebo / MuJoCo.
 */
export function exportRobotURDF(kinematics: RobotKinematicsTree): string {
  void kinematics;
  const lines: string[] = [
    '<?xml version="1.0"?>',
    '<robot name="dulya_humanoid_upper_body">',
    '  <link name="pelvis_link">',
    '    <inertial><mass value="4.5"/><inertia ixx="0.04" iyy="0.03" izz="0.04" ixy="0" ixz="0" iyz="0"/></inertial>',
    '    <visual><geometry><box size="0.28 0.11 0.16"/></geometry></visual>',
    '    <collision><geometry><box size="0.28 0.11 0.16"/></geometry></collision>',
    '  </link>',
  ];

  for (const spec of UPPER_BODY_JOINTS) {
    const parent = spec.parentId ?? 'pelvis_link';
    const ax =
      spec.axis === 'x' ? '1 0 0' : spec.axis === 'y' ? '0 1 0' : '0 0 1';
    const len = Math.max(0.015, spec.linkLengthM);
    const radius = spec.id.includes('finger') || spec.id.includes('thumb') || spec.id.includes('index') || spec.id.includes('middle') || spec.id.includes('ring') || spec.id.includes('pinky')
      ? 0.008
      : spec.id.includes('spine') || spec.id.includes('chest')
        ? 0.09
        : 0.032;

    const ixx = (spec.linkMassKg * (3 * radius * radius + len * len)) / 12;
    const iyy = (spec.linkMassKg * radius * radius) / 2;

    lines.push(
      `  <link name="${spec.linkName}">`,
      `    <inertial>`,
      `      <mass value="${f(spec.linkMassKg)}"/>`,
      `      <inertia ixx="${f(ixx)}" iyy="${f(iyy)}" izz="${f(ixx)}" ixy="0" ixz="0" iyz="0"/>`,
      `    </inertial>`,
      `    <visual><geometry><cylinder radius="${f(radius)}" length="${f(len)}"/></geometry></visual>`,
      `    <collision><geometry><cylinder radius="${f(radius)}" length="${f(len)}"/></geometry></collision>`,
      `  </link>`,
      `  <joint name="${spec.id}" type="revolute">`,
      `    <parent link="${parent}"/>`,
      `    <child link="${spec.linkName}"/>`,
      `    <origin xyz="${f(spec.offset[0])} ${f(spec.offset[1])} ${f(spec.offset[2])}" rpy="0 0 0"/>`,
      `    <axis xyz="${ax}"/>`,
      `    <limit lower="${f(spec.minRad)}" upper="${f(spec.maxRad)}" effort="${f(spec.maxTorqueNm)}" velocity="${f(spec.maxVelRad)}"/>`,
      `    <dynamics damping="${f(spec.damping)}"/>`,
      `  </joint>`
    );
  }

  lines.push('</robot>');
  return lines.join('\n');
}

/**
 * Generates a downloadable JSON hardware blueprint bundling all 44 joints,
 * muscle/tendon waypoints, and actuator spool channel mappings.
 */
export function exportRobotSpecJSON(channels: TendonChannelMapping[]): string {
  const payload = {
    schemaVersion: '1.0.0',
    platform: 'DulyaIndustry Upper-Body Musculoskeletal Digital Twin',
    exportedAt: new Date().toISOString(),
    jointCount: UPPER_BODY_JOINTS.length,
    joints: UPPER_BODY_JOINTS,
    muscleCount: UPPER_BODY_MUSCLES.length,
    muscles: UPPER_BODY_MUSCLES,
    actuatorChannelCount: channels.length,
    actuatorChannels: channels,
  };
  return JSON.stringify(payload, null, 2);
}

/**
 * Ready-to-flash Arduino / ESP32 serial parser stub matching the exact
 * WebSerial `CMD` / `ESTOP` / `FB` ASCII protocol.
 */
export function getEsp32FirmwareStub(): string {
  return `// DulyaIndustry Phase 20 — ESP32 HIL Serial Bridge Stub (115200 / 921600 baud)
// Protocol RX: CMD,<seq>,<armed>,<deg0>,...,*<xorHex>\\n  |  ESTOP\\n
// Protocol TX: FB,<seq>,<enc0>,...,<load0>,...,<busV>,<curA>,<mcuC>\\n

#include <Arduino.h>

const int NUM_JOINTS = 44;
const int NUM_CHANNELS = 52;
bool armed = false;
bool estopLatched = false;
unsigned long lastCmdMs = 0;
uint32_t lastSeq = 0;

void cutAllMotors() {
  armed = false;
  // TODO: Disable PWM / servo driver output enable pin (OE -> HIGH)
}

bool verifyXor(const String& line) {
  int star = line.lastIndexOf('*');
  if (star < 0) return true; // optional checksum
  uint8_t calc = 0;
  for (int i = 0; i < star; i++) calc ^= (uint8_t)line[i];
  uint8_t rx = (uint8_t)strtoul(line.substring(star + 1).c_str(), nullptr, 16);
  return calc == rx;
}

void sendFeedback() {
  Serial.print("FB,");
  Serial.print(lastSeq);
  for (int i = 0; i < NUM_JOINTS; i++) { Serial.print(",0.000"); } // replace with encoder rad
  for (int i = 0; i < NUM_CHANNELS; i++) { Serial.print(",0.0"); } // replace with load cell N
  Serial.println(",24.0,0.8,41.5");
}

void setup() {
  Serial.begin(115200);
  cutAllMotors();
}

void loop() {
  static String buf = "";
  while (Serial.available()) {
    char c = (char)Serial.read();
    if (c == '\\n') {
      buf.trim();
      if (buf == "ESTOP") {
        estopLatched = true;
        cutAllMotors();
      } else if (buf.startsWith("CMD,") && verifyXor(buf)) {
        lastCmdMs = millis();
        int c1 = buf.indexOf(',', 4);
        int c2 = buf.indexOf(',', c1 + 1);
        lastSeq = (uint32_t)buf.substring(4, c1).toInt();
        bool reqArm = buf.substring(c1 + 1, c2).toInt() == 1;
        armed = reqArm && !estopLatched;
        // Parse spoolTargetDeg[] after c2 and drive PID/servos when armed == true
      }
      buf = "";
    } else if (buf.length() < 1024) {
      buf += c;
    }
  }
  if (armed && millis() - lastCmdMs > 500) cutAllMotors(); // 500ms watchdog
  static unsigned long lastFb = 0;
  if (millis() - lastFb >= 20) { lastFb = millis(); sendFeedback(); } // 50 Hz FB
}`;
}

export function downloadTextFile(
  filename: string,
  content: string,
  mimeType = 'text/plain;charset=utf-8'
): void {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

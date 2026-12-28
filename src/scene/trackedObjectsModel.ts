import * as CANNON from 'cannon-es';
import * as THREE from 'three';
import type { TrackedObject3D } from '../vision/objectFusion';

const MAX_RENDER_PROPS = 8;

interface PropSlot {
  group: THREE.Group;
  wireBox: THREE.LineSegments;
  coreSphere: THREE.Mesh;
  labelSprite: THREE.Sprite;
  labelMat: THREE.SpriteMaterial;
  lastLabelText: string;
  body: CANNON.Body;
  bodyInWorld: boolean;
}

/**
 * Reusable mesh + sprite + optional KINEMATIC cannon-es collider pool for
 * real-world triangulated YOLO objects in `Scene3D`.
 */
export class TrackedObjectsModelManager {
  private readonly rootGroup: THREE.Group;
  private readonly world: CANNON.World | null;
  private readonly slots: PropSlot[] = [];
  private readonly disposables: Array<{ dispose: () => void }> = [];

  constructor(scene: THREE.Scene, physicsWorld?: CANNON.World) {
    this.rootGroup = new THREE.Group();
    scene.add(this.rootGroup);
    this.world = physicsWorld ?? null;

    const unitBoxEdges = new THREE.EdgesGeometry(new THREE.BoxGeometry(2, 2, 2));
    const unitSphere = new THREE.SphereGeometry(1, 14, 10);
    const wireMat = new THREE.LineBasicMaterial({
      color: 0x22d3ee,
      transparent: true,
      opacity: 0.85,
    });
    const coreMat = new THREE.MeshStandardMaterial({
      color: 0xf59e0b,
      emissive: 0x78350f,
      emissiveIntensity: 0.35,
      transparent: true,
      opacity: 0.22,
      roughness: 0.3,
      depthWrite: false,
    });
    this.disposables.push(unitBoxEdges, unitSphere, wireMat, coreMat);

    for (let i = 0; i < MAX_RENDER_PROPS; i++) {
      const group = new THREE.Group();
      group.visible = false;

      const wireBox = new THREE.LineSegments(unitBoxEdges, wireMat);
      const coreSphere = new THREE.Mesh(unitSphere, coreMat);
      const labelMat = new THREE.SpriteMaterial({
        transparent: true,
        depthWrite: false,
      });
      const labelSprite = new THREE.Sprite(labelMat);
      labelSprite.scale.set(0.22, 0.06, 1);
      labelSprite.position.set(0, 1.35, 0);

      group.add(wireBox, coreSphere, labelSprite);
      this.rootGroup.add(group);
      this.disposables.push(labelMat);

      const body = new CANNON.Body({
        mass: 0,
        type: CANNON.Body.KINEMATIC,
        shape: new CANNON.Sphere(0.08),
      });

      this.slots.push({
        group,
        wireBox,
        coreSphere,
        labelSprite,
        labelMat,
        lastLabelText: '',
        body,
        bodyInWorld: false,
      });
    }
  }

  private updateLabelTexture(slot: PropSlot, text: string): void {
    if (slot.lastLabelText === text || typeof document === 'undefined') return;
    slot.lastLabelText = text;
    slot.labelMat.map?.dispose();

    const canvas = document.createElement('canvas');
    canvas.width = 256;
    canvas.height = 64;
    const ctx = canvas.getContext('2d');
    if (ctx) {
      ctx.fillStyle = 'rgba(9, 9, 11, 0.85)';
      ctx.fillRect(0, 0, 256, 64);
      ctx.strokeStyle = '#22d3ee';
      ctx.lineWidth = 3;
      ctx.strokeRect(2, 2, 252, 60);
      ctx.fillStyle = '#e4e4e7';
      ctx.font = 'bold 26px monospace';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(text, 128, 33);
    }
    const tex = new THREE.CanvasTexture(canvas);
    tex.needsUpdate = true;
    slot.labelMat.map = tex;
    slot.labelMat.needsUpdate = true;
  }

  public update(
    objects: readonly TrackedObject3D[] | undefined,
    visible: boolean,
    collidersEnabled: boolean
  ): void {
    this.rootGroup.visible = visible;
    const count = objects ? Math.min(MAX_RENDER_PROPS, objects.length) : 0;

    for (let i = 0; i < MAX_RENDER_PROPS; i++) {
      const slot = this.slots[i];
      if (i >= count || !objects) {
        slot.group.visible = false;
        if (slot.bodyInWorld && this.world) {
          this.world.removeBody(slot.body);
          slot.bodyInWorld = false;
        }
        continue;
      }

      const obj = objects[i];
      slot.group.visible = true;
      slot.group.position.set(obj.position[0], obj.position[1], obj.position[2]);
      slot.group.scale.setScalar(obj.radius);

      const tag = `${obj.label.toUpperCase()} ${Math.round(obj.confidence * 100)}% (${obj.cameraCount}C)`;
      this.updateLabelTexture(slot, tag);

      if (this.world) {
        if (collidersEnabled) {
          slot.body.position.set(
            obj.position[0],
            obj.position[1],
            obj.position[2]
          );
          const s = slot.body.shapes[0] as CANNON.Sphere;
          if (Math.abs(s.radius - obj.radius) > 0.015) {
            s.radius = Math.max(0.03, obj.radius);
            s.updateBoundingSphereRadius();
            slot.body.updateBoundingRadius();
          }
          if (!slot.bodyInWorld) {
            this.world.addBody(slot.body);
            slot.bodyInWorld = true;
          }
        } else if (slot.bodyInWorld) {
          this.world.removeBody(slot.body);
          slot.bodyInWorld = false;
        }
      }
    }
  }

  public dispose(): void {
    for (const s of this.slots) {
      if (s.bodyInWorld && this.world) {
        this.world.removeBody(s.body);
      }
      s.labelMat.map?.dispose();
    }
    for (const d of this.disposables) {
      d.dispose();
    }
    this.disposables.length = 0;
    this.rootGroup.removeFromParent();
  }
}

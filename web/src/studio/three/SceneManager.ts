import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { getTopology } from '../../offline';
import type { SimulationResult } from '../../types';
import type { CameraPreset } from '../types';
import { ChipLayer } from './ChipLayer';
import { FabricLinksLayer } from './FabricLinksLayer';
import { HaloLayer } from './HaloLayer';
import { PacketLayer } from './PacketLayer';
import { TopologyDecorLayer } from './TopologyDecorLayer';

export const MAX_DPR = 2;

/** Fast capability probe used before constructing a WebGLRenderer. */
export function isWebGLSupported(): boolean {
  if (typeof document === 'undefined') return false;
  try {
    const canvas = document.createElement('canvas');
    const gl = canvas.getContext('webgl2') || canvas.getContext('webgl');
    return Boolean(gl);
  } catch {
    return false;
  }
}

export type SceneBeforeRender = (elapsedSeconds: number, deltaSeconds: number) => void;

export interface InspectCallbacks {
  onHoverChip?: (index: number | null) => void;
  onSelectChip?: (index: number | null) => void;
  onHoverLink?: (linkId: string | null) => void;
  onSelectLink?: (linkId: string | null) => void;
}

interface CameraTween {
  fromPos: THREE.Vector3;
  toPos: THREE.Vector3;
  fromTarget: THREE.Vector3;
  toTarget: THREE.Vector3;
  t: number;
  duration: number;
}

export const CAMERA_PRESETS: Record<Exclude<CameraPreset, 'reset' | 'orbit'>, { position: [number, number, number]; target: [number, number, number] }> = {
  isometric: { position: [19, 15, 23], target: [0, 0, 0] },
  top: { position: [0.01, 31, 0.02], target: [0, 0, 0] },
  rack: { position: [0, 3.2, 29], target: [0, 1.2, 0] },
};

export interface ScenePick {
  chip: number | null;
  linkId: string | null;
}

const LINK_PICK_THRESHOLD = 0.42;
const CLICK_DRAG_TOLERANCE = 5;

/**
 * WebGLRenderer lifecycle manager for the Studio 3D fabric viewport.
 * Owns DPR capping (<= 2), OrbitControls, ResizeObserver-driven sizing,
 * pointer raycasting, animation loop and deterministic GPU resource disposal.
 */
export class SceneManager {
  readonly scene: THREE.Scene;
  readonly camera: THREE.PerspectiveCamera;
  readonly renderer: THREE.WebGLRenderer;
  readonly controls: OrbitControls;

  private readonly container: HTMLElement;
  private readonly resizeObserver: ResizeObserver | null;
  private readonly onWindowResize: () => void;
  private raf = 0;
  private lastTime = 0;
  private disposed = false;
  private running = false;
  private onBeforeRender: SceneBeforeRender | null = null;
  private chipLayer: ChipLayer | null = null;
  private topologyDecor: TopologyDecorLayer | null = null;
  private linksLayer: FabricLinksLayer | null = null;
  private packetLayer: PacketLayer | null = null;
  private haloLayer: HaloLayer | null = null;
  private playbackTimeMs = 0;
  private simulation: SimulationResult | null = null;
  private cameraTween: CameraTween | null = null;
  private autoOrbit = false;

  // Raycast inspector state
  private readonly raycaster = new THREE.Raycaster();
  private readonly pointerNdc = new THREE.Vector2();
  private inspect: InspectCallbacks = {};
  private hoveredChip: number | null = null;
  private hoveredLink: string | null = null;
  private pointerDownX = 0;
  private pointerDownY = 0;
  private pointerDownValid = false;
  private readonly onPointerMove: (event: PointerEvent) => void;
  private readonly onPointerLeave: () => void;
  private readonly onPointerDown: (event: PointerEvent) => void;
  private readonly onPointerUp: (event: PointerEvent) => void;

  constructor(container: HTMLElement) {
    this.container = container;
    this.scene = new THREE.Scene();
    this.scene.background = null;

    const width = Math.max(1, container.clientWidth || 800);
    const height = Math.max(1, container.clientHeight || 480);
    this.camera = new THREE.PerspectiveCamera(42, width / height, 0.1, 600);
    this.camera.position.set(19, 15, 23);
    this.camera.lookAt(0, 0, 0);

    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: true,
      powerPreference: 'high-performance',
      preserveDrawingBuffer: false,
    });
    this.renderer.setPixelRatio(Math.min(MAX_DPR, typeof window !== 'undefined' ? window.devicePixelRatio || 1 : 1));
    this.renderer.setSize(width, height, false);
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.08;

    const canvas = this.renderer.domElement;
    canvas.style.display = 'block';
    canvas.style.width = '100%';
    canvas.style.height = '100%';
    canvas.style.outline = 'none';
    canvas.style.touchAction = 'none';
    canvas.setAttribute('aria-label', 'Interactive 3D cluster fabric viewport');
    canvas.setAttribute('role', 'img');
    container.appendChild(canvas);

    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.075;
    this.controls.rotateSpeed = 0.62;
    this.controls.zoomSpeed = 0.8;
    this.controls.panSpeed = 0.72;
    this.controls.minDistance = 4;
    this.controls.maxDistance = 130;
    this.controls.maxPolarAngle = Math.PI * 0.92;
    this.controls.target.set(0, 0, 0);
    this.controls.update();

    this.addBaseLighting();
    this.addBaseStage();
    this.topologyDecor = new TopologyDecorLayer();
    this.scene.add(this.topologyDecor.group);
    this.linksLayer = new FabricLinksLayer();
    this.scene.add(this.linksLayer.group);
    this.packetLayer = new PacketLayer();
    this.scene.add(this.packetLayer.group);
    this.haloLayer = new HaloLayer();
    this.scene.add(this.haloLayer.group);
    this.chipLayer = new ChipLayer();
    this.scene.add(this.chipLayer.group);

    // Pointer inspector listeners
    this.onPointerMove = (event) => this.handlePointerMove(event);
    this.onPointerLeave = () => this.handlePointerLeave();
    this.onPointerDown = (event) => {
      this.pointerDownX = event.clientX;
      this.pointerDownY = event.clientY;
      this.pointerDownValid = true;
    };
    this.onPointerUp = (event) => this.handlePointerUp(event);
    canvas.addEventListener('pointermove', this.onPointerMove);
    canvas.addEventListener('pointerleave', this.onPointerLeave);
    canvas.addEventListener('pointerdown', this.onPointerDown);
    canvas.addEventListener('pointerup', this.onPointerUp);

    this.onWindowResize = () => this.resize();
    if (typeof ResizeObserver !== 'undefined') {
      this.resizeObserver = new ResizeObserver(() => this.resize());
      this.resizeObserver.observe(container);
    } else {
      this.resizeObserver = null;
      if (typeof window !== 'undefined') window.addEventListener('resize', this.onWindowResize);
    }
  }

  private addBaseLighting(): void {
    const hemi = new THREE.HemisphereLight(0xcfe8ff, 0x06100c, 0.95);
    this.scene.add(hemi);

    const key = new THREE.DirectionalLight(0xffffff, 1.7);
    key.position.set(14, 24, 16);
    this.scene.add(key);

    const rim = new THREE.PointLight(0xff2e74, 85, 80, 2);
    rim.position.set(-18, 9, -14);
    this.scene.add(rim);

    const emerald = new THREE.PointLight(0x34d399, 55, 70, 2);
    emerald.position.set(16, -6, 12);
    this.scene.add(emerald);
  }

  private addBaseStage(): void {
    const grid = new THREE.GridHelper(80, 40, 0x1c2b26, 0x111816);
    grid.position.y = -6.5;
    const gridMat = grid.material as THREE.Material;
    gridMat.transparent = true;
    gridMat.opacity = 0.38;
    grid.name = '__base_grid';
    this.scene.add(grid);

    const floor = new THREE.Mesh(
      new THREE.CircleGeometry(36, 64),
      new THREE.MeshBasicMaterial({ color: 0x050807, transparent: true, opacity: 0.72, depthWrite: false }),
    );
    floor.rotation.x = -Math.PI / 2;
    floor.position.y = -6.56;
    floor.name = '__base_floor';
    this.scene.add(floor);
  }

  /** Updates chip-node heatmap, links, packets, halos and selection from a result. */
  setSimulation(result: SimulationResult, selectedChip: number | null = null): void {
    this.simulation = result;
    const topo = getTopology(result.topologyId);
    this.topologyDecor?.update(topo);
    this.linksLayer?.update(result, topo);
    this.packetLayer?.setPlayback(result.playback, this.linksLayer);
    this.packetLayer?.update(this.playbackTimeMs);
    this.haloLayer?.setSimulation(result, topo, this.linksLayer);
    this.chipLayer?.update(result, topo, selectedChip);
  }

  setSelectedChip(selectedChip: number | null): void {
    if (this.simulation) {
      this.chipLayer?.update(this.simulation, getTopology(this.simulation.topologyId), selectedChip);
    }
  }

  setSelectedLink(linkId: string | null): void {
    this.linksLayer?.setSelectedLink(linkId);
  }

  /** Registers hover/selection callbacks from pointer raycasting. */
  setInspectCallbacks(callbacks: InspectCallbacks): void {
    this.inspect = callbacks;
  }

  /** Smoothly focuses the camera on a preset view; 'orbit' toggles auto-rotation. */
  setCameraPreset(preset: CameraPreset): void {
    if (this.disposed) return;
    if (preset === 'orbit') {
      this.autoOrbit = !this.autoOrbit;
      this.controls.autoRotate = this.autoOrbit;
      this.controls.autoRotateSpeed = 1.15;
      return;
    }
    this.autoOrbit = false;
    this.controls.autoRotate = false;
    const spec = preset === 'reset' ? CAMERA_PRESETS.isometric : CAMERA_PRESETS[preset];
    const toPos = new THREE.Vector3(...spec.position);
    const toTarget = new THREE.Vector3(...spec.target);
    this.cameraTween = {
      fromPos: this.camera.position.clone(),
      toPos,
      fromTarget: this.controls.target.clone(),
      toTarget,
      t: 0,
      duration: 0.65,
    };
  }

  isAutoOrbit(): boolean {
    return this.autoOrbit;
  }

  /** Drives the packet layer from the shared Gantt/playback clock. */
  setPlaybackTime(timeMs: number): void {
    this.playbackTimeMs = timeMs;
    this.packetLayer?.update(timeMs);
  }

  getPlaybackTime(): number {
    return this.playbackTimeMs;
  }

  /** Registers a per-frame hook (packet motion, halo pulses, etc.). */
  setBeforeRender(hook: SceneBeforeRender | null): void {
    this.onBeforeRender = hook;
  }

  // ------------------------------------------------------------------
  // Raycast inspector
  // ------------------------------------------------------------------

  private updatePointerNdc(event: PointerEvent): void {
    const rect = this.renderer.domElement.getBoundingClientRect();
    const x = rect.width > 0 ? ((event.clientX - rect.left) / rect.width) * 2 - 1 : 0;
    const y = rect.height > 0 ? -((event.clientY - rect.top) / rect.height) * 2 + 1 : 0;
    this.pointerNdc.set(x, y);
  }

  /** Casts a ray from the pointer and resolves the nearest chip or fabric link. */
  pickAtPointer(): ScenePick {
    this.raycaster.setFromCamera(this.pointerNdc, this.camera);
    let chip: number | null = null;
    let linkId: string | null = null;

    const pickables = this.chipLayer?.getPickables() ?? [];
    if (pickables.length > 0) {
      const hits = this.raycaster.intersectObjects(pickables, false);
      for (const hit of hits) {
        if (typeof hit.instanceId === 'number' && hit.instanceId >= 0) {
          chip = hit.instanceId;
          break;
        }
      }
    }

    if (chip === null && this.linksLayer) {
      const ray = this.raycaster.ray;
      const segments = this.linksLayer.getSegments();
      const thresholdSq = LINK_PICK_THRESHOLD * LINK_PICK_THRESHOLD;
      let bestDistSq = thresholdSq;
      const pointOnRay = new THREE.Vector3();
      const pointOnSegment = new THREE.Vector3();
      for (const seg of segments) {
        const distSq = ray.distanceSqToSegment(seg.a, seg.b, pointOnRay, pointOnSegment);
        if (distSq < bestDistSq) {
          bestDistSq = distSq;
          linkId = seg.id;
        }
      }
    }

    return { chip, linkId };
  }

  private handlePointerMove(event: PointerEvent): void {
    if (this.disposed) return;
    this.updatePointerNdc(event);
    const pick = this.pickAtPointer();
    const canvas = this.renderer.domElement;

    if (pick.chip !== this.hoveredChip) {
      this.hoveredChip = pick.chip;
      this.inspect.onHoverChip?.(pick.chip);
    }
    if (pick.linkId !== this.hoveredLink) {
      this.hoveredLink = pick.linkId;
      this.inspect.onHoverLink?.(pick.linkId);
    }
    canvas.style.cursor = pick.chip !== null || pick.linkId !== null ? 'pointer' : 'grab';
  }

  private handlePointerLeave(): void {
    if (this.hoveredChip !== null) {
      this.hoveredChip = null;
      this.inspect.onHoverChip?.(null);
    }
    if (this.hoveredLink !== null) {
      this.hoveredLink = null;
      this.inspect.onHoverLink?.(null);
    }
    this.renderer.domElement.style.cursor = '';
  }

  private handlePointerUp(event: PointerEvent): void {
    if (this.disposed || !this.pointerDownValid) return;
    const moved = Math.hypot(event.clientX - this.pointerDownX, event.clientY - this.pointerDownY);
    this.pointerDownValid = false;
    if (moved > CLICK_DRAG_TOLERANCE) return; // orbit drag, not a click

    this.updatePointerNdc(event);
    const pick = this.pickAtPointer();
    if (pick.chip !== null) {
      this.inspect.onSelectChip?.(pick.chip);
      this.inspect.onSelectLink?.(null);
    } else if (pick.linkId !== null) {
      this.inspect.onSelectLink?.(pick.linkId);
      this.inspect.onSelectChip?.(null);
    } else {
      this.inspect.onSelectChip?.(null);
      this.inspect.onSelectLink?.(null);
    }
  }

  start(): void {
    if (this.running || this.disposed) return;
    this.running = true;
    this.lastTime = typeof performance !== 'undefined' ? performance.now() : Date.now();
    const tick = (now: number) => {
      if (this.disposed || !this.running) return;
      const delta = Math.min(0.1, Math.max(0, (now - this.lastTime) / 1000));
      this.lastTime = now;
      if (this.cameraTween) {
        const tween = this.cameraTween;
        tween.t = Math.min(1, tween.t + delta / tween.duration);
        const eased = tween.t * tween.t * (3 - 2 * tween.t);
        this.camera.position.lerpVectors(tween.fromPos, tween.toPos, eased);
        this.controls.target.lerpVectors(tween.fromTarget, tween.toTarget, eased);
        if (tween.t >= 1) this.cameraTween = null;
      }
      this.controls.update();
      this.packetLayer?.update(this.playbackTimeMs, now / 1000);
      this.haloLayer?.update(now / 1000);
      if (this.onBeforeRender) this.onBeforeRender(now / 1000, delta);
      this.renderer.render(this.scene, this.camera);
      this.raf = window.requestAnimationFrame(tick);
    };
    this.raf = window.requestAnimationFrame(tick);
  }

  stop(): void {
    this.running = false;
    if (this.raf) {
      window.cancelAnimationFrame(this.raf);
      this.raf = 0;
    }
  }

  resize(): void {
    if (this.disposed) return;
    const width = Math.max(1, this.container.clientWidth);
    const height = Math.max(1, this.container.clientHeight);
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.renderer.setPixelRatio(Math.min(MAX_DPR, typeof window !== 'undefined' ? window.devicePixelRatio || 1 : 1));
    this.renderer.setSize(width, height, false);
  }

  /** Releases every GPU resource, observer and DOM node owned by the manager. */
  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.stop();
    this.onBeforeRender = null;
    this.inspect = {};

    const canvas = this.renderer.domElement;
    canvas.removeEventListener('pointermove', this.onPointerMove);
    canvas.removeEventListener('pointerleave', this.onPointerLeave);
    canvas.removeEventListener('pointerdown', this.onPointerDown);
    canvas.removeEventListener('pointerup', this.onPointerUp);

    if (this.resizeObserver) {
      this.resizeObserver.disconnect();
    } else if (typeof window !== 'undefined') {
      window.removeEventListener('resize', this.onWindowResize);
    }

    this.controls.dispose();
    this.haloLayer?.dispose();
    this.haloLayer = null;
    this.packetLayer?.dispose();
    this.packetLayer = null;
    this.linksLayer?.dispose();
    this.linksLayer = null;
    this.topologyDecor?.dispose();
    this.topologyDecor = null;
    this.chipLayer?.dispose();
    this.chipLayer = null;

    const disposedGeometries = new Set<THREE.BufferGeometry>();
    const disposedMaterials = new Set<THREE.Material>();
    this.scene.traverse((obj) => {
      const mesh = obj as THREE.Mesh;
      if (mesh.geometry && !disposedGeometries.has(mesh.geometry)) {
        disposedGeometries.add(mesh.geometry);
        mesh.geometry.dispose();
      }
      const material = mesh.material as THREE.Material | THREE.Material[] | undefined;
      if (Array.isArray(material)) {
        for (const m of material) {
          if (!disposedMaterials.has(m)) {
            disposedMaterials.add(m);
            m.dispose();
          }
        }
      } else if (material && !disposedMaterials.has(material)) {
        disposedMaterials.add(material);
        material.dispose();
      }
    });
    this.scene.clear();

    this.renderer.dispose();
    if (canvas.parentElement === this.container) containerRemove(canvas);
  }
}

function containerRemove(node: HTMLElement): void {
  node.parentElement?.removeChild(node);
}

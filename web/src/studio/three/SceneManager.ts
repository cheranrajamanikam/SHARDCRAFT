import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { getTopology } from '../../offline';
import type { SimulationResult } from '../../types';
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

/**
 * WebGLRenderer lifecycle manager for the Studio 3D fabric viewport.
 * Owns DPR capping (<= 2), OrbitControls, ResizeObserver-driven sizing,
 * animation loop and deterministic GPU resource disposal.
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

  /** Updates chip-node heatmap and active selection from a simulation result. */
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

  start(): void {
    if (this.running || this.disposed) return;
    this.running = true;
    this.lastTime = typeof performance !== 'undefined' ? performance.now() : Date.now();
    const tick = (now: number) => {
      if (this.disposed || !this.running) return;
      const delta = Math.min(0.1, Math.max(0, (now - this.lastTime) / 1000));
      this.lastTime = now;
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
    const canvas = this.renderer.domElement;
    if (canvas.parentElement === this.container) containerRemove(canvas);
  }
}

function containerRemove(node: HTMLElement): void {
  node.parentElement?.removeChild(node);
}

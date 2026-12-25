import * as THREE from 'three';
import { mapRankToDevice, topologyDevicePositions } from '../../offline';
import type { LinkTelemetry, SimulationResult, TopologySpec } from '../../types';

const COLOR_INACTIVE = new THREE.Color(0x29323a);
const COLOR_COOL = new THREE.Color(0x10b981);
const COLOR_LIME = new THREE.Color(0xb4f558);
const COLOR_WARM = new THREE.Color(0xf59e0b);
const COLOR_HOT = new THREE.Color(0xff2e74);
const COLOR_SELECTED = new THREE.Color(0xffffff);

/** Maps 0..1 utilization to a cool-emerald → lime → amber → crimson heat ramp. */
export function heatColor(heat: number, active: boolean, target = new THREE.Color()): THREE.Color {
  if (!active) return target.copy(COLOR_INACTIVE);
  const h = Math.max(0, Math.min(1, heat));
  if (h < 0.34) return target.copy(COLOR_COOL).lerp(COLOR_LIME, h / 0.34);
  if (h < 0.62) return target.copy(COLOR_LIME).lerp(COLOR_WARM, (h - 0.34) / 0.28);
  return target.copy(COLOR_WARM).lerp(COLOR_HOT, (h - 0.62) / 0.38);
}

export interface ChipLayerStats {
  activeCount: number;
  hotCount: number;
  selectedIndex: number | null;
}

/**
 * InstancedMesh GPU/TPU chip-node layer. Every chip is drawn in two instanced
 * passes: a graphite package/substrate and a luminous emissive die whose
 * per-instance color encodes live utilization heat.
 */
export class ChipLayer {
  readonly group: THREE.Group;

  private count = 0;
  private baseMesh: THREE.InstancedMesh | null = null;
  private dieMesh: THREE.InstancedMesh | null = null;
  private selectionMesh: THREE.Mesh | null = null;
  private positions: [number, number, number][] = [];
  private chipSize = 1;
  private readonly dummy = new THREE.Object3D();
  private readonly tmpColor = new THREE.Color();
  private stats: ChipLayerStats = { activeCount: 0, hotCount: 0, selectedIndex: null };

  constructor() {
    this.group = new THREE.Group();
    this.group.name = 'chip-nodes-layer';
  }

  get chipMesh(): THREE.InstancedMesh | null {
    return this.baseMesh;
  }

  /** Returns instanced meshes that participate in raycasting. */
  getPickables(): THREE.Object3D[] {
    const out: THREE.Object3D[] = [];
    if (this.baseMesh) out.push(this.baseMesh);
    if (this.dieMesh) out.push(this.dieMesh);
    return out;
  }

  getStats(): ChipLayerStats {
    return { ...this.stats };
  }

  /** Rebuilds buffers only when topology/chip count changes. */
  ensureTopology(topo: TopologySpec): void {
    if (this.baseMesh && this.count === topo.chips) return;
    this.clear();
    this.positions = topologyDevicePositions(topo);
    this.count = Math.min(topo.chips, this.positions.length);
    this.chipSize = topo.kind === 'nvl72' ? 0.96 : topo.chips > 128 ? 0.78 : 0.9;

    const baseGeo = new THREE.BoxGeometry(this.chipSize, 0.18, this.chipSize);
    const baseMat = new THREE.MeshStandardMaterial({
      color: 0x1b2228,
      roughness: 0.34,
      metalness: 0.78,
      emissive: 0x050809,
      emissiveIntensity: 0.65,
    });
    this.baseMesh = new THREE.InstancedMesh(baseGeo, baseMat, this.count);
    this.baseMesh.name = 'chip-packages';
    this.baseMesh.frustumCulled = false;

    const dieSize = this.chipSize * 0.58;
    const dieGeo = new THREE.BoxGeometry(dieSize, 0.1, dieSize);
    const dieMat = new THREE.MeshBasicMaterial({ color: 0xffffff, toneMapped: false });
    this.dieMesh = new THREE.InstancedMesh(dieGeo, dieMat, this.count);
    this.dieMesh.name = 'chip-dies-emissive';
    this.dieMesh.frustumCulled = false;

    // Color buffers must be initialized before the first render.
    for (let i = 0; i < this.count; i++) {
      this.dieMesh.setColorAt(i, COLOR_INACTIVE);
    }
    if (this.dieMesh.instanceColor) this.dieMesh.instanceColor.needsUpdate = true;

    this.group.add(this.baseMesh, this.dieMesh);

    const selGeo = new THREE.BoxGeometry(this.chipSize * 1.55, 0.34, this.chipSize * 1.55);
    const selMat = new THREE.MeshBasicMaterial({
      color: 0xffffff,
      wireframe: true,
      transparent: true,
      opacity: 0.86,
      toneMapped: false,
    });
    this.selectionMesh = new THREE.Mesh(selGeo, selMat);
    this.selectionMesh.visible = false;
    this.selectionMesh.name = 'chip-selection-ring';
    this.group.add(this.selectionMesh);
  }

  /** Updates utilization heatmap, active-rank glow and selection from a result. */
  update(result: SimulationResult, topo: TopologySpec, selectedChip: number | null): void {
    this.ensureTopology(topo);
    if (!this.baseMesh || !this.dieMesh) return;

    const heat = new Array<number>(this.count).fill(0.16);
    const active = new Set<number>();
    const activeRanks = Math.max(1, Math.min(this.count, result.summary.ranks));
    for (let r = 0; r < activeRanks; r++) {
      active.add(mapRankToDevice(r, activeRanks, this.count));
    }
    // Ensure a sensible baseline active glow even if ranks collapse.
    if (active.size === 0) active.add(0);

    this.accumulateHeat(heat, result.links, activeRanks);

    let hotCount = 0;
    for (let i = 0; i < this.count; i++) {
      const [x, y, z] = this.positions[i];
      const isSelected = selectedChip === i;
      const isActive = active.has(i);
      const h = heat[i];

      const sx = isSelected ? 1.22 : 1;
      const sy = isSelected ? 1.45 : 1;
      const sz = isSelected ? 1.22 : 1;

      this.dummy.position.set(x, y, z);
      this.dummy.rotation.set(0, 0, 0);
      this.dummy.scale.set(sx, sy, sz);
      this.dummy.updateMatrix();
      this.baseMesh.setMatrixAt(i, this.dummy.matrix);

      this.dummy.position.set(x, y + 0.14 * sy, z);
      this.dummy.scale.set(sx, sy, sz);
      this.dummy.updateMatrix();
      this.dieMesh.setMatrixAt(i, this.dummy.matrix);

      heatColor(h, isActive, this.tmpColor);
      if (isSelected) this.tmpColor.lerp(COLOR_SELECTED, 0.45);
      this.dieMesh.setColorAt(i, this.tmpColor);
      if (isActive && h > 0.64) hotCount += 1;
    }

    this.baseMesh.instanceMatrix.needsUpdate = true;
    this.dieMesh.instanceMatrix.needsUpdate = true;
    if (this.dieMesh.instanceColor) this.dieMesh.instanceColor.needsUpdate = true;

    if (this.selectionMesh) {
      if (selectedChip !== null && selectedChip >= 0 && selectedChip < this.count) {
        const [x, y, z] = this.positions[selectedChip];
        this.selectionMesh.position.set(x, y + 0.06, z);
        this.selectionMesh.visible = true;
        this.selectionMesh.rotation.y = 0;
      } else {
        this.selectionMesh.visible = false;
      }
    }

    this.stats = {
      activeCount: active.size,
      hotCount,
      selectedIndex: selectedChip,
    };
  }

  private accumulateHeat(heat: number[], links: LinkTelemetry[], activeRanks: number): void {
    for (const link of links) {
      const s = link.srcIndex;
      const d = link.dstIndex;
      const pressure =
        link.status === 'congested'
          ? 0.95
          : link.status === 'throttled'
            ? 0.82
            : link.status === 'down'
              ? 0.1
              : Math.max(0.12, link.utilization * 0.94 + link.congestion * 0.28);
      if (s >= 0 && s < this.count) heat[s] = Math.max(heat[s], pressure);
      if (d >= 0 && d < this.count) heat[d] = Math.max(heat[d], pressure);
    }
    void activeRanks;
  }

  private clear(): void {
    if (this.baseMesh) {
      this.group.remove(this.baseMesh);
      this.baseMesh.geometry.dispose();
      (this.baseMesh.material as THREE.Material).dispose();
      this.baseMesh.dispose();
      this.baseMesh = null;
    }
    if (this.dieMesh) {
      this.group.remove(this.dieMesh);
      this.dieMesh.geometry.dispose();
      (this.dieMesh.material as THREE.Material).dispose();
      this.dieMesh.dispose();
      this.dieMesh = null;
    }
    if (this.selectionMesh) {
      this.group.remove(this.selectionMesh);
      this.selectionMesh.geometry.dispose();
      (this.selectionMesh.material as THREE.Material).dispose();
      this.selectionMesh = null;
    }
    this.count = 0;
  }

  dispose(): void {
    this.clear();
    this.group.clear();
  }
}

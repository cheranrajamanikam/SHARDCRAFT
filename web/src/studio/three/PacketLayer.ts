import * as THREE from 'three';
import type { FabricLinksLayer } from './FabricLinksLayer';
import type { PacketPlayback } from '../../types';

const MAX_PACKETS = 768;

/**
 * InstancedMesh animated collective light-packet particle system. Reads the
 * deterministic PacketPlayback path schedule (srcNode → dstNode along linkIds)
 * and places luminous instances along the batched link geometry at the current
 * playback clock. Colors follow the collective kind (crimson all-reduce, lime
 * all-gather, cyan reduce-scatter, amber all-to-all, violet send/recv).
 */
export class PacketLayer {
  readonly group: THREE.Group;
  readonly mesh: THREE.InstancedMesh;

  private readonly geometry: THREE.BufferGeometry;
  private readonly material: THREE.MeshBasicMaterial;
  private readonly dummy = new THREE.Object3D();
  private readonly tmpColor = new THREE.Color();
  private readonly zeroScale = new THREE.Vector3(0, 0, 0);
  private readonly colorCache = new Map<string, THREE.Color>();
  private playback: PacketPlayback | null = null;
  private linksLayer: FabricLinksLayer | null = null;
  private activeCount = 0;

  constructor() {
    this.group = new THREE.Group();
    this.group.name = 'collective-packets-layer';

    this.geometry = new THREE.OctahedronGeometry(0.17, 0);
    this.material = new THREE.MeshBasicMaterial({
      color: 0xffffff,
      transparent: true,
      opacity: 0.96,
      toneMapped: false,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    this.mesh = new THREE.InstancedMesh(this.geometry, this.material, MAX_PACKETS);
    this.mesh.name = 'collective-packets-instanced';
    this.mesh.frustumCulled = false;
    this.mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    for (let i = 0; i < MAX_PACKETS; i++) {
      this.mesh.setMatrixAt(i, new THREE.Matrix4().makeScale(0, 0, 0));
      this.mesh.setColorAt(i, this.tmpColor.setRGB(1, 1, 1));
    }
    if (this.mesh.instanceColor) this.mesh.instanceColor.needsUpdate = true;
    this.group.add(this.mesh);
  }

  setPlayback(playback: PacketPlayback | null, linksLayer: FabricLinksLayer | null): void {
    this.playback = playback;
    this.linksLayer = linksLayer;
  }

  getActiveCount(): number {
    return this.activeCount;
  }

  private colorFor(color: string): THREE.Color {
    const cached = this.colorCache.get(color);
    if (cached) return cached;
    let resolved: THREE.Color;
    try {
      resolved = new THREE.Color(color);
    } catch {
      resolved = new THREE.Color(0xff2e74);
    }
    this.colorCache.set(color, resolved);
    return resolved;
  }

  /**
   * Positions every in-flight packet along its current link for the given
   * playback clock (ms). Deterministic: the same time always yields the same
   * packet constellation, so the Gantt playhead and 3D scene stay in lockstep.
   */
  update(timeMs: number, elapsedSeconds = 0): void {
    const playback = this.playback;
    const links = this.linksLayer;
    if (!playback || !links) {
      this.hideAll();
      return;
    }
    const duration = Math.max(1e-6, playback.durationMs);
    const t = ((timeMs % duration) + duration) % duration;

    let slot = 0;
    for (let p = 0; p < playback.paths.length && slot < MAX_PACKETS; p++) {
      const path = playback.paths[p];
      if (path.linkIds.length === 0) continue;
      const end = path.startMs + path.durationMs;
      if (t < path.startMs || t > end) continue;
      const progress = Math.max(0, Math.min(1, (t - path.startMs) / Math.max(1e-6, path.durationMs)));
      const scaled = progress * path.linkIds.length;
      const linkIndex = Math.min(path.linkIds.length - 1, Math.floor(scaled));
      const tOnLink = Math.min(1, Math.max(0, scaled - linkIndex));
      const seg = links.getSegment(path.linkIds[linkIndex]);
      if (!seg) continue;

      const baseColor = this.colorFor(path.color);
      const intensity = Math.max(0.45, Math.min(1.4, path.intensity || 1));
      const pulse = 0.86 + 0.24 * Math.sin(elapsedSeconds * 6.4 + p * 1.7);
      const size = (0.72 + intensity * 0.52) * pulse;

      const x = seg.a.x + (seg.b.x - seg.a.x) * tOnLink;
      const y = seg.a.y + (seg.b.y - seg.a.y) * tOnLink + 0.16 + Math.sin(elapsedSeconds * 4 + p) * 0.04;
      const z = seg.a.z + (seg.b.z - seg.a.z) * tOnLink;

      this.dummy.position.set(x, y, z);
      this.dummy.rotation.set(elapsedSeconds * 1.8 + p * 0.6, elapsedSeconds * 2.4 + p, 0);
      this.dummy.scale.setScalar(size);
      this.dummy.updateMatrix();
      this.mesh.setMatrixAt(slot, this.dummy.matrix);

      this.tmpColor.copy(baseColor).multiplyScalar(Math.min(1.35, 0.95 + 0.35 * pulse));
      this.mesh.setColorAt(slot, this.tmpColor);
      slot += 1;
    }

    // Hide leftover instances from previous frames.
    for (let i = slot; i < this.activeCount; i++) {
      this.dummy.position.set(0, 0, 0);
      this.dummy.scale.copy(this.zeroScale);
      this.dummy.updateMatrix();
      this.mesh.setMatrixAt(i, this.dummy.matrix);
    }

    this.activeCount = slot;
    this.mesh.instanceMatrix.needsUpdate = true;
    if (this.mesh.instanceColor) this.mesh.instanceColor.needsUpdate = true;
  }

  private hideAll(): void {
    for (let i = 0; i < this.activeCount; i++) {
      this.dummy.position.set(0, 0, 0);
      this.dummy.scale.copy(this.zeroScale);
      this.dummy.updateMatrix();
      this.mesh.setMatrixAt(i, this.dummy.matrix);
    }
    this.activeCount = 0;
    this.mesh.instanceMatrix.needsUpdate = true;
  }

  dispose(): void {
    this.geometry.dispose();
    this.material.dispose();
    this.mesh.dispose();
    this.group.clear();
    this.colorCache.clear();
    this.playback = null;
    this.linksLayer = null;
  }
}

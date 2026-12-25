import * as THREE from 'three';
import { topologyDevicePositions } from '../../offline';
import type { LinkTelemetry, SimulationResult, TopologySpec } from '../../types';

interface LinkSegment {
  id: string;
  a: THREE.Vector3;
  b: THREE.Vector3;
  status: LinkTelemetry['status'];
}

function pressureColor(link: LinkTelemetry, out: [number, number, number]): void {
  if (link.status === 'down') {
    out[0] = 0.34;
    out[1] = 0.1;
    out[2] = 0.14;
    return;
  }
  if (link.status === 'congested') {
    out[0] = 1.0;
    out[1] = 0.18;
    out[2] = 0.45;
    return;
  }
  if (link.status === 'throttled') {
    out[0] = 0.96;
    out[1] = 0.62;
    out[2] = 0.04;
    return;
  }
  const heat = Math.max(0, Math.min(1, link.utilization * 0.86 + link.congestion * 0.22));
  if (heat < 0.45) {
    const t = heat / 0.45;
    out[0] = 0.13 + 0.1 * t;
    out[1] = 0.6 + 0.24 * t;
    out[2] = 0.62 - 0.2 * t;
  } else if (heat < 0.72) {
    const t = (heat - 0.45) / 0.27;
    out[0] = 0.23 + 0.48 * t;
    out[1] = 0.84 + 0.12 * t;
    out[2] = 0.42 - 0.36 * t;
  } else {
    const t = (heat - 0.72) / 0.28;
    out[0] = 0.71 + 0.29 * t;
    out[1] = 0.96 - 0.55 * t;
    out[2] = 0.06 + 0.24 * t;
  }
}

/**
 * Batched fabric connection layer. Every optical/NVLink/ICI edge for the
 * topology is packed into one BufferGeometry (2 vertices per link) with
 * per-vertex colors driven by congestion, utilization and fault status.
 */
export class FabricLinksLayer {
  readonly group: THREE.Group;
  readonly lines: THREE.LineSegments;

  private geometry: THREE.BufferGeometry;
  private material: THREE.LineBasicMaterial;
  private segments: LinkSegment[] = [];
  private byId = new Map<string, LinkSegment>();
  private selectedId: string | null = null;
  private highlight: THREE.Line | null = null;
  private lastResult: SimulationResult | null = null;
  private lastTopo: TopologySpec | null = null;

  constructor() {
    this.group = new THREE.Group();
    this.group.name = 'fabric-links-layer';

    this.geometry = new THREE.BufferGeometry();
    this.material = new THREE.LineBasicMaterial({
      vertexColors: true,
      transparent: true,
      opacity: 0.82,
      toneMapped: false,
      depthWrite: false,
      blending: THREE.NormalBlending,
    });
    this.lines = new THREE.LineSegments(this.geometry, this.material);
    this.lines.name = 'fabric-links-batched';
    this.lines.frustumCulled = false;
    this.group.add(this.lines);
  }

  update(result: SimulationResult, topo: TopologySpec): void {
    this.lastResult = result;
    this.lastTopo = topo;
    const positions = topologyDevicePositions(topo);
    const links = result.links ?? [];
    const posArray = new Float32Array(links.length * 6);
    const colArray = new Float32Array(links.length * 6);
    this.segments = [];
    this.byId.clear();

    const tmp: [number, number, number] = [1, 1, 1];
    for (let i = 0; i < links.length; i++) {
      const link = links[i];
      const p1 = positions[Math.max(0, Math.min(positions.length - 1, link.srcIndex))];
      const p2 = positions[Math.max(0, Math.min(positions.length - 1, link.dstIndex))];
      const base = i * 6;
      posArray[base] = p1[0];
      posArray[base + 1] = p1[1] + 0.02;
      posArray[base + 2] = p1[2];
      posArray[base + 3] = p2[0];
      posArray[base + 4] = p2[1] + 0.02;
      posArray[base + 5] = p2[2];

      pressureColor(link, tmp);
      // Slightly lift the destination end so links read as directional energy.
      const lift = link.status === 'congested' ? 1.25 : link.status === 'down' ? 0.5 : 1.08;
      colArray[base] = tmp[0] * 0.82;
      colArray[base + 1] = tmp[1] * 0.82;
      colArray[base + 2] = tmp[2] * 0.82;
      colArray[base + 3] = Math.min(1, tmp[0] * lift);
      colArray[base + 4] = Math.min(1, tmp[1] * lift);
      colArray[base + 5] = Math.min(1, tmp[2] * lift);

      const seg: LinkSegment = {
        id: link.id,
        a: new THREE.Vector3(p1[0], p1[1] + 0.02, p1[2]),
        b: new THREE.Vector3(p2[0], p2[1] + 0.02, p2[2]),
        status: link.status,
      };
      this.segments.push(seg);
      this.byId.set(link.id, seg);
    }

    const prev = this.geometry;
    this.geometry = new THREE.BufferGeometry();
    this.geometry.setAttribute('position', new THREE.BufferAttribute(posArray, 3));
    this.geometry.setAttribute('color', new THREE.BufferAttribute(colArray, 3));
    this.geometry.computeBoundingSphere();
    this.lines.geometry = this.geometry;
    prev.dispose();

    if (this.selectedId) this.setSelectedLink(this.selectedId);
  }

  /** All batched link segments (used by packet motion and raycast inspector). */
  getSegments(): readonly LinkSegment[] {
    return this.segments;
  }

  getSegment(linkId: string): LinkSegment | undefined {
    return this.byId.get(linkId);
  }

  getLinkIdAt(index: number): string | null {
    return this.segments[index]?.id ?? null;
  }

  setSelectedLink(linkId: string | null): void {
    this.selectedId = linkId;
    if (this.highlight) {
      this.group.remove(this.highlight);
      this.highlight.geometry.dispose();
      (this.highlight.material as THREE.Material).dispose();
      this.highlight = null;
    }
    if (!linkId) return;
    const seg = this.byId.get(linkId);
    if (!seg) return;
    const geo = new THREE.BufferGeometry().setFromPoints([seg.a, seg.b]);
    const mat = new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.95, toneMapped: false });
    this.highlight = new THREE.Line(geo, mat);
    this.highlight.name = 'fabric-link-highlight';
    this.group.add(this.highlight);
  }

  /** Re-applies the current result/topology (used after dispose-safe resets). */
  refresh(): void {
    if (this.lastResult && this.lastTopo) this.update(this.lastResult, this.lastTopo);
  }

  dispose(): void {
    this.geometry.dispose();
    this.material.dispose();
    if (this.highlight) {
      this.highlight.geometry.dispose();
      (this.highlight.material as THREE.Material).dispose();
      this.highlight = null;
    }
    this.group.clear();
    this.segments = [];
    this.byId.clear();
  }
}

export type { LinkSegment };

import * as THREE from 'three';
import { mapRankToDevice, topologyDevicePositions } from '../../offline';
import type { SimulationResult, TopologySpec } from '../../types';
import type { FabricLinksLayer } from './FabricLinksLayer';

const MAX_HALOS = 96;
const MAX_BEACONS = 48;

interface HaloSpec {
  x: number;
  y: number;
  z: number;
  radius: number;
  phase: number;
  color: THREE.Color;
}

interface BeaconSpec {
  x: number;
  y: number;
  z: number;
  phase: number;
  color: THREE.Color;
}

/**
 * Crimson pulsing congestion halos + straggler rank warning beacons.
 *
 *  - Halos: flat additive rings parked on congested / throttled links and hot
 *    chips, breathing outward on a per-instance phase.
 *  - Beacons: floating diamond beacons and light shafts above straggler ranks
 *    and cascaded barrier-bubble victims, color-coded crimson (primary fault)
 *    and amber (cascaded delay).
 */
export class HaloLayer {
  readonly group: THREE.Group;

  private readonly haloMesh: THREE.InstancedMesh;
  private readonly haloGeo: THREE.RingGeometry;
  private readonly haloMat: THREE.MeshBasicMaterial;

  private readonly beaconMesh: THREE.InstancedMesh;
  private readonly beaconGeo: THREE.OctahedronGeometry;
  private readonly beaconMat: THREE.MeshBasicMaterial;

  private readonly dummy = new THREE.Object3D();
  private readonly tmpColor = new THREE.Color();
  private readonly halos: HaloSpec[] = [];
  private readonly beacons: BeaconSpec[] = [];
  private readonly hidden = new THREE.Matrix4().makeScale(0, 0, 0);

  constructor() {
    this.group = new THREE.Group();
    this.group.name = 'congestion-halo-beacon-layer';

    this.haloGeo = new THREE.RingGeometry(0.66, 0.94, 40);
    this.haloMat = new THREE.MeshBasicMaterial({
      color: 0xffffff,
      transparent: true,
      opacity: 0.82,
      side: THREE.DoubleSide,
      toneMapped: false,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    this.haloMesh = new THREE.InstancedMesh(this.haloGeo, this.haloMat, MAX_HALOS);
    this.haloMesh.name = 'congestion-halos';
    this.haloMesh.frustumCulled = false;
    this.haloMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.group.add(this.haloMesh);

    this.beaconGeo = new THREE.OctahedronGeometry(0.26, 0);
    this.beaconMat = new THREE.MeshBasicMaterial({
      color: 0xffffff,
      transparent: true,
      opacity: 0.95,
      toneMapped: false,
      depthWrite: false,
    });
    this.beaconMesh = new THREE.InstancedMesh(this.beaconGeo, this.beaconMat, MAX_BEACONS);
    this.beaconMesh.name = 'straggler-beacons';
    this.beaconMesh.frustumCulled = false;
    this.beaconMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.group.add(this.beaconMesh);

    for (let i = 0; i < MAX_HALOS; i++) {
      this.haloMesh.setMatrixAt(i, this.hidden);
      this.haloMesh.setColorAt(i, this.tmpColor.setRGB(1, 0.18, 0.45));
    }
    for (let i = 0; i < MAX_BEACONS; i++) {
      this.beaconMesh.setMatrixAt(i, this.hidden);
      this.beaconMesh.setColorAt(i, this.tmpColor.setRGB(1, 0.25, 0.4));
    }
    if (this.haloMesh.instanceColor) this.haloMesh.instanceColor.needsUpdate = true;
    if (this.beaconMesh.instanceColor) this.beaconMesh.instanceColor.needsUpdate = true;
  }

  setSimulation(result: SimulationResult, topo: TopologySpec, linksLayer: FabricLinksLayer | null): void {
    this.halos.length = 0;
    this.beacons.length = 0;

    const positions = topologyDevicePositions(topo);
    const chipCount = Math.min(topo.chips, positions.length);

    // 1. Crimson congestion halos on hot chips and congested link midpoints.
    const hotChips: { index: number; score: number }[] = [];
    const seen = new Set<number>();
    for (const link of result.links) {
      const hot =
        link.status === 'congested' ||
        link.status === 'throttled' ||
        (link.status === 'healthy' && (link.congestion > 0.5 || link.utilization > 0.8));
      if (!hot) continue;

      const color =
        link.status === 'throttled'
          ? this.tmpColor.clone().setHex(0xf59e0b)
          : this.tmpColor.clone().setHex(0xff2e74);

      if (this.halos.length < MAX_HALOS && linksLayer) {
        const seg = linksLayer.getSegment(link.id);
        if (seg) {
          const mid = seg.a.clone().add(seg.b).multiplyScalar(0.5);
          this.halos.push({
            x: mid.x,
            y: mid.y + 0.06,
            z: mid.z,
            radius: 0.72 + Math.min(1, link.congestion) * 0.55,
            phase: (link.srcIndex * 0.37 + link.dstIndex * 0.19) % (Math.PI * 2),
            color,
          });
        }
      }
      for (const idx of [link.srcIndex, link.dstIndex]) {
        if (idx < 0 || idx >= chipCount || seen.has(idx)) continue;
        seen.add(idx);
        hotChips.push({ index: idx, score: Math.max(link.congestion, link.utilization) });
      }
    }
    hotChips.sort((a, b) => b.score - a.score);
    for (const chip of hotChips.slice(0, 12)) {
      if (this.halos.length >= MAX_HALOS) break;
      const [x, y, z] = positions[chip.index];
      this.halos.push({
        x,
        y: y + 0.2,
        z,
        radius: 0.95 + chip.score * 0.5,
        phase: chip.index * 0.41,
        color: this.tmpColor.clone().setHex(0xff0f5b),
      });
    }

    // 2. Straggler + cascaded rank beacons.
    const ranks = new Set<number>();
    for (const fault of result.chaos.faults) {
      if (typeof fault.rank === 'number' && fault.rank >= 0) ranks.add(fault.rank);
      if (fault.kind === 'moe_hot_expert') {
        const cascade = result.chaos.cascadingRanks ?? [];
        cascade.slice(0, 6).forEach((r) => ranks.add(r));
      }
    }
    if (result.chaos.active) {
      for (const bubble of result.chaos.bubbles ?? []) {
        if (bubble.cascaded && this.beacons.length < MAX_BEACONS) {
          const device = mapRankToDevice(bubble.rank, Math.max(1, result.summary.ranks), chipCount);
          const [x, y, z] = positions[Math.max(0, Math.min(positions.length - 1, device))];
          this.beacons.push({
            x,
            y: y + 1.55,
            z,
            phase: bubble.rank * 0.53,
            color: this.tmpColor.clone().setHex(0xf59e0b),
          });
        }
      }
      for (const rank of ranks) {
        if (this.beacons.length >= MAX_BEACONS) break;
        const device = mapRankToDevice(rank, Math.max(1, result.summary.ranks), chipCount);
        const [x, y, z] = positions[Math.max(0, Math.min(positions.length - 1, device))];
        this.beacons.push({
          x,
          y: y + 2.05,
          z,
          phase: rank * 0.47,
          color: this.tmpColor.clone().setHex(0xff2e74),
        });
      }
    }

    this.commitColors();
  }

  private commitColors(): void {
    for (let i = 0; i < MAX_HALOS; i++) {
      if (i < this.halos.length) this.haloMesh.setColorAt(i, this.halos[i].color);
      else this.haloMesh.setColorAt(i, this.tmpColor.setRGB(0, 0, 0));
    }
    for (let i = 0; i < MAX_BEACONS; i++) {
      if (i < this.beacons.length) this.beaconMesh.setColorAt(i, this.beacons[i].color);
      else this.beaconMesh.setColorAt(i, this.tmpColor.setRGB(0, 0, 0));
    }
    if (this.haloMesh.instanceColor) this.haloMesh.instanceColor.needsUpdate = true;
    if (this.beaconMesh.instanceColor) this.beaconMesh.instanceColor.needsUpdate = true;
  }

  /** Per-frame pulse: halos breathe outward, beacons bob and spin. */
  update(elapsedSeconds: number): void {
    for (let i = 0; i < MAX_HALOS; i++) {
      if (i >= this.halos.length) {
        this.haloMesh.setMatrixAt(i, this.hidden);
        continue;
      }
      const halo = this.halos[i];
      const pulse = 0.5 + 0.5 * Math.sin(elapsedSeconds * 2.6 + halo.phase);
      const scale = halo.radius * (0.86 + pulse * 0.34);
      this.dummy.position.set(halo.x, halo.y, halo.z);
      this.dummy.rotation.set(-Math.PI / 2, 0, elapsedSeconds * 0.35 + halo.phase);
      this.dummy.scale.set(scale, scale, scale);
      this.dummy.updateMatrix();
      this.haloMesh.setMatrixAt(i, this.dummy.matrix);
    }
    this.haloMesh.instanceMatrix.needsUpdate = true;

    for (let i = 0; i < MAX_BEACONS; i++) {
      if (i >= this.beacons.length) {
        this.beaconMesh.setMatrixAt(i, this.hidden);
        continue;
      }
      const beacon = this.beacons[i];
      const bob = Math.sin(elapsedSeconds * 3.4 + beacon.phase) * 0.18;
      const pulse = 0.88 + 0.22 * Math.sin(elapsedSeconds * 6.2 + beacon.phase);
      this.dummy.position.set(beacon.x, beacon.y + bob, beacon.z);
      this.dummy.rotation.set(0.4, elapsedSeconds * 2.2 + beacon.phase, 0.4);
      this.dummy.scale.setScalar(pulse);
      this.dummy.updateMatrix();
      this.beaconMesh.setMatrixAt(i, this.dummy.matrix);
    }
    this.beaconMesh.instanceMatrix.needsUpdate = true;
  }

  dispose(): void {
    this.haloGeo.dispose();
    this.haloMat.dispose();
    this.haloMesh.dispose();
    this.beaconGeo.dispose();
    this.beaconMat.dispose();
    this.beaconMesh.dispose();
    this.group.clear();
    this.halos.length = 0;
    this.beacons.length = 0;
  }
}

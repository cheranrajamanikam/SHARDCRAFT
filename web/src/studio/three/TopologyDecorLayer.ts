import * as THREE from 'three';
import { topologyDevicePositions } from '../../offline';
import type { TopologySpec } from '../../types';

function disposeNode(node: THREE.Object3D): void {
  const mesh = node as THREE.Mesh;
  if (mesh.geometry) mesh.geometry.dispose();
  const mat = mesh.material as THREE.Material | THREE.Material[] | undefined;
  if (Array.isArray(mat)) mat.forEach((m) => m.dispose());
  else mat?.dispose();
}

function addLine(
  group: THREE.Group,
  points: THREE.Vector3[],
  color: number,
  opacity: number,
  closed = false,
  dashed = false,
): void {
  const geo = new THREE.BufferGeometry().setFromPoints(closed ? [...points, points[0]] : points);
  const mat = dashed
    ? new THREE.LineDashedMaterial({
        color,
        transparent: true,
        opacity,
        dashSize: 0.45,
        gapSize: 0.28,
        toneMapped: false,
        depthWrite: false,
      })
    : new THREE.LineBasicMaterial({ color, transparent: true, opacity, toneMapped: false, depthWrite: false });
  const line = new THREE.Line(geo, mat);
  if (dashed) line.computeLineDistances();
  group.add(line);
}

function addBoxEdges(
  group: THREE.Group,
  center: THREE.Vector3,
  size: THREE.Vector3,
  color: number,
  opacity: number,
): void {
  const geo = new THREE.EdgesGeometry(new THREE.BoxGeometry(size.x, size.y, size.z));
  const mat = new THREE.LineBasicMaterial({ color, transparent: true, opacity, toneMapped: false, depthWrite: false });
  const lines = new THREE.LineSegments(geo, mat);
  lines.position.copy(center);
  group.add(lines);
}

function boundsOf(points: [number, number, number][]): { min: THREE.Vector3; max: THREE.Vector3; center: THREE.Vector3 } {
  const min = new THREE.Vector3(Infinity, Infinity, Infinity);
  const max = new THREE.Vector3(-Infinity, -Infinity, -Infinity);
  for (const [x, y, z] of points) {
    min.min(new THREE.Vector3(x, y, z));
    max.max(new THREE.Vector3(x, y, z));
  }
  return { min, max, center: min.clone().add(max).multiplyScalar(0.5) };
}

/**
 * Topology-specific structural geometry:
 *  - GB300 NVL72: sheet-metal rack frames + 18 tray sleds + copper backplanes
 *  - Ironwood 3D Torus: periodic X/Y/Z wrap-link arcs in luminous lime/cyan
 *  - Dragonfly: eight-chip group halos and a global spine/ring backbone
 *  - Fat-Tree: four pod cages wired into a central core spine
 *  - 2D Torus: perimeter wrap rails
 */
export class TopologyDecorLayer {
  readonly group: THREE.Group;
  private currentId: string | null = null;

  constructor() {
    this.group = new THREE.Group();
    this.group.name = 'topology-decor-layer';
  }

  update(topo: TopologySpec): void {
    if (this.currentId === topo.id) return;
    this.currentId = topo.id;
    this.clear();

    const positions = topologyDevicePositions(topo);
    if (positions.length === 0) return;

    switch (topo.kind) {
      case 'nvl72':
        this.buildNvl72(positions, topo);
        break;
      case 'torus3d':
        this.buildTorus3D(positions, topo);
        break;
      case 'torus2d':
        this.buildTorus2D(positions, topo);
        break;
      case 'dragonfly':
        this.buildDragonfly(positions);
        break;
      case 'fattree':
        this.buildFatTree(positions);
        break;
      default:
        break;
    }
  }

  private buildNvl72(positions: [number, number, number][], topo: TopologySpec): void {
    const trays = topo.dims[0] ?? 18;
    const perTray = topo.dims[1] ?? 4;
    const traysPerRack = 6;

    // Tray sleds
    for (let t = 0; t < Math.min(trays, Math.floor(positions.length / perTray)); t++) {
      const slice = positions.slice(t * perTray, t * perTray + perTray);
      const { min, max, center } = boundsOf(slice);
      const width = max.x - min.x + 1.35;
      addBoxEdges(this.group, new THREE.Vector3(center.x, center.y - 0.05, center.z), new THREE.Vector3(width, 0.92, 1.5), 0x38bdf8, 0.22);

      // Copper backplane spine behind each tray
      const spinePts = [
        new THREE.Vector3(center.x, center.y + 0.12, max.z + 0.72),
        new THREE.Vector3(center.x, center.y - 0.22, max.z + 0.72),
      ];
      addLine(this.group, spinePts, 0xff2e74, 0.42);
    }

    // Rack frames (3 racks × 6 trays)
    const rackCount = Math.max(1, Math.ceil(trays / traysPerRack));
    for (let r = 0; r < rackCount; r++) {
      const slice = positions.slice(r * traysPerRack * perTray, (r + 1) * traysPerRack * perTray);
      if (slice.length === 0) continue;
      const { min, max, center } = boundsOf(slice);
      addBoxEdges(
        this.group,
        new THREE.Vector3(center.x, center.y, center.z),
        new THREE.Vector3(max.x - min.x + 2.2, max.y - min.y + 1.9, max.z - min.z + 2.3),
        0xff5c8d,
        0.28,
      );
      // Rack label rails: vertical side masts
      for (const side of [-1, 1]) {
        addLine(
          this.group,
          [
            new THREE.Vector3(center.x + side * (max.x - min.x + 1.0) * 0.5, min.y - 0.8, center.z),
            new THREE.Vector3(center.x + side * (max.x - min.x + 1.0) * 0.5, max.y + 0.9, center.z),
          ],
          0x94a3b8,
          0.22,
        );
      }
    }
  }

  private torusIndex(x: number, y: number, z: number, nx: number, ny: number): number {
    return (z * ny + y) * nx + x;
  }

  private buildTorus3D(positions: [number, number, number][], topo: TopologySpec): void {
    const [nx, ny, nz] = topo.dims.length === 3 ? topo.dims : [4, 4, Math.max(1, topo.chips / 16)];
    const vec = (x: number, y: number, z: number) => {
      const idx = this.torusIndex(x, y, z, nx, ny);
      const p = positions[idx] ?? positions[0];
      return new THREE.Vector3(p[0], p[1], p[2]);
    };
    const center = new THREE.Vector3(0, 0, 0);
    const bow = (a: THREE.Vector3, b: THREE.Vector3, out: number) => {
      const mid = a.clone().add(b).multiplyScalar(0.5);
      const dir = mid.clone().sub(center);
      if (dir.lengthSq() < 1e-4) dir.set(0, 1, 0);
      dir.normalize().multiplyScalar(out);
      return mid.add(dir);
    };
    const wrapCurve = (a: THREE.Vector3, b: THREE.Vector3, out: number) => {
      const curve = new THREE.QuadraticBezierCurve3(a, bow(a, b, out), b);
      return curve.getPoints(14);
    };

    // X-axis wrap arcs (lime) sampled across Y/Z boundary lines
    const yzStride = Math.max(1, Math.ceil((ny * nz) / 10));
    for (let yz = 0; yz < ny * nz; yz += yzStride) {
      const y = Math.floor(yz / nz) % ny;
      const z = yz % nz;
      const a = vec(0, y, z);
      const b = vec(nx - 1, y, z);
      addLine(this.group, wrapCurve(a, b, 1.8), 0xb4f558, 0.48, false, true);
    }
    // Y-axis wrap arcs (cyan)
    const xzStride = Math.max(1, Math.ceil((nx * nz) / 6));
    for (let i = 0; i < nx * nz; i += xzStride) {
      const x = i % nx;
      const z = Math.floor(i / nx) % nz;
      const a = vec(x, 0, z);
      const b = vec(x, ny - 1, z);
      addLine(this.group, wrapCurve(a, b, 1.5), 0x38bdf8, 0.4, false, true);
    }
    // Z-axis wrap arcs (crimson, sparser)
    for (let x = 0; x < nx; x += Math.max(1, Math.floor(nx / 2))) {
      for (let y = 0; y < ny; y += Math.max(1, Math.floor(ny / 2))) {
        const a = vec(x, y, 0);
        const b = vec(x, y, nz - 1);
        addLine(this.group, wrapCurve(a, b, 1.9), 0xff2e74, 0.36, false, true);
      }
    }
  }

  private buildTorus2D(positions: [number, number, number][], topo: TopologySpec): void {
    const [nx, ny] = topo.dims.length >= 2 ? topo.dims : [8, 8];
    const idx = (x: number, y: number) => y * nx + x;
    const v = (i: number) => {
      const p = positions[Math.min(positions.length - 1, i)];
      return new THREE.Vector3(p[0], p[1], p[2]);
    };
    for (let y = 0; y < ny; y++) {
      const a = v(idx(0, y));
      const b = v(idx(nx - 1, y));
      const mid = a.clone().add(b).multiplyScalar(0.5);
      mid.z += 2.2;
      addLine(this.group, new THREE.QuadraticBezierCurve3(a, mid, b).getPoints(12), 0xb4f558, 0.38, false, true);
    }
    for (let x = 0; x < nx; x += 2) {
      const a = v(idx(x, 0));
      const b = v(idx(x, ny - 1));
      const mid = a.clone().add(b).multiplyScalar(0.5);
      mid.z -= 2.0;
      addLine(this.group, new THREE.QuadraticBezierCurve3(a, mid, b).getPoints(12), 0x38bdf8, 0.34, false, true);
    }
  }

  private buildDragonfly(positions: [number, number, number][]): void {
    const groupSize = 8;
    const groupCount = Math.ceil(positions.length / groupSize);
    const centroids: THREE.Vector3[] = [];
    for (let g = 0; g < groupCount; g++) {
      const slice = positions.slice(g * groupSize, g * groupSize + groupSize);
      const { center, max, min } = boundsOf(slice);
      centroids.push(center);
      const radius = Math.max(2.3, (max.x - min.x) * 0.72 + 1.3);
      const ring: THREE.Vector3[] = [];
      for (let k = 0; k < 32; k++) {
        const a = (k / 32) * Math.PI * 2;
        ring.push(new THREE.Vector3(center.x + Math.cos(a) * radius, center.y + 0.6, center.z + Math.sin(a) * radius * 0.8));
      }
      addLine(this.group, ring, g % 2 === 0 ? 0xf59e0b : 0xa855f7, 0.32, true);
      // Intra-group links to centroid
      for (let i = g * groupSize; i < Math.min(positions.length, (g + 1) * groupSize); i += 2) {
        const p = positions[i];
        addLine(this.group, [new THREE.Vector3(p[0], p[1], p[2]), center.clone().setY(center.y + 0.4)], 0xf59e0b, 0.18);
      }
    }
    // Global spine ring between groups
    if (centroids.length > 1) {
      addLine(this.group, centroids.map((c) => c.clone().setY(c.y + 1.1)), 0x38bdf8, 0.42, true, true);
      const hub = centroids.reduce((acc, c) => acc.add(c), new THREE.Vector3()).multiplyScalar(1 / centroids.length);
      hub.y += 5.4;
      for (const c of centroids) {
        addLine(this.group, [c.clone().setY(c.y + 1.1), hub], 0x38bdf8, 0.26);
      }
      addBoxEdges(this.group, hub, new THREE.Vector3(2.4, 0.5, 2.4), 0xff2e74, 0.45);
    }
  }

  private buildFatTree(positions: [number, number, number][]): void {
    const podSize = 16;
    const podCount = Math.ceil(positions.length / podSize);
    const core = new THREE.Vector3(0, 6.8, 0);
    for (let p = 0; p < podCount; p++) {
      const slice = positions.slice(p * podSize, (p + 1) * podSize);
      const { center, min, max } = boundsOf(slice);
      addBoxEdges(
        this.group,
        center.clone().setY(center.y + 0.2),
        new THREE.Vector3(max.x - min.x + 1.7, max.y - min.y + 1.6, max.z - min.z + 1.7),
        0xa855f7,
        0.32,
      );
      addLine(this.group, [center.clone().setY(max.y + 0.8), core], 0x38bdf8, 0.34, false, true);
      addLine(this.group, [new THREE.Vector3(center.x, max.y + 0.8, center.z), new THREE.Vector3(core.x, core.y, core.z)], 0xff2e74, 0.18);
    }
    const coreGeo = new THREE.OctahedronGeometry(0.85, 0);
    const coreMat = new THREE.MeshBasicMaterial({ color: 0xff2e74, wireframe: true, transparent: true, opacity: 0.72, toneMapped: false });
    const coreMesh = new THREE.Mesh(coreGeo, coreMat);
    coreMesh.position.copy(core);
    this.group.add(coreMesh);
  }

  private clear(): void {
    for (const child of [...this.group.children]) {
      this.group.remove(child);
      disposeNode(child);
    }
  }

  dispose(): void {
    this.clear();
    this.group.clear();
  }
}

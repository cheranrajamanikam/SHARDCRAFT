import type { HardwareProfile, LinkTelemetry, TopologyId, TopologySpec } from '../types';

export const TOPOLOGIES: TopologySpec[] = [
  {
    id: 'nvl72',
    name: 'NVIDIA GB300 NVL72 Rack',
    shortName: 'GB300 NVL72',
    kind: 'nvl72',
    vendor: 'NVIDIA',
    chips: 72,
    chipLabel: 'Blackwell Ultra GPU',
    dims: [18, 4],
    linkKind: 'nvlink',
    bandwidthGBs: 900,
    latencyNs: 600,
    hbmGB: 288,
    peakTflops: 2250,
    aggregateBandwidth: '130 TB/s NVLink',
    description:
      '72 Blackwell Ultra GPUs in 18x4 compute trays, unified into one all-to-all NVLink Switch domain with 1.8 TB/s bidirectional per GPU.',
    wrap: false,
    hasNVSwitch: true,
    hardwareName: 'GB300',
  },
  {
    id: 'ironwood-64',
    name: 'Google TPU Ironwood 3D Torus (4x4x4)',
    shortName: 'Ironwood-64',
    kind: 'torus3d',
    vendor: 'Google',
    chips: 64,
    chipLabel: 'Ironwood TPU',
    dims: [4, 4, 4],
    linkKind: 'ici',
    bandwidthGBs: 200,
    latencyNs: 1500,
    hbmGB: 192,
    peakTflops: 4614,
    aggregateBandwidth: '1.2 TB/s ICI per chip',
    description:
      '64 Ironwood TPUs arranged in a 4x4x4 wrap-around optical ICI torus. Six neighbors per chip, 200 GB/s per directional optical link.',
    wrap: true,
    hardwareName: 'Ironwood',
  },
  {
    id: 'ironwood-128',
    name: 'Google TPU Ironwood 3D Torus (4x4x8)',
    shortName: 'Ironwood-128',
    kind: 'torus3d',
    vendor: 'Google',
    chips: 128,
    chipLabel: 'Ironwood TPU',
    dims: [4, 4, 8],
    linkKind: 'ici',
    bandwidthGBs: 200,
    latencyNs: 1500,
    hbmGB: 192,
    peakTflops: 4614,
    aggregateBandwidth: '1.2 TB/s ICI per chip',
    description:
      '128-chip Ironwood pod on a 4x4x8 optical torus. Longer Z wraps model multi-pod collective latency and ring/path diversity.',
    wrap: true,
    hardwareName: 'Ironwood',
  },
  {
    id: 'ironwood-256',
    name: 'Google TPU Ironwood Mega-Pod (4x8x8)',
    shortName: 'Ironwood-256',
    kind: 'torus3d',
    vendor: 'Google',
    chips: 256,
    chipLabel: 'Ironwood TPU',
    dims: [4, 8, 8],
    linkKind: 'ici',
    bandwidthGBs: 200,
    latencyNs: 1500,
    hbmGB: 192,
    peakTflops: 4614,
    aggregateBandwidth: '1.2 TB/s ICI per chip',
    description:
      '256 Ironwood chips in a 4x8x8 3D torus for mega-batch training. Exercises 256-rank PAT trees and long wrap-around optical paths.',
    wrap: true,
    hardwareName: 'Ironwood',
  },
  {
    id: 'torus-64',
    name: '2D Torus Slice (8x8)',
    shortName: 'Torus-64',
    kind: 'torus2d',
    vendor: 'Open',
    chips: 64,
    chipLabel: 'Accelerator',
    dims: [8, 8],
    linkKind: 'wrap',
    bandwidthGBs: 400,
    latencyNs: 900,
    hbmGB: 192,
    peakTflops: 2250,
    aggregateBandwidth: '3.2 TB/s aggregate',
    description:
      'Classic 8x8 wrap-around 2D torus with four neighbors per chip and deterministic XY routing. A clean reference fabric for collective math.',
    wrap: true,
    hardwareName: 'B200',
  },
  {
    id: 'dragonfly-64',
    name: 'Dragonfly Optical Fabric (64)',
    shortName: 'Dragonfly-64',
    kind: 'dragonfly',
    vendor: 'Open',
    chips: 64,
    chipLabel: 'Accelerator',
    dims: [4, 4, 4],
    linkKind: 'optical',
    bandwidthGBs: 400,
    latencyNs: 1200,
    hbmGB: 192,
    peakTflops: 2250,
    aggregateBandwidth: '25.6 TB/s optical',
    description:
      'Eight high-radix local groups of eight chips joined by sparse global optical channels. Models minimal and Valiant adaptive routing.',
    wrap: true,
    hardwareName: 'B200',
  },
  {
    id: 'fattree-64',
    name: 'Multi-Rail Fat-Tree (64)',
    shortName: 'Fat-Tree-64',
    kind: 'fattree',
    vendor: 'Open',
    chips: 64,
    chipLabel: 'Accelerator',
    dims: [4, 4, 4],
    linkKind: 'ib',
    bandwidthGBs: 200,
    latencyNs: 1500,
    hbmGB: 192,
    peakTflops: 2250,
    aggregateBandwidth: '12.8 TB/s InfiniBand XDR',
    description:
      'Three-tier Spine / Aggregation / ToR-Leaf InfiniBand XDR fabric with 4:1 oversubscription and ECMP hash collision modeling.',
    wrap: false,
    oversubscription: 4,
    hardwareName: 'B200',
  },
];

export const TOPOLOGY_BY_ID: Record<TopologyId, TopologySpec> = TOPOLOGIES.reduce(
  (acc, t) => {
    acc[t.id] = t;
    return acc;
  },
  {} as Record<TopologyId, TopologySpec>,
);

const TOPOLOGY_ALIASES: Record<string, TopologyId> = {
  nvl72: 'nvl72',
  'gb300-nvl72': 'nvl72',
  nvl: 'nvl72',
  'ironwood-64': 'ironwood-64',
  ironwood64: 'ironwood-64',
  'ironwood-128': 'ironwood-128',
  ironwood128: 'ironwood-128',
  'ironwood-256': 'ironwood-256',
  ironwood256: 'ironwood-256',
  'torus-64': 'torus-64',
  torus64: 'torus-64',
  '2d-torus': 'torus-64',
  'dragonfly-64': 'dragonfly-64',
  dragonfly64: 'dragonfly-64',
  dragonfly: 'dragonfly-64',
  'fattree-64': 'fattree-64',
  fattree64: 'fattree-64',
  'fat-tree': 'fattree-64',
  'fat-tree-64': 'fattree-64',
  fattree: 'fattree-64',
};

export function normalizeTopologyId(input: string | undefined | null): TopologyId {
  const key = (input ?? 'nvl72').trim().toLowerCase().replace(/[\s_]+/g, '-');
  return TOPOLOGY_ALIASES[key] ?? 'nvl72';
}

export function getTopology(input: string | undefined | null): TopologySpec {
  return TOPOLOGY_BY_ID[normalizeTopologyId(input)];
}

export function topologyChipName(topo: TopologySpec, index: number): string {
  if (topo.vendor === 'NVIDIA') return `gpu-${index}`;
  if (topo.vendor === 'Google') return `tpu-${index}`;
  return `chip-${index}`;
}

export const HARDWARE_PROFILES: HardwareProfile[] = [
  {
    id: 'GB300',
    name: 'NVIDIA GB300',
    vendor: 'NVIDIA',
    hbmGB: 288,
    hbmBandwidthGBs: 8000,
    peakTflops: 2250,
    interconnect: 'NVLink 5',
    interconnectGBs: 900,
    note: 'Blackwell Ultra GPU with 288 GB HBM3e and 1.8 TB/s bidirectional NVLink 5.',
  },
  {
    id: 'B200',
    name: 'NVIDIA B200',
    vendor: 'NVIDIA',
    hbmGB: 192,
    hbmBandwidthGBs: 8000,
    peakTflops: 2250,
    interconnect: 'NVLink 5',
    interconnectGBs: 900,
    note: 'Blackwell GPU, 192 GB HBM3e, 8 TB/s memory bandwidth.',
  },
  {
    id: 'H100',
    name: 'NVIDIA H100 SXM',
    vendor: 'NVIDIA',
    hbmGB: 80,
    hbmBandwidthGBs: 3350,
    peakTflops: 989,
    interconnect: 'NVLink 4',
    interconnectGBs: 450,
    note: 'Hopper GPU with 80 GB HBM3 and 3.35 TB/s memory bandwidth.',
  },
  {
    id: 'Ironwood',
    name: 'Google Ironwood TPU v7',
    vendor: 'Google',
    hbmGB: 192,
    hbmBandwidthGBs: 7370,
    peakTflops: 4614,
    interconnect: 'Optical ICI 3D Torus',
    interconnectGBs: 200,
    note: '192 GB HBM3e, 1.2 TB/s bidirectional optical ICI per chip across 6 neighbors.',
  },
  {
    id: 'Trillium',
    name: 'Google Trillium TPU v6e',
    vendor: 'Google',
    hbmGB: 32,
    hbmBandwidthGBs: 1640,
    peakTflops: 918,
    interconnect: 'ICI 3D Torus',
    interconnectGBs: 100,
    note: '32 GB HBM, 918 TFLOPS peak, 3D torus ICI fabric.',
  },
];

/* ------------------------------------------------------------------ */
/* Deterministic physical link topology generation                     */
/* ------------------------------------------------------------------ */

function undirectedKey(a: number, b: number): string {
  return a < b ? `${a}:${b}` : `${b}:${a}`;
}

function pushLink(
  links: LinkTelemetry[],
  seen: Set<string>,
  topo: TopologySpec,
  a: number,
  b: number,
  kind: LinkTelemetry['kind'],
  index: number,
  bandwidthScale = 1,
): void {
  if (a === b) return;
  const key = undirectedKey(a, b);
  if (seen.has(key)) return;
  seen.add(key);
  const src = topologyChipName(topo, a);
  const dst = topologyChipName(topo, b);
  links.push({
    id: `l${links.length}`,
    src,
    dst,
    srcIndex: a,
    dstIndex: b,
    kind,
    bandwidthGBs: topo.bandwidthGBs * bandwidthScale,
    latencyNs: topo.latencyNs * (kind === 'wrap' ? 1.35 : 1),
    utilization: 0,
    congestion: 0,
    status: 'healthy',
  });
  void index;
}

function buildNvl72Links(topo: TopologySpec): LinkTelemetry[] {
  const links: LinkTelemetry[] = [];
  const seen = new Set<string>();
  const trays = topo.dims[0];
  const perTray = topo.dims[1];
  // Intra-tray NVLink Switch clique.
  for (let t = 0; t < trays; t++) {
    for (let i = 0; i < perTray; i++) {
      for (let j = i + 1; j < perTray; j++) {
        pushLink(links, seen, topo, t * perTray + i, t * perTray + j, 'nvlink', links.length);
      }
    }
  }
  // Rack-level NVSwitch trunk: tray leaders form a folded ring plus diagonal
  // links to model the non-blocking 130 TB/s switch domain.
  for (let t = 0; t < trays; t++) {
    const a = t * perTray;
    const next = ((t + 1) % trays) * perTray;
    const skip = ((t + 4) % trays) * perTray;
    pushLink(links, seen, topo, a, next, 'nvlink', links.length, 1.5);
    pushLink(links, seen, topo, a, skip, 'nvlink', links.length, 1.25);
  }
  return links;
}

function buildTorusLinks(topo: TopologySpec): LinkTelemetry[] {
  const links: LinkTelemetry[] = [];
  const seen = new Set<string>();
  const dims = topo.dims;
  if (dims.length === 2) {
    const [xDim, yDim] = dims;
    const idx = (x: number, y: number) => y * xDim + x;
    for (let y = 0; y < yDim; y++) {
      for (let x = 0; x < xDim; x++) {
        const a = idx(x, y);
        const rx = (x + 1) % xDim;
        const ry = (y + 1) % yDim;
        pushLink(links, seen, topo, a, idx(rx, y), rx === 0 ? 'wrap' : 'wrap', links.length);
        pushLink(links, seen, topo, a, idx(x, ry), ry === 0 ? 'wrap' : 'wrap', links.length);
      }
    }
    return links;
  }
  const [xDim, yDim, zDim] = dims;
  const idx = (x: number, y: number, z: number) => (z * yDim + y) * xDim + x;
  for (let z = 0; z < zDim; z++) {
    for (let y = 0; y < yDim; y++) {
      for (let x = 0; x < xDim; x++) {
        const a = idx(x, y, z);
        const rx = (x + 1) % xDim;
        const ry = (y + 1) % yDim;
        const rz = (z + 1) % zDim;
        const isWrapX = x === xDim - 1;
        const isWrapY = y === yDim - 1;
        const isWrapZ = z === zDim - 1;
        pushLink(links, seen, topo, a, idx(rx, y, z), isWrapX ? 'wrap' : 'ici', links.length);
        pushLink(links, seen, topo, a, idx(x, ry, z), isWrapY ? 'wrap' : 'ici', links.length);
        pushLink(links, seen, topo, a, idx(x, y, rz), isWrapZ ? 'wrap' : 'ici', links.length);
      }
    }
  }
  return links;
}

function buildDragonflyLinks(topo: TopologySpec): LinkTelemetry[] {
  const links: LinkTelemetry[] = [];
  const seen = new Set<string>();
  const groupSize = 8;
  const groups = topo.chips / groupSize;
  for (let g = 0; g < groups; g++) {
    const base = g * groupSize;
    for (let i = 0; i < groupSize; i++) {
      for (let j = i + 1; j < groupSize; j++) {
        pushLink(links, seen, topo, base + i, base + j, 'optical', links.length, 0.85);
      }
    }
  }
  // Global optical channels: group leaders in a ring plus chordal links.
  for (let g = 0; g < groups; g++) {
    const a = g * groupSize;
    const next = ((g + 1) % groups) * groupSize;
    const chord = ((g + 3) % groups) * groupSize;
    pushLink(links, seen, topo, a, next, 'optical', links.length, 1.25);
    pushLink(links, seen, topo, a, chord, 'optical', links.length, 1.1);
  }
  // Spare leader to neighbor group member to reflect multi-rail adaptivity.
  for (let g = 0; g < groups; g++) {
    const a = g * groupSize + 1;
    const b = ((g + 1) % groups) * groupSize + 2;
    pushLink(links, seen, topo, a, b, 'optical', links.length, 0.7);
  }
  return links;
}

function buildFatTreeLinks(topo: TopologySpec): LinkTelemetry[] {
  const links: LinkTelemetry[] = [];
  const seen = new Set<string>();
  const leafSize = 4;
  const leaves = topo.chips / leafSize;
  // ToR leaf groups: four hosts sharing one leaf switch (modeled as clique).
  for (let g = 0; g < leaves; g++) {
    const base = g * leafSize;
    for (let i = 0; i < leafSize; i++) {
      for (let j = i + 1; j < leafSize; j++) {
        pushLink(links, seen, topo, base + i, base + j, 'ib', links.length, 1.0);
      }
    }
  }
  // Aggregation: leaves grouped in fours; leaders connect in a clique.
  const pods = leaves / 4;
  for (let p = 0; p < pods; p++) {
    const leaders = [0, 1, 2, 3].map((k) => (p * 4 + k) * leafSize);
    for (let i = 0; i < leaders.length; i++) {
      for (let j = i + 1; j < leaders.length; j++) {
        pushLink(links, seen, topo, leaders[i], leaders[j], 'ib', links.length, 0.75);
      }
    }
  }
  // Spine: one representative per pod forms a full mesh (4 pods -> 6 links).
  for (let p = 0; p < pods; p++) {
    const a = p * 4 * leafSize;
    for (let q = p + 1; q < pods; q++) {
      const b = q * 4 * leafSize;
      pushLink(links, seen, topo, a, b, 'ib', links.length, 0.5);
    }
  }
  return links;
}

/** Generates the canonical physical links for a topology. Cached per id. */
const linkCache = new Map<TopologyId, LinkTelemetry[]>();

export function generateTopologyLinks(topoOrId: TopologySpec | TopologyId): LinkTelemetry[] {
  const topo = typeof topoOrId === 'string' ? getTopology(topoOrId) : topoOrId;
  const cached = linkCache.get(topo.id);
  if (cached) return cached.map((l) => ({ ...l }));
  let links: LinkTelemetry[];
  switch (topo.kind) {
    case 'nvl72':
      links = buildNvl72Links(topo);
      break;
    case 'torus3d':
    case 'torus2d':
      links = buildTorusLinks(topo);
      break;
    case 'dragonfly':
      links = buildDragonflyLinks(topo);
      break;
    case 'fattree':
      links = buildFatTreeLinks(topo);
      break;
    default:
      links = buildTorusLinks(topo);
  }
  linkCache.set(topo.id, links);
  return links.map((l) => ({ ...l }));
}

/** Deterministic device coordinates in 3D world space for the studio renderer. */
export function topologyDevicePositions(topo: TopologySpec): [number, number, number][] {
  const out: [number, number, number][] = [];
  const spacing = 2.2;
  if (topo.kind === 'nvl72') {
    const trays = topo.dims[0];
    const perTray = topo.dims[1];
    for (let t = 0; t < trays; t++) {
      for (let i = 0; i < perTray; i++) {
        const rack = Math.floor(t / 6);
        const slot = t % 6;
        const x = (i - (perTray - 1) / 2) * 1.45 + (rack - 1) * 7.2;
        const y = (2 - slot) * 1.65 + 1.4;
        const z = (rack - 1) * 1.6;
        out.push([x, y, z]);
      }
    }
    return out;
  }
  if (topo.kind === 'torus3d' || topo.kind === 'dragonfly') {
    const [nx, ny, nz] = topo.dims.length === 3 ? topo.dims : [4, 4, topo.chips / 16];
    const span = Math.max(nx, ny, nz) * spacing * 0.78;
    const scale = Math.max(0.72, Math.min(1.1, 8 / Math.max(nx, ny, nz)));
    for (let z = 0; z < nz; z++) {
      for (let y = 0; y < ny; y++) {
        for (let x = 0; x < nx; x++) {
          out.push([
            (x - (nx - 1) / 2) * spacing * scale,
            (y - (ny - 1) / 2) * spacing * scale,
            (z - (nz - 1) / 2) * spacing * scale,
          ]);
        }
      }
    }
    void span;
    return out;
  }
  if (topo.kind === 'torus2d') {
    const [nx, ny] = topo.dims;
    for (let y = 0; y < ny; y++) {
      for (let x = 0; x < nx; x++) {
        out.push([(x - (nx - 1) / 2) * 1.5, 0.8, (y - (ny - 1) / 2) * 1.5]);
      }
    }
    return out;
  }
  // Fat-tree: layered pods.
  const groups = topo.chips / 4;
  for (let g = 0; g < groups; g++) {
    for (let i = 0; i < 4; i++) {
      const pod = Math.floor(g / 4);
      const leaf = g % 4;
      const x = (pod - 1.5) * 4.4 + (i - 1.5) * 0.85;
      const y = 1.2 + leaf * 0.5 - (i % 2) * 0.4;
      const z = (leaf - 1.5) * 2.2 + (pod - 1.5) * 0.9;
      out.push([x, y, z]);
    }
  }
  return out;
}

/* SHARDCRAFT TypeScript contracts shared by the landing page, offline engine,
 * REST/WebSocket client, and 3D Studio cockpit. All numeric fields are in the
 * units documented on each interface. */

export type DType = 'FP32' | 'BF16' | 'FP16' | 'FP8' | 'FP4';

export type TensorRole =
  | 'weight'
  | 'activation'
  | 'kv_cache'
  | 'gradient'
  | 'logits'
  | 'expert'
  | 'optimizer';

export interface MeshAxis {
  name: string;
  size: number;
}

/** A logical N-D device mesh such as data=4 x tensor=8 x pipeline=2. */
export interface DeviceMesh {
  name: string;
  axes: MeshAxis[];
  shape: number[];
  devices: number;
}

/** Per-dimension sharding. Keys are tensor dimension indices ("0", "1", ...). */
export interface TensorSharding {
  axes: Record<string, string[]>;
  unreduced?: string[];
}

export interface TensorNode {
  name: string;
  shape: number[];
  dtype: DType;
  role: TensorRole;
  bytes: number;
  sharding: TensorSharding;
  producer?: string;
  consumers?: string[];
}

export type OpKind =
  | 'dot_general'
  | 'convolution'
  | 'elementwise'
  | 'reduce'
  | 'transpose'
  | 'reshape'
  | 'broadcast_in_dim'
  | 'gather'
  | 'scatter'
  | 'moe_router'
  | 'flash_attention'
  | 'layer_norm'
  | 'softmax'
  | 'all_reduce'
  | 'all_gather'
  | 'reduce_scatter'
  | 'all_to_all'
  | 'collective_permute'
  | 'custom_call';

export interface GraphOp {
  id: string;
  kind: OpKind;
  name: string;
  inputs: string[];
  outputs: string[];
  flops: number;
  bytes: number;
  stream: 'compute' | 'collective' | 'memory';
  notes?: string;
}

export interface ShardyDirective {
  kind: 'constraint' | 'group' | 'barrier' | 'manual' | 'reshard';
  target: string;
  detail: string;
}

export interface ComputationGraph {
  name: string;
  mesh: DeviceMesh;
  tensors: Record<string, TensorNode>;
  ops: GraphOp[];
  directives: ShardyDirective[];
  source: string;
}

/* ------------------------------------------------------------------ */
/* Shardy propagation contracts                                        */
/* ------------------------------------------------------------------ */

export interface ShardyResolution {
  tensor: string;
  dim: number;
  axes: string[];
  rule: string;
  reason: string;
}

export interface ShardyRound {
  id: number;
  name: string;
  priority: number;
  axes: string[];
  iterations: number;
  changes: number;
  converged: boolean;
  resolutions: ShardyResolution[];
}

export interface ShardyStep {
  id: number;
  iteration: number;
  roundId: number;
  roundName: string;
  tensor: string;
  dim: number;
  from: string[];
  to: string[];
  direction: 'forward' | 'backward' | 'group' | 'conflict';
  rule: string;
  reason: string;
  barrierBlocked: boolean;
}

export interface ShardingDiffEntry {
  tensor: string;
  role: TensorRole;
  beforeAxes: string[];
  afterAxes: string[];
  beforeBytes: number;
  afterBytes: number;
  changed: boolean;
}

export interface ShardyResult {
  shardings: Record<string, TensorSharding>;
  rounds: ShardyRound[];
  steps: ShardyStep[];
  diffs: ShardingDiffEntry[];
  iterations: number;
  converged: boolean;
  totalChanges: number;
  barrierBlocked: number;
  unreduced: string[];
}

/* ------------------------------------------------------------------ */
/* Topology & hardware contracts                                       */
/* ------------------------------------------------------------------ */

export type TopologyId =
  | 'nvl72'
  | 'ironwood-64'
  | 'ironwood-128'
  | 'ironwood-256'
  | 'torus-64'
  | 'dragonfly-64'
  | 'fattree-64';

export type TopologyKind = 'nvl72' | 'torus3d' | 'torus2d' | 'dragonfly' | 'fattree';

export type LinkKind = 'nvlink' | 'ici' | 'optical' | 'ib' | 'wrap' | 'pcie';

export interface TopologySpec {
  id: TopologyId;
  name: string;
  shortName: string;
  kind: TopologyKind;
  vendor: 'NVIDIA' | 'Google' | 'Open';
  chips: number;
  chipLabel: string;
  dims: number[];
  linkKind: LinkKind;
  bandwidthGBs: number;
  latencyNs: number;
  hbmGB: number;
  peakTflops: number;
  aggregateBandwidth: string;
  description: string;
  wrap: boolean;
  hasNVSwitch?: boolean;
  oversubscription?: number;
  hardwareName: string;
}

export interface HardwareProfile {
  id: string;
  name: string;
  vendor: string;
  hbmGB: number;
  hbmBandwidthGBs: number;
  peakTflops: number;
  interconnect: string;
  interconnectGBs: number;
  note: string;
}

export interface LinkTelemetry {
  id: string;
  src: string;
  dst: string;
  srcIndex: number;
  dstIndex: number;
  kind: LinkKind;
  bandwidthGBs: number;
  latencyNs: number;
  utilization: number;
  congestion: number;
  status: 'healthy' | 'congested' | 'throttled' | 'down';
  fault?: string;
}

/* ------------------------------------------------------------------ */
/* Collective routing contracts                                        */
/* ------------------------------------------------------------------ */

export type CollectiveKind =
  | 'AllReduce'
  | 'AllGather'
  | 'ReduceScatter'
  | 'AllToAll'
  | 'CollectivePermute';

export type CollectiveAlgorithm =
  | 'auto'
  | 'ring'
  | 'halving-doubling'
  | 'double-binary-tree'
  | 'nvls'
  | 'pat'
  | 'pairwise-alltoall'
  | 'hierarchical-alltoall';

export type CollectiveStatus = 'optimal' | 'bottleneck' | 'congested';

export interface CollectiveOp {
  id: string;
  name: string;
  kind: CollectiveKind;
  algorithm: CollectiveAlgorithm;
  tensor: string;
  axes: string[];
  bytes: number;
  ranks: number;
  startMs: number;
  durationMs: number;
  exposedMs: number;
  overlapPct: number;
  bandwidthGBs: number;
  status: CollectiveStatus;
  linkIds: string[];
  criticalPath: boolean;
}

export interface CollectivePlanSummary {
  algorithm: CollectiveAlgorithm;
  label: string;
  steps: number;
  busFactor: number;
  predictedMs: number;
  note: string;
}

/* ------------------------------------------------------------------ */
/* Gantt & packet contracts                                            */
/* ------------------------------------------------------------------ */

export type GanttStream = 'compute' | 'collective' | 'exposed' | 'bubble';

export interface GanttTask {
  id: string;
  rank: number;
  label: string;
  stream: GanttStream;
  startMs: number;
  durationMs: number;
  collectiveId?: string;
  severity?: 'normal' | 'warning' | 'critical';
  exposed?: boolean;
}

export interface GanttData {
  ranks: number[];
  tasks: GanttTask[];
  stepMs: number;
  bubbles: { rank: number; startMs: number; durationMs: number; cause: string }[];
  exposedWindows: { startMs: number; durationMs: number; collectiveId: string }[];
}

export interface PacketPath {
  id: string;
  collectiveId: string;
  kind: CollectiveKind;
  color: string;
  linkIds: string[];
  nodeIds: string[];
  startMs: number;
  durationMs: number;
  bytes: number;
  intensity: number;
}

export interface PacketPosition {
  pathId: string;
  collectiveId: string;
  kind: CollectiveKind;
  color: string;
  linkIndex: number;
  linkId: string;
  /** 0..1 along the current link. */
  tOnLink: number;
  srcNode: string;
  dstNode: string;
  progress: number;
  intensity: number;
}

export interface PacketFrame {
  timeMs: number;
  packets: PacketPosition[];
}

export interface PacketPlayback {
  paths: PacketPath[];
  frames: PacketFrame[];
  durationMs: number;
  fps: number;
}

/* ------------------------------------------------------------------ */
/* Telemetry, chaos & simulation results                               */
/* ------------------------------------------------------------------ */

export interface UtilizationPoint {
  timeMs: number;
  utilization: number;
  exposedComm: number;
  overlap: number;
  bandwidthGBs: number;
  peakLinkUtilization: number;
}

export type ChaosPresetId =
  | 'none'
  | 'straggler'
  | 'thermal-throttle'
  | 'link-failure'
  | 'moe-hot-expert';

export interface ChaosConfig {
  straggler: boolean;
  stragglerRank: number;
  stragglerFactor: number;
  thermalThrottle: boolean;
  thermalFactor: number;
  linkFailure: boolean;
  failedLinkId: string;
  degradedLink: boolean;
  degradedLinkId: string;
  linkThrottle: number;
  killedRail: boolean;
  moeSkew: number;
}

export interface FaultSpec {
  id: string;
  kind: 'straggler' | 'thermal_throttle' | 'link_failure' | 'link_throttle' | 'moe_hot_expert';
  target: string;
  rank?: number;
  factor: number;
  delayNs: number;
  description: string;
}

export interface ChaosImpact {
  active: boolean;
  preset: ChaosPresetId;
  faults: FaultSpec[];
  mfuBefore: number;
  mfuAfter: number;
  stepBeforeMs: number;
  stepAfterMs: number;
  barrierBubbleNs: number;
  cascadingRanks: number[];
  bubbles: { rank: number; stallNs: number; cause: string; cascaded: boolean }[];
  hotExpertPct?: number;
}

export interface SimulationSummary {
  topology: string;
  mesh: string;
  ranks: number;
  ops: number;
  collectives: number;
  stepMs: number;
  computeMs: number;
  exposedCommMs: number;
  overlapMs: number;
  collectiveTotalNs: number;
  mfu: number;
  hfu: number;
  effectiveTflops: number;
  peakTflops: number;
  peakHbmGB: number;
  hbmCapacityGB: number;
  barrierBubbleNs: number;
  pipelineBubblePct: number;
  chaosFaults: number;
}

export interface EfficiencyBreakdown {
  computeUtil: number;
  commOverlap: number;
  linkHeadroom: number;
  memoryHeadroom: number;
}

export interface BeforeAfterMetrics {
  naiveMfu: number;
  optimizedMfu: number;
  naiveStepMs: number;
  optimizedStepMs: number;
  naiveExposedCommMs: number;
  optimizedExposedCommMs: number;
  naiveCongestedLinks: number;
  optimizedCongestedLinks: number;
}

export interface HbmBreakdown {
  weightsGB: number;
  activationsGB: number;
  kvCacheGB: number;
  optimizerGB: number;
  capacityGB: number;
  peakGB: number;
  oom: boolean;
  perRank: { rank: number; weightsGB: number; activationsGB: number; kvCacheGB: number; optimizerGB: number }[];
}

export interface ParetoRun {
  name: string;
  algorithm: CollectiveAlgorithm;
  label: string;
  stepMs: number;
  mfu: number;
  exposedCommMs: number;
  collectiveMs: number;
  source: 'measured' | 'projected';
  best?: boolean;
}

export interface SimulationResult {
  id: string;
  presetId: string;
  topologyId: TopologyId;
  algorithm: CollectiveAlgorithm;
  timestamp: number;
  mode: 'offline' | 'live';
  graph: ComputationGraph;
  shardy: ShardyResult;
  summary: SimulationSummary;
  breakdown: EfficiencyBreakdown;
  beforeAfter: BeforeAfterMetrics;
  hbm: HbmBreakdown;
  links: LinkTelemetry[];
  collectives: CollectiveOp[];
  gantt: GanttData;
  playback: PacketPlayback;
  utilizationSeries: UtilizationPoint[];
  chaos: ChaosImpact;
  pareto: ParetoRun[];
  scorecard: string;
  perfetto?: Record<string, unknown>;
  activeAxes: string[];
  disabledAxes: string[];
}

/* ------------------------------------------------------------------ */
/* Workload catalog contracts                                          */
/* ------------------------------------------------------------------ */

export type PresetCategory =
  | 'Training'
  | 'MoE'
  | 'Long Context'
  | 'Memory Bound'
  | 'Inference'
  | 'Scientific'
  | 'Playground';

export interface PresetTensorDef {
  name: string;
  shape: number[];
  dtype: DType;
  role: TensorRole;
  preferredAxes?: Record<string, string[]>;
}

export interface PresetOpDef {
  id: string;
  kind: OpKind;
  name: string;
  inputs: string[];
  outputs: string[];
  flops: number;
  bytes: number;
  stream?: 'compute' | 'collective' | 'memory';
  notes?: string;
}

export interface WorkloadPreset {
  id: string;
  name: string;
  shortName: string;
  category: PresetCategory;
  tagline: string;
  description: string;
  topology: TopologyId;
  algorithm: CollectiveAlgorithm;
  mesh: DeviceMesh;
  naiveMfu: number;
  optimizedMfu: number;
  naiveStepMs: number;
  optimizedStepMs: number;
  targetMfuRange: [number, number];
  expectedGain: string;
  tags: string[];
  source: string;
  tensors: PresetTensorDef[];
  ops: PresetOpDef[];
  collectiveSpecs: {
    name: string;
    kind: CollectiveKind;
    tensor: string;
    axes: string[];
    bytes: number;
    preferredAlgorithm?: CollectiveAlgorithm;
  }[];
  hbm: {
    weightsGB: number;
    activationsGB: number;
    kvCacheGB: number;
    optimizerGB: number;
  };
  moeSkew?: number;
  stageLabel?: string;
  params?: string;
  sequenceLength?: number;
  batchSize?: number;
  accent?: string;
}

/* ------------------------------------------------------------------ */
/* REST / WebSocket contracts                                          */
/* ------------------------------------------------------------------ */

export interface RunRequest {
  preset?: string;
  source?: string;
  topology?: string;
  algorithm?: string;
  algo?: string;
  hardware_profile?: string;
  chaos_preset?: string;
  chaos?: string | Partial<ChaosConfig>;
  seed?: number;
  auto_shard?: boolean;
  frames?: number;
  axis_toggles?: Record<string, boolean>;
}

export interface ApiErrorShape {
  error: {
    code: string;
    message: string;
    details?: unknown;
  };
  path?: string;
}

export interface ConnectionStatus {
  mode: 'offline' | 'live' | 'connecting';
  wsConnected: boolean;
  apiReachable: boolean;
  lastChecked?: number;
  message?: string;
}

export type WsServerMessage =
  | { type: 'hello'; service: string; protocol: number; presets: string[] }
  | { type: 'start'; preset: string; topology: string; algorithm: string; chaos_preset?: string }
  | { type: 'summary'; summary: unknown; metrics: unknown; collectives: number; faults: FaultSpec[] }
  | { type: 'packet'; collective_id: string; op_kind: string; algorithm: string; duration_ns: number; frame: unknown }
  | { type: 'telemetry'; telemetry: unknown; links: unknown[]; utilization_series: unknown[]; barrier: unknown }
  | { type: 'chaos_update'; faults: FaultSpec[]; summary: unknown; barrier: unknown }
  | { type: 'chaos_broadcast'; faults: FaultSpec[]; summary: unknown }
  | { type: 'complete'; summary: unknown; metrics: unknown; scorecard: string; perfetto_bytes: number; frames: number }
  | { type: 'pong'; message?: string; time: string }
  | { type: 'error'; error: string };

export interface StudioAxisToggleState {
  disabled: string[];
  enabled: string[];
}

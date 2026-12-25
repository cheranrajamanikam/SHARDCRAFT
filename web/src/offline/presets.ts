import type {
  CollectiveAlgorithm,
  CollectiveKind,
  DeviceMesh,
  PresetCategory,
  PresetOpDef,
  PresetTensorDef,
  TopologyId,
  WorkloadPreset,
} from '../types';

function makeMesh(name: string, axes: [string, number][]): DeviceMesh {
  const shape = axes.map(([, size]) => size);
  return {
    name,
    axes: axes.map(([axisName, size]) => ({ name: axisName, size })),
    shape,
    devices: shape.reduce((a, b) => a * b, 1),
  };
}

function tensor(
  name: string,
  shape: number[],
  dtype: PresetTensorDef['dtype'],
  role: PresetTensorDef['role'],
  preferredAxes: Record<string, string[]>,
): PresetTensorDef {
  return { name, shape, dtype, role, preferredAxes };
}

function op(
  id: string,
  kind: PresetOpDef['kind'],
  name: string,
  inputs: string[],
  outputs: string[],
  flops: number,
  bytes: number,
  stream: PresetOpDef['stream'] = 'compute',
  notes?: string,
): PresetOpDef {
  return { id, kind, name, inputs, outputs, flops, bytes, stream, notes };
}

function normalizeAlgo(input: string | undefined): CollectiveAlgorithm {
  switch ((input ?? 'auto').trim().toLowerCase()) {
    case 'pat':
    case 'pat-allreduce':
      return 'pat';
    case 'ring':
    case 'ring-allreduce':
      return 'ring';
    case 'nvls':
      return 'nvls';
    case 'halving-doubling':
      return 'halving-doubling';
    case 'double-binary-tree':
      return 'double-binary-tree';
    case 'pairwise-alltoall':
      return 'pairwise-alltoall';
    case 'hierarchical-alltoall':
      return 'hierarchical-alltoall';
    default:
      return 'auto';
  }
}

type PresetCollectiveSpec = Omit<
  WorkloadPreset['collectiveSpecs'][number],
  'preferredAlgorithm'
> & { preferredAlgorithm?: string };

function collective(
  name: string,
  kind: CollectiveKind,
  tensorName: string,
  axes: string[],
  bytes: number,
  preferredAlgorithm?: string,
): PresetCollectiveSpec {
  return { name, kind, tensor: tensorName, axes, bytes, preferredAlgorithm };
}

interface PresetInput {
  id: string;
  name: string;
  shortName: string;
  category: PresetCategory;
  tagline: string;
  description: string;
  topology: TopologyId;
  algorithm: string;
  mesh: DeviceMesh;
  naiveMfu: number;
  optimizedMfu: number;
  naiveStepMs: number;
  optimizedStepMs: number;
  expectedGain: string;
  tags: string[];
  source: string;
  tensors: PresetTensorDef[];
  ops: PresetOpDef[];
  collectives: PresetCollectiveSpec[];
  hbm: WorkloadPreset['hbm'];
  moeSkew?: number;
  params?: string;
  sequenceLength?: number;
  batchSize?: number;
  accent?: string;
}

function buildPreset(p: PresetInput): WorkloadPreset {
  const { collectives, ...rest } = p;
  return {
    ...rest,
    algorithm: normalizeAlgo(p.algorithm),
    collectiveSpecs: collectives.map((c) => ({
      ...c,
      preferredAlgorithm: c.preferredAlgorithm ? normalizeAlgo(c.preferredAlgorithm) : undefined,
    })),
    targetMfuRange: [Math.max(0.05, p.optimizedMfu - 0.16), Math.min(0.95, p.optimizedMfu + 0.14)],
    stageLabel: p.category,
  };
}

export const PRESETS: WorkloadPreset[] = [
  buildPreset({
    id: 'llama-405b',
    name: 'Llama-405B 3D-Parallel Transformer',
    shortName: 'Llama-405B',
    category: 'Training',
    tagline: 'DP + TP + PP 3D parallelism across a GB300 NVL72 rack',
    description:
      'A 405B-parameter dense Transformer block sharded across data=2, tensor=4, and pipeline=2. Shardy propagates batch sharding through attention, contracts tensor axes on the MLP weights, and synthesizes only boundary AllReduces.',
    topology: 'nvl72',
    algorithm: 'pat-allreduce',
    mesh: makeMesh('llama-3d', [
      ['data', 2],
      ['tensor', 4],
      ['pipeline', 2],
    ]),
    naiveMfu: 0.314,
    optimizedMfu: 0.682,
    naiveStepMs: 1.84,
    optimizedStepMs: 0.85,
    expectedGain: '+117% MFU · 2.16x faster step',
    tags: ['3d-parallel', 'transformer', 'dense', 'pat', 'flagship'],
    params: '405B',
    sequenceLength: 8192,
    batchSize: 64,
    tensors: [
      tensor('hidden', [64, 8192, 16384], 'BF16', 'activation', { '0': ['data'], '1': ['tensor'] }),
      tensor('qkv_w', [16384, 49152], 'BF16', 'weight', { '0': ['tensor'] }),
      tensor('attn_out', [64, 8192, 16384], 'BF16', 'activation', { '0': ['data'], '2': ['tensor'] }),
      tensor('mlp_w1', [16384, 53248], 'BF16', 'weight', { '0': ['tensor'] }),
      tensor('mlp_act', [64, 8192, 53248], 'BF16', 'activation', { '0': ['data'], '2': ['tensor'] }),
      tensor('mlp_w2', [53248, 16384], 'BF16', 'weight', { '0': ['tensor'] }),
      tensor('block_out', [64, 8192, 16384], 'BF16', 'activation', { '0': ['data'], '1': ['tensor'] }),
    ],
    ops: [
      op('qkv_proj', 'dot_general', 'qkv_proj', ['hidden', 'qkv_w'], ['qkv'], 4.4e14, 3.6e9, 'compute', 'TP contracting dim'),
      op('flash_attn', 'flash_attention', 'flash_attention', ['qkv'], ['attn_out'], 6.8e14, 4.2e9, 'compute', 'sequence x head parallel'),
      op('o_proj', 'dot_general', 'o_proj', ['attn_out', 'qkv_w'], ['hidden'], 2.2e14, 2.1e9, 'compute'),
      op('mlp_up', 'dot_general', 'mlp_up', ['hidden', 'mlp_w1'], ['mlp_act'], 8.8e14, 4.8e9, 'compute'),
      op('mlp_gelu', 'elementwise', 'gelu', ['mlp_act'], ['mlp_act'], 1.8e13, 3.9e9, 'compute'),
      op('mlp_down', 'dot_general', 'mlp_down', ['mlp_act', 'mlp_w2'], ['block_out'], 8.8e14, 4.6e9, 'compute'),
    ],
    collectives: [
      collective('allreduce_attn', 'AllReduce', 'attn_out', ['tensor'], 512 << 20),
      collective('allreduce_mlp', 'AllReduce', 'block_out', ['tensor'], 512 << 20),
      collective('allgather_pp', 'AllGather', 'hidden', ['pipeline'], 384 << 20),
    ],
    hbm: { weightsGB: 142.6, activationsGB: 38.4, kvCacheGB: 22.8, optimizerGB: 0.9 },
    source: `sdy.mesh @llama_3d = <["data"=2, "tensor"=4, "pipeline"=2]>

#sdy.sharding = #sdy.sharding<@llama_3d, [{"data"}, {"tensor"}]>

func.func @llama_block(%x: tensor<64x8192x16384xbf16>, %w1: tensor<16384x53248xbf16>) -> tensor<64x8192x16384xbf16> {
  %qkv = stablehlo.dot_general %x, %w1 {name = "qkv_proj", contracting = [2]} : (tensor<64x8192x16384xbf16>, tensor<16384x53248xbf16>) -> tensor<64x8192x49152xbf16>
  %attn = stablehlo.flash_attention %qkv {name = "flash_attention", num_heads = 128} : (tensor<64x8192x49152xbf16>) -> tensor<64x8192x16384xbf16>
  sdy.sharding_constraint %attn, sharding=#sdy.sharding<@llama_3d, [{"data"}, {"tensor"}]>
  %mlp = stablehlo.dot_general %attn, %w1 {name = "mlp_up"} : (tensor<64x8192x16384xbf16>, tensor<16384x53248xbf16>) -> tensor<64x8192x53248xbf16>
  %out = stablehlo.dot_general %mlp, %w1 {name = "mlp_down"} : (tensor<64x8192x53248xbf16>, tensor<16384x53248xbf16>) -> tensor<64x8192x16384xbf16>
  return %out : tensor<64x8192x16384xbf16>
}`,
  }),
  buildPreset({
    id: 'deepseek-moe',
    name: 'DeepSeek-V3 MoE 671B Expert-Parallel',
    shortName: 'DeepSeek-V3 MoE',
    category: 'MoE',
    tagline: '671B sparse MoE with All-to-All expert dispatch on NVL72',
    description:
      '256 routed experts and shared experts sharded across expert=4 with data=2. Token routing is propagated through moe_router and converted into minimal All-to-All dispatch/combine collectives.',
    topology: 'nvl72',
    algorithm: 'pairwise-alltoall',
    mesh: makeMesh('deepseek-ep', [
      ['data', 2],
      ['expert', 4],
    ]),
    naiveMfu: 0.276,
    optimizedMfu: 0.618,
    naiveStepMs: 2.31,
    optimizedStepMs: 1.12,
    expectedGain: '+124% MFU · 2.06x faster step',
    tags: ['moe', 'expert-parallel', 'all-to-all', '671b', 'flagship'],
    params: '671B (37B active)',
    sequenceLength: 4096,
    batchSize: 32,
    tensors: [
      tensor('tokens', [32, 4096, 7168], 'FP8', 'activation', { '0': ['data'] }),
      tensor('router_w', [7168, 256], 'BF16', 'weight', { '0': ['data'] }),
      tensor('expert_w1', [256, 7168, 2048], 'FP8', 'expert', { '0': ['expert'] }),
      tensor('expert_w2', [256, 2048, 7168], 'FP8', 'expert', { '0': ['expert'] }),
      tensor('expert_out', [32, 4096, 7168], 'FP8', 'activation', { '0': ['data'] }),
      tensor('combined', [32, 4096, 7168], 'FP8', 'activation', { '0': ['data'] }),
    ],
    ops: [
      op('router', 'moe_router', 'router', ['tokens', 'router_w'], ['routing'], 1.2e12, 1.4e9, 'compute', 'top-8 gate'),
      op('dispatch', 'all_to_all', 'dispatch', ['tokens'], ['dispatched'], 0, 768 << 20, 'collective', 'expert parallel'),
      op('moe_expert_ffn', 'dot_general', 'moe_expert_ffn', ['dispatched', 'expert_w1', 'expert_w2'], ['expert_out'], 4.2e14, 3.8e9, 'compute'),
      op('combine_copy', 'all_to_all', 'combine', ['expert_out'], ['combined'], 0, 768 << 20, 'collective', 'expert parallel'),
    ],
    collectives: [
      collective('dispatch_logits', 'AllToAll', 'tokens', ['expert'], 128 << 20, 'pairwise-alltoall'),
      collective('dispatch_tokens', 'AllToAll', 'tokens', ['expert'], 512 << 20, 'pairwise-alltoall'),
      collective('combine_expert_out', 'AllToAll', 'expert_out', ['expert'], 512 << 20, 'pairwise-alltoall'),
    ],
    hbm: { weightsGB: 186.4, activationsGB: 44.2, kvCacheGB: 12.6, optimizerGB: 1.2 },
    source: `sdy.mesh @deepseek_ep = <["data"=2, "expert"=4]>

#sdy.sharding = #sdy.sharding<@deepseek_ep, [{"data"}]>
#sdy.sharding.expert = #sdy.sharding<@deepseek_ep, [{"expert"}]>

func.func @moe_layer(%tokens: tensor<32x4096x7168xfp8>, %w1: tensor<256x7168x2048xfp8>) -> tensor<32x4096x7168xfp8> {
  %routing = stablehlo.moe_router %tokens {name = "router", top_k = 8, num_experts = 256} : (tensor<32x4096x7168xfp8>) -> tensor<32x4096x8xidx>
  %dispatched = sdy.all_to_all "expert" %tokens, out_sharding=#sdy.sharding<@deepseek_ep, [{"expert"}]> : tensor<32x4096x7168xfp8>
  %expert_out = stablehlo.dot_general %dispatched, %w1 {name = "moe_expert_ffn"} : (tensor<32x4096x7168xfp8>, tensor<256x7168x2048xfp8>) -> tensor<32x4096x7168xfp8>
  %combined = sdy.all_to_all "expert" %expert_out, out_sharding=#sdy.sharding<@deepseek_ep, [{"data"}]> : tensor<32x4096x7168xfp8>
  return %combined : tensor<32x4096x7168xfp8>
}`,
  }),
  buildPreset({
    id: 'long-context-ring',
    name: '1M-Context Ring-Attention Context Parallelism',
    shortName: '1M-Context Ring',
    category: 'Long Context',
    tagline: '1,048,576-token context sharded across ring-attention devices',
    description:
      'A 1M-token context window split across context=4 with data=2. FlashAttention blocks rotate K/V tiles around a ring while Q stays local, overlapping AllGather with softmax rescaling.',
    topology: 'nvl72',
    algorithm: 'ring-allreduce',
    mesh: makeMesh('ring-context', [
      ['data', 2],
      ['context', 4],
    ]),
    naiveMfu: 0.249,
    optimizedMfu: 0.584,
    naiveStepMs: 2.92,
    optimizedStepMs: 1.48,
    expectedGain: '+134% MFU · 1.97x faster step',
    tags: ['long-context', 'ring-attention', 'context-parallel', '1m-tokens'],
    params: '70B',
    sequenceLength: 1048576,
    batchSize: 4,
    tensors: [
      tensor('q', [4, 1048576, 8192], 'BF16', 'activation', { '0': ['data'], '1': ['context'] }),
      tensor('k', [4, 1048576, 8192], 'BF16', 'activation', { '1': ['context'] }),
      tensor('v', [4, 1048576, 8192], 'BF16', 'activation', { '1': ['context'] }),
      tensor('kv_cache', [4, 1048576, 8192], 'FP8', 'kv_cache', { '1': ['context'] }),
      tensor('attn_out', [4, 1048576, 8192], 'BF16', 'activation', { '0': ['data'], '1': ['context'] }),
    ],
    ops: [
      op('qkv_proj', 'dot_general', 'qkv_proj', ['q', 'k', 'v'], ['q', 'k', 'v'], 3.1e14, 2.8e9, 'compute'),
      op('ring_flash_attention', 'flash_attention', 'ring_flash_attention', ['q', 'k', 'v'], ['attn_out'], 9.6e14, 5.6e9, 'compute', 'ring rotation over context axis'),
      op('softmax_rescale', 'softmax', 'online_softmax', ['attn_out'], ['attn_out'], 2.4e13, 1.9e9, 'compute'),
      op('o_proj', 'dot_general', 'o_proj', ['attn_out', 'q'], ['out'], 2.1e14, 2.2e9, 'compute'),
    ],
    collectives: [
      collective('ring_kv_allgather', 'AllGather', 'k', ['context'], 384 << 20, 'ring-allreduce'),
      collective('ring_kv_reducescatter', 'ReduceScatter', 'attn_out', ['context'], 256 << 20, 'ring-allreduce'),
      collective('ring_softmax_merge', 'AllReduce', 'attn_out', ['context'], 192 << 20, 'ring-allreduce'),
    ],
    hbm: { weightsGB: 86.2, activationsGB: 62.4, kvCacheGB: 98.6, optimizerGB: 0.4 },
    source: `sdy.mesh @ring_ctx = <["data"=2, "context"=4]>

#sdy.sharding = #sdy.sharding<@ring_ctx, [{"data"}, {"context"}]>

func.func @ring_attention(%q: tensor<4x1048576x8192xbf16>, %k: tensor<4x1048576x8192xbf16>, %v: tensor<4x1048576x8192xbf16>) -> tensor<4x1048576x8192xbf16> {
  %k_shard = sdy.all_gather "context" %k, out_sharding=#sdy.sharding<@ring_ctx, [{"data"}, {"context"}]> : tensor<4x1048576x8192xbf16>
  %out = stablehlo.flash_attention %q, %k_shard, %v {name = "ring_flash_attention", ring = true, causal = true} : (tensor<4x1048576x8192xbf16>, tensor<4x1048576x8192xbf16>, tensor<4x1048576x8192xbf16>) -> tensor<4x1048576x8192xbf16>
  %merged = sdy.reduce_scatter "context" %out : tensor<4x1048576x8192xbf16>
  sdy.sharding_constraint %merged, sharding=#sdy.sharding<@ring_ctx, [{"data"}, {"context"}]>
  return %merged : tensor<4x1048576x8192xbf16>
}`,
  }),
  buildPreset({
    id: 'fsdp-zero3',
    name: 'FSDP / ZeRO-3 AllGather + ReduceScatter',
    shortName: 'FSDP / ZeRO-3',
    category: 'Memory Bound',
    tagline: 'Memory-bound parameter sharding with fused AllGather + ReduceScatter',
    description:
      'Weights, gradients, and optimizer states are sharded across zero=4 with data=2. Shardy emits per-layer AllGather before compute and ReduceScatter after backward, keeping peak HBM below the OOM threshold.',
    topology: 'nvl72',
    algorithm: 'ring-allreduce',
    mesh: makeMesh('fsdp-mesh', [
      ['data', 2],
      ['zero', 4],
    ]),
    naiveMfu: 0.221,
    optimizedMfu: 0.542,
    naiveStepMs: 2.86,
    optimizedStepMs: 1.31,
    expectedGain: '+145% MFU · 2.18x faster step',
    tags: ['fsdp', 'zero-3', 'allgather', 'reducescatter', 'memory-bound'],
    params: '70B',
    sequenceLength: 4096,
    batchSize: 128,
    tensors: [
      tensor('x', [128, 4096, 8192], 'BF16', 'activation', { '0': ['data'] }),
      tensor('w1', [8192, 28672], 'BF16', 'weight', { '0': ['zero'], '1': ['zero'] }),
      tensor('h', [128, 4096, 28672], 'BF16', 'activation', { '0': ['data'] }),
      tensor('w2', [28672, 8192], 'BF16', 'weight', { '0': ['zero'], '1': ['zero'] }),
      tensor('grad_w1', [8192, 28672], 'BF16', 'gradient', { '0': ['zero'], '1': ['zero'] }),
      tensor('out', [128, 4096, 8192], 'BF16', 'activation', { '0': ['data'] }),
    ],
    ops: [
      op('allgather_w1', 'all_gather', 'allgather_w1', ['w1'], ['w1_full'], 0, 448 << 20, 'collective', 'ZeRO-3 prefetch'),
      op('up_proj', 'dot_general', 'up_proj', ['x', 'w1_full'], ['h'], 2.8e14, 3.1e9, 'compute'),
      op('gelu', 'elementwise', 'gelu', ['h'], ['h'], 8.4e12, 2.4e9, 'compute'),
      op('down_proj', 'dot_general', 'down_proj', ['h', 'w2'], ['out'], 2.8e14, 2.9e9, 'compute'),
      op('reducescatter_grad', 'reduce_scatter', 'reducescatter_grad', ['grad_w1'], ['grad_w1'], 0, 448 << 20, 'collective', 'ZeRO-3 gradient shard'),
    ],
    collectives: [
      collective('fsdp_allgather_w1', 'AllGather', 'w1', ['zero'], 448 << 20, 'ring-allreduce'),
      collective('fsdp_allgather_w2', 'AllGather', 'w2', ['zero'], 448 << 20, 'ring-allreduce'),
      collective('fsdp_reducescatter_grad', 'ReduceScatter', 'grad_w1', ['zero'], 448 << 20, 'ring-allreduce'),
    ],
    hbm: { weightsGB: 35.4, activationsGB: 48.2, kvCacheGB: 0, optimizerGB: 12.8 },
    source: `sdy.mesh @fsdp = <["data"=2, "zero"=4]>

#sdy.sharding.zero = #sdy.sharding<@fsdp, [{"zero"}, {"zero"}]>
#sdy.sharding.act = #sdy.sharding<@fsdp, [{"data"}]>

func.func @fsdp_block(%x: tensor<128x4096x8192xbf16>, %w1: tensor<8192x28672xbf16>) -> tensor<128x4096x8192xbf16> {
  %w1_full = sdy.all_gather "zero" %w1, out_sharding=#sdy.sharding<@fsdp, []> : tensor<8192x28672xbf16>
  %h = stablehlo.dot_general %x, %w1_full {name = "up_proj"} : (tensor<128x4096x8192xbf16>, tensor<8192x28672xbf16>) -> tensor<128x4096x28672xbf16>
  %a = stablehlo.add %h, %h {name = "gelu"} : (tensor<128x4096x28672xbf16>, tensor<128x4096x28672xbf16>) -> tensor<128x4096x28672xbf16>
  sdy.sharding_constraint %a, sharding=#sdy.sharding.act
  %grad = sdy.reduce_scatter "zero" %h : tensor<128x4096x28672xbf16>
  return %grad : tensor<128x4096x28672xbf16>
}`,
  }),
  buildPreset({
    id: 'megatron-tp8',
    name: 'Megatron-Core TP=8 + Sequence Parallelism',
    shortName: 'Megatron TP=8',
    category: 'Training',
    tagline: 'Tensor=8 NVLink domain with sequence-parallel LayerNorm/MLP',
    description:
      'Eight-way Megatron tensor parallelism paired with sequence parallelism keeps activations sharded between GEMMs. NVLS in-switch reductions collapse AllReduce traffic inside the rack.',
    topology: 'nvl72',
    algorithm: 'nvls',
    mesh: makeMesh('megatron-tp8', [
      ['tensor', 8],
      ['context', 2],
    ]),
    naiveMfu: 0.338,
    optimizedMfu: 0.667,
    naiveStepMs: 1.72,
    optimizedStepMs: 0.94,
    expectedGain: '+97% MFU · 1.83x faster step',
    tags: ['megatron', 'tensor-parallel', 'sequence-parallel', 'nvls', 'nvlink'],
    params: '175B',
    sequenceLength: 4096,
    batchSize: 64,
    tensors: [
      tensor('hidden', [64, 4096, 12288], 'BF16', 'activation', { '0': ['context'], '2': ['tensor'] }),
      tensor('wqkv', [12288, 36864], 'BF16', 'weight', { '1': ['tensor'] }),
      tensor('attn', [64, 4096, 12288], 'BF16', 'activation', { '0': ['context'], '2': ['tensor'] }),
      tensor('wproj', [12288, 12288], 'BF16', 'weight', { '1': ['tensor'] }),
      tensor('wmlp', [12288, 49152], 'BF16', 'weight', { '1': ['tensor'] }),
      tensor('out', [64, 4096, 12288], 'BF16', 'activation', { '0': ['context'], '2': ['tensor'] }),
    ],
    ops: [
      op('qkv_gemm', 'dot_general', 'qkv_gemm', ['hidden', 'wqkv'], ['qkv'], 2.4e14, 1.8e9, 'compute'),
      op('attention_core', 'flash_attention', 'attention_core', ['qkv'], ['attn'], 3.2e14, 2.2e9, 'compute'),
      op('row_parallel_proj', 'dot_general', 'row_parallel_proj', ['attn', 'wproj'], ['hidden'], 2.1e14, 1.6e9, 'compute'),
      op('allreduce_tp', 'all_reduce', 'allreduce_tp', ['hidden'], ['hidden'], 0, 96 << 20, 'collective'),
      op('sequence_parallel_norm', 'layer_norm', 'sequence_parallel_norm', ['hidden'], ['norm'], 8.2e11, 1.1e9, 'compute'),
      op('mlp_up', 'dot_general', 'mlp_up', ['norm', 'wmlp'], ['out'], 5.4e14, 2.4e9, 'compute'),
    ],
    collectives: [
      collective('tp_allreduce_attn', 'AllReduce', 'hidden', ['tensor'], 96 << 20, 'nvls'),
      collective('tp_allreduce_mlp', 'AllReduce', 'out', ['tensor'], 96 << 20, 'nvls'),
      collective('sp_allgather', 'AllGather', 'attn', ['context'], 64 << 20, 'nvls'),
    ],
    hbm: { weightsGB: 118.4, activationsGB: 42.6, kvCacheGB: 18.2, optimizerGB: 0.8 },
    source: `sdy.mesh @megatron = <["tensor"=8, "context"=2]>

#sdy.sharding.tp = #sdy.sharding<@megatron, [{"context"}, {"tensor"}]>

func.func @megatron_layer(%x: tensor<64x4096x12288xbf16>, %wqkv: tensor<12288x36864xbf16>) -> tensor<64x4096x12288xbf16> {
  %qkv = stablehlo.dot_general %x, %wqkv {name = "qkv_gemm"} : (tensor<64x4096x12288xbf16>, tensor<12288x36864xbf16>) -> tensor<64x4096x36864xbf16>
  %attn = stablehlo.flash_attention %qkv {name = "attention_core", sequence_parallel = true} : (tensor<64x4096x36864xbf16>) -> tensor<64x4096x12288xbf16>
  sdy.sharding_constraint %attn, sharding=#sdy.sharding.tp
  %proj = stablehlo.dot_general %attn, %wqkv {name = "row_parallel_proj"} : (tensor<64x4096x12288xbf16>, tensor<12288x36864xbf16>) -> tensor<64x4096x12288xbf16>
  %reduced = sdy.all_reduce "tensor" %proj : tensor<64x4096x12288xbf16>
  return %reduced : tensor<64x4096x12288xbf16>
}`,
  }),
  buildPreset({
    id: 'dualpipe',
    name: 'DualPipe Bidirectional Pipeline Overlap',
    shortName: 'DualPipe PP',
    category: 'Training',
    tagline: 'Bidirectional pipeline schedule hiding PP bubbles behind collectives',
    description:
      'A four-stage pipeline with forward and backward microbatches flowing in opposite directions. DualPipe interleaves stage compute with AllReduce and P2P transfers to shrink pipeline bubbles to near zero.',
    topology: 'nvl72',
    algorithm: 'pat-allreduce',
    mesh: makeMesh('dualpipe-mesh', [
      ['data', 2],
      ['tensor', 2],
      ['pipeline', 4],
    ]),
    naiveMfu: 0.294,
    optimizedMfu: 0.635,
    naiveStepMs: 2.08,
    optimizedStepMs: 1.02,
    expectedGain: '+116% MFU · 2.04x faster step',
    tags: ['dualpipe', 'pipeline-parallel', 'overlap', 'schedule', 'bidirectional'],
    params: '236B',
    sequenceLength: 4096,
    batchSize: 128,
    tensors: [
      tensor('x', [128, 4096, 10240], 'BF16', 'activation', { '0': ['data'], '2': ['tensor'] }),
      tensor('w1', [10240, 30720], 'BF16', 'weight', { '1': ['tensor'] }),
      tensor('h', [128, 4096, 30720], 'BF16', 'activation', { '0': ['data'], '2': ['tensor'] }),
      tensor('w2', [30720, 10240], 'BF16', 'weight', { '1': ['tensor'] }),
      tensor('out', [128, 4096, 10240], 'BF16', 'activation', { '0': ['data'], '2': ['tensor'] }),
    ],
    ops: [
      op('stage0_proj', 'dot_general', 'stage0_proj', ['x', 'w1'], ['h'], 3.4e14, 2.8e9, 'compute', 'pipeline stage 0'),
      op('gelu', 'elementwise', 'gelu', ['h'], ['h'], 1.1e13, 2.1e9, 'compute'),
      op('stage1_proj', 'dot_general', 'stage1_proj', ['h', 'w2'], ['out'], 3.4e14, 2.5e9, 'compute', 'pipeline stage 1'),
      op('allreduce_tp', 'all_reduce', 'allreduce_tp', ['out'], ['out'], 0, 128 << 20, 'collective'),
      op('p2p_forward', 'collective_permute', 'p2p_forward', ['out'], ['stage_next'], 0, 128 << 20, 'collective', 'PP boundary'),
    ],
    collectives: [
      collective('dualpipe_tp_allreduce', 'AllReduce', 'out', ['tensor'], 128 << 20, 'pat-allreduce'),
      collective('dualpipe_pp_permute', 'CollectivePermute', 'out', ['pipeline'], 128 << 20, 'pat-allreduce'),
      collective('dualpipe_dp_allreduce', 'AllReduce', 'x', ['data'], 64 << 20, 'pat-allreduce'),
    ],
    hbm: { weightsGB: 104.8, activationsGB: 52.4, kvCacheGB: 16.4, optimizerGB: 0.7 },
    source: `sdy.mesh @dualpipe = <["data"=2, "tensor"=2, "pipeline"=4]>

#sdy.sharding.tp = #sdy.sharding<@dualpipe, [{"data"}, {"tensor"}]>
sdy.propagation_barrier %stage_boundary, direction = "forward"

func.func @dualpipe_stage(%x: tensor<128x4096x10240xbf16>, %w1: tensor<10240x30720xbf16>) -> tensor<128x4096x10240xbf16> {
  %h = stablehlo.dot_general %x, %w1 {name = "stage0_proj"} : (tensor<128x4096x10240xbf16>, tensor<10240x30720xbf16>) -> tensor<128x4096x30720xbf16>
  %a = stablehlo.add %h, %h {name = "gelu"} : (tensor<128x4096x30720xbf16>, tensor<128x4096x30720xbf16>) -> tensor<128x4096x30720xbf16>
  sdy.sharding_constraint %a, sharding=#sdy.sharding.tp
  %out = sdy.all_reduce "tensor" %a : tensor<128x4096x30720xbf16>
  %next = sdy.collective_permute "pipeline" %out : tensor<128x4096x30720xbf16>
  return %next : tensor<128x4096x30720xbf16>
}`,
  }),
  buildPreset({
    id: 'multimodal-vlm',
    name: 'Multimodal Vision-Language Encoder + LLM',
    shortName: 'Multimodal VLM',
    category: 'Training',
    tagline: 'Heterogeneous vision encoder + LLM with cross-attention fusion',
    description:
      'A ViT vision tower sharded over vision=2 feeds a 3D-parallel LLM (data=2, tensor=4). Cross-attention tokens reshard across the vision-to-language boundary using a single CollectivePermute.',
    topology: 'nvl72',
    algorithm: 'pat-allreduce',
    mesh: makeMesh('vlm-mesh', [
      ['vision', 2],
      ['data', 2],
      ['tensor', 4],
    ]),
    naiveMfu: 0.253,
    optimizedMfu: 0.579,
    naiveStepMs: 2.54,
    optimizedStepMs: 1.26,
    expectedGain: '+129% MFU · 2.02x faster step',
    tags: ['multimodal', 'vision', 'vlm', 'cross-attention', 'heterogeneous'],
    params: '72B',
    sequenceLength: 8192,
    batchSize: 32,
    tensors: [
      tensor('pixels', [32, 576, 3, 1024], 'BF16', 'activation', { '0': ['vision'] }),
      tensor('vision_w', [1024, 4096], 'BF16', 'weight', { '1': ['vision'] }),
      tensor('image_tokens', [32, 576, 4096], 'BF16', 'activation', { '0': ['vision'] }),
      tensor('text_tokens', [32, 8192, 4096], 'BF16', 'activation', { '0': ['data'], '2': ['tensor'] }),
      tensor('fused', [32, 8768, 4096], 'BF16', 'activation', { '0': ['data'], '2': ['tensor'] }),
      tensor('llm_out', [32, 8192, 4096], 'BF16', 'activation', { '0': ['data'], '2': ['tensor'] }),
    ],
    ops: [
      op('vision_patch_embed', 'convolution', 'vision_patch_embed', ['pixels', 'vision_w'], ['image_tokens'], 1.8e14, 1.2e9, 'compute'),
      op('vision_encoder', 'flash_attention', 'vision_encoder', ['image_tokens'], ['image_tokens'], 2.4e14, 1.4e9, 'compute'),
      op('token_permute', 'collective_permute', 'token_permute', ['image_tokens'], ['image_tokens'], 0, 96 << 20, 'collective', 'vision -> language'),
      op('cross_attention', 'flash_attention', 'cross_attention', ['text_tokens', 'image_tokens'], ['fused'], 3.8e14, 2.8e9, 'compute'),
      op('llm_mlp', 'dot_general', 'llm_mlp', ['fused', 'vision_w'], ['llm_out'], 4.4e14, 2.6e9, 'compute'),
    ],
    collectives: [
      collective('vlm_token_permute', 'CollectivePermute', 'image_tokens', ['vision'], 96 << 20, 'pat-allreduce'),
      collective('vlm_tp_allreduce', 'AllReduce', 'fused', ['tensor'], 256 << 20, 'pat-allreduce'),
      collective('vlm_vision_allgather', 'AllGather', 'image_tokens', ['vision'], 64 << 20, 'pat-allreduce'),
    ],
    hbm: { weightsGB: 92.6, activationsGB: 58.4, kvCacheGB: 22.1, optimizerGB: 0.6 },
    source: `sdy.mesh @vlm = <["vision"=2, "data"=2, "tensor"=4]>

#sdy.sharding.vision = #sdy.sharding<@vlm, [{"vision"}]>
#sdy.sharding.text = #sdy.sharding<@vlm, [{"data"}, {"tensor"}]>

func.func @vlm_fusion(%pixels: tensor<32x576x3x1024xbf16>, %text: tensor<32x8192x4096xbf16>) -> tensor<32x8192x4096xbf16> {
  %img = stablehlo.convolution %pixels {name = "vision_patch_embed"} : (tensor<32x576x3x1024xbf16>) -> tensor<32x576x4096xbf16>
  sdy.sharding_constraint %img, sharding=#sdy.sharding.vision
  %moved = sdy.collective_permute "vision" %img : tensor<32x576x4096xbf16>
  %fused = stablehlo.flash_attention %text, %moved {name = "cross_attention"} : (tensor<32x8192x4096xbf16>, tensor<32x576x4096xbf16>) -> tensor<32x8768x4096xbf16>
  %out = stablehlo.dot_general %fused, %text {name = "llm_mlp"} : (tensor<32x8768x4096xbf16>, tensor<32x8192x4096xbf16>) -> tensor<32x8192x4096xbf16>
  return %out : tensor<32x8192x4096xbf16>
}`,
  }),
  buildPreset({
    id: 'fp8-disagg',
    name: 'FP8 Prefill-Decode Disaggregated Inference',
    shortName: 'FP8 Disagg',
    category: 'Inference',
    tagline: 'Separate prefill and decode pools with NVLS KV-cache handoff',
    description:
      'Prefill=2 and decode=2 pools each run tensor=2 FP8 inference. KV cache is transferred once across the disaggregated boundary while NVLS accelerates intra-pool reductions.',
    topology: 'nvl72',
    algorithm: 'nvls',
    mesh: makeMesh('disagg-inference', [
      ['prefill', 2],
      ['decode', 2],
      ['tensor', 2],
    ]),
    naiveMfu: 0.365,
    optimizedMfu: 0.713,
    naiveStepMs: 1.18,
    optimizedStepMs: 0.62,
    expectedGain: '+95% MFU · 1.90x faster step',
    tags: ['fp8', 'inference', 'disaggregated', 'prefill', 'decode', 'kv-cache'],
    params: 'Llama-70B FP8',
    sequenceLength: 8192,
    batchSize: 64,
    tensors: [
      tensor('prompt', [64, 8192, 8192], 'FP8', 'activation', { '0': ['prefill'], '2': ['tensor'] }),
      tensor('kv_cache', [64, 8192, 1024], 'FP8', 'kv_cache', { '0': ['prefill'] }),
      tensor('wq', [8192, 8192], 'FP8', 'weight', { '1': ['tensor'] }),
      tensor('prefill_hidden', [64, 8192, 8192], 'FP8', 'activation', { '0': ['prefill'], '2': ['tensor'] }),
      tensor('kv_handoff', [64, 8192, 1024], 'FP8', 'kv_cache', { '0': ['decode'] }),
      tensor('decode_hidden', [64, 1, 8192], 'FP8', 'activation', { '0': ['decode'], '2': ['tensor'] }),
    ],
    ops: [
      op('prefill_proj', 'dot_general', 'prefill_proj', ['prompt', 'wq'], ['prefill_hidden'], 3.2e14, 1.6e9, 'compute'),
      op('prefill_attention', 'flash_attention', 'prefill_attention', ['prefill_hidden'], ['kv_cache'], 1.8e14, 1.2e9, 'compute'),
      op('kv_transfer', 'collective_permute', 'kv_transfer', ['kv_cache'], ['kv_handoff'], 0, 192 << 20, 'collective', 'disagg boundary'),
      op('decode_proj', 'dot_general', 'decode_proj', ['decode_hidden', 'wq'], ['decode_hidden'], 2.4e14, 1.4e9, 'compute'),
      op('decode_attention', 'flash_attention', 'decode_attention', ['decode_hidden', 'kv_handoff'], ['out'], 2.1e14, 1.6e9, 'compute'),
    ],
    collectives: [
      collective('disagg_kv_handoff', 'CollectivePermute', 'kv_cache', ['prefill', 'decode'], 192 << 20, 'nvls'),
      collective('prefill_tp_allreduce', 'AllReduce', 'prefill_hidden', ['tensor'], 48 << 20, 'nvls'),
      collective('decode_tp_allreduce', 'AllReduce', 'decode_hidden', ['tensor'], 32 << 20, 'nvls'),
    ],
    hbm: { weightsGB: 68.4, activationsGB: 22.6, kvCacheGB: 46.8, optimizerGB: 0 },
    source: `sdy.mesh @disagg = <["prefill"=2, "decode"=2, "tensor"=2]>

#sdy.sharding.prefill = #sdy.sharding<@disagg, [{"prefill"}, {"tensor"}]>
#sdy.sharding.decode = #sdy.sharding<@disagg, [{"decode"}, {"tensor"}]>

func.func @disagg_infer(%prompt: tensor<64x8192x8192xfp8>, %wq: tensor<8192x8192xfp8>) -> tensor<64x1x8192xfp8> {
  %h = stablehlo.dot_general %prompt, %wq {name = "prefill_proj"} : (tensor<64x8192x8192xfp8>, tensor<8192x8192xfp8>) -> tensor<64x8192x8192xfp8>
  %kv = stablehlo.flash_attention %h {name = "prefill_attention", kv_cache = true} : (tensor<64x8192x8192xfp8>) -> tensor<64x8192x1024xfp8>
  %handoff = sdy.collective_permute "prefill" %kv : tensor<64x8192x1024xfp8>
  sdy.sharding_constraint %handoff, sharding=#sdy.sharding.decode
  %dec = stablehlo.flash_attention %handoff {name = "decode_attention", decode = true} : (tensor<64x8192x1024xfp8>) -> tensor<64x1x8192xfp8>
  return %dec : tensor<64x1x8192xfp8>
}`,
  }),
  buildPreset({
    id: 'moe-hot-expert',
    name: 'Sparse MoE Hot-Expert Skew (Zipf 1.3)',
    shortName: 'MoE Hot-Expert',
    category: 'MoE',
    tagline: 'Zipf-1.3 expert skew exposing cascading hot-expert stragglers',
    description:
      'A stress test for sparse MoE routing where a Zipf(1.3) token distribution concentrates 46% of dispatch traffic on the hottest expert. Shardy balances expert placement while the simulator exposes straggler cascades.',
    topology: 'nvl72',
    algorithm: 'pairwise-alltoall',
    mesh: makeMesh('hot-expert-ep', [
      ['data', 2],
      ['expert', 4],
    ]),
    naiveMfu: 0.218,
    optimizedMfu: 0.476,
    naiveStepMs: 2.64,
    optimizedStepMs: 1.37,
    expectedGain: '+118% MFU with hot-expert aware routing',
    tags: ['moe', 'hot-expert', 'zipf', 'skew', 'stress', 'all-to-all'],
    params: '671B (37B active)',
    sequenceLength: 4096,
    batchSize: 32,
    moeSkew: 1.3,
    tensors: [
      tensor('tokens', [32, 4096, 7168], 'FP8', 'activation', { '0': ['data'] }),
      tensor('router_w', [7168, 256], 'BF16', 'weight', { '0': ['data'] }),
      tensor('expert_w1', [256, 7168, 2048], 'FP8', 'expert', { '0': ['expert'] }),
      tensor('expert_out', [32, 4096, 7168], 'FP8', 'activation', { '0': ['data'] }),
    ],
    ops: [
      op('router', 'moe_router', 'router_zipf', ['tokens', 'router_w'], ['routing'], 1.2e12, 1.4e9, 'compute', 'Zipf 1.3 skew'),
      op('dispatch_hot', 'all_to_all', 'dispatch_hot', ['tokens'], ['dispatched'], 0, 1.4e9, 'collective', 'hot expert hotspot'),
      op('moe_expert_ffn', 'dot_general', 'moe_expert_ffn', ['dispatched', 'expert_w1'], ['expert_out'], 4.2e14, 3.8e9, 'compute'),
      op('combine_hot', 'all_to_all', 'combine_hot', ['expert_out'], ['combined'], 0, 1.1e9, 'collective'),
    ],
    collectives: [
      collective('hot_dispatch_tokens', 'AllToAll', 'tokens', ['expert'], 768 << 20, 'pairwise-alltoall'),
      collective('hot_combine_out', 'AllToAll', 'expert_out', ['expert'], 640 << 20, 'pairwise-alltoall'),
    ],
    hbm: { weightsGB: 186.4, activationsGB: 44.2, kvCacheGB: 12.6, optimizerGB: 1.2 },
    source: `sdy.mesh @hot_expert = <["data"=2, "expert"=4]>

#sdy.sharding.expert = #sdy.sharding<@hot_expert, [{"expert"}]>
sdy.propagation_barrier %router, direction = "backward"

func.func @hot_moe(%tokens: tensor<32x4096x7168xfp8>) -> tensor<32x4096x7168xfp8> {
  %routing = stablehlo.moe_router %tokens {name = "router_zipf", num_experts = 256, top_k = 8, skew = "zipf:1.3"} : (tensor<32x4096x7168xfp8>) -> tensor<32x4096x8xidx>
  %dispatched = sdy.all_to_all "expert" %tokens, out_sharding=#sdy.sharding.expert : tensor<32x4096x7168xfp8>
  %out = stablehlo.dot_general %dispatched, %dispatched {name = "moe_expert_ffn"} : (tensor<32x4096x7168xfp8>, tensor<32x4096x7168xfp8>) -> tensor<32x4096x7168xfp8>
  %combined = sdy.all_to_all "expert" %out : tensor<32x4096x7168xfp8>
  return %combined : tensor<32x4096x7168xfp8>
}`,
  }),
  buildPreset({
    id: 'hpc-3d-fft',
    name: 'Scientific 3D-FFT All-to-All Spectral',
    shortName: '3D-FFT Spectral',
    category: 'Scientific',
    tagline: 'Pencil-decomposed 3D FFT with hierarchical All-to-All on Dragonfly',
    description:
      'A 512^3 spectral solver uses pencil decomposition across data=2 and spectral=4. The transpose phase is a hierarchical All-to-All across Dragonfly optical groups before twiddle multiplication.',
    topology: 'dragonfly-64',
    algorithm: 'hierarchical-alltoall',
    mesh: makeMesh('fft_mesh', [
      ['data', 2],
      ['spectral', 4],
    ]),
    naiveMfu: 0.352,
    optimizedMfu: 0.613,
    naiveStepMs: 1.76,
    optimizedStepMs: 0.89,
    expectedGain: '+74% MFU · 1.98x faster step',
    tags: ['hpc', '3d-fft', 'spectral', 'all-to-all', 'dragonfly', 'scientific'],
    params: '512^3 grid',
    sequenceLength: 512,
    batchSize: 2,
    tensors: [
      tensor('field', [64, 256, 2, 4], 'FP32', 'activation', { '0': ['data'], '1': ['spectral'] }),
      tensor('slab', [64, 256, 4, 2], 'FP32', 'activation', { '0': ['spectral'], '1': ['data'] }),
      tensor('twiddle', [256, 256], 'FP32', 'weight', { '0': ['data'] }),
      tensor('spectrum', [64, 256, 2, 4], 'FP32', 'activation', { '0': ['data'], '1': ['spectral'] }),
    ],
    ops: [
      op('fft_x', 'elementwise', 'fft_x', ['field'], ['field'], 4.8e13, 3.2e9, 'compute', 'local X pass'),
      op('transpose_slab', 'all_to_all', 'transpose_slab', ['field'], ['slab'], 0, 640 << 20, 'collective', 'spectral transpose'),
      op('twiddle_multiply', 'elementwise', 'twiddle_multiply', ['slab', 'twiddle'], ['spectrum'], 2.4e13, 2.8e9, 'compute'),
      op('fft_yz', 'elementwise', 'fft_yz', ['spectrum'], ['spectrum'], 5.6e13, 3.4e9, 'compute'),
    ],
    collectives: [
      collective('fft_transpose_alltoall', 'AllToAll', 'field', ['spectral'], 640 << 20, 'hierarchical-alltoall'),
      collective('fft_global_exchange', 'AllToAll', 'slab', ['data'], 384 << 20, 'hierarchical-alltoall'),
      collective('fft_spectral_allgather', 'AllGather', 'spectrum', ['spectral'], 128 << 20, 'hierarchical-alltoall'),
    ],
    hbm: { weightsGB: 12.4, activationsGB: 96.8, kvCacheGB: 0, optimizerGB: 0 },
    source: `sdy.mesh @fft_mesh = <["data"=2, "spectral"=4]>

func.func @fft3d(%x: tensor<64x256x2x4xf32>) -> tensor<64x256x2x4xf32> {
  %t = sdy.all_to_all "spectral" %x, out_sharding=#sdy.sharding<@fft_mesh, [{"spectral"}, {"data"}]> : tensor<64x256x2x4xf32>
  %y = stablehlo.add %t, %t {name = "twiddle_multiply", fft_3d = true, transform = "3d-fft"} : (tensor<64x256x2x4xf32>, tensor<64x256x2x4xf32>) -> tensor<64x256x2x4xf32>
  sdy.sharding_constraint %x, sharding=#sdy.sharding<@fft_mesh, [{"data"}, {"spectral"}]>
  return %y : tensor<64x256x2x4xf32>
}`,
  }),
  buildPreset({
    id: 'ironwood-256',
    name: 'Ironwood 3D-Torus 256-Chip Mega-Batch Training',
    shortName: 'Ironwood-256',
    category: 'Training',
    tagline: '256 TPU Ironwood chips on a 4x8x8 optical torus',
    description:
      'Mega-batch training across 256 Ironwood TPUs in a 4x8x8 3D torus. PAT builds logarithmic aggregation trees along wrap-around ICI links while pipeline=4 overlaps stage transfers.',
    topology: 'ironwood-256',
    algorithm: 'pat-allreduce',
    mesh: makeMesh('ironwood-mega', [
      ['data', 8],
      ['tensor', 8],
      ['pipeline', 4],
    ]),
    naiveMfu: 0.302,
    optimizedMfu: 0.741,
    naiveStepMs: 28.6,
    optimizedStepMs: 12.4,
    expectedGain: '+145% MFU · 2.31x faster step',
    tags: ['ironwood', 'tpu', '3d-torus', '256-chip', 'mega-batch', 'pat', 'flagship'],
    params: '1.2T sparse',
    sequenceLength: 8192,
    batchSize: 1024,
    tensors: [
      tensor('tokens', [1024, 8192, 8192], 'BF16', 'activation', { '0': ['data'], '1': ['tensor'] }),
      tensor('wq', [8192, 16384], 'BF16', 'weight', { '0': ['tensor'] }),
      tensor('attn', [1024, 8192, 8192], 'BF16', 'activation', { '0': ['data'], '2': ['tensor'] }),
      tensor('w1', [8192, 32768], 'BF16', 'weight', { '1': ['tensor'] }),
      tensor('out', [1024, 8192, 8192], 'BF16', 'activation', { '0': ['data'], '1': ['tensor'] }),
    ],
    ops: [
      op('qkv_proj', 'dot_general', 'qkv_proj', ['tokens', 'wq'], ['qkv'], 2.4e15, 8.4e9, 'compute'),
      op('attention', 'flash_attention', 'attention', ['qkv'], ['attn'], 4.8e15, 9.6e9, 'compute'),
      op('mlp_up', 'dot_general', 'mlp_up', ['attn', 'w1'], ['out'], 6.2e15, 12.2e9, 'compute'),
      op('allreduce_grads', 'all_reduce', 'allreduce_grads', ['out'], ['out'], 0, 2.4e9, 'collective', 'PAT on 3D torus'),
      op('pipeline_send', 'collective_permute', 'pipeline_send', ['out'], ['next_stage'], 0, 1.2e9, 'collective'),
    ],
    collectives: [
      collective('iw_allreduce_grads', 'AllReduce', 'out', ['tensor'], 2.4e9, 'pat-allreduce'),
      collective('iw_pipeline_permute', 'CollectivePermute', 'out', ['pipeline'], 1.2e9, 'pat-allreduce'),
      collective('iw_dp_allreduce', 'AllReduce', 'tokens', ['data'], 1.6e9, 'pat-allreduce'),
    ],
    hbm: { weightsGB: 128.4, activationsGB: 74.6, kvCacheGB: 28.4, optimizerGB: 1.8 },
    source: `sdy.mesh @ironwood_mega = <["data"=8, "tensor"=8, "pipeline"=4]>

#sdy.sharding.act = #sdy.sharding<@ironwood_mega, [{"data"}, {"tensor"}]>
#sdy.sharding.weight = #sdy.sharding<@ironwood_mega, [{"tensor"}]>

func.func @mega_block(%x: tensor<1024x8192x8192xbf16>, %w1: tensor<8192x32768xbf16>) -> tensor<1024x8192x8192xbf16> {
  %qkv = stablehlo.dot_general %x, %w1 {name = "qkv_proj"} : (tensor<1024x8192x8192xbf16>, tensor<8192x32768xbf16>) -> tensor<1024x8192x32768xbf16>
  sdy.sharding_constraint %qkv, sharding=#sdy.sharding.act
  %out = stablehlo.dot_general %qkv, %w1 {name = "mlp_up"} : (tensor<1024x8192x32768xbf16>, tensor<8192x32768xbf16>) -> tensor<1024x8192x8192xbf16>
  %reduced = sdy.all_reduce "tensor" %out : tensor<1024x8192x8192xbf16>
  return %reduced : tensor<1024x8192x8192xbf16>
}`,
  }),
  buildPreset({
    id: 'shardy-playground',
    name: 'Custom Shardy MLIR Playground',
    shortName: 'Shardy Playground',
    category: 'Playground',
    tagline: 'Editable sdy.mesh + constraints starter with live propagation',
    description:
      'An editable Shardy MLIR starter with sdy.mesh, sharding constraints, a directional propagation barrier, and a tied sharding group. Toggle axes in the studio and watch propagation re-solve instantly.',
    topology: 'nvl72',
    algorithm: 'pat-allreduce',
    mesh: makeMesh('playground', [
      ['data', 2],
      ['tensor', 4],
    ]),
    naiveMfu: 0.4,
    optimizedMfu: 0.66,
    naiveStepMs: 1.08,
    optimizedStepMs: 0.72,
    expectedGain: '+65% MFU from constraint-aware propagation',
    tags: ['playground', 'mlir', 'shardy', 'editor', 'starter', 'constraints'],
    params: 'starter module',
    sequenceLength: 512,
    batchSize: 128,
    tensors: [
      tensor('x', [128, 512], 'BF16', 'activation', { '0': ['data'], '1': ['tensor'] }),
      tensor('w', [512, 512], 'BF16', 'weight', { '0': ['tensor'] }),
      tensor('h', [128, 512], 'BF16', 'activation', { '0': ['data'], '1': ['tensor'] }),
      tensor('out', [128, 512], 'BF16', 'activation', { '0': ['data'], '1': ['tensor'] }),
    ],
    ops: [
      op('proj', 'dot_general', 'proj', ['x', 'w'], ['h'], 3.4e13, 512 << 20, 'compute'),
      op('act', 'elementwise', 'gelu', ['h'], ['h'], 4.2e11, 256 << 20, 'compute'),
      op('out_proj', 'dot_general', 'out_proj', ['h', 'w'], ['out'], 3.4e13, 512 << 20, 'compute'),
    ],
    collectives: [
      collective('playground_allreduce_h', 'AllReduce', 'h', ['tensor'], 32 << 20, 'pat-allreduce'),
      collective('playground_allreduce_out', 'AllReduce', 'out', ['tensor'], 32 << 20, 'pat-allreduce'),
    ],
    hbm: { weightsGB: 0.52, activationsGB: 0.38, kvCacheGB: 0, optimizerGB: 0.04 },
    source: `sdy.mesh @playground = <["data"=2, "tensor"=4]>

#sdy.sharding = #sdy.sharding<@playground, [{"data"}, {"tensor"}]>

func.func @playground(%x: tensor<128x512xbf16>, %w: tensor<512x512xbf16>) -> tensor<128x512xbf16> {
  %h = stablehlo.dot_general %x, %w {name = "proj", async = true} : (tensor<128x512xbf16>, tensor<512x512xbf16>) -> tensor<128x512xbf16>
  %a = stablehlo.add %h, %h {name = "act", activation = "gelu"} : (tensor<128x512xbf16>, tensor<128x512xbf16>) -> tensor<128x512xbf16>
  sdy.sharding_constraint %x, sharding=#sdy.sharding<@playground, [{"data"}, {"tensor"}]>
  sdy.sharding_constraint %a, sharding=#sdy.sharding<@playground, [{"data"}, {"tensor"}]>
  sdy.propagation_barrier %h, direction = "backward"
  sdy.sharding_group @tied = [%x, %w]
  return %a : tensor<128x512xbf16>
}`,
  }),
];

export const PRESET_BY_ID: Record<string, WorkloadPreset> = PRESETS.reduce(
  (acc, p) => {
    acc[p.id] = p;
    return acc;
  },
  {} as Record<string, WorkloadPreset>,
);

const PRESET_ALIASES: Record<string, string> = {
  'llama-405b': 'llama-405b',
  llama: 'llama-405b',
  llama405b: 'llama-405b',
  'deepseek-moe': 'deepseek-moe',
  'deepseek-v3': 'deepseek-moe',
  deepseek: 'deepseek-moe',
  'long-context-ring': 'long-context-ring',
  'long-context': 'long-context-ring',
  ring: 'long-context-ring',
  'fsdp-zero3': 'fsdp-zero3',
  fsdp: 'fsdp-zero3',
  zero3: 'fsdp-zero3',
  'megatron-tp8': 'megatron-tp8',
  megatron: 'megatron-tp8',
  tp8: 'megatron-tp8',
  dualpipe: 'dualpipe',
  'multimodal-vlm': 'multimodal-vlm',
  vlm: 'multimodal-vlm',
  multimodal: 'multimodal-vlm',
  'fp8-disagg': 'fp8-disagg',
  'fp8-disaggregated': 'fp8-disagg',
  disagg: 'fp8-disagg',
  'moe-hot-expert': 'moe-hot-expert',
  'hot-expert': 'moe-hot-expert',
  hotskew: 'moe-hot-expert',
  'hpc-3d-fft': 'hpc-3d-fft',
  '3d-fft': 'hpc-3d-fft',
  fft: 'hpc-3d-fft',
  'ironwood-256': 'ironwood-256',
  ironwood: 'ironwood-256',
  ironwood256: 'ironwood-256',
  'shardy-playground': 'shardy-playground',
  playground: 'shardy-playground',
  'custom-mlir': 'shardy-playground',
};

export function resolvePresetId(input: string | undefined | null): string {
  const key = (input ?? 'llama-405b').trim().toLowerCase().replace(/[\s_]+/g, '-');
  if (PRESET_BY_ID[key]) return key;
  return PRESET_ALIASES[key] ?? 'llama-405b';
}

export function getPreset(input: string | undefined | null): WorkloadPreset {
  return PRESET_BY_ID[resolvePresetId(input)];
}

export function presetDisplayName(input: string): string {
  return getPreset(input).name;
}

export const PRESET_IDS = PRESETS.map((p) => p.id);

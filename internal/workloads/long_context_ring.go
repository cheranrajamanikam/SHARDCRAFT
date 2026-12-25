package workloads

// 1M-context ring-attention preset: sequence/context parallelism shards the
// query/key/value sequence dimension across four context ranks while data
// parallelism splits the batch. FlashAttention propagates context sharding
// through Q/K/V/O for ring-style KV exchange.
func init() {
	MustRegister(WorkloadPreset{
		ID:           "long-context-ring",
		Name:         "1M-Context Ring-Attention Context-Parallel",
		Category:     "Long Context",
		Summary:      "1M-token causal attention with context parallelism, GQA, and ring KV exchange across 8 devices.",
		Description:  "Long-context decoder attention sharded on data=2 x context=4. FlashAttention propagates sequence sharding across Q/K/V/O; the simulator models the resulting ring KV exchange and long-context memory pressure.",
		Topology:     "NVL72",
		Algorithm:    "ring-allreduce",
		Tags:         []string{"attention", "ring-attention", "context-parallel", "1m-context", "long-context", "nvl72"},
		ExpectedMFU:  63.0,
		BaselineMFU:  34.0,
		MFUGainPct:   85.3,
		PipelineMode: "1f1b",
		Source: `id: long-context-ring
name: 1M-Context Ring-Attention Context-Parallel
summary: 1M-token causal attention with context parallelism and ring KV exchange.
category: Long Context
topology: NVL72
algo: ring-allreduce
mesh:
  name: ring-context
  axes:
    - {name: data, size: 2}
    - {name: context, size: 4}
tensors:
  - name: q
    shape: [2, 8, 128, 64]
    dtype: bf16
    role: activation
    sharding:
      dims: [["data"], [], ["context"], []]
  - name: k
    shape: [2, 8, 128, 64]
    dtype: bf16
    role: activation
    sharding:
      dims: [["data"], [], ["context"], []]
  - name: v
    shape: [2, 8, 128, 64]
    dtype: bf16
    role: activation
    sharding:
      dims: [["data"], [], ["context"], []]
  - name: attn
    shape: [2, 8, 128, 64]
    dtype: bf16
    role: activation
  - name: out
    shape: [2, 8, 128, 64]
    dtype: bf16
    role: output
ops:
  - name: ring_attention
    kind: flash_attention
    inputs: [q, k, v]
    outputs: [attn]
    output_shape: [2, 8, 128, 64]
    output_dtype: bf16
    attrs: {num_heads: 8, kv_heads: 2, causal: true, ring_size: 4, context_len: 1048576, scale: 0.125}
  - name: residual_add
    kind: elementwise
    inputs: [attn, q]
    outputs: [out]
    attrs: {activation: identity}
directives:
  - kind: sharding_constraint
    target: q
    sharding:
      dims: [["data"], [], ["context"], []]
  - kind: sharding_constraint
    target: k
    sharding:
      dims: [["data"], [], ["context"], []]
  - kind: sharding_constraint
    target: v
    sharding:
      dims: [["data"], [], ["context"], []]
metadata:
  return: [out]
  context_tokens: 1048576
  num_heads: 8
  kv_heads: 2
  head_dim: 64
`,
	})
	RegisterAlias("1m-context", "long-context-ring")
	RegisterAlias("ring-attention", "long-context-ring")
}

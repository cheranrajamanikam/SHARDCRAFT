package workloads

// Megatron-Core TP=8 + Sequence-Parallelism preset on an NVLink domain:
// attention heads are tensor-parallel across eight ranks while the sequence
// dimension is context/sequence-parallel across two ranks.
func init() {
	MustRegister(WorkloadPreset{
		ID:           "megatron-tp8",
		Name:         "Megatron-Core TP=8 + Sequence Parallelism",
		Category:     "Training",
		Summary:      "NVLink-resident TP=8 attention with sequence parallelism, GQA, and NVLS in-network reduction.",
		Description:  "Megatron-Core style TP=8 x SP=2 attention block on NVL72. Heads shard across the tensor axis, the sequence dimension shards across the context axis, and AllReduce traffic targets NVLS in-network reduction.",
		Topology:     "NVL72",
		Algorithm:    "nvls",
		Tags:         []string{"megatron", "tensor-parallel", "sequence-parallel", "nvlink", "nvls", "nvl72"},
		ExpectedMFU:  74.0,
		BaselineMFU:  43.0,
		MFUGainPct:   72.1,
		PipelineMode: "1f1b",
		Source: `id: megatron-tp8
name: Megatron-Core TP=8 + Sequence Parallelism
summary: TP=8 attention with sequence parallelism and NVLS reduction.
category: Training
topology: NVL72
algo: nvls
mesh:
  name: megatron-tp-sp
  axes:
    - {name: tensor, size: 8}
    - {name: context, size: 2}
tensors:
  - name: q
    shape: [2, 8, 128, 64]
    dtype: bf16
    role: activation
    sharding:
      dims: [[], ["tensor"], ["context"], []]
  - name: k
    shape: [2, 8, 128, 64]
    dtype: bf16
    role: activation
    sharding:
      dims: [[], ["tensor"], ["context"], []]
  - name: v
    shape: [2, 8, 128, 64]
    dtype: bf16
    role: activation
    sharding:
      dims: [[], ["tensor"], ["context"], []]
  - name: attn
    shape: [2, 8, 128, 64]
    dtype: bf16
    role: activation
  - name: out
    shape: [2, 8, 128, 64]
    dtype: bf16
    role: output
ops:
  - name: tp_attention
    kind: flash_attention
    inputs: [q, k, v]
    outputs: [attn]
    output_shape: [2, 8, 128, 64]
    output_dtype: bf16
    attrs: {num_heads: 8, kv_heads: 8, causal: true, tensor_parallel: 8, sequence_parallel: 2}
  - name: residual
    kind: elementwise
    inputs: [attn, q]
    outputs: [out]
    attrs: {activation: identity}
directives:
  - kind: sharding_constraint
    target: q
    sharding:
      dims: [[], ["tensor"], ["context"], []]
  - kind: sharding_constraint
    target: k
    sharding:
      dims: [[], ["tensor"], ["context"], []]
  - kind: sharding_constraint
    target: v
    sharding:
      dims: [[], ["tensor"], ["context"], []]
metadata:
  return: [out]
  tensor_parallel: 8
  sequence_parallel: 2
  num_heads: 8
  hidden: 4096
`,
	})
	RegisterAlias("megatron", "megatron-tp8")
	RegisterAlias("tp8-sp", "megatron-tp8")
}

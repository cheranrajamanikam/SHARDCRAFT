package workloads

// Sparse MoE hot-expert skew stress preset: Zipf(1.3) routing concentrates
// tokens on a small set of experts, creating all-to-all hotspots and
// straggler-like imbalance across the expert-parallel mesh.
func init() {
	MustRegister(WorkloadPreset{
		ID:           "moe-hot-expert",
		Name:         "Sparse MoE Hot-Expert Skew (Zipf 1.3)",
		Category:     "Stress / MoE",
		Summary:      "Zipf(1.3) skewed sparse MoE traffic that stresses hot-expert All-to-All links and cascading barriers.",
		Description:  "Stress workload with Zipf(1.3) token routing concentrated on experts 0 and 1. Expert-parallel All-to-All dispatch/combine creates link hotspots, and the chaos presets can inject hot-expert imbalance for before/after comparison.",
		Topology:     "NVL72",
		Algorithm:    "pairwise-alltoall",
		Tags:         []string{"moe", "hot-expert", "zipf", "skew", "stress", "all-to-all", "nvl72"},
		ExpectedMFU:  54.0,
		BaselineMFU:  39.0,
		MFUGainPct:   38.5,
		PipelineMode: "1f1b",
		Source: `id: moe-hot-expert
name: Sparse MoE Hot-Expert Skew (Zipf 1.3)
summary: Zipf(1.3) skewed sparse MoE traffic with hot-expert All-to-All hotspots.
category: Stress / MoE
topology: NVL72
algo: pairwise-alltoall
mesh:
  name: hot-expert-mesh
  axes:
    - {name: data, size: 2}
    - {name: expert, size: 4}
tensors:
  - name: tokens
    shape: [256, 512]
    dtype: bf16
    role: activation
    sharding:
      dims: [["data"], []]
  - name: router_w
    shape: [512, 4]
    dtype: bf16
    role: weight
  - name: logits
    shape: [256, 4]
    dtype: fp32
    role: activation
    sharding:
      dims: [["data"], []]
  - name: expert_out
    shape: [256, 512]
    dtype: bf16
    role: activation
  - name: out
    shape: [256, 512]
    dtype: bf16
    role: output
ops:
  - name: zipf_router
    kind: moe_router
    inputs: [tokens, router_w]
    outputs: [logits]
    attrs: {num_experts: 4, top_k: 2, zipf_alpha: 1.3, hot_experts: [0, 1], capacity_factor: 1.5}
  - name: hot_expert_ffn
    kind: elementwise
    inputs: [logits, tokens]
    outputs: [expert_out]
    attrs: {moe: true, zipf_alpha: 1.3, hot_experts: [0, 1], activation: silu}
  - name: combine
    kind: elementwise
    inputs: [expert_out]
    outputs: [out]
directives:
  - kind: sharding_constraint
    target: tokens
    sharding:
      dims: [["data"], []]
  - kind: sharding_constraint
    target: logits
    sharding:
      dims: [["data"], []]
metadata:
  return: [out]
  zipf_alpha: 1.3
  hot_experts: [0, 1]
  hot_expert_share: 0.62
  chaos_preset: moe-hot-expert
`,
	})
	RegisterAlias("hot-expert", "moe-hot-expert")
	RegisterAlias("moe-zipf", "moe-hot-expert")
}

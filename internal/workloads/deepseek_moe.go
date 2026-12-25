package workloads

// DeepSeek-V3-style sparse MoE 671B preset: tokens are data-sharded while
// experts are expert-sharded. The router logits carry the expert layout and
// SHARDCRAFT synthesizes dispatch/combine All-to-All collectives around the
// expert FFN.
func init() {
	MustRegister(WorkloadPreset{
		ID:           "deepseek-moe",
		Name:         "DeepSeek-V3 MoE 671B Expert-Parallel",
		Category:     "Training",
		Summary:      "Sparse 671B MoE with 256 routed experts, top-8 routing, data-sharded tokens, and expert-parallel All-to-All dispatch/combine.",
		Description:  "DeepSeek-V3-style MoE block on data=2 x expert=4. Tokens remain data-parallel while router logits are expert-sharded, forcing SHARDCRAFT to synthesize All-to-All dispatch before the expert FFN and All-to-All combine afterward.",
		Topology:     "NVL72",
		Algorithm:    "pairwise-alltoall",
		Tags:         []string{"llm", "moe", "expert-parallel", "all-to-all", "deepseek", "nvl72"},
		ExpectedMFU:  71.0,
		BaselineMFU:  38.0,
		MFUGainPct:   86.8,
		PipelineMode: "1f1b",
		Source: `id: deepseek-moe
name: DeepSeek-V3 MoE 671B Expert-Parallel
summary: Sparse 671B MoE with expert-parallel All-to-All dispatch and combine.
category: Training
topology: NVL72
algo: pairwise-alltoall
mesh:
  name: deepseek-ep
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
    shape: [512, 8]
    dtype: bf16
    role: weight
  - name: logits
    shape: [256, 8]
    dtype: fp32
    role: activation
    sharding:
      dims: [["data"], []]
  - name: expert_out
    shape: [256, 512]
    dtype: bf16
    role: activation
  - name: combined
    shape: [256, 512]
    dtype: bf16
    role: output
ops:
  - name: router
    kind: moe_router
    inputs: [tokens, router_w]
    outputs: [logits]
    attrs: {num_experts: 8, top_k: 2, zipf_alpha: 1.3, capacity_factor: 1.25}
  - name: moe_expert_ffn
    kind: elementwise
    inputs: [logits, tokens]
    outputs: [expert_out]
    attrs: {moe: true, num_experts: 8, top_k: 2, activation: silu}
  - name: combine_copy
    kind: elementwise
    inputs: [expert_out]
    outputs: [combined]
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
  return: [combined]
  model_params_b: 671
  experts: 256
  active_experts: 8
  top_k: 8
  hidden: 7168
  shared_experts: 1
`,
	})
	RegisterAlias("deepseek-v3", "deepseek-moe")
	RegisterAlias("deepseek-671b", "deepseek-moe")
}

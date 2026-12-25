package workloads

// FSDP / ZeRO-3 memory-bound preset: activations are data-parallel while
// weights are sharded across the ZeRO axis. Before each GEMM SHARDCRAFT
// synthesizes an AllGather of the full weight, and backward pass promotion
// yields ReduceScatter to return gradients to the ZeRO-sharded layout.
func init() {
	MustRegister(WorkloadPreset{
		ID:           "fsdp-zero3",
		Name:         "FSDP / ZeRO-3 AllGather + ReduceScatter",
		Category:     "Memory-Bound Training",
		Summary:      "ZeRO-3 parameter sharding with AllGather before each projection and ReduceScatter gradient return, tuned for HBM relief.",
		Description:  "Memory-bound FSDP/ZeRO-3 MLP on data=2 x zero=4. Weights are partitioned across the zero axis; SHARDCRAFT synthesizes weight AllGathers and ReduceScatter gradient collectives while the scheduler highlights exposed communication and HBM savings.",
		Topology:     "NVL72",
		Algorithm:    "ring-allreduce",
		Tags:         []string{"fsdp", "zero-3", "all-gather", "reduce-scatter", "memory-bound", "nvl72"},
		ExpectedMFU:  58.0,
		BaselineMFU:  33.0,
		MFUGainPct:   75.8,
		PipelineMode: "1f1b",
		Source: `id: fsdp-zero3
name: FSDP / ZeRO-3 AllGather + ReduceScatter
summary: ZeRO-3 parameter sharding with AllGather and ReduceScatter collectives.
category: Memory-Bound Training
topology: NVL72
algo: ring-allreduce
mesh:
  name: fsdp-mesh
  axes:
    - {name: data, size: 2}
    - {name: zero, size: 4}
tensors:
  - name: x
    shape: [128, 256]
    dtype: bf16
    role: activation
    sharding:
      dims: [["data"], []]
  - name: w1
    shape: [256, 512]
    dtype: bf16
    role: weight
    sharding:
      dims: [[], ["zero"]]
  - name: h
    shape: [128, 512]
    dtype: bf16
    role: activation
  - name: act
    shape: [128, 512]
    dtype: bf16
    role: activation
  - name: w2
    shape: [512, 256]
    dtype: bf16
    role: weight
    sharding:
      dims: [[], ["zero"]]
  - name: out
    shape: [128, 256]
    dtype: bf16
    role: output
ops:
  - name: up_proj
    kind: dot_general
    inputs: [x, w1]
    outputs: [h]
    output_shape: [128, 512]
    output_dtype: bf16
  - name: gelu
    kind: elementwise
    inputs: [h]
    outputs: [act]
    attrs: {activation: gelu}
  - name: down_proj
    kind: dot_general
    inputs: [act, w2]
    outputs: [out]
    output_shape: [128, 256]
    output_dtype: bf16
directives:
  - kind: sharding_constraint
    target: x
    sharding:
      dims: [["data"], []]
  - kind: sharding_group
    group: tied_weights
    targets: [w1, w2]
  - kind: propagation_barrier
    target: act
    direction: backward
metadata:
  return: [out]
  zero_stage: 3
  sharded_params_b: 405
  hbm_saved_gb_per_gpu: 14.2
`,
	})
	RegisterAlias("fsdp", "fsdp-zero3")
	RegisterAlias("zero3", "fsdp-zero3")
	RegisterAlias("zero-3", "fsdp-zero3")
}

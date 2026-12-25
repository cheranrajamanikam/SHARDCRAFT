package workloads

// Llama-405B 3D-parallel Transformer block: data (DP), tensor (TP), and
// pipeline (PP) axes over 16 devices in an NVL72 domain. TP contraction
// produces unreduced partial sums, PP weights carry pipeline sharding, and
// the synthesized collectives exercise AllReduce + CollectivePermute.
func init() {
	MustRegister(WorkloadPreset{
		ID:           "llama-405b",
		Name:         "Llama-405B 3D-Parallel Transformer Block",
		Category:     "Training",
		Summary:      "DP x TP x PP Transformer block with 405B-class GEMMs, TP partial-sum reduction, and pipeline stage transfer.",
		Description:  "Flagship 3D-parallel Llama-405B decoder block sharded across data=2, tensor=4, pipeline=2. Contraction on the tensor axis creates unreduced activations that SHARDCRAFT promotes to AllReduce, while pipeline-sharded weights synthesize stage CollectivePermute.",
		Topology:     "NVL72",
		Algorithm:    "pat-allreduce",
		Tags:         []string{"llm", "transformer", "3d-parallel", "dp", "tp", "pp", "nvl72"},
		ExpectedMFU:  68.0,
		BaselineMFU:  41.0,
		MFUGainPct:   65.9,
		PipelineMode: "1f1b",
		Source: `id: llama-405b
name: Llama-405B 3D-Parallel Transformer Block
summary: DP x TP x PP Transformer block with TP partial-sum reduction and pipeline stage transfer.
category: Training
topology: NVL72
algo: pat-allreduce
mesh:
  name: llama3d
  axes:
    - {name: data, size: 2}
    - {name: tensor, size: 4}
    - {name: pipeline, size: 2}
tensors:
  - name: x
    shape: [256, 1024]
    dtype: bf16
    role: activation
    sharding:
      dims: [["data"], ["tensor"]]
  - name: wq
    shape: [1024, 1024]
    dtype: bf16
    role: weight
    sharding:
      dims: [["tensor"], ["pipeline"]]
  - name: q
    shape: [256, 1024]
    dtype: bf16
    role: activation
  - name: act
    shape: [256, 1024]
    dtype: bf16
    role: activation
  - name: norm
    shape: [256, 1024]
    dtype: bf16
    role: activation
  - name: wo
    shape: [1024, 1024]
    dtype: bf16
    role: weight
    sharding:
      dims: [["pipeline"], []]
ops:
  - name: qkv_proj
    kind: dot_general
    inputs: [x, wq]
    outputs: [q]
    output_shape: [256, 1024]
    output_dtype: bf16
  - name: silu_gelu
    kind: elementwise
    inputs: [q]
    outputs: [act]
    attrs: {activation: gelu}
  - name: rms_norm
    kind: layer_norm
    inputs: [act]
    outputs: [norm]
  - name: o_proj
    kind: dot_general
    inputs: [norm, wo]
    outputs: [out]
    output_shape: [256, 1024]
    output_dtype: bf16
directives:
  - kind: sharding_constraint
    target: x
    sharding:
      dims: [["data"], ["tensor"]]
  - kind: propagation_barrier
    target: norm
    direction: backward
metadata:
  return: [out]
  model_params_b: 405
  layers: 126
  hidden: 16384
  pipeline_stages: 2
`,
	})
	RegisterAlias("llama405b", "llama-405b")
	RegisterAlias("llama-405b-3d", "llama-405b")
}

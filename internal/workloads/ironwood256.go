package workloads

// Ironwood 3D-Torus 256-chip mega-batch training preset: an 8x8x4 Ironwood
// torus (256 TPU v7 chips) sharded across data, tensor, and pipeline axes for
// large-batch Transformer training.
func init() {
	MustRegister(WorkloadPreset{
		ID:           "ironwood-256",
		Name:         "Ironwood 3D-Torus 256-Chip Mega-Batch Training",
		Category:     "Training / TPU",
		Summary:      "256-chip Ironwood 8x8x4 3D torus training block with DP=8, TP=8, PP=4 and mega-batch GEMMs.",
		Description:  "Mega-batch training preset targeting a 256-chip Ironwood 3D torus. Data=8, tensor=8, and pipeline=4 axes map onto the torus, with TP contraction reduction and pipeline-sharded weights exercising ICI routing.",
		Topology:     "Ironwood-256",
		Algorithm:    "pat-allreduce",
		Tags:         []string{"tpu", "ironwood", "3d-torus", "256-chip", "mega-batch", "training", "ici"},
		ExpectedMFU:  69.0,
		BaselineMFU:  40.0,
		MFUGainPct:   72.5,
		PipelineMode: "1f1b",
		Source: `id: ironwood-256
name: Ironwood 3D-Torus 256-Chip Mega-Batch Training
summary: 256-chip Ironwood 8x8x4 torus mega-batch training block.
category: Training / TPU
topology: Ironwood-256
algo: pat-allreduce
mesh:
  name: ironwood256-mesh
  axes:
    - {name: data, size: 8}
    - {name: tensor, size: 8}
    - {name: pipeline, size: 4}
tensors:
  - name: x
    shape: [256, 1024]
    dtype: bf16
    role: activation
    sharding:
      dims: [["data"], ["tensor"]]
  - name: w1
    shape: [1024, 1024]
    dtype: bf16
    role: weight
    sharding:
      dims: [["tensor"], ["pipeline"]]
  - name: h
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
  - name: w2
    shape: [1024, 1024]
    dtype: bf16
    role: weight
    sharding:
      dims: [[], ["pipeline"]]
  - name: out
    shape: [256, 1024]
    dtype: bf16
    role: output
ops:
  - name: mega_proj_a
    kind: dot_general
    inputs: [x, w1]
    outputs: [h]
    output_shape: [256, 1024]
    output_dtype: bf16
  - name: gelu
    kind: elementwise
    inputs: [h]
    outputs: [act]
    attrs: {activation: gelu}
  - name: norm
    kind: layer_norm
    inputs: [act]
    outputs: [norm]
  - name: mega_proj_b
    kind: dot_general
    inputs: [norm, w2]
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
  chips: 256
  torus: 8x8x4
  data_parallel: 8
  tensor_parallel: 8
  pipeline_stages: 4
  mega_batch: 4096
`,
	})
	RegisterAlias("ironwood256", "ironwood-256")
	RegisterAlias("ironwood-3d-256", "ironwood-256")
}

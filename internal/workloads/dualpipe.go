package workloads

// DualPipe bidirectional pipeline-parallel preset: two directions of
// microbatches overlap forward and backward work across four pipeline stages
// while tensor and data axes shard the block's projections.
func init() {
	MustRegister(WorkloadPreset{
		ID:           "dualpipe",
		Name:         "DualPipe Bidirectional Pipeline Overlap",
		Category:     "Pipeline Parallel",
		Summary:      "Bidirectional DualPipe schedule over 4 stages with 8 microbatches, TP=2, DP=2, and pipeline-stage CollectivePermute.",
		Description:  "DualPipe preset for overlapping forward and backward microbatches in both pipeline directions. Pipeline-sharded weights synthesize stage CollectivePermute while the scheduler builds a DualPipe timeline with bounded bubble percentage.",
		Topology:     "NVL72",
		Algorithm:    "pat-allreduce",
		Tags:         []string{"dualpipe", "pipeline-parallel", "overlap", "microbatch", "nvl72"},
		ExpectedMFU:  72.0,
		BaselineMFU:  39.0,
		MFUGainPct:   84.6,
		PipelineMode: "dualpipe",
		Source: `id: dualpipe
name: DualPipe Bidirectional Pipeline Overlap
summary: Bidirectional DualPipe schedule with pipeline-sharded stage weights.
category: Pipeline Parallel
topology: NVL72
algo: pat-allreduce
mesh:
  name: dualpipe-mesh
  axes:
    - {name: data, size: 2}
    - {name: tensor, size: 2}
    - {name: pipeline, size: 4}
tensors:
  - name: x
    shape: [256, 512]
    dtype: bf16
    role: activation
    sharding:
      dims: [["data"], ["tensor"]]
  - name: w1
    shape: [512, 512]
    dtype: bf16
    role: weight
    sharding:
      dims: [["tensor"], ["pipeline"]]
  - name: h
    shape: [256, 512]
    dtype: bf16
    role: activation
  - name: act
    shape: [256, 512]
    dtype: bf16
    role: activation
  - name: norm
    shape: [256, 512]
    dtype: bf16
    role: activation
  - name: w2
    shape: [512, 512]
    dtype: bf16
    role: weight
    sharding:
      dims: [[], ["pipeline"]]
  - name: out
    shape: [256, 512]
    dtype: bf16
    role: output
ops:
  - name: stage0_proj
    kind: dot_general
    inputs: [x, w1]
    outputs: [h]
    output_shape: [256, 512]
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
  - name: stage1_proj
    kind: dot_general
    inputs: [norm, w2]
    outputs: [out]
    output_shape: [256, 512]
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
  pipeline_stages: 4
  microbatches: 8
  bidirectional: true
  dualpipe: true
`,
	})
	RegisterAlias("dualpipe-pp", "dualpipe")
}

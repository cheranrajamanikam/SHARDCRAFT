package workloads

// FP8 quantized prefill-decode disaggregated inference preset: separate
// prefill and decode pools share tensor-parallel FP8 weights and exchange KV
// state across the disaggregation boundary.
func init() {
	MustRegister(WorkloadPreset{
		ID:           "fp8-disagg",
		Name:         "FP8 Prefill-Decode Disaggregated Inference",
		Category:     "Inference",
		Summary:      "Disaggregated prefill and decode pools with FP8 weights, tensor parallelism, and KV-cache handoff.",
		Description:  "FP8 inference preset on prefill=2 x decode=2 x tensor=2. The prefill pool computes prompt projections in FP8, the decode pool owns the KV cache, and a handoff op models disaggregated KV transfer before merged decoding.",
		Topology:     "NVL72",
		Algorithm:    "nvls",
		Tags:         []string{"inference", "fp8", "prefill", "decode", "disaggregated", "kv-cache", "nvl72"},
		ExpectedMFU:  76.0,
		BaselineMFU:  45.0,
		MFUGainPct:   68.9,
		PipelineMode: "1f1b",
		Source: `id: fp8-disagg
name: FP8 Prefill-Decode Disaggregated Inference
summary: FP8 prefill/decode pools with tensor parallelism and KV handoff.
category: Inference
topology: NVL72
algo: nvls
mesh:
  name: disagg-inference
  axes:
    - {name: prefill, size: 2}
    - {name: decode, size: 2}
    - {name: tensor, size: 2}
tensors:
  - name: prompt
    shape: [64, 512]
    dtype: fp8
    role: activation
    sharding:
      dims: [["prefill"], []]
  - name: kv_cache
    shape: [64, 512]
    dtype: fp8
    role: activation
    sharding:
      dims: [["decode"], []]
  - name: wq
    shape: [512, 512]
    dtype: fp8
    role: weight
    sharding:
      dims: [["tensor"], []]
  - name: prefill_hidden
    shape: [64, 512]
    dtype: fp8
    role: activation
  - name: decode_hidden
    shape: [64, 512]
    dtype: fp8
    role: activation
  - name: kv_handoff
    shape: [64, 512]
    dtype: fp8
    role: activation
  - name: out
    shape: [64, 512]
    dtype: fp8
    role: output
ops:
  - name: prefill_proj
    kind: dot_general
    inputs: [prompt, wq]
    outputs: [prefill_hidden]
    output_shape: [64, 512]
    output_dtype: fp8
    attrs: {quantization: fp8, phase: prefill}
  - name: decode_proj
    kind: dot_general
    inputs: [kv_cache, wq]
    outputs: [decode_hidden]
    output_shape: [64, 512]
    output_dtype: fp8
    attrs: {quantization: fp8, phase: decode}
  - name: kv_transfer
    kind: elementwise
    inputs: [prefill_hidden, kv_cache]
    outputs: [kv_handoff]
    attrs: {activation: identity, transport: nvlink}
  - name: decode_merge
    kind: layer_norm
    inputs: [decode_hidden, kv_handoff]
    outputs: [out]
    attrs: {phase: decode}
directives:
  - kind: sharding_constraint
    target: prompt
    sharding:
      dims: [["prefill"], []]
  - kind: sharding_constraint
    target: kv_cache
    sharding:
      dims: [["decode"], []]
metadata:
  return: [out]
  quantization: fp8
  prefill_tokens_per_s: 185000
  decode_tokens_per_s: 12400
  kv_cache_gb: 42.5
`,
	})
	RegisterAlias("fp8", "fp8-disagg")
	RegisterAlias("prefill-decode", "fp8-disagg")
}

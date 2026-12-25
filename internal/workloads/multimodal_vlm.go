package workloads

// Multimodal vision-language preset: a vision tower and language model share
// a heterogeneous mesh with dedicated vision, data, and tensor axes. Patch
// embeddings and text embeddings meet in a cross-modal fusion block.
func init() {
	MustRegister(WorkloadPreset{
		ID:           "multimodal-vlm",
		Name:         "Multimodal Vision-Language Encoder + LLM",
		Category:     "Multimodal",
		Summary:      "Heterogeneous vision encoder + language model with patch embedding, cross-modal fusion, and tensor-parallel projections.",
		Description:  "Vision-language preset combining a ViT-style patch encoder and an LLM decoder block on vision=2 x data=2 x tensor=4. Distinct vision and text sharding layouts converge in a cross-modal fusion layer, stressing layout propagation and collective placement.",
		Topology:     "NVL72",
		Algorithm:    "pat-allreduce",
		Tags:         []string{"multimodal", "vision", "vlm", "heterogeneous", "encoder", "llm", "nvl72"},
		ExpectedMFU:  64.0,
		BaselineMFU:  36.0,
		MFUGainPct:   77.8,
		PipelineMode: "1f1b",
		Source: `id: multimodal-vlm
name: Multimodal Vision-Language Encoder + LLM
summary: Vision encoder and LLM with heterogeneous mesh and cross-modal fusion.
category: Multimodal
topology: NVL72
algo: pat-allreduce
mesh:
  name: vlm-hetero
  axes:
    - {name: vision, size: 2}
    - {name: data, size: 2}
    - {name: tensor, size: 4}
tensors:
  - name: image_patches
    shape: [128, 1024]
    dtype: bf16
    role: activation
    sharding:
      dims: [["vision"], []]
  - name: vision_w
    shape: [1024, 512]
    dtype: bf16
    role: weight
    sharding:
      dims: [["tensor"], []]
  - name: vision_embed
    shape: [128, 512]
    dtype: bf16
    role: activation
  - name: text_tokens
    shape: [128, 512]
    dtype: bf16
    role: activation
    sharding:
      dims: [["data"], []]
  - name: text_w
    shape: [512, 512]
    dtype: bf16
    role: weight
    sharding:
      dims: [[], ["tensor"]]
  - name: text_embed
    shape: [128, 512]
    dtype: bf16
    role: activation
  - name: fused
    shape: [128, 512]
    dtype: bf16
    role: activation
  - name: out
    shape: [128, 512]
    dtype: bf16
    role: output
ops:
  - name: patch_embed
    kind: dot_general
    inputs: [image_patches, vision_w]
    outputs: [vision_embed]
    output_shape: [128, 512]
    output_dtype: bf16
    attrs: {patch_size: 14, image_tokens: 4096}
  - name: text_embed
    kind: dot_general
    inputs: [text_tokens, text_w]
    outputs: [text_embed]
    output_shape: [128, 512]
    output_dtype: bf16
  - name: cross_modal_fuse
    kind: elementwise
    inputs: [vision_embed, text_embed]
    outputs: [fused]
    attrs: {activation: gelu, modality: "vision+text"}
  - name: llm_norm
    kind: layer_norm
    inputs: [fused]
    outputs: [out]
directives:
  - kind: sharding_constraint
    target: image_patches
    sharding:
      dims: [["vision"], []]
  - kind: sharding_constraint
    target: text_tokens
    sharding:
      dims: [["data"], []]
metadata:
  return: [out]
  vision_params_b: 5.5
  llm_params_b: 72
  image_tokens: 4096
  encoder_layers: 32
  llm_layers: 80
`,
	})
	RegisterAlias("vlm", "multimodal-vlm")
	RegisterAlias("vision-language", "multimodal-vlm")
}

package workloads

// Custom Shardy MLIR Playground starter: a compact editable module with
// sdy.mesh, sharding constraints, a propagation barrier, and a tied sharding
// group. It seeds the studio IR editor for interactive experimentation.
func init() {
	MustRegister(WorkloadPreset{
		ID:           "shardy-playground",
		Name:         "Custom Shardy MLIR Playground",
		Category:     "Playground",
		Summary:      "Editable Shardy MLIR starter with mesh axes, sharding constraints, propagation barrier, and tied sharding group.",
		Description:  "Starter module for the interactive Shardy IR editor. Edit the sdy.mesh axes, #sdy.sharding constraints, or operations and re-run propagation, collective synthesis, and simulation live.",
		Topology:     "NVL72",
		Algorithm:    "pat-allreduce",
		Tags:         []string{"playground", "mlir", "shardy", "editor", "starter", "constraints"},
		ExpectedMFU:  66.0,
		BaselineMFU:  40.0,
		MFUGainPct:   65.0,
		PipelineMode: "1f1b",
		Source: `sdy.mesh @playground = <["data"=2, "tensor"=4]>

#sdy.sharding = #sdy.sharding<@playground, [{"data"}, {"tensor"}]>

func.func @playground(%x: tensor<128x512xbf16>, %w: tensor<512x512xbf16>) -> tensor<128x512xbf16> {
  %h = stablehlo.dot_general %x, %w {name = "proj", async = true} : (tensor<128x512xbf16>, tensor<512x512xbf16>) -> tensor<128x512xbf16>
  %a = stablehlo.add %h, %h {name = "act", activation = "gelu"} : (tensor<128x512xbf16>, tensor<128x512xbf16>) -> tensor<128x512xbf16>
  sdy.sharding_constraint %x, sharding=#sdy.sharding<@playground, [{"data"}, {"tensor"}]>
  sdy.sharding_constraint %a, sharding=#sdy.sharding<@playground, [{"data"}, {"tensor"}]>
  sdy.propagation_barrier %h, direction = "backward"
  sdy.sharding_group @tied = [%x, %w]
  return %a : tensor<128x512xbf16>
}`,
	})
	RegisterAlias("playground", "shardy-playground")
	RegisterAlias("custom-mlir", "shardy-playground")
}

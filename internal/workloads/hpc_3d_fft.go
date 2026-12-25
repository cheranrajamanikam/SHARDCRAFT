package workloads

// Scientific 3D-FFT spectral preset: pencil decomposition transposes spectral
// slabs with an explicit All-to-All collective before twiddle multiplication.
// The source is an MLIR/Shardy module demonstrating explicit collective ops.
func init() {
	MustRegister(WorkloadPreset{
		ID:           "hpc-3d-fft",
		Name:         "Scientific 3D-FFT All-to-All Spectral",
		Category:     "HPC / Scientific",
		Summary:      "3D-FFT pencil decomposition with explicit spectral All-to-All transpose and twiddle multiplication on Dragonfly.",
		Description:  "HPC spectral workload expressed as a Shardy MLIR module on data=2 x spectral=4. An explicit sdy.all_to_all transposes spectral slabs before the twiddle multiply, modeling the communication-heavy transpose phase of a distributed 3D FFT.",
		Topology:     "Dragonfly-64",
		Algorithm:    "hierarchical-alltoall",
		Tags:         []string{"hpc", "fft", "3d-fft", "all-to-all", "spectral", "mlir", "dragonfly"},
		ExpectedMFU:  61.0,
		BaselineMFU:  35.0,
		MFUGainPct:   74.3,
		PipelineMode: "1f1b",
		Source: `sdy.mesh @fft_mesh = <["data"=2, "spectral"=4]>
func.func @fft3d(%x: tensor<64x256xf32>) -> tensor<64x256xf32> {
  %t = sdy.all_to_all "spectral" %x, out_sharding=#sdy.sharding<@fft_mesh, [{"spectral"}, {"data"}]> : tensor<64x256xf32>
  %y = stablehlo.add %t, %t {name = "twiddle_multiply", fft_3d = true, transform = "3d-fft"} : (tensor<64x256xf32>, tensor<64x256xf32>) -> tensor<64x256xf32>
  sdy.sharding_constraint %x, sharding=#sdy.sharding<@fft_mesh, [{"data"}, {"spectral"}]>
  return %y : tensor<64x256xf32>
}`,
	})
	RegisterAlias("3d-fft", "hpc-3d-fft")
	RegisterAlias("fft", "hpc-3d-fft")
}

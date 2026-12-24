package ir

import (
	"math"
	"testing"
)

func TestFLOPsEstimatorForCoreOps(t *testing.T) {
	mesh := DeviceMesh{Name: "m", Axes: []MeshAxis{{"data", 2}}}
	g := NewComputationGraph("flops", mesh)
	mustAdd := func(tn *TensorNode) {
		t.Helper()
		if err := g.AddTensor(tn); err != nil {
			t.Fatal(err)
		}
	}
	mustAdd(&TensorNode{Name: "x", Shape: NewShape(4, 8, 16), DType: BF16, Role: RoleActivation})
	mustAdd(&TensorNode{Name: "w", Shape: NewShape(16, 32), DType: BF16, Role: RoleWeight})
	mustAdd(&TensorNode{Name: "y", Shape: NewShape(4, 8, 32), DType: BF16})
	mustAdd(&TensorNode{Name: "q", Shape: NewShape(2, 4, 128, 64), DType: BF16})
	mustAdd(&TensorNode{Name: "attn", Shape: NewShape(2, 4, 128, 64), DType: BF16})
	mustAdd(&TensorNode{Name: "tokens", Shape: NewShape(64, 256), DType: BF16})
	mustAdd(&TensorNode{Name: "logits", Shape: NewShape(64, 8), DType: FP32})
	mustAdd(&TensorNode{Name: "sum", Shape: NewShape(64), DType: FP32})
	ops := []*GraphOp{
		{ID: "dot", Kind: OpDotGeneral, Name: "dot", Inputs: []string{"x", "w"}, Outputs: []string{"y"}},
		{ID: "attn", Kind: OpFlashAttention, Name: "attn", Inputs: []string{"q", "q", "q"}, Outputs: []string{"attn"}},
		{ID: "router", Kind: OpMoERouter, Name: "router", Inputs: []string{"tokens"}, Outputs: []string{"logits"}},
		{ID: "sum", Kind: OpReduce, Name: "sum", Inputs: []string{"logits"}, Outputs: []string{"sum"}},
	}
	for _, op := range ops {
		if err := g.AddOp(op); err != nil {
			t.Fatal(err)
		}
	}
	dot := EstimateOpFLOPs(ops[0], g)
	wantDot := 2.0 * float64(4*8*32) * 16
	if dot != wantDot {
		t.Fatalf("dot FLOPs = %v, want %v", dot, wantDot)
	}
	attn := EstimateOpFLOPs(ops[1], g)
	wantAttn := float64(2*4) * (4.0*128*128*64 + 5.0*128*128)
	if math.Abs(attn-wantAttn) > 1 {
		t.Fatalf("attention FLOPs = %v, want %v", attn, wantAttn)
	}
	if got := EstimateOpFLOPs(ops[2], g); got != 2.0*64*8*256 {
		t.Fatalf("router FLOPs = %v", got)
	}
	if got := EstimateGraphFLOPs(g); got <= dot {
		t.Fatalf("graph FLOPs too small: %v", got)
	}
	if ai := EstimateArithmeticIntensity(ops[0], g); ai <= 0 {
		t.Fatalf("arithmetic intensity = %v", ai)
	}
	cMs, mMs := EstimateRooflineMs(ops[0], g, 1000, 8000)
	if cMs <= 0 || mMs <= 0 {
		t.Fatalf("roofline estimates must be positive: %v %v", cMs, mMs)
	}
}

func TestHBMFootprintAndOOM(t *testing.T) {
	mesh := DeviceMesh{Name: "m", Axes: []MeshAxis{{"data", 2}, {"tensor", 4}}}
	g := NewComputationGraph("hbm", mesh)
	_ = g.AddTensor(&TensorNode{Name: "act", Shape: NewShape(8, 1024, 1024), DType: BF16, Role: RoleActivation})
	_ = g.AddTensor(&TensorNode{Name: "weight", Shape: NewShape(4096, 4096), DType: BF16, Role: RoleWeight})
	_ = g.AddTensor(&TensorNode{Name: "kv", Shape: NewShape(8, 32, 128, 128), DType: FP8, Role: RoleKVCache})
	_ = g.AddOp(&GraphOp{ID: "a", Kind: OpElementwise, Name: "a", Inputs: []string{"act"}, Outputs: []string{"act2"}})
	_ = g.AddTensor(&TensorNode{Name: "act2", Shape: NewShape(8, 1024, 1024), DType: BF16})
	res := AnalyzeHBM(g, nil, 0.05) // 50 MB capacity forces OOM
	if !res.OOM || res.HeadroomGB >= 0 {
		t.Fatalf("expected OOM at 50MB, got %+v", res.PerChip)
	}
	if res.PerChip.WeightsBytes <= 0 || res.PerChip.ActivationsBytes <= 0 || res.PerChip.KVCacheBytes <= 0 {
		t.Fatalf("missing role accounting: %+v", res.PerChip)
	}
	shard := map[string]TensorSharding{
		"act":    {Mesh: "m", Dims: []DimensionSharding{{Axes: []AxisRef{A("data")}}, {}, {}}},
		"weight": {Mesh: "m", Dims: []DimensionSharding{{Axes: []AxisRef{A("tensor")}}, {}}},
	}
	sharded := AnalyzeHBM(g, shard, 0.05)
	if sharded.PerChip.ActivationsBytes >= res.PerChip.ActivationsBytes {
		t.Fatal("data sharding should reduce per-chip activations")
	}
	if sharded.PerChip.WeightsBytes >= res.PerChip.WeightsBytes {
		t.Fatal("tensor sharding should reduce per-chip weights")
	}
	if sharded.LargestTensor == "" || len(sharded.Tensors) == 0 {
		t.Fatal("tensor footprint details missing")
	}
}

func TestGraphVerifierCatchesErrors(t *testing.T) {
	mesh := DeviceMesh{Name: "m", Axes: []MeshAxis{{"data", 2}, {"tensor", 4}}}
	g := NewComputationGraph("verify", mesh)
	_ = g.AddTensor(&TensorNode{Name: "a", Shape: NewShape(3, 16), DType: BF16, Sharding: &TensorSharding{Mesh: "m", Dims: []DimensionSharding{{Axes: []AxisRef{A("data")}}, {}}}})
	_ = g.AddTensor(&TensorNode{Name: "b", Shape: NewShape(16, 8), DType: FP16})
	_ = g.AddTensor(&TensorNode{Name: "c", Shape: NewShape(3, 8), DType: BF16})
	_ = g.AddOp(&GraphOp{ID: "bad_dot", Kind: OpDotGeneral, Name: "bad_dot", Inputs: []string{"a", "b"}, Outputs: []string{"c"}})
	issues := Verify(g)
	found := map[string]bool{}
	for _, is := range issues {
		found[is.Code] = true
	}
	for _, code := range []string{"E_DIVISIBILITY", "E_DTYPE_MISMATCH"} {
		if !found[code] {
			t.Errorf("expected %s in %v", code, issues)
		}
	}
	if err := VerifyGraph(g); err == nil {
		t.Fatal("VerifyGraph should fail")
	}
	// Cycle detection.
	cyc := NewComputationGraph("cycle", mesh)
	_ = cyc.AddTensor(&TensorNode{Name: "x", Shape: NewShape(2, 4), DType: FP32})
	_ = cyc.AddTensor(&TensorNode{Name: "y", Shape: NewShape(2, 4), DType: FP32})
	_ = cyc.AddOp(&GraphOp{ID: "o1", Kind: OpElementwise, Name: "o1", Inputs: []string{"x"}, Outputs: []string{"y"}})
	// Force a cycle by rewriting input to its own output.
	cyc.Ops[0].Inputs = []string{"y"}
	// Make producer relation cyclic with a second op that produces x from y.
	_ = cyc.AddOp(&GraphOp{ID: "o2", Kind: OpElementwise, Name: "o2", Inputs: []string{"y"}, Outputs: []string{"x"}})
	cyc.Tensors["x"].Producer = "o2"
	if !cyc.HasCycle() {
		t.Fatal("expected cycle detection")
	}
}

func TestTopologicalSortDeterministic(t *testing.T) {
	mesh := DeviceMesh{Name: "m", Axes: []MeshAxis{{"data", 1}}}
	g := NewComputationGraph("topo", mesh)
	for _, n := range []string{"x", "a", "b", "c"} {
		_ = g.AddTensor(&TensorNode{Name: n, Shape: NewShape(4, 4), DType: FP32})
	}
	// b depends on a; both added before unrelated c.
	_ = g.AddOp(&GraphOp{ID: "op_b", Kind: OpElementwise, Name: "op_b", Inputs: []string{"a"}, Outputs: []string{"b"}})
	_ = g.AddOp(&GraphOp{ID: "op_a", Kind: OpElementwise, Name: "op_a", Inputs: []string{"x"}, Outputs: []string{"a"}})
	_ = g.AddOp(&GraphOp{ID: "op_c", Kind: OpElementwise, Name: "op_c", Inputs: []string{"x"}, Outputs: []string{"c"}})
	order, err := g.TopologicalSort()
	if err != nil {
		t.Fatal(err)
	}
	pos := map[string]int{}
	for i, op := range order {
		pos[op.ID] = i
	}
	if pos["op_a"] > pos["op_b"] {
		t.Fatalf("dependency order violated: %v", pos)
	}
}

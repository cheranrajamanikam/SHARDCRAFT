package shardy

import (
	"testing"

	"github.com/cheranrajamanikam/shardcraft/pkg/ir"
)

func testMesh(axes ...ir.MeshAxis) ir.DeviceMesh {
	return ir.DeviceMesh{Name: "test_mesh", Axes: axes}
}

func ax(name string, size int) ir.MeshAxis { return ir.MeshAxis{Name: name, Size: size} }

func mustAddTensor(t *testing.T, g *ir.ComputationGraph, name string, shape ir.TensorShape, dtype ir.DType, role ir.TensorRole) {
	t.Helper()
	if role == "" {
		role = ir.RoleActivation
	}
	if err := g.AddTensor(&ir.TensorNode{Name: name, Shape: shape, DType: dtype, Role: role}); err != nil {
		t.Fatalf("AddTensor(%s): %v", name, err)
	}
}

func mustAddOp(t *testing.T, g *ir.ComputationGraph, op *ir.GraphOp) {
	t.Helper()
	if err := g.AddOp(op); err != nil {
		t.Fatalf("AddOp(%s): %v", op.ID, err)
	}
}

func shardDim(ts ir.TensorSharding, mesh ir.DeviceMesh, dim int, axes ...string) ir.TensorSharding {
	out := ts.Clone()
	out.EnsureDims(dim + 1)
	out.Mesh = mesh.Name
	if dim >= 0 {
		out.Dims[dim].Axes = nil
		for _, a := range axes {
			out.Dims[dim].Axes = append(out.Dims[dim].Axes, ir.AxisRef{Name: a})
		}
	}
	return out
}

func seedPinned(t *testing.T, g *ir.ComputationGraph, tensor string, dim int, axes ...string) {
	t.Helper()
	var ts ir.TensorSharding
	if existing := g.Tensors[tensor].Sharding; existing != nil {
		ts = existing.Clone()
	} else {
		ts = ir.TensorSharding{Mesh: g.Mesh.Name}
	}
	ts.EnsureDims(g.Tensors[tensor].Shape.Rank())
	ts = shardDim(ts, g.Mesh, dim, axes...)
	ts.Dims[dim].Closed = true
	g.Tensors[tensor].Sharding = &ts
}

func TestDotGeneralRuleFactors(t *testing.T) {
	g := ir.NewComputationGraph("dot_rule", testMesh(ax("data", 2), ax("tensor", 2)))
	mustAddTensor(t, g, "lhs", ir.NewShape(2, 8, 16), ir.BF16, ir.RoleActivation)
	mustAddTensor(t, g, "rhs", ir.NewShape(2, 16, 4), ir.BF16, ir.RoleWeight)
	mustAddTensor(t, g, "out", ir.NewShape(2, 8, 4), ir.BF16, ir.RoleActivation)
	op := &ir.GraphOp{ID: "dot", Name: "dot", Kind: ir.OpDotGeneral, Inputs: []string{"lhs", "rhs"}, Outputs: []string{"out"}}
	mustAddOp(t, g, op)

	rule := BuildRule(op, g)
	if err := rule.Validate(); err != nil {
		t.Fatalf("dot rule invalid: %v", err)
	}
	if !rule.Contracting {
		t.Fatal("dot rule must mark a contracting factor")
	}
	contracting := rule.FactorByKind(FactorContracting)
	if len(contracting) != 1 {
		t.Fatalf("want 1 contracting factor, got %d", len(contracting))
	}
	want := []TensorDimRef{inRef(0, 2), inRef(1, 1)}
	if len(contracting[0].Dims) != 2 || contracting[0].Dims[0] != want[0] || contracting[0].Dims[1] != want[1] {
		t.Fatalf("contracting dims = %+v, want %+v", contracting[0].Dims, want)
	}
	batch, ok := rule.FactorByName("batch_0")
	if !ok || len(batch.Dims) != 3 {
		t.Fatalf("batch_0 factor missing or wrong arity: %+v", batch)
	}
	if m, ok := rule.FactorByName("M"); !ok || m.Dims[0] != inRef(0, 1) || m.Dims[1] != outRef(0, 1) {
		t.Fatalf("M factor wrong: %+v", m)
	}
	if n, ok := rule.FactorByName("N"); !ok || n.Dims[0] != inRef(1, 2) || n.Dims[1] != outRef(0, 2) {
		t.Fatalf("N factor wrong: %+v", n)
	}
}

func TestDotGeneralPropagationAndUnreduced(t *testing.T) {
	g := ir.NewComputationGraph("dot_prop", testMesh(ax("tensor", 2)))
	mustAddTensor(t, g, "lhs", ir.NewShape(8, 16), ir.BF16, ir.RoleActivation)
	mustAddTensor(t, g, "rhs", ir.NewShape(16, 4), ir.BF16, ir.RoleWeight)
	mustAddTensor(t, g, "out", ir.NewShape(8, 4), ir.BF16, ir.RoleActivation)
	op := &ir.GraphOp{ID: "gemm", Name: "gemm", Kind: ir.OpDotGeneral, Inputs: []string{"lhs", "rhs"}, Outputs: []string{"out"}}
	mustAddOp(t, g, op)
	seedPinned(t, g, "lhs", 1, "tensor")

	opts := DefaultPropagationOptions()
	opts.RecordTrace = true
	res := Solve(g, opts)
	if !res.Converged {
		t.Fatalf("solver did not converge: %+v", res.Audit)
	}
	sh := res.Shardings
	if got := sh["rhs"].AxisNames(0); len(got) != 1 || got[0] != "tensor" {
		t.Fatalf("rhs contracting dim axes = %v, want [tensor]", got)
	}
	if got := sh["lhs"].AxisNames(1); len(got) != 1 || got[0] != "tensor" {
		t.Fatalf("lhs contracting dim axes = %v, want [tensor]", got)
	}
	if !sh["out"].HasUnreduced("tensor") {
		t.Fatalf("output should carry unreduced tensor axis, got %+v", sh["out"].Unreduced)
	}
}

func TestFlashAttentionRuleAndPropagation(t *testing.T) {
	g := ir.NewComputationGraph("attn_rule", testMesh(ax("tensor", 2), ax("data", 2)))
	shape := ir.NewShape(2, 4, 128, 64)
	for _, n := range []string{"q", "k", "v", "o"} {
		mustAddTensor(t, g, n, shape, ir.BF16, ir.RoleActivation)
	}
	op := &ir.GraphOp{ID: "attn", Name: "attn", Kind: ir.OpFlashAttention, Inputs: []string{"q", "k", "v"}, Outputs: []string{"o"}}
	mustAddOp(t, g, op)

	rule := BuildRule(op, g)
	if err := rule.Validate(); err != nil {
		t.Fatalf("attention rule invalid: %v", err)
	}
	if batch, ok := rule.FactorByName("batch"); !ok || len(batch.Dims) != 4 {
		t.Fatalf("attention batch factor should span Q/K/V/O, got %+v", batch)
	}
	if head, ok := rule.FactorByName("head"); !ok || len(head.Dims) != 4 {
		t.Fatalf("attention head factor should span Q/K/V/O, got %+v", head)
	}
	if seq, ok := rule.FactorByName("sequence_q"); !ok || len(seq.Dims) < 2 {
		t.Fatalf("attention sequence factor wrong: %+v", seq)
	}
	// Q sequence dim sharded on tensor must propagate to K, V, and output.
	seedPinned(t, g, "q", 2, "tensor")
	res := Solve(g, DefaultPropagationOptions())
	for _, n := range []string{"k", "v", "o"} {
		if got := res.Shardings[n].AxisNames(2); len(got) != 1 || got[0] != "tensor" {
			t.Fatalf("%s dim 2 axes = %v, want [tensor]", n, got)
		}
	}
	// Output batch seeding propagates backward to all four operands' batch dims.
	seedPinned(t, g, "o", 0, "data")
	res = Solve(g, DefaultPropagationOptions())
	for _, n := range []string{"q", "k", "v"} {
		if got := res.Shardings[n].AxisNames(0); len(got) != 1 || got[0] != "data" {
			t.Fatalf("%s dim 0 axes = %v, want [data]", n, got)
		}
	}
}

func TestMoERouterRuleAndPropagation(t *testing.T) {
	g := ir.NewComputationGraph("moe_rule", testMesh(ax("data", 2), ax("expert", 2)))
	mustAddTensor(t, g, "tokens", ir.NewShape(32, 64), ir.BF16, ir.RoleActivation)
	mustAddTensor(t, g, "router_w", ir.NewShape(64, 8), ir.BF16, ir.RoleWeight)
	mustAddTensor(t, g, "logits", ir.NewShape(32, 8), ir.FP32, ir.RoleActivation)
	op := &ir.GraphOp{ID: "router", Name: "router", Kind: ir.OpMoERouter, Inputs: []string{"tokens", "router_w"}, Outputs: []string{"logits"}}
	mustAddOp(t, g, op)

	rule := BuildRule(op, g)
	if err := rule.Validate(); err != nil {
		t.Fatalf("moe rule invalid: %v", err)
	}
	if tok, ok := rule.FactorByName("token"); !ok || tok.Kind != FactorToken || tok.Dims[0] != inRef(0, 0) || tok.Dims[1] != outRef(0, 0) {
		t.Fatalf("moe token factor wrong: %+v", tok)
	}
	if exp, ok := rule.FactorByName("expert"); !ok || exp.Kind != FactorExpert {
		t.Fatalf("moe expert factor missing: %+v", exp)
	}
	seedPinned(t, g, "tokens", 0, "data")
	res := Solve(g, DefaultPropagationOptions())
	if got := res.Shardings["logits"].AxisNames(0); len(got) != 1 || got[0] != "data" {
		t.Fatalf("logits token dim axes = %v, want [data]", got)
	}
}

func TestElementwiseLayoutReduceAndGatherRules(t *testing.T) {
	g := ir.NewComputationGraph("misc_rules", testMesh(ax("tensor", 2), ax("data", 2)))
	mustAddTensor(t, g, "x", ir.NewShape(4, 8), ir.FP32, ir.RoleActivation)
	mustAddTensor(t, g, "bias", ir.NewShape(1, 8), ir.FP32, ir.RoleWeight)
	mustAddTensor(t, g, "add_out", ir.NewShape(4, 8), ir.FP32, ir.RoleActivation)
	add := &ir.GraphOp{ID: "add", Name: "add", Kind: ir.OpElementwise, Inputs: []string{"x", "bias"}, Outputs: []string{"add_out"}}
	mustAddOp(t, g, add)
	addRule := BuildRule(add, g)
	if err := addRule.Validate(); err != nil {
		t.Fatalf("elementwise rule invalid: %v", err)
	}
	for _, f := range addRule.Factors {
		for _, d := range f.Dims {
			if d == inRef(1, 0) {
				t.Fatalf("broadcasted dim 0 of bias must not join an elementwise factor: %+v", f)
			}
		}
	}

	// reduce over trailing dim
	mustAddTensor(t, g, "rout", ir.NewShape(4), ir.FP32, ir.RoleActivation)
	red := &ir.GraphOp{ID: "sum", Name: "sum", Kind: ir.OpReduce, Inputs: []string{"x"}, Outputs: []string{"rout"}, Attrs: map[string]any{"axes": []int{1}}}
	mustAddOp(t, g, red)
	redRule := BuildRule(red, g)
	if !redRule.Reduction || len(redRule.FactorByKind(FactorReduction)) != 1 {
		t.Fatalf("reduce rule must expose one reduction factor: %+v", redRule.Factors)
	}

	// transpose
	mustAddTensor(t, g, "xt", ir.NewShape(8, 4), ir.FP32, ir.RoleActivation)
	tr := &ir.GraphOp{ID: "tr", Name: "tr", Kind: ir.OpTranspose, Inputs: []string{"x"}, Outputs: []string{"xt"}, Attrs: map[string]any{"perm": []int{1, 0}}}
	mustAddOp(t, g, tr)
	trRule := BuildRule(tr, g)
	f0, ok := trRule.FactorByName("perm_0")
	if !ok || f0.Dims[0] != inRef(0, 1) || f0.Dims[1] != outRef(0, 0) {
		t.Fatalf("transpose perm_0 wrong: %+v", f0)
	}

	// broadcast_in_dim [4] -> [4, 8]
	mustAddTensor(t, g, "v", ir.NewShape(4), ir.FP32, ir.RoleActivation)
	mustAddTensor(t, g, "vb", ir.NewShape(4, 8), ir.FP32, ir.RoleActivation)
	bc := &ir.GraphOp{ID: "bc", Name: "bc", Kind: ir.OpBroadcastInDim, Inputs: []string{"v"}, Outputs: []string{"vb"}, Attrs: map[string]any{"broadcast_dimensions": []int{0}}}
	mustAddOp(t, g, bc)
	bcRule := BuildRule(bc, g)
	if f, ok := bcRule.FactorByName("broadcast_0"); !ok || f.Dims[0] != inRef(0, 0) || f.Dims[1] != outRef(0, 0) {
		t.Fatalf("broadcast factor wrong: %+v", f)
	}
}

func TestCompatibilityAndSubAxisSplit(t *testing.T) {
	mesh := testMesh(ax("data", 2), ax("tensor", 4))
	shape := ir.NewShape(10, 8)
	if c := CheckCompatibility(mesh, shape, 0, []string{"tensor"}); c.OK {
		t.Fatalf("extent 10 must not be divisible by tensor=4: %+v", c)
	}
	if c := CheckCompatibility(mesh, shape, 1, []string{"tensor"}); !c.OK || c.Local != 2 || c.Product != 4 {
		t.Fatalf("tensor=4 should divide 8 with local 2: %+v", c)
	}
	if c := CheckCompatibility(mesh, shape, 1, []string{"data", "tensor"}); !c.OK || c.Local != 1 {
		t.Fatalf("data*tensor product 8 should divide 8: %+v", c)
	}
	ts := ir.TensorSharding{Mesh: mesh.Name, Dims: []ir.DimensionSharding{{}}}
	if ok, reason := AddAxisCompat(&ts, mesh, ir.NewShape(2, 8), 0, "data"); !ok {
		t.Fatalf("AddAxisCompat failed: %s", reason)
	}
	if ok, _ := AddAxisCompat(&ts, mesh, ir.NewShape(2, 8), 1, "data"); ok {
		t.Fatal("axis already used on another dimension must be rejected")
	}
	composite := ir.AxisRef{Name: "data", SubAxes: []string{"dp0", "dp1"}}
	parts := SplitAxisRef(composite)
	if len(parts) != 2 || parts[0].Name != "data" || parts[0].SubAxes[0] != "dp0" || parts[1].SubAxes[0] != "dp1" {
		t.Fatalf("SplitAxisRef = %+v", parts)
	}
	if single := SplitAxisRef(ir.AxisRef{Name: "tensor"}); len(single) != 1 || single[0].Name != "tensor" {
		t.Fatalf("plain SplitAxisRef changed ref: %+v", single)
	}
}

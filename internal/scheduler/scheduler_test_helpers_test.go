package scheduler

import (
	"testing"

	"github.com/cheranrajamanikam/shardcraft/pkg/ir"
)

func testIRGraph() *ir.ComputationGraph {
	mesh := ir.DeviceMesh{
		Name: "test-mesh",
		Axes: []ir.MeshAxis{{Name: "data", Size: 2}, {Name: "tensor", Size: 4}},
	}
	g := ir.NewComputationGraph("roofline-test", mesh)
	add := func(name string, shape ir.TensorShape, role ir.TensorRole) {
		_ = g.AddTensor(&ir.TensorNode{Name: name, Shape: shape, DType: ir.BF16, Role: role})
	}
	add("x", ir.NewShape(1024, 1024), ir.RoleActivation)
	add("w", ir.NewShape(1024, 1024), ir.RoleWeight)
	add("y", ir.NewShape(1024, 1024), ir.RoleActivation)
	add("z", ir.NewShape(1024, 1024), ir.RoleActivation)
	add("out", ir.NewShape(1024, 1), ir.RoleOutput)
	_ = g.AddOp(&ir.GraphOp{
		ID: "matmul", Kind: ir.OpDotGeneral, Name: "matmul",
		Inputs: []string{"x", "w"}, Outputs: []string{"y"},
		Attrs: map[string]any{"lhs_contracting_dims": []int{1}, "rhs_contracting_dims": []int{0}},
	})
	_ = g.AddOp(&ir.GraphOp{ID: "act", Kind: ir.OpElementwise, Name: "act", Inputs: []string{"y"}, Outputs: []string{"z"}})
	_ = g.AddOp(&ir.GraphOp{ID: "reduce", Kind: ir.OpReduce, Name: "reduce", Inputs: []string{"z"}, Outputs: []string{"out"}})
	return g
}

func assertNearSch(t *testing.T, name string, got, want float64, tol float64) {
	t.Helper()
	if tol <= 0 {
		tol = 1e-9
	}
	scale := 1.0
	if want > scale {
		scale = want
	}
	if absSch(got-want) > tol*scale {
		t.Fatalf("%s: got %v, want %v", name, got, want)
	}
}

func absSch(v float64) float64 {
	if v < 0 {
		return -v
	}
	return v
}

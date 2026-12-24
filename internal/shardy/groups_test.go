package shardy

import (
	"reflect"
	"testing"

	"github.com/cheranrajamanikam/shardcraft/pkg/ir"
)

func TestUnionFindAndGroupEquivalenceClasses(t *testing.T) {
	uf := NewUnionFind("a", "b", "c", "d")
	if !uf.Union("a", "b") || uf.Union("a", "b") {
		t.Fatal("Union should report whether components merged")
	}
	uf.Union("c", "d")
	if !uf.Connected("a", "b") {
		t.Fatal("a and b should be connected")
	}
	if uf.Connected("a", "c") {
		t.Fatal("a and c are in different components")
	}
	uf.Union("b", "d")
	if !uf.Connected("a", "c") {
		t.Fatal("a and c should now be connected through d")
	}
	groups := uf.Groups()
	if len(groups) != 1 || !reflect.DeepEqual(groups[0], []string{"a", "b", "c", "d"}) {
		t.Fatalf("Groups = %v", groups)
	}
	if got := uf.Component("c"); !reflect.DeepEqual(got, []string{"a", "b", "c", "d"}) {
		t.Fatalf("Component(c) = %v", got)
	}
	if !uf.Connected("a", "a") {
		t.Fatal("Find must connect a node to itself")
	}

	g := ir.NewComputationGraph("groups", testMesh(ax("data", 2)))
	mustAddTensor(t, g, "x", ir.NewShape(4), ir.FP32, ir.RoleActivation)
	mustAddTensor(t, g, "y", ir.NewShape(4), ir.FP32, ir.RoleActivation)
	mustAddTensor(t, g, "z", ir.NewShape(4), ir.FP32, ir.RoleActivation)
	mustAddTensor(t, g, "free", ir.NewShape(4), ir.FP32, ir.RoleActivation)
	g.Directives = []ir.Directive{
		{ID: "grp1", Kind: ir.DirectiveShardingGroup, Group: "tied", Targets: []string{"x", "y"}},
		{ID: "grp2", Kind: ir.DirectiveShardingGroup, Group: "tied", Targets: []string{"y", "z"}},
	}
	uf = GroupEquivalenceClasses(g)
	if !uf.Connected("x", "z") || uf.Connected("x", "free") {
		t.Fatalf("GroupEquivalenceClasses failed: groups=%v", uf.Groups())
	}
	membership := GroupMembership(g)
	if !reflect.DeepEqual(membership["y"], []string{"tied"}) {
		t.Fatalf("GroupMembership(y) = %v", membership["y"])
	}
	classes := g.ShardingGroups()
	if len(classes["tied"]) != 4 {
		t.Fatalf("ShardingGroups(tied) = %v", classes["tied"])
	}
}

func TestSynchronizeGroupsPropagatesAxesAndUnreduced(t *testing.T) {
	mesh := testMesh(ax("data", 2), ax("tensor", 4))
	g := ir.NewComputationGraph("sync", mesh)
	for _, n := range []string{"a", "b", "c"} {
		mustAddTensor(t, g, n, ir.NewShape(8, 8), ir.BF16, ir.RoleActivation)
	}
	g.Directives = []ir.Directive{
		{ID: "grp", Kind: ir.DirectiveShardingGroup, Group: "g", Targets: []string{"a", "b", "c"}},
	}
	sh := map[string]ir.TensorSharding{}
	for _, n := range []string{"a", "b", "c"} {
		ts := ir.TensorSharding{Mesh: mesh.Name}
		ts.EnsureDims(2)
		sh[n] = ts
	}
	a := sh["a"]
	a.Dims[0].Axes = []ir.AxisRef{{Name: "data"}}
	a.AddUnreduced("tensor")
	sh["a"] = a
	fixed := map[string]bool{"a": true}
	changed, err := SynchronizeGroups(g, sh, fixed)
	if err != nil {
		t.Fatalf("SynchronizeGroups: %v", err)
	}
	if changed != 2 {
		t.Fatalf("changed = %d, want 2 (b and c)", changed)
	}
	for _, n := range []string{"a", "b", "c"} {
		if got := sh[n].AxisNames(0); !reflect.DeepEqual(got, []string{"data"}) {
			t.Fatalf("%s dim0 = %v, want [data]", n, got)
		}
		if !sh[n].HasUnreduced("tensor") {
			t.Fatalf("%s missing synchronized unreduced tensor", n)
		}
	}
	// Idempotent: a second pass makes no changes.
	changed, err = SynchronizeGroups(g, sh, fixed)
	if err != nil || changed != 0 {
		t.Fatalf("second sync = %d, %v; want 0, nil", changed, err)
	}
}

func TestSynchronizeGroupsClosedConflictIsError(t *testing.T) {
	mesh := testMesh(ax("data", 2), ax("tensor", 2))
	g := ir.NewComputationGraph("closed_conflict", mesh)
	mustAddTensor(t, g, "a", ir.NewShape(4), ir.FP32, ir.RoleActivation)
	mustAddTensor(t, g, "b", ir.NewShape(4), ir.FP32, ir.RoleActivation)
	g.Directives = []ir.Directive{
		{ID: "grp", Kind: ir.DirectiveShardingGroup, Group: "g", Targets: []string{"a", "b"}},
	}
	sh := map[string]ir.TensorSharding{}
	for i, n := range []string{"a", "b"} {
		ts := ir.TensorSharding{Mesh: mesh.Name, Dims: []ir.DimensionSharding{{Closed: true}}}
		if i == 0 {
			ts.Dims[0].Axes = []ir.AxisRef{{Name: "data"}}
		} else {
			ts.Dims[0].Axes = []ir.AxisRef{{Name: "tensor"}}
		}
		sh[n] = ts
	}
	if _, err := SynchronizeGroups(g, sh, nil); err == nil {
		t.Fatal("closed dimension with conflicting group axes must error")
	}

	// Compatible closed shardings synchronize successfully.
	sh["b"] = ir.TensorSharding{Mesh: mesh.Name, Dims: []ir.DimensionSharding{{Closed: true, Axes: []ir.AxisRef{{Name: "data"}}}}}
	if _, err := SynchronizeGroups(g, sh, nil); err != nil {
		t.Fatalf("compatible closed group sync failed: %v", err)
	}
}

func TestUnreducedTrackerMarkCarryDefer(t *testing.T) {
	mesh := testMesh(ax("tensor", 2))
	u := NewUnreducedTracker(mesh)
	if !u.Mark("a", "tensor", "seed") || u.Mark("a", "tensor", "dup") {
		t.Fatal("Mark should report only first insert")
	}
	u.Mark("a", "data", "seed")
	if got := u.Axes("a"); !reflect.DeepEqual(got, []string{"data", "tensor"}) {
		t.Fatalf("Axes(a) = %v, want sorted [data tensor]", got)
	}
	if !u.Has("a", "data") || u.Has("a", "missing") {
		t.Fatal("Has returned wrong result")
	}
	if u.Origin("a", "tensor") != "seed" {
		t.Fatalf("Origin = %q", u.Origin("a", "tensor"))
	}
	d1 := u.Defer("a", "tensor", "op1", "consumer needs complete value", []string{"out"})
	d2 := u.Defer("a", "tensor", "op1", "duplicate", nil)
	if d1.ID != d2.ID || len(u.Pending()) != 1 {
		t.Fatalf("duplicate Defer must collapse: %+v", u.Pending())
	}
	if len(u.DeferredForTensor("a")) != 1 {
		t.Fatal("DeferredForTensor failed")
	}
	if !u.Clear("a", "data") || u.Clear("a", "data") {
		t.Fatal("Clear should report only the first removal")
	}

	// Carry through elementwise and defer at a dot_general consumer.
	g := ir.NewComputationGraph("carry", mesh)
	mustAddTensor(t, g, "x", ir.NewShape(4, 8), ir.BF16, ir.RoleActivation)
	mustAddTensor(t, g, "mid", ir.NewShape(4, 8), ir.BF16, ir.RoleActivation)
	mustAddTensor(t, g, "w", ir.NewShape(8, 4), ir.BF16, ir.RoleWeight)
	mustAddTensor(t, g, "out", ir.NewShape(4, 4), ir.BF16, ir.RoleActivation)
	addOp := &ir.GraphOp{ID: "add", Name: "add", Kind: ir.OpElementwise, Inputs: []string{"x"}, Outputs: []string{"mid"}}
	dotOp := &ir.GraphOp{ID: "dot", Name: "dot", Kind: ir.OpDotGeneral, Inputs: []string{"mid", "w"}, Outputs: []string{"out"}}
	mustAddOp(t, g, addOp)
	mustAddOp(t, g, dotOp)
	sh := map[string]ir.TensorSharding{}
	for name, t := range g.Tensors {
		ts := ir.TensorSharding{Mesh: mesh.Name}
		ts.EnsureDims(t.Shape.Rank())
		sh[name] = ts
	}
	tr := NewUnreducedTracker(mesh)
	tr.Mark("x", "tensor", "mm0")
	events := tr.Propagate(addOp, sh)
	if len(events) == 0 || events[0].Action != "carry" || !tr.Has("mid", "tensor") {
		t.Fatalf("elementwise carry events = %+v, mid axes = %v", events, tr.Axes("mid"))
	}
	if !sh["mid"].HasUnreduced("tensor") {
		t.Fatalf("carry must update sharding map: %+v", sh["mid"])
	}
	events = tr.Propagate(dotOp, sh)
	sawDeferred := false
	for _, ev := range events {
		if ev.Action == "deferred" && ev.Tensor == "mid" && ev.Axis == "tensor" {
			sawDeferred = true
		}
	}
	if !sawDeferred {
		t.Fatalf("dot_general must defer reduction of unreduced operand: %+v", events)
	}
	pending := tr.Pending()
	if len(pending) != 1 || pending[0].Tensor != "mid" || pending[0].Axis != "tensor" || pending[0].Source != "dot" {
		t.Fatalf("Pending = %+v", pending)
	}
	applied := tr.ApplyToSharding("mid", sh["mid"])
	if !applied.HasUnreduced("tensor") {
		t.Fatalf("ApplyToSharding lost unreduced axis: %+v", applied)
	}
}

func TestUnreducedEndToEndSolve(t *testing.T) {
	mesh := testMesh(ax("tensor", 2))
	g := ir.NewComputationGraph("unreduced_e2e", mesh)
	mustAddTensor(t, g, "lhs", ir.NewShape(8, 16), ir.BF16, ir.RoleActivation)
	mustAddTensor(t, g, "rhs", ir.NewShape(16, 8), ir.BF16, ir.RoleWeight)
	mustAddTensor(t, g, "h", ir.NewShape(8, 8), ir.BF16, ir.RoleActivation)
	mustAddTensor(t, g, "e", ir.NewShape(8, 8), ir.BF16, ir.RoleActivation)
	mustAddTensor(t, g, "w2", ir.NewShape(8, 4), ir.BF16, ir.RoleWeight)
	mustAddTensor(t, g, "y", ir.NewShape(8, 4), ir.BF16, ir.RoleActivation)
	mustAddOp(t, g, &ir.GraphOp{ID: "mm1", Name: "mm1", Kind: ir.OpDotGeneral, Inputs: []string{"lhs", "rhs"}, Outputs: []string{"h"}})
	mustAddOp(t, g, &ir.GraphOp{ID: "elt", Name: "elt", Kind: ir.OpElementwise, Inputs: []string{"h"}, Outputs: []string{"e"}})
	mustAddOp(t, g, &ir.GraphOp{ID: "mm2", Name: "mm2", Kind: ir.OpDotGeneral, Inputs: []string{"e", "w2"}, Outputs: []string{"y"}})
	seedPinned(t, g, "lhs", 1, "tensor")

	opts := DefaultPropagationOptions()
	opts.UsePriorityRounds = false
	res := Solve(g, opts)
	if !res.Converged {
		t.Fatalf("solve did not converge: %+v", res.Audit)
	}
	if !res.Shardings["h"].HasUnreduced("tensor") {
		t.Fatalf("h should be unreduced on tensor: %+v", res.Shardings["h"])
	}
	if !res.Shardings["e"].HasUnreduced("tensor") {
		t.Fatalf("e should carry unreduced tensor through elementwise: %+v", res.Shardings["e"])
	}
	sawDeferred := false
	for _, d := range res.Deferred {
		if d.Tensor == "e" && d.Axis == "tensor" {
			sawDeferred = true
		}
	}
	if !sawDeferred {
		t.Fatalf("expected deferred reduction at mm2 boundary, got %+v", res.Deferred)
	}
	axesMap := res.Unreduced
	if len(axesMap["h"]) == 0 {
		t.Fatalf("result.Unreduced missing h: %+v", axesMap)
	}
}

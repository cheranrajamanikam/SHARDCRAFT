package shardy

import (
	"reflect"
	"testing"

	"github.com/cheranrajamanikam/shardcraft/pkg/ir"
)

func TestPriorityRoundClassificationAndNormalize(t *testing.T) {
	mesh := testMesh(ax("data", 2), ax("tensor", 2), ax("zero", 2), ax("expert", 4), ax("pipeline", 2))
	mesh.Name = "five_d"
	specs := DefaultRoundSpecs(mesh)
	wantOrder := []PriorityRound{RoundDP, RoundTP, RoundZeRO, RoundEP, RoundPP}
	if len(specs) != len(wantOrder) {
		t.Fatalf("DefaultRoundSpecs len = %d, want %d: %+v", len(specs), len(wantOrder), specs)
	}
	wantAxes := map[PriorityRound]string{RoundDP: "data", RoundTP: "tensor", RoundZeRO: "zero", RoundEP: "expert", RoundPP: "pipeline"}
	for i, s := range specs {
		if s.Round != wantOrder[i] || s.Priority != i {
			t.Fatalf("spec[%d] = %+v, want round %s priority %d", i, s, wantOrder[i], i)
		}
		if len(s.Axes) != 1 || s.Axes[0] != wantAxes[s.Round] {
			t.Fatalf("spec %s axes = %v, want [%s]", s.Round, s.Axes, wantAxes[s.Round])
		}
	}
	for _, tc := range []struct {
		in   string
		want PriorityRound
	}{{"dp", RoundDP}, {"data", RoundDP}, {"tensor", RoundTP}, {"tp", RoundTP}, {"fsdp", RoundZeRO}, {"zero3", RoundZeRO}, {"ep", RoundEP}, {"pipeline", RoundPP}} {
		got, err := ParsePriorityRound(tc.in)
		if err != nil || got != tc.want {
			t.Fatalf("ParsePriorityRound(%q) = %q, %v; want %q", tc.in, got, err, tc.want)
		}
	}
	if _, err := ParsePriorityRound("bogus"); err == nil {
		t.Fatal("ParsePriorityRound should reject unknown round")
	}

	normalized := NormalizeRoundSpecs([]RoundSpec{
		{Round: RoundTP, Axes: []string{"tensor"}},
		{Round: RoundDP, Axes: []string{"data", "dp"}},
		{Round: RoundTP, Axes: []string{"tensor", "model"}},
	})
	if len(normalized) != 2 || normalized[0].Round != RoundDP || normalized[1].Round != RoundTP {
		t.Fatalf("normalized = %+v", normalized)
	}
	if !reflect.DeepEqual(normalized[1].Axes, []string{"tensor", "model"}) {
		t.Fatalf("duplicate round axes not merged/deduped: %v", normalized[1].Axes)
	}
	// Explicit single-round schedule must remain scoped to that round.
	dpOnly := ResolveRoundSpecs(mesh, []RoundSpec{{Round: RoundDP}})
	if len(dpOnly) != 1 || dpOnly[0].Round != RoundDP || !reflect.DeepEqual(dpOnly[0].Axes, []string{"data"}) {
		t.Fatalf("ResolveRoundSpecs DP-only = %+v", dpOnly)
	}
	allowed := AllowedAxesForRound(specs, RoundTP)
	if len(allowed) != 1 || !allowed["tensor"] {
		t.Fatalf("AllowedAxesForRound(TP) = %v", allowed)
	}
	ranks := RoundScheduleString(specs)
	if ranks == "" {
		t.Fatal("RoundScheduleString returned empty")
	}
	if rank, round, ok := AxisRoundRank("expert", specs); !ok || rank != 3 || round != RoundEP {
		t.Fatalf("AxisRoundRank(expert) = %d, %s, %v", rank, round, ok)
	}
}

func TestOpPriorityQueueOrdering(t *testing.T) {
	g := ir.NewComputationGraph("queue", testMesh(ax("data", 2)))
	for _, n := range []string{"x", "h1", "h2", "h3", "dot", "out", "attn", "mo"} {
		mustAddTensor(t, g, n, ir.NewShape(8), ir.FP32, ir.RoleActivation)
	}
	// Elementwise(0), layer_norm(1), reduce(2), dot_general(3), moe_router(4)
	ops := []*ir.GraphOp{
		{ID: "dot", Name: "dot", Kind: ir.OpDotGeneral, Inputs: []string{"x"}, Outputs: []string{"h1"}},
		{ID: "attn", Name: "attn", Kind: ir.OpFlashAttention, Inputs: []string{"h1"}, Outputs: []string{"h2"}},
		{ID: "reduce", Name: "reduce", Kind: ir.OpReduce, Inputs: []string{"h2"}, Outputs: []string{"h3"}},
		{ID: "add", Name: "add", Kind: ir.OpElementwise, Inputs: []string{"h3"}, Outputs: []string{"dot"}},
		{ID: "norm", Name: "norm", Kind: ir.OpLayerNorm, Inputs: []string{"dot"}, Outputs: []string{"out"}},
		{ID: "moe", Name: "moe", Kind: ir.OpMoERouter, Inputs: []string{"out"}, Outputs: []string{"mo"}},
	}
	for _, op := range ops {
		// Graph.AddOp validates producer uniqueness; inputs without producers are
		// still valid SSA values, so each op can be appended in arbitrary order.
		if err := g.AddOp(op); err != nil {
			t.Fatalf("AddOp(%s): %v", op.ID, err)
		}
	}
	got := QueueOrder(g)
	want := []string{"add", "norm", "reduce", "dot", "attn", "moe"}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("QueueOrder = %v, want %v", got, want)
	}
	q := NewOpPriorityQueue()
	for i, op := range g.Ops {
		q.PushOp(op, i, "", false)
	}
	var popped []string
	for q.Len() > 0 {
		if item, ok := q.PopOp(); ok {
			popped = append(popped, item.Op.IDOrName())
		}
	}
	if !reflect.DeepEqual(popped, want) {
		t.Fatalf("priority queue pop order = %v, want %v", popped, want)
	}
	// Input slice must not be mutated by sorting.
	if g.Ops[0].ID != "dot" {
		t.Fatalf("SortOpsByPriority mutated graph op order: %s", g.Ops[0].ID)
	}
	seen := 0
	ProcessReadyOps(g, func(op *ir.GraphOp) bool {
		seen++
		return op.Kind != ir.OpDotGeneral
	})
	if seen != len(g.Ops) {
		t.Fatalf("ProcessReadyOps visited %d ops, want %d", seen, len(g.Ops))
	}
}

func TestPriorityRoundsSolvePropagation(t *testing.T) {
	mesh := testMesh(ax("data", 2), ax("tensor", 2))
	g := ir.NewComputationGraph("rounds", mesh)
	mustAddTensor(t, g, "x", ir.NewShape(4, 8), ir.BF16, ir.RoleActivation)
	mustAddTensor(t, g, "y", ir.NewShape(4, 8), ir.BF16, ir.RoleActivation)
	mustAddOp(t, g, &ir.GraphOp{ID: "e", Name: "e", Kind: ir.OpElementwise, Inputs: []string{"x"}, Outputs: []string{"y"}})
	seedPinned(t, g, "x", 0, "data")
	seedPinned(t, g, "x", 1, "tensor")

	res := Solve(g, DefaultPropagationOptions())
	if !res.Converged {
		t.Fatalf("solve did not converge: %+v", res.Audit)
	}
	if got := res.Shardings["y"].AxisNames(0); !reflect.DeepEqual(got, []string{"data"}) {
		t.Fatalf("y dim0 = %v, want [data]; x=%+v y=%+v audit=%+v trace=%v", got, res.Shardings["x"], res.Shardings["y"], res.Audit, res.Trace)
	}
	if got := res.Shardings["y"].AxisNames(1); !reflect.DeepEqual(got, []string{"tensor"}) {
		t.Fatalf("y dim1 = %v, want [tensor]", got)
	}
	if len(res.Audit.Rounds) != 4 {
		t.Fatalf("default schedule without pipeline axis should run 4 rounds, got %d: %+v", len(res.Audit.Rounds), res.Audit.Rounds)
	}
	for i, want := range []PriorityRound{RoundDP, RoundTP, RoundZeRO, RoundEP} {
		if res.Audit.Rounds[i].Round != want || !res.Audit.Rounds[i].Converged {
			t.Fatalf("round[%d] = %+v, want %s converged", i, res.Audit.Rounds[i], want)
		}
	}
	if res.Audit.Rounds[0].ForwardChanges == 0 {
		t.Fatalf("DP round should propagate data axis: %+v", res.Audit.Rounds[0])
	}
	if res.Audit.Rounds[1].ForwardChanges == 0 {
		t.Fatalf("TP round should propagate tensor axis: %+v", res.Audit.Rounds[1])
	}

	// A single TP round must only propagate the tensor axis.
	single := PropagateRound(g, RoundTP, DefaultPropagationOptions())
	if dims := foundAxis(single, "y", "data"); len(dims) > 0 {
		t.Fatalf("TP-only round leaked data axis onto y dims %v: %+v", dims, single.Shardings["y"])
	}
	if got := single.Shardings["y"].AxisNames(1); !reflect.DeepEqual(got, []string{"tensor"}) {
		t.Fatalf("TP-only round y dim1 = %v, want [tensor]", got)
	}
}

func foundAxis(res *PropagationResult, tensor, axis string) []int {
	var dims []int
	ts, ok := res.Shardings[tensor]
	if !ok {
		return nil
	}
	for d, dim := range ts.Dims {
		for _, a := range dim.Axes {
			if a.Name == axis {
				dims = append(dims, d)
			}
		}
	}
	return dims
}

func TestPriorityRoundsIncludePipelineWhenPresent(t *testing.T) {
	mesh := testMesh(ax("data", 2), ax("tensor", 2), ax("pipeline", 2))
	g := ir.NewComputationGraph("pp", mesh)
	mustAddTensor(t, g, "x", ir.NewShape(8, 8, 4), ir.BF16, ir.RoleActivation)
	mustAddTensor(t, g, "y", ir.NewShape(8, 8, 4), ir.BF16, ir.RoleActivation)
	mustAddOp(t, g, &ir.GraphOp{ID: "layernorm", Name: "layernorm", Kind: ir.OpElementwise, Inputs: []string{"x"}, Outputs: []string{"y"}})
	seedPinned(t, g, "x", 0, "data")
	seedPinned(t, g, "x", 1, "tensor")
	seedPinned(t, g, "x", 2, "pipeline")
	res := Solve(g, DefaultPropagationOptions())
	if !res.Converged {
		t.Fatalf("solve did not converge: %+v", res.Audit)
	}
	if len(res.Audit.Rounds) != 5 || res.Audit.Rounds[4].Round != RoundPP {
		t.Fatalf("expected 5 rounds ending in PP, got %+v", res.Audit.Rounds)
	}
	if got := res.Shardings["y"].AxisNames(2); !reflect.DeepEqual(got, []string{"pipeline"}) {
		t.Fatalf("y pipeline dim = %v, want [pipeline]", got)
	}
}

func TestBarrierDirectionalBlocking(t *testing.T) {
	mesh := testMesh(ax("tensor", 2))
	build := func(barrierDir ir.BarrierDirection) *ir.ComputationGraph {
		g := ir.NewComputationGraph("barrier", mesh)
		mustAddTensor(t, g, "x", ir.NewShape(8), ir.BF16, ir.RoleActivation)
		mustAddTensor(t, g, "y", ir.NewShape(8), ir.BF16, ir.RoleActivation)
		mustAddOp(t, g, &ir.GraphOp{ID: "add", Name: "add", Kind: ir.OpElementwise, Inputs: []string{"x"}, Outputs: []string{"y"}})
		g.Directives = append(g.Directives, ir.Directive{
			ID: "gate", Kind: ir.DirectivePropagationBarrier, Target: "add", Direction: barrierDir,
		})
		seedPinned(t, g, "x", 0, "tensor")
		seedPinned(t, g, "y", 0, "tensor")
		return g
	}
	forwardOnly := func() PropagationOptions {
		opts := DefaultPropagationOptions()
		opts.UsePriorityRounds = false
		opts.Directions = []Direction{DirForward}
		return opts
	}
	backwardOnly := func() PropagationOptions {
		opts := DefaultPropagationOptions()
		opts.UsePriorityRounds = false
		opts.Directions = []Direction{DirBackward}
		return opts
	}

	// Forward barrier blocks input->result flow.
	g := build(ir.BarrierForward)
	// Seed x only for forward test: remove y seed.
	g.Tensors["y"].Sharding = nil
	res := Solve(g, forwardOnly())
	if got := res.Shardings["y"].AxisNames(0); len(got) != 0 {
		t.Fatalf("forward barrier leaked axes onto y: %v", got)
	}
	if res.BarrierBlocked == 0 {
		t.Fatal("forward barrier should increment BarrierBlocked")
	}
	hasBlockedStep := false
	for _, s := range res.Trace {
		if s.Action == TraceBlocked {
			hasBlockedStep = true
		}
	}
	if !hasBlockedStep {
		t.Fatalf("trace missing barrier_block step: %+v", res.Trace)
	}
	// Same barrier permits backward flow.
	res = Solve(g, backwardOnly())
	if got := res.Shardings["x"].AxisNames(0); !reflect.DeepEqual(got, []string{"tensor"}) {
		t.Fatalf("forward barrier unexpectedly blocked backward flow: x=%v", got)
	}

	// Backward barrier blocks result->operand flow.
	g = build(ir.BarrierBackward)
	g.Tensors["x"].Sharding = nil
	res = Solve(g, backwardOnly())
	if got := res.Shardings["x"].AxisNames(0); len(got) != 0 {
		t.Fatalf("backward barrier leaked axes onto x: %v", got)
	}
	if res.BarrierBlocked == 0 {
		t.Fatal("backward barrier should increment BarrierBlocked")
	}

	// None blocks both directions.
	g = build(ir.BarrierNone)
	g.Tensors["y"].Sharding = nil
	res = Solve(g, forwardOnly())
	if got := res.Shardings["y"].AxisNames(0); len(got) != 0 {
		t.Fatalf("barrier none leaked forward axes: %v", got)
	}
	g = build(ir.BarrierNone)
	g.Tensors["x"].Sharding = nil
	res = Solve(g, backwardOnly())
	if got := res.Shardings["x"].AxisNames(0); len(got) != 0 {
		t.Fatalf("barrier none leaked backward axes: %v", got)
	}

	// BarrierStatus must report blocked forward/backward hits and helpers agree.
	g = build(ir.BarrierForward)
	hits := BarrierStatus(g, "add")
	if len(hits) == 0 {
		t.Fatal("BarrierStatus returned no hits")
	}
	sawForward, sawBackward := false, false
	for _, h := range hits {
		if h.Flow == DirForward && h.Blocked {
			sawForward = true
		}
		if h.Flow == DirBackward && h.Blocked {
			t.Fatalf("forward barrier should not block backward: %+v", h)
		}
		if h.Flow == DirBackward {
			sawBackward = true
		}
	}
	if !sawForward || !sawBackward {
		t.Fatalf("BarrierStatus hits incomplete: %+v", hits)
	}
	if !DirectionBlocked(ir.BarrierNone, ir.BarrierForward) || !DirectionBlocked(ir.BarrierNone, ir.BarrierBackward) {
		t.Fatal("none barrier should block both directions")
	}
	if DirectionBlocked(ir.BarrierForward, ir.BarrierBackward) {
		t.Fatal("forward barrier must not block backward")
	}
}

func TestConflictResolutionHeuristics(t *testing.T) {
	mesh := testMesh(ax("data", 2), ax("tensor", 4))
	policy := DefaultConflictPolicy()
	// Batch preference chooses data over the larger tensor axis.
	shape := ir.NewShape(12)
	decision := ResolveAxisConflict(mesh, shape, 0, []AxisCandidate{
		{Axis: "tensor", Extent: 4},
		{Axis: "data", Extent: 2, IsBatch: true},
	}, policy, true)
	if !reflect.DeepEqual(decision.Axes, []string{"data"}) {
		t.Fatalf("batch preference decision = %+v, want [data] (data*tensor=8 does not divide 12)", decision)
	}
	// Combined axes must divide extent: data*tensor=8 divides 8, batch axis first.
	shape8 := ir.NewShape(8)
	decision = ResolveAxisConflict(mesh, shape8, 0, []AxisCandidate{
		{Axis: "tensor", Extent: 4},
		{Axis: "data", Extent: 2, IsBatch: true},
	}, policy, true)
	if !reflect.DeepEqual(decision.Axes, []string{"data", "tensor"}) {
		t.Fatalf("compatible axes should combine batch-first: %+v", decision)
	}
	// tensor=4 does not divide extent 6 -> dropped.
	shape6 := ir.NewShape(6)
	decision = ResolveAxisConflict(mesh, shape6, 0, []AxisCandidate{
		{Axis: "data", Extent: 2, IsBatch: true},
		{Axis: "tensor", Extent: 4},
	}, policy, true)
	if !reflect.DeepEqual(decision.Axes, []string{"data"}) || len(decision.Dropped) != 1 || decision.Dropped[0] != "tensor" {
		t.Fatalf("divisibility conflict decision = %+v", decision)
	}
	// Winner helper favors batch axis.
	if win := ChooseWinningAxis(mesh, ir.NewShape(8), 0, []string{"tensor"}, []string{"data"}, policy, true); win != "data" {
		t.Fatalf("ChooseWinningAxis = %q, want data", win)
	}
	order := LargestDimPreference(ir.NewShape(4, 16, 8))
	if !reflect.DeepEqual(order, []int{1, 2, 0}) {
		t.Fatalf("LargestDimPreference = %v, want [1 2 0]", order)
	}
	// BestAxisForExtent must skip used and excluded axes.
	ts := ir.TensorSharding{Mesh: mesh.Name, Dims: []ir.DimensionSharding{{Axes: []ir.AxisRef{{Name: "data"}}}}}
	axis, ok := BestAxisForExtent(mesh, ts, ir.NewShape(8), 0, policy, false, nil)
	if !ok || axis != "tensor" {
		t.Fatalf("BestAxisForExtent = %q, %v; want tensor", axis, ok)
	}
	if _, ok := BestAxisForExtent(mesh, ts, ir.NewShape(8), 0, policy, false, map[string]bool{"tensor": true}); ok {
		t.Fatal("BestAxisForExtent ignored exclusions")
	}
}

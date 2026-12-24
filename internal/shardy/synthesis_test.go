package shardy

import (
	"strings"
	"testing"

	"github.com/cheranrajamanikam/shardcraft/pkg/ir"
)

func TestSynthesizeAllReduceAndReduceScatterPromotion(t *testing.T) {
	mesh := testMesh(ax("tensor", 2))
	// Dot contraction sharded on tensor: result carries unreduced tensor axis.
	build := func(name string) (*ir.ComputationGraph, *PropagationResult) {
		g := ir.NewComputationGraph(name, mesh)
		mustAddTensor(t, g, "lhs", ir.NewShape(8, 16), ir.BF16, ir.RoleActivation)
		mustAddTensor(t, g, "rhs", ir.NewShape(16, 4), ir.BF16, ir.RoleWeight)
		mustAddTensor(t, g, "out", ir.NewShape(8, 4), ir.BF16, ir.RoleActivation)
		mustAddOp(t, g, &ir.GraphOp{ID: "mm", Name: "mm", Kind: ir.OpDotGeneral, Inputs: []string{"lhs", "rhs"}, Outputs: []string{"out"}})
		seedPinned(t, g, "lhs", 1, "tensor")
		res := Solve(g, DefaultPropagationOptions())
		if !res.Converged {
			t.Fatalf("solve did not converge: %+v", res.Audit)
		}
		if !res.Shardings["out"].HasUnreduced("tensor") {
			t.Fatalf("out should be unreduced on tensor: %+v", res.Shardings["out"])
		}
		return g, res
	}

	g, res := build("allreduce_synth")
	plan := Synthesize(g, res, DefaultSynthesisOptions())
	if len(plan.Collectives) != 1 {
		t.Fatalf("plan = %+v, want one all_reduce", plan.Collectives)
	}
	c := plan.Collectives[0]
	if c.Kind != ir.CollectiveAllReduce || c.Tensor != "out" || c.Axis != "tensor" {
		t.Fatalf("synthesized collective = %+v", c)
	}
	if c.InputSharding == nil || !c.InputSharding.HasUnreduced("tensor") {
		t.Fatalf("all_reduce input sharding should carry unreduced axis: %+v", c.InputSharding)
	}
	if c.OutputSharding == nil || c.OutputSharding.HasUnreduced("tensor") {
		t.Fatalf("all_reduce output sharding should clear unreduced axis: %+v", c.OutputSharding)
	}
	if c.Bytes <= 0 || c.Phase != "forward" || !strings.Contains(c.Reason, "unreduced") {
		t.Fatalf("all_reduce metadata incomplete: %+v", c)
	}
	if plan.Counts[string(ir.CollectiveAllReduce)] != 1 {
		t.Fatalf("counts = %+v", plan.Counts)
	}
	if got := plan.ByKind(ir.CollectiveAllReduce); len(got) != 1 || got[0].ID != c.ID {
		t.Fatalf("ByKind = %+v", got)
	}
	explicit := plan.ToExplicitCollectives()
	if len(explicit) != 1 || explicit[0].Kind != ir.CollectiveAllReduce || explicit[0].Reduction != "sum" || explicit[0].InSharding == nil || explicit[0].OutSharding == nil {
		t.Fatalf("explicit lowering = %+v", explicit)
	}
	if !strings.Contains(plan.Summary(), "all_reduce=1") {
		t.Fatalf("summary = %q", plan.Summary())
	}

	// PreferReduceScatter promotes the unreduced axis when the consumer's
	// output keeps the same axis, emitting reduce_scatter instead of all_reduce
	// for that tensor.
	g2 := ir.NewComputationGraph("rs_synth", mesh)
	mustAddTensor(t, g2, "lhs", ir.NewShape(8, 16), ir.BF16, ir.RoleActivation)
	mustAddTensor(t, g2, "rhs", ir.NewShape(16, 4), ir.BF16, ir.RoleWeight)
	mustAddTensor(t, g2, "h", ir.NewShape(8, 4), ir.BF16, ir.RoleActivation)
	mustAddTensor(t, g2, "act", ir.NewShape(8, 4), ir.BF16, ir.RoleActivation)
	mustAddOp(t, g2, &ir.GraphOp{ID: "mm", Name: "mm", Kind: ir.OpDotGeneral, Inputs: []string{"lhs", "rhs"}, Outputs: []string{"h"}})
	mustAddOp(t, g2, &ir.GraphOp{ID: "elt", Name: "elt", Kind: ir.OpElementwise, Inputs: []string{"h"}, Outputs: []string{"act"}})
	seedPinned(t, g2, "lhs", 1, "tensor")
	res2 := Solve(g2, DefaultPropagationOptions())
	if !res2.Converged || !res2.Shardings["h"].HasUnreduced("tensor") || !res2.Shardings["act"].HasUnreduced("tensor") {
		t.Fatalf("solve expected unreduced chain: converged=%v h=%+v act=%+v", res2.Converged, res2.Shardings["h"], res2.Shardings["act"])
	}
	opts := DefaultSynthesisOptions()
	opts.PreferReduceScatter = true
	plan2 := Synthesize(g2, res2, opts)
	rs := plan2.ByKind(ir.CollectiveReduceScatter)
	if len(rs) != 1 || rs[0].Tensor != "h" || rs[0].Axis != "tensor" || rs[0].FromOp != "elt" {
		t.Fatalf("reduce_scatter promotion = %+v (plan=%+v)", rs, plan2.Collectives)
	}
	if rs[0].OutputSharding == nil || rs[0].OutputSharding.HasUnreduced("tensor") {
		t.Fatalf("reduce_scatter output must clear unreduced axis: %+v", rs[0].OutputSharding)
	}
	// act still carries unreduced tensor and has no sharded consumer, so an
	// all_reduce remains for it.
	ar := plan2.ByKind(ir.CollectiveAllReduce)
	if len(ar) != 1 || ar[0].Tensor != "act" {
		t.Fatalf("remaining all_reduce = %+v", ar)
	}
}

func TestSynthesizeZeROWeightAllGather(t *testing.T) {
	mesh := testMesh(ax("data", 2), ax("zero", 4))
	g := ir.NewComputationGraph("zero_synth", mesh)
	mustAddTensor(t, g, "W", ir.NewShape(16, 32), ir.BF16, ir.RoleWeight)
	mustAddTensor(t, g, "x", ir.NewShape(8, 16), ir.BF16, ir.RoleActivation)
	mustAddTensor(t, g, "y", ir.NewShape(8, 32), ir.BF16, ir.RoleActivation)
	mustAddOp(t, g, &ir.GraphOp{ID: "mm", Name: "mm", Kind: ir.OpDotGeneral, Inputs: []string{"x", "W"}, Outputs: []string{"y"}})
	seedPinned(t, g, "W", 1, "zero")
	seedPinned(t, g, "x", 0, "data")
	res := Solve(g, DefaultPropagationOptions())
	if !res.Converged {
		t.Fatalf("solve did not converge: %+v", res.Audit)
	}

	plan := Synthesize(g, res, DefaultSynthesisOptions())
	ags := plan.ByKind(ir.CollectiveAllGather)
	if len(ags) != 1 {
		t.Fatalf("expected one ZeRO all_gather, got %+v (plan=%+v)", ags, plan.Collectives)
	}
	ag := ags[0]
	if ag.Tensor != "W" || ag.Axis != "zero" || ag.Phase != "pre-forward" {
		t.Fatalf("all_gather = %+v", ag)
	}
	if ag.InputSharding == nil || ag.OutputSharding == nil {
		t.Fatalf("all_gather missing sharding annotations: %+v", ag)
	}
	if got := ag.InputSharding.AxisNames(1); len(got) != 1 || got[0] != "zero" {
		t.Fatalf("all_gather input dim1 = %v, want [zero]", got)
	}
	if len(ag.OutputSharding.AllAxes()) != 0 {
		t.Fatalf("all_gather output should be fully unsharded, got %+v", ag.OutputSharding)
	}
	if !strings.Contains(ag.Reason, "FSDP") && !strings.Contains(ag.Reason, "ZeRO") {
		t.Fatalf("all_gather reason = %q", ag.Reason)
	}
	if strings.TrimSpace(plan.Summary()) == "" {
		t.Fatal("empty plan summary")
	}

	// Disabling ZeRO and all-gather suppresses the collective.
	none := SynthesisOptions{EnableAllReduce: true, EnablePermute: true}
	planNone := Synthesize(g, res, none)
	if got := planNone.ByKind(ir.CollectiveAllGather); len(got) != 0 {
		t.Fatalf("disabled synthesis emitted all_gather: %+v", got)
	}
}

func TestSynthesizeAllToAllMoEDispatchCombine(t *testing.T) {
	mesh := testMesh(ax("data", 2), ax("expert", 4))
	g := ir.NewComputationGraph("moe_synth", mesh)
	mustAddTensor(t, g, "tokens", ir.NewShape(32, 64), ir.BF16, ir.RoleActivation)
	mustAddTensor(t, g, "router_w", ir.NewShape(64, 4), ir.BF16, ir.RoleWeight)
	mustAddTensor(t, g, "logits", ir.NewShape(32, 4), ir.FP32, ir.RoleActivation)
	mustAddTensor(t, g, "expert_out", ir.NewShape(32, 64), ir.BF16, ir.RoleActivation)
	mustAddTensor(t, g, "combined", ir.NewShape(32, 64), ir.BF16, ir.RoleActivation)
	mustAddOp(t, g, &ir.GraphOp{ID: "router", Name: "router", Kind: ir.OpMoERouter, Inputs: []string{"tokens", "router_w"}, Outputs: []string{"logits"}})
	expert := &ir.GraphOp{ID: "moe_expert_ffn", Name: "moe_expert_ffn", Kind: ir.OpElementwise, Inputs: []string{"logits", "tokens"}, Outputs: []string{"expert_out"}, Attrs: map[string]any{"moe": true}}
	mustAddOp(t, g, expert)
	mustAddOp(t, g, &ir.GraphOp{ID: "combine_copy", Name: "combine_copy", Kind: ir.OpElementwise, Inputs: []string{"expert_out"}, Outputs: []string{"combined"}})
	seedPinned(t, g, "tokens", 0, "data")
	seedPinned(t, g, "logits", 0, "data")
	res := Solve(g, DefaultPropagationOptions())
	if !res.Converged {
		t.Fatalf("solve did not converge: %+v", res.Audit)
	}
	plan := Synthesize(g, res, DefaultSynthesisOptions())
	a2as := plan.ByKind(ir.CollectiveAllToAll)
	if len(a2as) != 2 {
		t.Fatalf("expected dispatch+combine all_to_all, got %d: %+v", len(a2as), plan.Collectives)
	}
	var dispatch, combine *SyntheticCollective
	for i := range a2as {
		switch a2as[i].Phase {
		case "dispatch":
			dispatch = &a2as[i]
		case "combine":
			combine = &a2as[i]
		}
	}
	if dispatch == nil || combine == nil {
		t.Fatalf("missing dispatch/combine phase: %+v", a2as)
	}
	if dispatch.Axis != "expert" || dispatch.FromOp != "router" || dispatch.InputSharding == nil || dispatch.OutputSharding == nil {
		t.Fatalf("dispatch collective = %+v", dispatch)
	}
	if !strings.Contains(dispatch.Reason, "dispatch") || !strings.Contains(combine.Reason, "combine") {
		t.Fatalf("all_to_all reasons = %q / %q", dispatch.Reason, combine.Reason)
	}
	if combine.Tensor != "expert_out" || combine.Consumer != "router" {
		t.Fatalf("combine collective = %+v", combine)
	}
	// Dispatch target layout puts expert on the token dim (tokens dim0=32
	// divisible by expert=4) while preserving the token-parallel data axis.
	if got := dispatch.OutputSharding.AxisNames(0); !containsString(got, "expert") {
		t.Fatalf("dispatch target dim0 = %v, want expert among axes", got)
	}
	if got := dispatch.InputSharding.AxisNames(0); containsString(got, "expert") {
		t.Fatalf("dispatch source must not carry expert axis: %v", got)
	}
	// Combine returns to token-parallel layout (expert removed).
	if got := combine.OutputSharding.AxisNames(0); len(got) == 1 && got[0] == "expert" {
		t.Fatalf("combine output still expert-sharded: %+v", combine.OutputSharding)
	}
	if explicit := plan.ToExplicitCollectives(); len(explicit) != 2 {
		t.Fatalf("explicit all_to_all lowering = %+v", explicit)
	}
}

func TestSynthesizeCollectivePermuteForPipelineAndAxisSwap(t *testing.T) {
	// Pipeline stage transfer on a pipeline-classified axis (size 3).
	mesh := testMesh(ax("data", 2), ax("pipeline", 3))
	g := ir.NewComputationGraph("pipeline_synth", mesh)
	mustAddTensor(t, g, "x", ir.NewShape(8, 12), ir.BF16, ir.RoleActivation)
	mustAddTensor(t, g, "y", ir.NewShape(8, 12), ir.BF16, ir.RoleActivation)
	mustAddOp(t, g, &ir.GraphOp{ID: "ln", Name: "ln", Kind: ir.OpLayerNorm, Inputs: []string{"x"}, Outputs: []string{"y"}})
	seedPinned(t, g, "x", 0, "data")
	seedPinned(t, g, "x", 1, "pipeline")
	res := Solve(g, DefaultPropagationOptions())
	if !res.Converged {
		t.Fatalf("solve did not converge: %+v", res.Audit)
	}
	if got := res.Shardings["y"].AxisNames(1); len(got) != 1 || got[0] != "pipeline" {
		t.Fatalf("y dim1 = %v, want [pipeline]; x=%+v y=%+v audit=%+v", got, res.Shardings["x"], res.Shardings["y"], res.Audit)
	}
	plan := Synthesize(g, res, DefaultSynthesisOptions())
	perms := plan.ByKind(ir.CollectiveCollectivePermute)
	if len(perms) < 1 {
		t.Fatalf("expected pipeline collective_permute, got %+v", plan.Collectives)
	}
	var pipe *SyntheticCollective
	for i := range perms {
		if perms[i].Axis == "pipeline" && perms[i].Phase == "pipeline" {
			pipe = &perms[i]
		}
	}
	if pipe == nil {
		t.Fatalf("missing pipeline permute: %+v", perms)
	}
	wantPairs := [][2]int{{0, 1}, {1, 2}}
	if len(pipe.SourceTargets) != 2 || pipe.SourceTargets[0] != wantPairs[0] || pipe.SourceTargets[1] != wantPairs[1] {
		t.Fatalf("pipeline source/target pairs = %v, want %v", pipe.SourceTargets, wantPairs)
	}
	if pipe.Input != "x" || pipe.Output != "y" || pipe.Tensor != "y" || pipe.FromOp != "ln" {
		t.Fatalf("pipeline permute metadata = %+v", pipe)
	}

	// Axis swap: transpose moves tensor axis from dim1 of input to dim0 of
	// output, synthesizing a collective_permute for the swap.
	mesh2 := testMesh(ax("tensor", 2))
	g2 := ir.NewComputationGraph("swap_synth", mesh2)
	mustAddTensor(t, g2, "a", ir.NewShape(4, 8), ir.BF16, ir.RoleActivation)
	mustAddTensor(t, g2, "b", ir.NewShape(8, 4), ir.BF16, ir.RoleActivation)
	mustAddOp(t, g2, &ir.GraphOp{ID: "tr", Name: "tr", Kind: ir.OpTranspose, Inputs: []string{"a"}, Outputs: []string{"b"}, Attrs: map[string]any{"perm": []int{1, 0}}})
	seedPinned(t, g2, "a", 1, "tensor")
	res2 := Solve(g2, DefaultPropagationOptions())
	if !res2.Converged {
		t.Fatalf("swap solve did not converge: %+v", res2.Audit)
	}
	if got := res2.Shardings["b"].AxisNames(0); len(got) != 1 || got[0] != "tensor" {
		t.Fatalf("b dim0 = %v, want [tensor]", got)
	}
	plan2 := Synthesize(g2, res2, DefaultSynthesisOptions())
	swapPerms := plan2.ByKind(ir.CollectiveCollectivePermute)
	if len(swapPerms) != 1 {
		t.Fatalf("expected one axis-swap permute, got %+v", plan2.Collectives)
	}
	sp := swapPerms[0]
	if sp.Phase != "swap" || sp.Dim != 1 || sp.ToDim != 0 || sp.Axis != "tensor" || len(sp.SourceTargets) != 2 || sp.SourceTargets[0] != [2]int{0, 1} || sp.SourceTargets[1] != [2]int{1, 0} {
		t.Fatalf("axis-swap permute = %+v", sp)
	}
	if sp.InputSharding == nil || sp.InputSharding.AxisNames(1)[0] != "tensor" {
		t.Fatalf("swap input sharding = %+v", sp.InputSharding)
	}
	if sp.OutputSharding == nil || sp.OutputSharding.AxisNames(0)[0] != "tensor" {
		t.Fatalf("swap output sharding = %+v", sp.OutputSharding)
	}
}

func TestSynthesize3DParallelTransformer(t *testing.T) {
	// 3D parallel Transformer block: data (DP) x tensor (TP) x pipeline (PP)
	// plus ZeRO sharded weights. DP/TP/PP propagation plus collective synthesis
	// must yield all-reduce, all-gather, and collective-permute collectives.
	mesh := testMesh(ax("data", 2), ax("tensor", 2), ax("zero", 2), ax("pipeline", 4))
	g := ir.NewComputationGraph("transformer_3d", mesh)
	mustAddTensor(t, g, "x", ir.NewShape(8, 16), ir.BF16, ir.RoleActivation)
	mustAddTensor(t, g, "W1", ir.NewShape(16, 16), ir.BF16, ir.RoleWeight)
	mustAddTensor(t, g, "h", ir.NewShape(8, 16), ir.BF16, ir.RoleActivation)
	mustAddTensor(t, g, "gelu", ir.NewShape(8, 16), ir.BF16, ir.RoleActivation)
	mustAddTensor(t, g, "norm", ir.NewShape(8, 16), ir.BF16, ir.RoleActivation)
	mustAddTensor(t, g, "Wz", ir.NewShape(16, 16), ir.BF16, ir.RoleWeight)
	mustAddOp(t, g, &ir.GraphOp{ID: "mm1", Name: "mm1", Kind: ir.OpDotGeneral, Inputs: []string{"x", "W1"}, Outputs: []string{"h"}})
	mustAddOp(t, g, &ir.GraphOp{ID: "gelu", Name: "gelu", Kind: ir.OpElementwise, Inputs: []string{"h"}, Outputs: []string{"gelu"}})
	mustAddOp(t, g, &ir.GraphOp{ID: "norm", Name: "norm", Kind: ir.OpLayerNorm, Inputs: []string{"gelu"}, Outputs: []string{"norm"}})
	seedPinned(t, g, "x", 0, "data")
	seedPinned(t, g, "x", 1, "tensor")
	seedPinned(t, g, "W1", 0, "tensor")
	seedPinned(t, g, "W1", 1, "pipeline")
	seedPinned(t, g, "Wz", 1, "zero")

	res := Solve(g, DefaultPropagationOptions())
	if !res.Converged {
		t.Fatalf("3D transformer solve did not converge: %+v", res.Audit)
	}
	for _, name := range []string{"h", "gelu"} {
		sh := res.Shardings[name]
		if !sh.HasUnreduced("tensor") {
			t.Fatalf("%s should carry unreduced tensor from TP contraction: %+v", name, sh)
		}
		if got := sh.AxisNames(0); len(got) != 1 || got[0] != "data" {
			t.Fatalf("%s dim0 = %v, want [data]", name, got)
		}
		if got := sh.AxisNames(1); len(got) != 1 || got[0] != "pipeline" {
			t.Fatalf("%s dim1 = %v, want [pipeline]", name, got)
		}
	}
	if res.Shardings["W1"].AxisNames(0)[0] != "tensor" || res.Shardings["W1"].AxisNames(1)[0] != "pipeline" {
		t.Fatalf("W1 sharding = %+v", res.Shardings["W1"])
	}
	if res.Shardings["Wz"].AxisNames(1)[0] != "zero" {
		t.Fatalf("Wz sharding = %+v", res.Shardings["Wz"])
	}

	plan := Synthesize(g, res, DefaultSynthesisOptions())
	counts := map[ir.ExplicitCollectiveKind]int{}
	for _, c := range plan.Collectives {
		counts[c.Kind]++
	}
	if counts[ir.CollectiveAllReduce] < 2 {
		t.Fatalf("expected TP all-reduces for h and gelu, counts=%+v", counts)
	}
	if counts[ir.CollectiveAllGather] != 1 {
		t.Fatalf("expected ZeRO all-gather for Wz, counts=%+v", counts)
	}
	if counts[ir.CollectiveCollectivePermute] < 2 {
		t.Fatalf("expected pipeline transfers for h and gelu, counts=%+v", counts)
	}
	// All-reduce inputs are dual-annotated with DP and PP layout.
	for _, ar := range plan.ByKind(ir.CollectiveAllReduce) {
		if ar.InputSharding == nil || ar.OutputSharding == nil {
			t.Fatalf("all_reduce %s missing sharding annotations", ar.ID)
		}
		if len(ar.Axes) != 1 || ar.Axes[0] != "tensor" {
			t.Fatalf("all_reduce %s axes = %v, want [tensor]", ar.ID, ar.Axes)
		}
		if len(ar.OutputSharding.Unreduced) != 0 {
			t.Fatalf("all_reduce %s output still unreduced: %+v", ar.ID, ar.OutputSharding)
		}
	}
	for _, ag := range plan.ByKind(ir.CollectiveAllGather) {
		if ag.Axis != "zero" || ag.Tensor != "Wz" {
			t.Fatalf("all_gather = %+v", ag)
		}
	}
	for _, p := range plan.ByKind(ir.CollectiveCollectivePermute) {
		if p.Axis != "pipeline" || len(p.SourceTargets) != 3 {
			t.Fatalf("pipeline permute = %+v", p)
		}
	}
	// Every synthesized collective is valid against its sharding annotations.
	for _, c := range plan.Collectives {
		if c.InputSharding != nil {
			if err := c.InputSharding.ValidateShape(mesh, g.Tensors[c.Input].Shape); err != nil {
				t.Fatalf("collective %s input sharding invalid: %v", c.ID, err)
			}
		}
		if c.OutputSharding != nil {
			if err := c.OutputSharding.ValidateShape(mesh, g.Tensors[c.Output].Shape); err != nil {
				t.Fatalf("collective %s output sharding invalid: %v", c.ID, err)
			}
		}
	}
	if len(plan.ToExplicitCollectives()) != len(plan.Collectives) {
		t.Fatal("explicit lowering lost collectives")
	}
	if strings.TrimSpace(plan.Summary()) == "" {
		t.Fatal("missing plan summary")
	}
}

func TestFuseAdjacentCollectives(t *testing.T) {
	plan := NewSynthesisPlan()
	mk := func(tensor string, axes []string) SyntheticCollective {
		return SyntheticCollective{
			Kind: ir.CollectiveAllReduce, Tensor: tensor, Input: tensor, Output: tensor,
			Axis: axes[0], Axes: axes, Bytes: 100, Reason: "test",
			InputSharding: &ir.TensorSharding{}, OutputSharding: &ir.TensorSharding{},
		}
	}
	plan.Add(mk("t", []string{"tensor"}))
	plan.Add(mk("t", []string{"tensor", "data"}))
	plan.Add(mk("t", []string{"tensor"})) // duplicate identical reduction
	plan.Add(mk("u", []string{"data"}))   // different target, must remain separate
	plan.Reindex()
	if plan.Counts[string(ir.CollectiveAllReduce)] != 4 {
		t.Fatalf("pre-fusion counts = %+v", plan.Counts)
	}
	fused := FuseCollectives(plan)
	if fused != 2 {
		t.Fatalf("fused = %d, want 2 (plan=%+v)", fused, plan.Collectives)
	}
	if len(plan.Collectives) != 2 {
		t.Fatalf("post-fusion plan = %+v", plan.Collectives)
	}
	first := plan.Collectives[0]
	if first.Tensor != "t" || len(first.Axes) != 2 || first.Axes[0] != "tensor" || first.Axes[1] != "data" {
		t.Fatalf("fused collective axes = %+v", first)
	}
	if !first.Fused || len(first.FusedFrom) != 2 || first.Bytes != 300 {
		t.Fatalf("fused metadata = %+v", first)
	}
	if first.Axis != "tensor" {
		t.Fatalf("fused axis = %q, want tensor", first.Axis)
	}
	if !strings.Contains(first.Reason, "fused") || plan.Fused != 2 || len(plan.Notes) == 0 {
		t.Fatalf("fusion bookkeeping missing: reason=%q fused=%d notes=%v", first.Reason, plan.Fused, plan.Notes)
	}
	if plan.Counts[string(ir.CollectiveAllReduce)] != 2 {
		t.Fatalf("reindexed counts = %+v", plan.Counts)
	}
	// Idempotent.
	if again := FuseCollectives(plan); again != 0 {
		t.Fatalf("second fusion = %d, want 0", again)
	}

	// Chained reduce-scatter: second consumes first's output with overlapping
	// axes, so they fuse and the merged collective spans a -> c.
	chain := NewSynthesisPlan()
	chain.Add(SyntheticCollective{Kind: ir.CollectiveReduceScatter, Tensor: "t", Input: "a", Output: "b", Axis: "tensor", Axes: []string{"tensor"}, Bytes: 50})
	chain.Add(SyntheticCollective{Kind: ir.CollectiveReduceScatter, Tensor: "t", Input: "b", Output: "c", Axis: "data", Axes: []string{"data", "tensor"}, Bytes: 25})
	chain.Add(SyntheticCollective{Kind: ir.CollectiveAllGather, Tensor: "t", Input: "c", Output: "d", Axis: "tensor", Axes: []string{"tensor"}, Bytes: 10})
	chain.Reindex()
	if got := FuseCollectives(chain); got != 1 {
		t.Fatalf("chain fusion = %d, want 1", got)
	}
	if len(chain.Collectives) != 2 {
		t.Fatalf("chain plan = %+v", chain.Collectives)
	}
	merged := chain.Collectives[0]
	if merged.Input != "a" || merged.Output != "c" || merged.Bytes != 75 {
		t.Fatalf("merged chain = %+v", merged)
	}
	if len(merged.Axes) != 2 || merged.Axes[0] != "tensor" || merged.Axes[1] != "data" {
		t.Fatalf("merged chain axes = %v", merged.Axes)
	}
	// Non-adjacent reductions must not fuse across an intervening all-gather.
	separated := NewSynthesisPlan()
	separated.Add(SyntheticCollective{Kind: ir.CollectiveAllReduce, Tensor: "t", Input: "t", Output: "t", Axes: []string{"tensor"}, Bytes: 1})
	separated.Add(SyntheticCollective{Kind: ir.CollectiveCollectivePermute, Tensor: "t", Input: "t", Output: "t", Axis: "pipeline", Axes: []string{"pipeline"}})
	separated.Add(SyntheticCollective{Kind: ir.CollectiveAllReduce, Tensor: "t", Input: "t", Output: "t", Axes: []string{"tensor"}, Bytes: 1})
	separated.Reindex()
	if got := FuseCollectives(separated); got != 0 || len(separated.Collectives) != 3 {
		t.Fatalf("non-adjacent reductions fused: %d, %+v", got, separated.Collectives)
	}
	// Nil and short plans are no-ops.
	if FuseCollectives(nil) != 0 {
		t.Fatal("nil plan should not fuse")
	}
	short := NewSynthesisPlan()
	short.Add(mk("t", []string{"tensor"}))
	if FuseCollectives(short) != 0 || len(short.Collectives) != 1 {
		t.Fatal("single-collective plan should be untouched")
	}
}

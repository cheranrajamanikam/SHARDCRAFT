package shardy

import (
	"math"
	"strings"
	"testing"

	"github.com/cheranrajamanikam/shardcraft/pkg/ir"
)

func TestCostModelReshardAndCollectives(t *testing.T) {
	mesh := testMesh(ax("data", 2), ax("tensor", 4))
	model := DefaultMeshCostModel(mesh)
	if model.Link("tensor").BandwidthGBs <= model.Link("data").BandwidthGBs {
		t.Fatalf("tensor NVLink-class link should be faster than data link: %+v", model.Axes)
	}
	shape := ir.NewShape(8, 8)
	bytes := shape.Bytes(ir.BF16)
	from := ir.TensorSharding{Mesh: mesh.Name, Dims: []ir.DimensionSharding{
		{Axes: []ir.AxisRef{{Name: "tensor"}}}, {},
	}}
	to := ir.TensorSharding{Mesh: mesh.Name, Dims: []ir.DimensionSharding{{}, {}}}

	ag := model.EstimateAllGather(shape, ir.BF16, from, "tensor")
	if ag.NoOp || !ag.Feasible {
		t.Fatalf("all-gather cost invalid: %+v", ag)
	}
	wantVol := TransitBytes(bytes, 4)
	if math.Abs(ag.VolumeBytes-wantVol) > 1e-6 {
		t.Fatalf("all-gather volume = %v, want %v", ag.VolumeBytes, wantVol)
	}
	if ag.TimeMs <= 0 || ag.BandwidthMs <= 0 || !strings.Contains(ag.Description, "all_gather@tensor") {
		t.Fatalf("all-gather cost details wrong: %+v", ag)
	}
	if len(ag.Terms) != 1 || ag.Terms[0].Action != "all_gather" || ag.Terms[0].GroupSize != 4 {
		t.Fatalf("all-gather terms = %+v", ag.Terms)
	}

	// Slower link for the same collective increases time.
	slow := model.WithAxis("tensor", 100, 5)
	slowCost := slow.EstimateAllGather(shape, ir.BF16, from, "tensor")
	if slowCost.TimeMs <= ag.TimeMs {
		t.Fatalf("slower link should cost more: fast=%v slow=%v", ag.TimeMs, slowCost.TimeMs)
	}

	// Unreduced axis with no sharding resolves via all-reduce.
	partial := ir.TensorSharding{Mesh: mesh.Name, Dims: []ir.DimensionSharding{{}, {}}}
	partial.Unreduced = []ir.AxisRef{{Name: "tensor"}}
	ar := model.EstimateAllReduce(shape, ir.BF16, partial, "tensor")
	if ar.NoOp || len(ar.Terms) != 1 || ar.Terms[0].Action != "all_reduce" {
		t.Fatalf("all-reduce cost = %+v", ar)
	}
	if math.Abs(ar.VolumeBytes-2*TransitBytes(bytes, 4)) > 1e-6 {
		t.Fatalf("all-reduce volume = %v, want %v", ar.VolumeBytes, 2*TransitBytes(bytes, 4))
	}

	// Sharded + unreduced -> sharded + fully reduced is a reduce-scatter.
	rsFrom := from.Clone()
	rsFrom.Unreduced = []ir.AxisRef{{Name: "tensor"}}
	rs := model.EstimateReshard(shape, ir.BF16, rsFrom, from)
	if len(rs.Terms) != 1 || rs.Terms[0].Action != "reduce_scatter" {
		t.Fatalf("reduce-scatter cost = %+v", rs)
	}

	// Replicated -> sharded requires no inter-device traffic.
	r2s := model.EstimateReshard(shape, ir.BF16, to, from)
	if r2s.VolumeBytes != 0 || r2s.TimeMs != 0 {
		t.Fatalf("replicated->sharded should be local, got %+v", r2s)
	}

	// Moving a sharded axis between dimensions requires all-to-all.
	moved := ir.TensorSharding{Mesh: mesh.Name, Dims: []ir.DimensionSharding{{}, {Axes: []ir.AxisRef{{Name: "tensor"}}}}}
	a2a := model.EstimateReshard(shape, ir.BF16, from, moved)
	if len(a2a.Terms) != 1 || a2a.Terms[0].Action != "all_to_all" {
		t.Fatalf("all-to-all cost = %+v", a2a)
	}

	// Unknown axis is flagged infeasible.
	bogusFrom := ir.TensorSharding{Mesh: mesh.Name, Dims: []ir.DimensionSharding{{Axes: []ir.AxisRef{{Name: "missing"}}}, {}}}
	bogus := model.EstimateReshard(shape, ir.BF16, bogusFrom, to)
	if bogus.Feasible {
		t.Fatalf("unknown axis should be infeasible: %+v", bogus)
	}
	if math.Abs(TransitBytes(1000, 4)-750) > 1e-9 {
		t.Fatal("TransitBytes formula mismatch")
	}
	if got := TransferMs(1e9, 100); math.Abs(got-10) > 1e-9 {
		t.Fatalf("TransferMs(1GB,100GB/s) = %v, want 10", got)
	}
}

func TestTransitionAnalyzerClassifiesMinimalCollectives(t *testing.T) {
	mesh := testMesh(ax("data", 2), ax("tensor", 4))
	model := DefaultMeshCostModel(mesh)
	shape := ir.NewShape(8, 8)
	from := ir.TensorSharding{Mesh: mesh.Name, Dims: []ir.DimensionSharding{
		{Axes: []ir.AxisRef{{Name: "tensor"}}}, {},
	}}
	to := ir.TensorSharding{Mesh: mesh.Name, Dims: []ir.DimensionSharding{{}, {}}}
	ts := AnalyzeReshard(shape, ir.BF16, from, to, model)
	if len(ts) != 1 || ts[0].Kind != TransitionAllGather {
		t.Fatalf("sharded->replicated transitions = %+v", ts)
	}
	if ClassifyTransitions(ts) != TransitionAllGather {
		t.Fatalf("classify = %s", ClassifyTransitions(ts))
	}
	vol, ms, summary := SummarizeTransitions(ts)
	if vol <= 0 || ms <= 0 || !strings.Contains(summary, "all_gather") {
		t.Fatalf("summary = %q vol=%v ms=%v", summary, vol, ms)
	}
	// Sharded->sharded same dim unreduced->reduced is reduce_scatter.
	from.Unreduced = []ir.AxisRef{{Name: "tensor"}}
	// Use valid target with tensor kept and no unreduced.
	kept := ir.TensorSharding{Mesh: mesh.Name, Dims: []ir.DimensionSharding{
		{Axes: []ir.AxisRef{{Name: "tensor"}}}, {},
	}}
	ts = AnalyzeReshard(shape, ir.BF16, from, kept, model)
	if len(ts) != 1 || ts[0].Kind != TransitionReduceScatter {
		t.Fatalf("unreduced reduce-scatter transition = %+v", ts)
	}
	// Replicated partial -> replicated final is all_reduce.
	rep := ir.TensorSharding{Mesh: mesh.Name, Dims: []ir.DimensionSharding{{}, {}}}
	rep.Unreduced = []ir.AxisRef{{Name: "tensor"}}
	ts = AnalyzeReshard(shape, ir.BF16, rep, to, model)
	if len(ts) != 1 || ts[0].Kind != TransitionAllReduce {
		t.Fatalf("all-reduce transition = %+v", ts)
	}
	// Axis move is all_to_all.
	moved := ir.TensorSharding{Mesh: mesh.Name, Dims: []ir.DimensionSharding{{}, {Axes: []ir.AxisRef{{Name: "tensor"}}}}}
	ts = AnalyzeReshard(shape, ir.BF16, kept, moved, model)
	if len(ts) != 1 || ts[0].Kind != TransitionAllToAll || ts[0].FromDim != 0 || ts[0].ToDim != 1 {
		t.Fatalf("all-to-all transition = %+v", ts)
	}
	if MinimalCollectives(ts)[0] != TransitionAllToAll {
		t.Fatalf("MinimalCollectives = %v", MinimalCollectives(ts))
	}
	// Unsharding a partial sum requires all_reduce, not all_gather.
	partialSharded := kept.Clone()
	partialSharded.Unreduced = []ir.AxisRef{{Name: "tensor"}}
	ts = AnalyzeReshard(shape, ir.BF16, partialSharded, to, model)
	if len(ts) != 1 || ts[0].Kind != TransitionAllReduce {
		t.Fatalf("unshard partial sum transition = %+v", ts)
	}
	if ClassifyTransitions(nil) != TransitionNone {
		t.Fatal("empty transitions should classify as none")
	}
}

func TestCandidateGeneratorEnumeratesOpenDims(t *testing.T) {
	mesh := testMesh(ax("data", 2), ax("tensor", 4))
	g := ir.NewComputationGraph("candidates", mesh)
	mustAddTensor(t, g, "W", ir.NewShape(8, 16), ir.BF16, ir.RoleWeight)
	opts := CandidateOptions{MaxCandidates: 32, IncludeReplication: true, PreferBatch: true, AllowMultiAxis: true}
	base := ir.TensorSharding{Mesh: mesh.Name, Dims: []ir.DimensionSharding{{}, {}}}
	cands := GenerateTensorCandidates(g.Tensors["W"], mesh, base, nil, opts)
	if len(cands) < 4 {
		t.Fatalf("expected multiple candidates, got %d: %+v", len(cands), cands)
	}
	sawCombo := false
	seen := map[string]bool{}
	for _, c := range cands {
		if seen[c.Sharding.Key()] {
			t.Fatalf("duplicate candidate key %q", c.Sharding.Key())
		}
		seen[c.Sharding.Key()] = true
		if err := c.Sharding.ValidateShape(mesh, g.Tensors["W"].Shape); err != nil {
			t.Fatalf("candidate failed shape validation: %v (%+v)", err, c)
		}
		if c.LocalBytes <= 0 || c.LocalBytes > g.Tensors["W"].Bytes() {
			t.Fatalf("candidate local bytes out of range: %+v", c)
		}
		if strings.Contains(c.Axis, "+") {
			sawCombo = true
		}
	}
	if !sawCombo {
		t.Fatalf("expected multi-axis candidates for 8x16 tensor, got %+v", cands)
	}
	// Bounded generation.
	opts.MaxCandidates = 2
	limited := GenerateTensorCandidates(g.Tensors["W"], mesh, base, nil, opts)
	if len(limited) != 2 {
		t.Fatalf("MaxCandidates not enforced: got %d", len(limited))
	}
	// Closed dimension must never receive sharding candidates.
	closed := base.Clone()
	closed.Dims[0].Closed = true
	closed.Dims[1].Closed = true
	closedCands := GenerateTensorCandidates(g.Tensors["W"], mesh, closed, nil, opts)
	for _, c := range closedCands {
		for _, d := range c.Sharding.Dims {
			if len(d.Axes) > 0 {
				t.Fatalf("closed dimensions must stay unsharded: %+v", c)
			}
		}
	}
	all := GenerateCandidates(g, map[string]ir.TensorSharding{"W": base}, DefaultCandidateOptions())
	if len(all) != 1 || all[0].Tensor != "W" {
		t.Fatalf("GenerateCandidates = %+v", all)
	}
}

func TestAutoPartitionCostAndDeterminism(t *testing.T) {
	mesh := testMesh(ax("data", 2), ax("tensor", 2))
	g := ir.NewComputationGraph("autopart", mesh)
	// ~426 KB aggregate: 0.0002 GB per-chip forces the beam to shard while
	// communication time stays tiny compared with the overflow penalty.
	mustAddTensor(t, g, "x", ir.NewShape(64, 256), ir.BF16, ir.RoleActivation)
	mustAddTensor(t, g, "W", ir.NewShape(256, 512), ir.BF16, ir.RoleWeight)
	mustAddTensor(t, g, "y", ir.NewShape(64, 512), ir.BF16, ir.RoleActivation)
	mustAddTensor(t, g, "z", ir.NewShape(64, 512), ir.BF16, ir.RoleActivation)
	mustAddOp(t, g, &ir.GraphOp{ID: "dot", Name: "dot", Kind: ir.OpDotGeneral, Inputs: []string{"x", "W"}, Outputs: []string{"y"}})
	mustAddOp(t, g, &ir.GraphOp{ID: "elt", Name: "elt", Kind: ir.OpElementwise, Inputs: []string{"y"}, Outputs: []string{"z"}})
	opts := DefaultPartitionOptions(0.0002)
	opts.BeamWidth = 3
	opts.MaxCandidates = 6
	opts.MaxSearchTensors = 4
	opts.UsePriorityRounds = false
	res := AutoPartition(g, opts)
	if res.Solver == nil || !res.Solver.Converged {
		t.Fatalf("partition solver did not converge: %+v", res.Solver)
	}
	if res.Evaluations <= 1 {
		t.Fatalf("expected beam evaluations, got %d", res.Evaluations)
	}
	if len(res.SearchTensors) == 0 {
		t.Fatalf("expected search tensors, got none")
	}
	if res.OOM {
		t.Fatalf("expected capacity fit after partitioning/guard: %+v", res.HBM)
	}
	if res.CommunicationMs < 0 || res.Objective < 0 || res.BestState == nil {
		t.Fatalf("partition result malformed: %+v", res)
	}
	if len(res.Shardings) != len(g.Tensors) {
		t.Fatalf("missing shardings: %v", res.Shardings)
	}
	// The partitioner must explore at least one non-replicated assignment for
	// weights/activations to reduce communication or HBM.
	nonReplicated := false
	for _, ts := range res.Shardings {
		if len(ts.AllAxes()) > 0 {
			nonReplicated = true
			break
		}
	}
	if !nonReplicated {
		t.Fatalf("auto-partitioner returned an all-replicated solution: %+v", res)
	}
	verify := VerifyPartition(g, res.Shardings, res.Solver)
	if !verify.OK {
		t.Fatalf("partition verification failed: %+v\nchosen=%v\nshardings=%+v", verify.Issues, res.BestState.Chosen, res.Shardings)
	}
	// Determinism: same inputs produce identical objective and seed signature.
	res2 := AutoPartition(g, opts)
	if res2.Objective != res.Objective || res2.BestState.Signature != res.BestState.Signature {
		t.Fatalf("auto-partition not deterministic: %v/%s vs %v/%s", res.Objective, res.BestState.Signature, res2.Objective, res2.BestState.Signature)
	}
}

func TestOOMGuardPromotesWeightSharding(t *testing.T) {
	mesh := testMesh(ax("data", 4), ax("tensor", 2))
	g := ir.NewComputationGraph("oom", mesh)
	mustAddTensor(t, g, "W", ir.NewShape(1024, 1024), ir.BF16, ir.RoleWeight)
	mustAddTensor(t, g, "x", ir.NewShape(16, 1024), ir.BF16, ir.RoleActivation)
	mustAddTensor(t, g, "y", ir.NewShape(16, 1024), ir.BF16, ir.RoleActivation)
	mustAddOp(t, g, &ir.GraphOp{ID: "mm", Name: "mm", Kind: ir.OpDotGeneral, Inputs: []string{"x", "W"}, Outputs: []string{"y"}})
	initial := map[string]ir.TensorSharding{}
	for name, t := range g.Tensors {
		ts := ir.TensorSharding{Mesh: mesh.Name}
		ts.EnsureDims(t.Shape.Rank())
		initial[name] = ts
	}
	// W is ~2.1 MB; a 1 MB (0.001 GB decimal) device must OOM initially.
	opts := DefaultOOMGuardOptions(0.001)
	report, guarded := ApplyOOMGuard(g, initial, opts)
	if !report.OOMBefore || !report.Applied || report.StepsApplied == 0 {
		t.Fatalf("expected OOM guard to promote weights: %+v", report)
	}
	if report.OOMAfter {
		t.Fatalf("guard should restore capacity fit: %+v", report)
	}
	if report.SavedGB <= 0 || report.AfterGB >= report.BeforeGB {
		t.Fatalf("guard did not reduce HBM: %+v", report)
	}
	if len(guarded["W"].AllAxes()) == 0 {
		t.Fatalf("weight W was not sharded: %+v", guarded["W"])
	}
	if !FitsHBM(g, guarded, 0.001) {
		t.Fatal("guarded shardings still exceed capacity")
	}
	// Input map must not be mutated.
	if len(initial["W"].AllAxes()) != 0 {
		t.Fatalf("ApplyOOMGuard mutated input map: %+v", initial["W"])
	}
	// No-OOM path leaves map untouched.
	report, unchanged := ApplyOOMGuard(g, initial, DefaultOOMGuardOptions(10))
	if report.Applied || report.OOMBefore || report.OOMAfter || report.StopReason != "no OOM" {
		t.Fatalf("no-OOM report = %+v", report)
	}
	if len(unchanged["W"].AllAxes()) != 0 {
		t.Fatalf("no-OOM guard sharded W: %+v", unchanged["W"])
	}
}

func TestAutoPartitionWithTightCapacityInvokesOOMGuard(t *testing.T) {
	mesh := testMesh(ax("data", 4), ax("tensor", 2))
	g := ir.NewComputationGraph("auto_oom", mesh)
	// Activations dominate footprint ranking; limiting MaxSearchTensors to 1
	// leaves the 2 MiB weight unsearched so the beam cannot fit 2.5 MB per chip
	// on its own. The OOM guard then promotes the weight onto data=4.
	mustAddTensor(t, g, "W", ir.NewShape(1024, 1024), ir.BF16, ir.RoleWeight)
	mustAddTensor(t, g, "x", ir.NewShape(1024, 2048), ir.BF16, ir.RoleActivation)
	mustAddTensor(t, g, "y", ir.NewShape(1024, 2048), ir.BF16, ir.RoleActivation)
	mustAddOp(t, g, &ir.GraphOp{ID: "elt", Name: "elt", Kind: ir.OpElementwise, Inputs: []string{"x"}, Outputs: []string{"y"}})
	opts := DefaultPartitionOptions(0.0025)
	opts.BeamWidth = 4
	opts.MaxCandidates = 8
	opts.MaxSearchTensors = 1
	opts.UsePriorityRounds = false
	res := AutoPartition(g, opts)
	if res.OOMGuard == nil || !res.OOMGuard.Applied {
		t.Fatalf("expected OOM guard to trigger during auto-partition: %+v (oom=%v shardings=%v)", res.OOMGuard, res.OOM, res.Shardings)
	}
	if res.OOM {
		t.Fatalf("final partition still OOMs: %+v", res.HBM)
	}
	if res.Objective < res.CommunicationMs*opts.CommWeight-1e-9 {
		t.Fatalf("objective inconsistent: %+v", res)
	}
}

func TestVerifyShardingConsistencyFindsViolations(t *testing.T) {
	mesh := testMesh(ax("data", 2), ax("tensor", 4))
	g := ir.NewComputationGraph("verify", mesh)
	mustAddTensor(t, g, "x", ir.NewShape(10, 8), ir.BF16, ir.RoleActivation)
	mustAddTensor(t, g, "y", ir.NewShape(10, 8), ir.BF16, ir.RoleActivation)
	mustAddOp(t, g, &ir.GraphOp{ID: "add", Name: "add", Kind: ir.OpElementwise, Inputs: []string{"x"}, Outputs: []string{"y"}})
	good := ir.TensorSharding{Mesh: mesh.Name, Dims: []ir.DimensionSharding{
		{Axes: []ir.AxisRef{{Name: "data"}}},
		{Axes: []ir.AxisRef{{Name: "tensor"}}},
	}}
	sh := map[string]ir.TensorSharding{"x": good, "y": good.Clone()}
	rep := VerifyShardingConsistency(g, sh)
	if !rep.OK || len(rep.Issues) != 0 {
		t.Fatalf("valid sharding flagged issues: %+v", rep.Issues)
	}
	if rep.LocalShapes["x"].String() != "5x2" {
		t.Fatalf("local shape = %s, want 5x2", rep.LocalShapes["x"].String())
	}
	if rep.CheckedTensors != 2 || rep.CheckedOps != 1 || rep.MaxLocalTensor != "x" && rep.MaxLocalTensor != "y" {
		t.Fatalf("verification summary wrong: %+v", rep)
	}
	if !strings.Contains(LocalShardingSummary(rep), "x=5x2") {
		t.Fatalf("LocalShardingSummary = %q", LocalShardingSummary(rep))
	}

	// Divisibility violation.
	bad := map[string]ir.TensorSharding{"x": good, "y": good.Clone()}
	by := bad["y"]
	by.Dims[0].Axes = []ir.AxisRef{{Name: "tensor"}}
	by.Dims[1].Axes = nil
	bad["y"] = by
	rep = VerifyShardingConsistency(g, bad)
	if rep.OK {
		t.Fatal("divisibility violation not detected")
	}
	foundCode := false
	for _, is := range rep.Issues {
		if is.Code == "V_DIVISIBILITY" && is.Tensor == "y" {
			foundCode = true
		}
	}
	if !foundCode {
		t.Fatalf("expected V_DIVISIBILITY for y, got %+v", rep.Issues)
	}

	// Constraint mismatch.
	g.Directives = []ir.Directive{{
		ID: "c1", Kind: ir.DirectiveShardingConstraint, Target: "x",
		Sharding: &ir.TensorSharding{Mesh: mesh.Name, Dims: []ir.DimensionSharding{
			{Axes: []ir.AxisRef{{Name: "tensor"}}}, {},
		}},
	}}
	rep = VerifyShardingConsistency(g, sh)
	if rep.OK {
		t.Fatal("constraint mismatch not detected")
	}
	sawConstraint := false
	for _, is := range rep.Issues {
		if is.Code == "V_CONSTRAINT_MISMATCH" && is.Tensor == "x" {
			sawConstraint = true
		}
	}
	if !sawConstraint {
		t.Fatalf("expected V_CONSTRAINT_MISMATCH, got %+v", rep.Issues)
	}
	if rep.ConstraintsChecked != 1 {
		t.Fatalf("ConstraintsChecked = %d, want 1", rep.ConstraintsChecked)
	}
}

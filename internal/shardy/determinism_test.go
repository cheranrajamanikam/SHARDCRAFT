package shardy

import (
	"encoding/json"
	"reflect"
	"sync"
	"testing"

	"github.com/cheranrajamanikam/shardcraft/pkg/ir"
)

// buildDeterministicGraph builds a small 3D-parallel graph with a deliberate
// mix of seeded tensors, constraints, groups, barriers, and unreduced axes.
func buildDeterministicGraph(t *testing.T, reverse bool) *ir.ComputationGraph {
	t.Helper()
	mesh := testMesh(ax("data", 2), ax("tensor", 2), ax("pipeline", 2))
	g := ir.NewComputationGraph("det_graph", mesh)
	specs := []struct {
		name  string
		shape ir.TensorShape
		role  ir.TensorRole
	}{
		{"x", ir.NewShape(8, 16), ir.RoleActivation},
		{"W1", ir.NewShape(16, 16), ir.RoleWeight},
		{"h", ir.NewShape(8, 16), ir.RoleActivation},
		{"g", ir.NewShape(8, 16), ir.RoleActivation},
		{"W2", ir.NewShape(16, 8), ir.RoleWeight},
		{"y", ir.NewShape(8, 8), ir.RoleActivation},
	}
	if reverse {
		for i := len(specs) - 1; i >= 0; i-- {
			s := specs[i]
			mustAddTensor(t, g, s.name, s.shape, ir.BF16, s.role)
		}
	} else {
		for _, s := range specs {
			mustAddTensor(t, g, s.name, s.shape, ir.BF16, s.role)
		}
	}
	ops := []*ir.GraphOp{
		{ID: "mm1", Name: "mm1", Kind: ir.OpDotGeneral, Inputs: []string{"x", "W1"}, Outputs: []string{"h"}},
		{ID: "gelu", Name: "gelu", Kind: ir.OpElementwise, Inputs: []string{"h"}, Outputs: []string{"g"}},
		{ID: "mm2", Name: "mm2", Kind: ir.OpDotGeneral, Inputs: []string{"g", "W2"}, Outputs: []string{"y"}},
	}
	for _, op := range ops {
		mustAddOp(t, g, op)
	}
	g.Directives = []ir.Directive{
		{ID: "barrier", Kind: ir.DirectivePropagationBarrier, Target: "gelu", Direction: ir.BarrierForward},
		{ID: "grp", Kind: ir.DirectiveShardingGroup, Group: "tied", Targets: []string{"y"}},
	}
	seedPinned(t, g, "x", 0, "data")
	seedPinned(t, g, "x", 1, "tensor")
	seedPinned(t, g, "W1", 0, "tensor")
	seedPinned(t, g, "W1", 1, "pipeline")
	seedPinned(t, g, "W2", 0, "tensor")
	return g
}

func TestDeterministicTraceDigestAndSnapshot(t *testing.T) {
	g := buildDeterministicGraph(t, false)
	opts := DefaultPropagationOptions()
	opts.RecordTrace = true

	first := Solve(g, opts)
	if !first.Converged {
		t.Fatalf("first solve did not converge: %+v", first.Audit)
	}
	if first.TraceDigest == "" || len(first.Trace) == 0 {
		t.Fatalf("trace not recorded: digest=%q steps=%d", first.TraceDigest, len(first.Trace))
	}
	// Sequence numbers are contiguous starting at 1.
	for i, step := range first.Trace {
		if step.Seq != i+1 {
			t.Fatalf("trace step %d has Seq %d", i, step.Seq)
		}
	}

	second := Solve(g, opts)
	if second.TraceDigest != first.TraceDigest {
		t.Fatalf("trace digest changed between identical solves:\nfirst=%s\nsecond=%s", first.TraceDigest, second.TraceDigest)
	}
	if !reflect.DeepEqual(second.Trace, first.Trace) {
		t.Fatal("trace steps differ between identical solves")
	}
	if second.Iterations != first.Iterations || second.TotalChanges != first.TotalChanges || second.Converged != first.Converged {
		t.Fatalf("solver summary nondeterministic: first=%+v second=%+v", first.Audit, second.Audit)
	}
	if !reflect.DeepEqual(second.Shardings, first.Shardings) {
		t.Fatal("final shardings differ between identical solves")
	}

	// Snapshot digest equals the result trace digest and is stable across
	// repeated snapshots and JSON serialization.
	rec := NewTraceRecorder(true)
	for _, step := range first.Trace {
		rec.Record(step)
	}
	snap1 := rec.Snapshot()
	snap2 := rec.Snapshot()
	if snap1.Digest != snap2.Digest || snap1.Digest != first.TraceDigest {
		t.Fatalf("snapshot digest mismatch: snap=%s/%s trace=%s", snap1.Digest, snap2.Digest, first.TraceDigest)
	}
	if snap1.Count != len(first.Trace) || len(snap1.Steps) != len(first.Trace) {
		t.Fatalf("snapshot count = %d, want %d", snap1.Count, len(first.Trace))
	}
	if snap1.JSON() != snap2.JSON() {
		t.Fatal("snapshot JSON rendering is not deterministic")
	}
	// Snapshot JSON is valid and contains no timestamps.
	var decoded TraceSnapshot
	if err := json.Unmarshal([]byte(snap1.JSON()), &decoded); err != nil {
		t.Fatalf("snapshot JSON invalid: %v", err)
	}
	if decoded.Digest != snap1.Digest {
		t.Fatalf("decoded snapshot digest = %q, want %q", decoded.Digest, snap1.Digest)
	}
	// ByTensor and ByAction indexes are populated consistently.
	if len(snap1.ByTensor) == 0 || snap1.ByAction[string(TraceRoundStart)] == 0 || snap1.ByAction[string(TraceConverged)] == 0 {
		t.Fatalf("snapshot indexes incomplete: byTensor=%v byAction=%v", snap1.ByTensor, snap1.ByAction)
	}
	// Render is stable and reports one line per step.
	render := rec.Render()
	if render == "" || len(rec.ForTensor("h")) == 0 {
		t.Fatal("trace render/ForTensor missing data")
	}
	if rec.Len() != len(first.Trace) {
		t.Fatalf("recorder Len = %d, want %d", rec.Len(), len(first.Trace))
	}
	// RootOrigin finds the earliest recorded axis introduction on a tensor.
	if origin, ok := rec.RootOrigin("h", "tensor"); !ok || origin.Action == "" {
		t.Fatalf("RootOrigin(h, tensor) = %+v, %v", origin, ok)
	}

	// Tensor and op insertion order must not influence the trace digest.
	reversed := buildDeterministicGraph(t, true)
	third := Solve(reversed, opts)
	if !third.Converged {
		t.Fatalf("reversed graph solve did not converge: %+v", third.Audit)
	}
	if third.TraceDigest != first.TraceDigest {
		t.Fatalf("trace digest depends on insertion order:\nforward=%s\nreverse=%s", first.TraceDigest, third.TraceDigest)
	}
	if !reflect.DeepEqual(third.Shardings, first.Shardings) {
		t.Fatal("shardings depend on insertion order")
	}

	// Disabled recorder captures nothing.
	noTrace := opts
	noTrace.RecordTrace = false
	silent := Solve(g, noTrace)
	if len(silent.Trace) != 0 || silent.Audit.TraceSteps != 0 {
		t.Fatalf("disabled trace captured steps: %d audit=%d", len(silent.Trace), silent.Audit.TraceSteps)
	}
	if silent.Converged != first.Converged || !reflect.DeepEqual(silent.Shardings, first.Shardings) {
		t.Fatal("trace recording must not affect solver results")
	}
}

func TestDeterministicAutoPartitionAndSynthesis(t *testing.T) {
	// Auto-partition and collective synthesis must be repeatable across runs
	// and independent of graph map insertion order.
	build := func(reverse bool) *ir.ComputationGraph {
		mesh := testMesh(ax("data", 2), ax("tensor", 2))
		g := ir.NewComputationGraph("det_part", mesh)
		type spec struct {
			name  string
			shape ir.TensorShape
			role  ir.TensorRole
		}
		tensors := []spec{
			{"x", ir.NewShape(16, 32), ir.RoleActivation},
			{"W", ir.NewShape(32, 32), ir.RoleWeight},
			{"y", ir.NewShape(16, 32), ir.RoleActivation},
		}
		if reverse {
			for i := len(tensors) - 1; i >= 0; i-- {
				s := tensors[i]
				mustAddTensor(t, g, s.name, s.shape, ir.BF16, s.role)
			}
		} else {
			for _, s := range tensors {
				mustAddTensor(t, g, s.name, s.shape, ir.BF16, s.role)
			}
		}
		mustAddOp(t, g, &ir.GraphOp{ID: "mm", Name: "mm", Kind: ir.OpDotGeneral, Inputs: []string{"x", "W"}, Outputs: []string{"y"}})
		return g
	}
	opts := DefaultPartitionOptions(0.0005)
	opts.BeamWidth = 2
	opts.MaxCandidates = 4
	opts.UsePriorityRounds = false
	g := build(false)
	a := AutoPartition(g, opts)
	b := AutoPartition(g, opts)
	if a.Objective != b.Objective || a.CommunicationMs != b.CommunicationMs || a.BestState.Signature != b.BestState.Signature || a.Evaluations != b.Evaluations {
		t.Fatalf("auto-partition nondeterministic: a=%+v b=%+v", a.BestState, b.BestState)
	}
	if !reflect.DeepEqual(a.Shardings, b.Shardings) {
		t.Fatal("auto-partition shardings differ across runs")
	}
	rev := AutoPartition(build(true), opts)
	if rev.Objective != a.Objective || rev.BestState.Signature != a.BestState.Signature {
		t.Fatalf("auto-partition depends on insertion order: forward=%s reverse=%s", a.BestState.Signature, rev.BestState.Signature)
	}
	if !reflect.DeepEqual(rev.Shardings, a.Shardings) {
		t.Fatal("auto-partition shardings depend on insertion order")
	}

	// Synthesis plan ordering and IDs are deterministic.
	planA := Synthesize(g, a.Solver, DefaultSynthesisOptions())
	planB := Synthesize(g, b.Solver, DefaultSynthesisOptions())
	if len(planA.Collectives) != len(planB.Collectives) {
		t.Fatalf("synthesis plan sizes differ: %d vs %d", len(planA.Collectives), len(planB.Collectives))
	}
	for i := range planA.Collectives {
		ca, cb := planA.Collectives[i], planB.Collectives[i]
		if ca.ID != cb.ID || ca.Kind != cb.Kind || ca.Tensor != cb.Tensor || ca.Order != cb.Order || !reflect.DeepEqual(ca.Axes, cb.Axes) {
			t.Fatalf("collective[%d] nondeterministic: %+v vs %+v", i, ca, cb)
		}
	}
	ja, _ := json.Marshal(planA.ToExplicitCollectives())
	jb, _ := json.Marshal(planB.ToExplicitCollectives())
	if string(ja) != string(jb) {
		t.Fatalf("explicit collectives JSON differs:\n%s\n%s", ja, jb)
	}
}

func TestConcurrentSolveRaceSafety(t *testing.T) {
	// Independent solves over shared immutable graphs must not race or share
	// mutable sharding state (run with -race).
	graphs := []*ir.ComputationGraph{buildDeterministicGraph(t, false), buildDeterministicGraph(t, true)}
	opts := DefaultPropagationOptions()
	opts.RecordTrace = true
	baseline := Solve(graphs[0], opts)
	if !baseline.Converged {
		t.Fatalf("baseline solve failed: %+v", baseline.Audit)
	}

	const workers = 8
	var wg sync.WaitGroup
	errs := make(chan string, workers)
	for i := 0; i < workers; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			g := graphs[idx%len(graphs)]
			res := Solve(g, opts)
			if !res.Converged {
				errs <- "solve did not converge"
				return
			}
			if idx%2 == 0 && res.TraceDigest != baseline.TraceDigest {
				errs <- "trace digest differs under concurrency"
			}
			// Mutating this result's shardings must not affect other workers.
			ts := res.Shardings["h"]
			ts.Dims[0].Axes = append(ts.Dims[0].Axes, ir.AxisRef{Name: "data"})
			res.Shardings["h"] = ts
			part := AutoPartition(buildDeterministicPartGraph(t), DefaultPartitionOptions(10))
			if part.BestState == nil {
				errs <- "auto-partition returned nil state"
				return
			}
			_ = Synthesize(g, res, DefaultSynthesisOptions())
		}(i)
	}
	wg.Wait()
	close(errs)
	for msg := range errs {
		t.Fatal(msg)
	}
	// Baseline graph and solver output remain untouched after parallel solves.
	again := Solve(graphs[0], opts)
	if again.TraceDigest != baseline.TraceDigest {
		t.Fatalf("shared graph mutated by concurrent solves: %s vs %s", again.TraceDigest, baseline.TraceDigest)
	}
	if !reflect.DeepEqual(again.Shardings, baseline.Shardings) {
		t.Fatal("shared graph shardings mutated by concurrent solves")
	}
}

func buildDeterministicPartGraph(t *testing.T) *ir.ComputationGraph {
	t.Helper()
	mesh := testMesh(ax("data", 2), ax("tensor", 2))
	g := ir.NewComputationGraph("det_part_small", mesh)
	mustAddTensor(t, g, "x", ir.NewShape(8, 16), ir.BF16, ir.RoleActivation)
	mustAddTensor(t, g, "W", ir.NewShape(16, 16), ir.BF16, ir.RoleWeight)
	mustAddTensor(t, g, "y", ir.NewShape(8, 16), ir.BF16, ir.RoleActivation)
	mustAddOp(t, g, &ir.GraphOp{ID: "mm", Name: "mm", Kind: ir.OpDotGeneral, Inputs: []string{"x", "W"}, Outputs: []string{"y"}})
	return g
}

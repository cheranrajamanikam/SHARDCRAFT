package shardy

import (
	"sort"

	"github.com/cheranrajamanikam/shardcraft/pkg/ir"
)

// RoundAudit records convergence statistics for one priority round.
type RoundAudit struct {
	Round           PriorityRound `json:"round"`
	Priority        int           `json:"priority"`
	Axes            []string      `json:"axes"`
	Iterations      int           `json:"iterations"`
	ForwardChanges  int           `json:"forward_changes"`
	BackwardChanges int           `json:"backward_changes"`
	GroupChanges    int           `json:"group_changes"`
	Converged       bool          `json:"converged"`
}

// ConvergenceAudit summarizes the fixed-point driver for UI debugging and
// deterministic tests.
type ConvergenceAudit struct {
	Iterations        int          `json:"iterations"`
	MaxIterations     int          `json:"max_iterations"`
	Converged         bool         `json:"converged"`
	StopReason        string       `json:"stop_reason"`
	ForwardPasses     int          `json:"forward_passes"`
	BackwardPasses    int          `json:"backward_passes"`
	ForwardChanges    int          `json:"forward_changes"`
	BackwardChanges   int          `json:"backward_changes"`
	GroupChanges      int          `json:"group_changes"`
	BarrierBlocked    int          `json:"barrier_blocked"`
	Rounds            []RoundAudit `json:"rounds,omitempty"`
	GroupErrors       []string     `json:"group_errors,omitempty"`
	TraceSteps        int          `json:"trace_steps"`
	ReachedFixedPoint bool         `json:"reached_fixed_point"`
}

// Solve runs the complete fixed-point propagation driver. When priority rounds
// are enabled (the default), each round allows only axes belonging to that
// round, in DP -> TP -> ZeRO -> EP (-> PP) order.
func Solve(g *ir.ComputationGraph, opts PropagationOptions) *PropagationResult {
	if g == nil {
		return &PropagationResult{
			Shardings: map[string]ir.TensorSharding{},
			Rules:     map[string]OpShardingRule{},
			Converged: true,
			Audit:     ConvergenceAudit{MaxIterations: 1, StopReason: "empty graph", ReachedFixedPoint: true},
		}
	}
	opts = opts.normalize()
	solver := NewPropagationSolver(g, opts)
	audit := ConvergenceAudit{MaxIterations: opts.MaxIterations}
	useRounds := opts.UsePriorityRounds || len(opts.Rounds) > 0
	if useRounds {
		specs := opts.Rounds
		if len(specs) == 0 {
			specs = DefaultRoundSpecs(g.Mesh)
		}
		specs = EnsureAllAxesCovered(g.Mesh, specs)
		audit.Converged = true
		for _, spec := range specs {
			solver.ActiveRound = string(spec.Round)
			solver.ActiveAxes = AllowedAxesForRound(specs, spec.Round)
			solver.Iteration = 0
			solver.record(TraceStep{Action: TraceRoundStart, Source: string(spec.Round), Detail: "axes=" + joinComma(spec.Axes)})
			ra := runFixedPoint(g, solver, opts, &audit)
			ra.Round = spec.Round
			ra.Priority = spec.Priority
			ra.Axes = append([]string(nil), spec.Axes...)
			audit.Rounds = append(audit.Rounds, ra)
			if !ra.Converged {
				audit.Converged = false
			}
			solver.record(TraceStep{Action: TraceRoundEnd, Source: string(spec.Round), Detail: "converged=" + boolWord(ra.Converged)})
		}
	} else {
		solver.ActiveRound = ""
		solver.ActiveAxes = nil
		ra := runFixedPoint(g, solver, opts, &audit)
		audit.Rounds = append(audit.Rounds, ra)
		audit.Converged = ra.Converged
	}
	solver.SyncUnreduced()
	// Re-sync tracker after carry so result exposes every unreduced axis.
	for name, ts := range solver.Shardings {
		solver.Unreduced.SyncFromSharding(name, ts)
	}
	audit.BarrierBlocked = solver.barrierBlocked
	audit.ReachedFixedPoint = audit.Converged
	if audit.Converged {
		audit.StopReason = "converged"
	} else {
		audit.StopReason = "max_iterations"
	}
	rules := make(map[string]OpShardingRule, len(solver.Rules))
	keys := make([]string, 0, len(solver.Rules))
	for k := range solver.Rules {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	for _, k := range keys {
		rules[k] = solver.Rules[k]
	}
	shCopy := make(map[string]ir.TensorSharding, len(solver.Shardings))
	for k, v := range solver.Shardings {
		shCopy[k] = v.Clone()
	}
	snapshot := solver.Trace.Snapshot()
	audit.TraceSteps = snapshot.Count
	res := &PropagationResult{
		Shardings:      shCopy,
		Rules:          rules,
		Iterations:     audit.Iterations,
		Converged:      audit.Converged,
		TotalChanges:   audit.ForwardChanges + audit.BackwardChanges + audit.GroupChanges,
		BarrierBlocked: solver.barrierBlocked,
		Unreduced:      solver.Unreduced.AllAxes(),
		Deferred:       solver.Unreduced.Pending(),
		Trace:          snapshot.Steps,
		TraceDigest:    snapshot.Digest,
		Audit:          audit,
	}
	return res
}

func runFixedPoint(g *ir.ComputationGraph, solver *PropagationSolver, opts PropagationOptions, audit *ConvergenceAudit) RoundAudit {
	ra := RoundAudit{}
	for iter := 1; iter <= opts.MaxIterations; iter++ {
		solver.Iteration = iter
		iterChanges := 0
		if opts.hasDirection(DirForward) {
			c := solver.ForwardPass()
			ra.ForwardChanges += c
			audit.ForwardChanges += c
			audit.ForwardPasses++
			iterChanges += c
		}
		if opts.hasDirection(DirBackward) {
			c := solver.BackwardPass()
			ra.BackwardChanges += c
			audit.BackwardChanges += c
			audit.BackwardPasses++
			iterChanges += c
		}
		if opts.EnableGroups {
			gc, err := SynchronizeGroups(g, solver.Shardings, solver.Fixed)
			if err != nil {
				audit.GroupErrors = append(audit.GroupErrors, err.Error())
				solver.record(TraceStep{Action: TraceGroupSync, Detail: "group sync error: " + err.Error()})
			} else if gc > 0 {
				ra.GroupChanges += gc
				audit.GroupChanges += gc
				iterChanges += gc
				solver.record(TraceStep{Action: TraceGroupSync, Detail: "synchronized " + itoa(gc) + " tensor(s)"})
			}
		}
		ra.Iterations++
		audit.Iterations++
		solver.record(TraceStep{Action: TraceIteration, Source: solver.ActiveRound, Detail: "changes=" + itoa(iterChanges)})
		if iterChanges == 0 {
			ra.Converged = true
			solver.record(TraceStep{Action: TraceConverged, Source: solver.ActiveRound, Detail: "fixed point after " + itoa(iter) + " iteration(s)"})
			return ra
		}
	}
	ra.Converged = false
	return ra
}

// Propagate is the convenience entry point: seed the graph and return final
// shardings after priority-round propagation.
func Propagate(g *ir.ComputationGraph, seeds map[string]ir.TensorSharding) map[string]ir.TensorSharding {
	opts := DefaultPropagationOptions()
	opts.Seeds = seeds
	opts.RecordTrace = false
	return Solve(g, opts).Shardings
}

// PropagateForward runs only forward (operand-to-result) propagation.
func PropagateForward(g *ir.ComputationGraph, seeds map[string]ir.TensorSharding) map[string]ir.TensorSharding {
	opts := DefaultPropagationOptions()
	opts.Seeds = seeds
	opts.Directions = []Direction{DirForward}
	opts.RecordTrace = false
	opts.UsePriorityRounds = false
	return Solve(g, opts).Shardings
}

// PropagateBackward runs only backward (result-to-operand) propagation.
func PropagateBackward(g *ir.ComputationGraph, seeds map[string]ir.TensorSharding) map[string]ir.TensorSharding {
	opts := DefaultPropagationOptions()
	opts.Seeds = seeds
	opts.Directions = []Direction{DirBackward}
	opts.RecordTrace = false
	opts.UsePriorityRounds = false
	return Solve(g, opts).Shardings
}

// PropagateRound runs a single named priority round with all other options
// inherited from opts.
func PropagateRound(g *ir.ComputationGraph, round PriorityRound, opts PropagationOptions) *PropagationResult {
	opts.RecordTrace = true
	opts.UsePriorityRounds = true
	opts.Rounds = []RoundSpec{{Round: round, Priority: 0}}
	return Solve(g, opts)
}

// PropagateWithOptions is an alias for Solve that reads naturally at call sites.
func PropagateWithOptions(g *ir.ComputationGraph, opts PropagationOptions) *PropagationResult {
	return Solve(g, opts)
}

func boolWord(b bool) string {
	if b {
		return "true"
	}
	return "false"
}

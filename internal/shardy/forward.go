package shardy

import (
	"sort"

	"github.com/cheranrajamanikam/shardcraft/pkg/ir"
)

// Direction selects which way sharding information flows through an op.
type Direction string

const (
	DirForward  Direction = "forward"
	DirBackward Direction = "backward"
)

// PropagationOptions configures the Shardy-style solver.
type PropagationOptions struct {
	MaxIterations     int                          `json:"max_iterations"`
	Directions        []Direction                  `json:"directions,omitempty"`
	Rounds            []RoundSpec                  `json:"rounds,omitempty"`
	UsePriorityRounds bool                         `json:"use_priority_rounds"`
	PreferBatch       bool                         `json:"prefer_batch"`
	PreferLargestDim  bool                         `json:"prefer_largest_dim"`
	EnableBarriers    bool                         `json:"enable_barriers"`
	EnableGroups      bool                         `json:"enable_groups"`
	TrackUnreduced    bool                         `json:"track_unreduced"`
	RecordTrace       bool                         `json:"record_trace"`
	Seeds             map[string]ir.TensorSharding `json:"seeds,omitempty"`
	Fixed             map[string]bool              `json:"fixed,omitempty"`
}

// DefaultPropagationOptions returns the production solver configuration.
func DefaultPropagationOptions() PropagationOptions {
	return PropagationOptions{
		MaxIterations:     64,
		Directions:        []Direction{DirForward, DirBackward},
		UsePriorityRounds: true,
		PreferBatch:       true,
		PreferLargestDim:  true,
		EnableBarriers:    true,
		EnableGroups:      true,
		TrackUnreduced:    true,
		RecordTrace:       true,
	}
}

func (o PropagationOptions) normalize() PropagationOptions {
	if o.MaxIterations <= 0 {
		o.MaxIterations = 64
	}
	if len(o.Directions) == 0 {
		o.Directions = []Direction{DirForward, DirBackward}
	}
	return o
}

func (o PropagationOptions) hasDirection(d Direction) bool {
	for _, x := range o.Directions {
		if x == d {
			return true
		}
	}
	return false
}

// PropagationResult is the complete output of the solver, including audit and
// trace data for the studio cockpit.
type PropagationResult struct {
	Shardings      map[string]ir.TensorSharding `json:"shardings"`
	Rules          map[string]OpShardingRule    `json:"rules,omitempty"`
	Iterations     int                          `json:"iterations"`
	Converged      bool                         `json:"converged"`
	TotalChanges   int                          `json:"total_changes"`
	BarrierBlocked int                          `json:"barrier_blocked"`
	Unreduced      map[string][]string          `json:"unreduced,omitempty"`
	Deferred       []DeferredReduction          `json:"deferred_reductions,omitempty"`
	Trace          []TraceStep                  `json:"trace,omitempty"`
	TraceDigest    string                       `json:"trace_digest,omitempty"`
	Audit          ConvergenceAudit             `json:"audit"`
}

// PropagationSolver holds mutable sharding state for one graph solve.
type PropagationSolver struct {
	Graph     *ir.ComputationGraph
	Options   PropagationOptions
	Shardings map[string]ir.TensorSharding
	Fixed     map[string]bool
	Rules     map[string]OpShardingRule
	Unreduced *UnreducedTracker
	Trace     *TraceRecorder

	// ActiveAxes limits incoming axes to the current priority round. Nil means
	// every mesh axis is eligible.
	ActiveAxes  map[string]bool
	ActiveRound string
	Iteration   int

	changed        bool
	barrierBlocked int
}

// NewPropagationSolver seeds shardings from graph tensor annotations, explicit
// sharding_constraint directives, and the supplied Seeds map.
func NewPropagationSolver(g *ir.ComputationGraph, opts PropagationOptions) *PropagationSolver {
	opts = opts.normalize()
	s := &PropagationSolver{
		Graph:     g,
		Options:   opts,
		Shardings: map[string]ir.TensorSharding{},
		Fixed:     map[string]bool{},
		Rules:     map[string]OpShardingRule{},
		Unreduced: NewUnreducedTracker(g.Mesh),
		Trace:     NewTraceRecorder(opts.RecordTrace),
	}
	for name, t := range g.Tensors {
		ts := ir.TensorSharding{Mesh: g.Mesh.Name}
		if t.Sharding != nil {
			ts = t.Sharding.Clone()
		}
		if ts.Mesh == "" {
			ts.Mesh = g.Mesh.Name
		}
		ts.EnsureDims(t.Shape.Rank())
		s.Shardings[name] = ts
	}
	for name, seed := range opts.Seeds {
		if _, ok := g.Tensors[name]; !ok {
			continue
		}
		cp := seed.Clone()
		if cp.Mesh == "" {
			cp.Mesh = g.Mesh.Name
		}
		cp.EnsureDims(g.Tensors[name].Shape.Rank())
		s.Shardings[name] = cp
	}
	for name := range opts.Fixed {
		if _, ok := g.Tensors[name]; ok {
			s.Fixed[name] = true
		}
	}
	for _, d := range g.Constraints() {
		if d.Sharding == nil {
			continue
		}
		if t, ok := g.Tensors[d.Target]; ok {
			cp := d.Sharding.Clone()
			if cp.Mesh == "" {
				cp.Mesh = g.Mesh.Name
			}
			cp.EnsureDims(t.Shape.Rank())
			s.Shardings[d.Target] = cp
			s.Fixed[d.Target] = true
		}
	}
	names := make([]string, 0, len(g.Tensors))
	for name := range g.Tensors {
		names = append(names, name)
	}
	sort.Strings(names)
	for _, name := range names {
		ts := s.Shardings[name]
		s.Unreduced.SyncFromSharding(name, ts)
		if len(ts.AllAxes()) > 0 || len(ts.UnreducedNames()) > 0 {
			action := TraceSeed
			detail := "initial tensor sharding"
			if s.Fixed[name] {
				action = TraceConstraint
				detail = "constraint sharding"
			}
			s.Trace.Record(TraceStep{Action: action, Tensor: name, Before: "", After: ts.Key(), Detail: detail})
		}
	}
	return s
}

// RuleFor returns the cached factor rule for op.
func (s *PropagationSolver) RuleFor(op *ir.GraphOp) OpShardingRule {
	key := op.IDOrName()
	if r, ok := s.Rules[key]; ok {
		return r
	}
	r := BuildRule(op, s.Graph)
	s.Rules[key] = r
	return r
}

func (s *PropagationSolver) axisAllowed(axis string) bool {
	if s.ActiveAxes == nil {
		return true
	}
	return s.ActiveAxes[axis]
}

func (s *PropagationSolver) policy() ConflictPolicy {
	return ConflictPolicy{
		PreferBatch:         s.Options.PreferBatch,
		PreferLargestExtent: s.Options.PreferLargestDim,
	}
}

func (s *PropagationSolver) record(step TraceStep) {
	if !s.Trace.Enabled() {
		return
	}
	step.Iteration = s.Iteration
	if s.ActiveRound != "" {
		step.Round = s.ActiveRound
	}
	s.Trace.Record(step)
}

func (s *PropagationSolver) refNames(op *ir.GraphOp, ref TensorDimRef) (string, *ir.TensorNode, bool) {
	if op == nil {
		return "", nil, false
	}
	list := op.Inputs
	if ref.Result {
		list = op.Outputs
	}
	if ref.Index < 0 || ref.Index >= len(list) {
		return "", nil, false
	}
	name := list[ref.Index]
	t, ok := s.Graph.Tensors[name]
	return name, t, ok
}

func (s *PropagationSolver) collectCandidates(op *ir.GraphOp, refs []TensorDimRef, kind FactorKind, rule OpShardingRule) []AxisCandidate {
	var out []AxisCandidate
	for _, ref := range refs {
		name, t, ok := s.refNames(op, ref)
		if !ok || t == nil || ref.Dim < 0 || ref.Dim >= t.Shape.Rank() {
			continue
		}
		ts, ok := s.Shardings[name]
		if !ok {
			continue
		}
		axes := ts.AxisNames(ref.Dim)
		batch := kind == FactorBatch || kind == FactorToken || kind == FactorHead
		if !batch {
			for _, f := range rule.Factors {
				if f.Kind == FactorBatch || f.Kind == FactorToken {
					for _, d := range f.Dims {
						if d == ref {
							batch = true
						}
					}
				}
			}
		}
		for _, axis := range axes {
			if !s.axisAllowed(axis) {
				continue
			}
			extent := 0.0
			if ax, ok := s.Graph.Mesh.Axis(axis); ok {
				extent = float64(ax.Size)
			}
			out = append(out, AxisCandidate{Axis: axis, Extent: extent, IsBatch: batch, FromGroup: false})
		}
	}
	return out
}

// applyAxesToRef merges incoming axis candidates into one tensor dimension.
func (s *PropagationSolver) applyAxesToRef(op *ir.GraphOp, ref TensorDimRef, incoming []AxisCandidate, factorKind FactorKind, reason string) bool {
	name, t, ok := s.refNames(op, ref)
	if !ok || t == nil || ref.Dim < 0 || ref.Dim >= t.Shape.Rank() {
		return false
	}
	if s.Fixed[name] || len(incoming) == 0 {
		return false
	}
	ts, ok := s.Shardings[name]
	if !ok {
		return false
	}
	ts.EnsureDims(t.Shape.Rank())
	if ref.Dim >= len(ts.Dims) || ts.Dims[ref.Dim].Closed {
		return false
	}
	current := ts.AxisNames(ref.Dim)
	// During a priority round, dimensions already carrying axes from another
	// round are frozen for that round so earlier/parallel decisions are not
	// accidentally displaced by conflict scoring.
	if s.ActiveAxes != nil {
		for _, ax := range current {
			if !s.axisAllowed(ax) {
				return false
			}
		}
	}
	// Filter axes that are ineligible, closed out, or already used on other dims.
	filtered := make([]AxisCandidate, 0, len(incoming))
	for _, c := range incoming {
		if c.Axis == "" || !s.axisAllowed(c.Axis) {
			continue
		}
		if usedDim, used := AxisAlreadyUsed(ts, c.Axis); used && usedDim != ref.Dim {
			continue
		}
		filtered = append(filtered, c)
	}
	if len(filtered) == 0 {
		return false
	}
	cands := make([]AxisCandidate, 0, len(current)+len(filtered))
	for _, axis := range current {
		extent := 0.0
		if ax, ok := s.Graph.Mesh.Axis(axis); ok {
			extent = float64(ax.Size)
		}
		batch := factorKind == FactorBatch && len(current) > 0
		cands = append(cands, AxisCandidate{Axis: axis, Extent: extent, IsBatch: batch, FromGroup: true})
	}
	cands = append(cands, filtered...)
	batchDim := factorKind == FactorBatch || factorKind == FactorToken
	decision := ResolveAxisConflict(s.Graph.Mesh, t.Shape, ref.Dim, cands, s.policy(), batchDim)
	if axisSetsEqualStrings(decision.Axes, current) {
		return false
	}
	before := ts.Key()
	ts.Dims[ref.Dim].Axes = make([]ir.AxisRef, 0, len(decision.Axes))
	for _, axis := range decision.Axes {
		ts.Dims[ref.Dim].Axes = append(ts.Dims[ref.Dim].Axes, ir.AxisRef{Name: axis})
	}
	s.Shardings[name] = ts
	s.changed = true
	after := ts.Key()
	added := diffStrings(decision.Axes, current)
	removed := diffStrings(current, decision.Axes)
	detail := reason
	if len(removed) > 0 {
		detail += "; dropped " + joinComma(removed)
	}
	if len(decision.Dropped) > 0 {
		detail += "; conflicts: " + joinComma(decision.Dropped)
	}
	action := TraceForward
	if s.Iteration == 0 {
		action = TraceForward
	}
	for _, axis := range added {
		s.record(TraceStep{Action: action, Tensor: name, Op: op.IDOrName(), Source: op.IDOrName(), Dim: ref.Dim, Axis: axis, Before: before, After: after, Detail: detail})
	}
	if len(added) == 0 && len(removed) > 0 {
		s.record(TraceStep{Action: action, Tensor: name, Op: op.IDOrName(), Source: op.IDOrName(), Dim: ref.Dim, Before: before, After: after, Detail: detail})
	}
	return true
}

func (s *PropagationSolver) markUnreduced(tensor, axis, source, opID string) bool {
	if tensor == "" || axis == "" {
		return false
	}
	if _, ok := s.Graph.Tensors[tensor]; !ok {
		return false
	}
	ts := s.Shardings[tensor]
	before := ts.Key()
	added := ts.AddUnreduced(axis)
	if !added {
		return false
	}
	s.Shardings[tensor] = ts
	s.Unreduced.Mark(tensor, axis, source)
	s.changed = true
	s.record(TraceStep{Action: TraceUnreduced, Tensor: tensor, Op: opID, Source: source, Axis: axis, Before: before, After: ts.Key(), Detail: "contracting axis becomes unreduced partial sum"})
	return true
}

// propagateRule applies factor-based propagation for one op in one direction.
func (s *PropagationSolver) propagateRule(op *ir.GraphOp, rule OpShardingRule, dir Direction) bool {
	changed := false
	for _, f := range rule.Factors {
		if f.Kind == FactorContracting {
			inputs := f.InputsOf()
			if len(inputs) == 0 {
				continue
			}
			// Contracting dims do not appear in results; both operands must use
			// the same axis for the partial-sum partition to be valid.
			cands := s.collectCandidates(op, inputs, f.Kind, rule)
			if len(cands) == 0 {
				continue
			}
			for _, ref := range inputs {
				if s.applyAxesToRef(op, ref, cands, f.Kind, "contracting factor "+f.Name) {
					changed = true
				}
			}
			if dir == DirForward && s.Options.TrackUnreduced {
				for _, c := range cands {
					for _, out := range op.Outputs {
						if s.markUnreduced(out, c.Axis, op.IDOrName(), op.IDOrName()) {
							changed = true
						}
					}
				}
			}
			continue
		}
		var sources, targets []TensorDimRef
		if dir == DirForward {
			sources = f.InputsOf()
			if len(sources) == 0 {
				continue
			}
			targets = append(targets, f.ResultsOf()...)
			for _, r := range f.InputsOf() {
				targets = append(targets, r)
			}
		} else {
			sources = f.ResultsOf()
			if len(sources) == 0 {
				continue
			}
			targets = append(targets, f.InputsOf()...)
			for _, r := range f.ResultsOf() {
				targets = append(targets, r)
			}
		}
		cands := s.collectCandidates(op, sources, f.Kind, rule)
		if len(cands) == 0 {
			continue
		}
		reason := string(dir) + " factor " + f.Name
		for _, ref := range targets {
			if s.applyAxesToRef(op, ref, cands, f.Kind, reason) {
				changed = true
			}
		}
	}
	return changed
}

// PropagateForward runs one op's forward (operand to result) propagation.
func (s *PropagationSolver) PropagateForward(op *ir.GraphOp) bool {
	if op == nil {
		return false
	}
	if s.Options.EnableBarriers && s.barrierBlocks(op, true) {
		s.barrierBlocked++
		s.record(TraceStep{Action: TraceBlocked, Op: op.IDOrName(), Source: "forward", Detail: "propagation_barrier blocks operand-to-result flow"})
		return false
	}
	rule := s.RuleFor(op)
	changed := s.propagateRule(op, rule, DirForward)
	if s.Options.TrackUnreduced {
		events := s.Unreduced.Propagate(op, s.Shardings)
		for _, ev := range events {
			if ev.Action == "carry" || ev.Action == "deferred" {
				s.changed = true
				changed = true
			}
			action := TraceUnreduced
			if ev.Action == "deferred" {
				action = TraceDeferred
			}
			s.record(TraceStep{Action: action, Tensor: ev.Tensor, Op: op.IDOrName(), Source: ev.Source, Axis: ev.Axis, Detail: ev.Detail + " -> " + ev.Target})
		}
	}
	return changed
}

// ForwardPass sweeps all ops in priority-queue order once.
func (s *PropagationSolver) ForwardPass() int {
	ops := SortOpsByPriority(s.Graph)
	changes := 0
	for _, op := range ops {
		if s.PropagateForward(op) {
			changes++
		}
	}
	return changes
}

// SyncUnreduced writes tracked unreduced axes back into the sharding map.
func (s *PropagationSolver) SyncUnreduced() {
	for name, ts := range s.Shardings {
		next := s.Unreduced.ApplyToSharding(name, ts)
		s.Shardings[name] = next
	}
}

func axisSetsEqualStrings(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	seen := map[string]bool{}
	for _, x := range a {
		seen[x] = true
	}
	for _, x := range b {
		if !seen[x] {
			return false
		}
	}
	return true
}

func diffStrings(next, prev []string) []string {
	seen := map[string]bool{}
	for _, x := range prev {
		seen[x] = true
	}
	var out []string
	for _, x := range next {
		if !seen[x] {
			out = append(out, x)
		}
	}
	return out
}

func joinComma(items []string) string {
	out := ""
	for i, s := range items {
		if i > 0 {
			out += ","
		}
		out += s
	}
	return out
}

package shardy

import "github.com/cheranrajamanikam/shardcraft/pkg/ir"

// PropagateBackward runs one op's backward (result-to-operand) propagation.
// Backward propagation mirrors every factor: axes on a result dimension flow to
// the matching operand dimensions, and contracting factors unify both operands.
// A propagation_barrier with direction backward (or none) suppresses the flow.
func (s *PropagationSolver) PropagateBackward(op *ir.GraphOp) bool {
	if op == nil {
		return false
	}
	if s.Options.EnableBarriers && s.barrierBlocks(op, false) {
		s.barrierBlocked++
		s.record(TraceStep{Action: TraceBlocked, Op: op.IDOrName(), Source: "backward", Detail: "propagation_barrier blocks result-to-operand flow"})
		return false
	}
	rule := s.RuleFor(op)
	return s.propagateRule(op, rule, DirBackward)
}

// BackwardPass sweeps all ops in reverse priority-queue order once. Walking
// contractions and attention before elementwise producers lets output seeds
// reach operands before earlier ops consume the newly propagated axes.
func (s *PropagationSolver) BackwardPass() int {
	ops := SortOpsByPriority(s.Graph)
	changes := 0
	for i := len(ops) - 1; i >= 0; i-- {
		if s.PropagateBackward(ops[i]) {
			changes++
		}
	}
	return changes
}

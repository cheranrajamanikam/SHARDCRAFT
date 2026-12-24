package shardy

import "github.com/cheranrajamanikam/shardcraft/pkg/ir"

// BarrierHit describes a propagation_barrier directive that guarded an op.
type BarrierHit struct {
	Op        string              `json:"op"`
	Tensor    string              `json:"tensor,omitempty"`
	Direction ir.BarrierDirection `json:"direction"`
	Flow      Direction           `json:"flow"`
	Directive string              `json:"directive,omitempty"`
	Blocked   bool                `json:"blocked"`
}

func (s *PropagationSolver) barrierBlocks(op *ir.GraphOp, forward bool) bool {
	for _, d := range s.Graph.Directives {
		if d.Kind != ir.DirectivePropagationBarrier {
			continue
		}
		if !directiveAppliesToOp(d, op) {
			continue
		}
		dir := d.Direction
		if dir == "" {
			dir = ir.BarrierNone
		}
		if forward && dir.BlocksForward() {
			return true
		}
		if !forward && dir.BlocksBackward() {
			return true
		}
	}
	return false
}

func directiveAppliesToOp(d ir.Directive, op *ir.GraphOp) bool {
	if op == nil {
		return false
	}
	if d.Target == "" || d.Target == op.ID || d.Target == op.Name {
		return true
	}
	for _, in := range op.Inputs {
		if d.Target == in {
			return true
		}
	}
	for _, out := range op.Outputs {
		if d.Target == out {
			return true
		}
	}
	return false
}

// BarrierStatus reports the effective barrier direction(s) protecting an op
// and whether forward/backward information flow is blocked.
func BarrierStatus(g *ir.ComputationGraph, opID string) []BarrierHit {
	var hits []BarrierHit
	op, ok := g.Op(opID)
	if !ok {
		// Allow tensor names in place of op IDs.
		if t, tok := g.Tensors[opID]; tok {
			op, ok = g.Op(t.Producer)
		}
	}
	if !ok {
		return hits
	}
	for _, d := range g.Directives {
		if d.Kind != ir.DirectivePropagationBarrier || !directiveAppliesToOp(d, op) {
			continue
		}
		dir := d.Direction
		if dir == "" {
			dir = ir.BarrierNone
		}
		hits = append(hits,
			BarrierHit{Op: op.IDOrName(), Tensor: d.Target, Direction: dir, Flow: DirForward, Directive: d.ID, Blocked: dir.BlocksForward()},
			BarrierHit{Op: op.IDOrName(), Tensor: d.Target, Direction: dir, Flow: DirBackward, Directive: d.ID, Blocked: dir.BlocksBackward()},
		)
	}
	return hits
}

// DirectionBlocked reports whether the named barrier direction blocks the
// requested information-flow direction.
func DirectionBlocked(barrier, flow ir.BarrierDirection) bool {
	switch flow {
	case ir.BarrierForward:
		return barrier.BlocksForward()
	case ir.BarrierBackward:
		return barrier.BlocksBackward()
	default:
		return false
	}
}

package shardy

import (
	"container/heap"

	"github.com/cheranrajamanikam/shardcraft/pkg/ir"
)

// OpQueueItem is one schedulable propagation op.
type OpQueueItem struct {
	Op       *ir.GraphOp   `json:"op"`
	Priority int           `json:"priority"`
	Order    int           `json:"order"`
	Round    PriorityRound `json:"round,omitempty"`
	HasRound bool          `json:"has_round,omitempty"`
}

// OpPriorityQueue is a min-heap ordered by (priority, original order).
type OpPriorityQueue []OpQueueItem

func (q OpPriorityQueue) Len() int { return len(q) }
func (q OpPriorityQueue) Less(i, j int) bool {
	if q[i].Priority != q[j].Priority {
		return q[i].Priority < q[j].Priority
	}
	return q[i].Order < q[j].Order
}
func (q OpPriorityQueue) Swap(i, j int) { q[i], q[j] = q[j], q[i] }
func (q *OpPriorityQueue) Push(x any) {
	item, ok := x.(OpQueueItem)
	if !ok {
		return
	}
	*q = append(*q, item)
}
func (q *OpPriorityQueue) Pop() any {
	old := *q
	n := len(old)
	item := old[n-1]
	*q = old[:n-1]
	return item
}

// NewOpPriorityQueue creates an initialized min-heap.
func NewOpPriorityQueue() *OpPriorityQueue {
	q := &OpPriorityQueue{}
	heap.Init(q)
	return q
}

// PushOp inserts op with its kind-derived propagation priority.
func (q *OpPriorityQueue) PushOp(op *ir.GraphOp, order int, round PriorityRound, hasRound bool) {
	if op == nil {
		return
	}
	heap.Push(q, OpQueueItem{
		Op:       op,
		Priority: OpPropagationPriority(op),
		Order:    order,
		Round:    round,
		HasRound: hasRound,
	})
}

// PopOp removes and returns the highest-priority op.
func (q *OpPriorityQueue) PopOp() (OpQueueItem, bool) {
	if q == nil || len(*q) == 0 {
		return OpQueueItem{}, false
	}
	item, ok := heap.Pop(q).(OpQueueItem)
	return item, ok
}

// OpPropagationPriority returns the priority class: elementwise and parameter
// ops first, then layout/normalization, gather/reduce, contractions, and
// finally attention/MoE.
func OpPropagationPriority(op *ir.GraphOp) int {
	if op == nil {
		return 99
	}
	return op.Kind.PropagationPriority()
}

// SortOpsByPriority returns graph ops ordered by priority class and original
// order. The input slice is never mutated.
func SortOpsByPriority(g *ir.ComputationGraph) []*ir.GraphOp {
	if g == nil || len(g.Ops) == 0 {
		return nil
	}
	q := NewOpPriorityQueue()
	for i, op := range g.Ops {
		q.PushOp(op, i, "", false)
	}
	out := make([]*ir.GraphOp, 0, len(g.Ops))
	for q.Len() > 0 {
		if item, ok := q.PopOp(); ok && item.Op != nil {
			out = append(out, item.Op)
		}
	}
	return out
}

// SortOpsForRound returns the op order annotated with which ops touch axes of
// the given round. Ops without matching axes still participate because their
// open dimensions can relay sharding; the round annotation is informational
// and used by traces.
func SortOpsForRound(g *ir.ComputationGraph, round PriorityRound, specs []RoundSpec) []OpQueueItem {
	if g == nil {
		return nil
	}
	allowed := AllowedAxesForRound(specs, round)
	q := NewOpPriorityQueue()
	for i, op := range g.Ops {
		relevant := false
		for _, in := range append(append([]string(nil), op.Inputs...), op.Outputs...) {
			t := g.Tensors[in]
			if t == nil || t.Sharding == nil {
				continue
			}
			for _, ax := range t.Sharding.AllAxes() {
				if allowed[ax] {
					relevant = true
				}
			}
		}
		if !relevant && len(allowed) > 0 {
			// Keep the op in the queue: a constraint on a future round may still
			// make the op's dimensions eligible to relay axes already present.
		}
		q.PushOp(op, i, round, true)
	}
	out := make([]OpQueueItem, 0, q.Len())
	for q.Len() > 0 {
		if item, ok := q.PopOp(); ok {
			out = append(out, item)
		}
	}
	return out
}

// QueueOrder renders op IDs in heap pop order for debugging and tests.
func QueueOrder(g *ir.ComputationGraph) []string {
	ops := SortOpsByPriority(g)
	out := make([]string, 0, len(ops))
	for _, op := range ops {
		out = append(out, op.IDOrName())
	}
	return out
}

// ProcessReadyOps performs one priority-queue sweep, invoking fn for each op
// until fn returns false for an op, in which case the op is not retried in this
// sweep. It returns the number of ops for which fn returned true.
func ProcessReadyOps(g *ir.ComputationGraph, fn func(*ir.GraphOp) bool) int {
	count := 0
	for _, op := range SortOpsByPriority(g) {
		if fn(op) {
			count++
		}
	}
	return count
}

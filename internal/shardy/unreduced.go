package shardy

import (
	"sort"
	"strings"

	"github.com/cheranrajamanikam/shardcraft/pkg/ir"
)

// DeferredReduction records that a tensor carries an unreduced partial-sum
// axis and that a consumer needs that axis reduced (or reduced-scattered)
// before the value can be used as a complete tensor.
type DeferredReduction struct {
	ID        string   `json:"id"`
	Tensor    string   `json:"tensor"`
	Axis      string   `json:"axis"`
	Source    string   `json:"source,omitempty"`
	Consumers []string `json:"consumers,omitempty"`
	Reason    string   `json:"reason"`
	Bytes     float64  `json:"bytes"`
}

// UnreducedEvent describes one tracker mutation, suitable for recording in the
// propagation trace.
type UnreducedEvent struct {
	Tensor string `json:"tensor"`
	Axis   string `json:"axis"`
	Source string `json:"source,omitempty"`
	Target string `json:"target,omitempty"`
	Action string `json:"action"` // mark, carry, deferred, clear
	Detail string `json:"detail,omitempty"`
}

// UnreducedTracker tracks unreduced axes per tensor and queues deferred
// reductions for consumers that require fully summed values.
type UnreducedTracker struct {
	Mesh     ir.DeviceMesh
	axes     map[string]map[string]string // tensor -> axis -> origin source
	deferred map[string]DeferredReduction // stable key -> record
	order    []string                     // deterministic insertion order
	events   []UnreducedEvent
}

// NewUnreducedTracker creates a tracker bound to a logical device mesh.
func NewUnreducedTracker(mesh ir.DeviceMesh) *UnreducedTracker {
	return &UnreducedTracker{
		Mesh:     mesh,
		axes:     map[string]map[string]string{},
		deferred: map[string]DeferredReduction{},
	}
}

// Mark adds an unreduced axis to tensor. It returns true when the axis was new.
func (u *UnreducedTracker) Mark(tensor, axis, source string) bool {
	if u == nil || tensor == "" || axis == "" {
		return false
	}
	if u.axes[tensor] == nil {
		u.axes[tensor] = map[string]string{}
	}
	if _, exists := u.axes[tensor][axis]; exists {
		return false
	}
	u.axes[tensor][axis] = source
	u.events = append(u.events, UnreducedEvent{Tensor: tensor, Axis: axis, Source: source, Action: "mark", Detail: "unreduced partial-sum axis"})
	return true
}

// Clear removes an unreduced axis after a reduction has been scheduled.
func (u *UnreducedTracker) Clear(tensor, axis string) bool {
	if u == nil {
		return false
	}
	m := u.axes[tensor]
	if _, exists := m[axis]; !exists {
		return false
	}
	delete(m, axis)
	if len(m) == 0 {
		delete(u.axes, tensor)
	}
	u.events = append(u.events, UnreducedEvent{Tensor: tensor, Axis: axis, Action: "clear", Detail: "reduction scheduled"})
	return true
}

// Has reports whether tensor currently carries axis as unreduced.
func (u *UnreducedTracker) Has(tensor, axis string) bool {
	if u == nil {
		return false
	}
	_, ok := u.axes[tensor][axis]
	return ok
}

// Axes returns the sorted unreduced axes of tensor.
func (u *UnreducedTracker) Axes(tensor string) []string {
	if u == nil {
		return nil
	}
	m := u.axes[tensor]
	out := make([]string, 0, len(m))
	for a := range m {
		out = append(out, a)
	}
	sort.Strings(out)
	return out
}

// AllAxes returns a snapshot mapping tensor names to their sorted unreduced
// axes. Only tensors with at least one unreduced axis are included.
func (u *UnreducedTracker) AllAxes() map[string][]string {
	out := map[string][]string{}
	if u == nil {
		return out
	}
	for name := range u.axes {
		if axes := u.Axes(name); len(axes) > 0 {
			out[name] = axes
		}
	}
	return out
}

// Origin returns the source recorded when tensor's unreduced axis was marked.
func (u *UnreducedTracker) Origin(tensor, axis string) string {
	if u == nil {
		return ""
	}
	return u.axes[tensor][axis]
}

// SyncFromSharding ingests unreduced axes already encoded on a sharding.
func (u *UnreducedTracker) SyncFromSharding(tensor string, ts ir.TensorSharding) {
	if u == nil {
		return
	}
	for _, axis := range ts.UnreducedNames() {
		u.Mark(tensor, axis, "seed")
	}
}

// ApplyToSharding returns a copy of ts whose Unreduced list reflects the
// tracker plus any unreduced axes already present.
func (u *UnreducedTracker) ApplyToSharding(tensor string, ts ir.TensorSharding) ir.TensorSharding {
	out := ts.Clone()
	out.Unreduced = nil
	seen := map[string]bool{}
	for _, a := range u.Axes(tensor) {
		if !seen[a] {
			out.Unreduced = append(out.Unreduced, ir.AxisRef{Name: a})
			seen[a] = true
		}
	}
	for _, a := range ts.UnreducedNames() {
		if !seen[a] {
			out.Unreduced = append(out.Unreduced, ir.AxisRef{Name: a})
			seen[a] = true
		}
	}
	return out
}

// Defer records that tensor's unreduced axis must be reduced at the consumer
// boundary identified by source and reason. Duplicate records are collapsed.
func (u *UnreducedTracker) Defer(tensor, axis, source, reason string, consumers []string) DeferredReduction {
	key := tensor + "|" + axis + "|" + source
	if existing, ok := u.deferred[key]; ok {
		return existing
	}
	rec := DeferredReduction{
		ID:        "reduce_" + sanitizeKey(tensor) + "_" + sanitizeKey(axis) + "_" + itoa(len(u.order)),
		Tensor:    tensor,
		Axis:      axis,
		Source:    source,
		Consumers: append([]string(nil), consumers...),
		Reason:    reason,
	}
	u.deferred[key] = rec
	u.order = append(u.order, key)
	u.events = append(u.events, UnreducedEvent{Tensor: tensor, Axis: axis, Source: source, Action: "deferred", Detail: reason})
	return rec
}

// Pending returns deferred reductions in deterministic insertion order.
func (u *UnreducedTracker) Pending() []DeferredReduction {
	if u == nil {
		return nil
	}
	out := make([]DeferredReduction, 0, len(u.order))
	for _, key := range u.order {
		out = append(out, u.deferred[key])
	}
	return out
}

// DeferredForTensor returns deferred reductions attached to tensor.
func (u *UnreducedTracker) DeferredForTensor(tensor string) []DeferredReduction {
	var out []DeferredReduction
	for _, rec := range u.Pending() {
		if rec.Tensor == tensor {
			out = append(out, rec)
		}
	}
	return out
}

// Events returns a copy of all tracker events since creation.
func (u *UnreducedTracker) Events() []UnreducedEvent {
	if u == nil {
		return nil
	}
	out := make([]UnreducedEvent, len(u.events))
	copy(out, u.events)
	return out
}

// DrainEvents returns and clears pending events.
func (u *UnreducedTracker) DrainEvents() []UnreducedEvent {
	ev := u.Events()
	u.events = nil
	return ev
}

// carriesUnreduced reports whether an op transports a partial sum without
// finalizing it. Elementwise, layout, gather/scatter, and attention outputs can
// remain partial; contractions and reductions require a complete operand.
func carriesUnreduced(kind ir.OpKind) bool {
	switch kind {
	case ir.OpElementwise, ir.OpTranspose, ir.OpReshape, ir.OpBroadcastInDim,
		ir.OpGather, ir.OpScatter, ir.OpFlashAttention:
		return true
	default:
		return false
	}
}

// requiresReducedOperands reports whether an op consumes mathematically
// complete operands and therefore defers a reduction across its boundary.
func requiresReducedOperands(kind ir.OpKind) bool {
	switch kind {
	case ir.OpDotGeneral, ir.OpConvolution, ir.OpMoERouter, ir.OpReduce, ir.OpSoftmax, ir.OpLayerNorm:
		return true
	default:
		return false
	}
}

// Propagate carries unreduced axes through ops whose semantics preserve
// partial sums and emits deferred reductions when a consumer needs a complete
// tensor. It mutates shardings and the tracker, returning mutation events.
func (u *UnreducedTracker) Propagate(op *ir.GraphOp, shardings map[string]ir.TensorSharding) []UnreducedEvent {
	if u == nil || op == nil {
		return nil
	}
	var out []UnreducedEvent
	// Pick up any unreduced axes added to shardings since the last pass.
	for _, in := range op.Inputs {
		if ts, ok := shardings[in]; ok {
			for _, axis := range ts.UnreducedNames() {
				if u.Mark(in, axis, "sharding") {
					out = append(out, UnreducedEvent{Tensor: in, Axis: axis, Source: "sharding", Action: "mark"})
				}
			}
		}
	}
	carry := carriesUnreduced(op.Kind)
	needsReduced := requiresReducedOperands(op.Kind)
	for _, in := range op.Inputs {
		axes := u.Axes(in)
		if len(axes) == 0 {
			continue
		}
		for _, axis := range axes {
			switch {
			case carry:
				for _, dst := range op.Outputs {
					if u.Mark(dst, axis, op.IDOrName()) {
						out = append(out, UnreducedEvent{Tensor: in, Axis: axis, Source: op.IDOrName(), Target: dst, Action: "carry", Detail: "partial sum transported through " + string(op.Kind)})
					}
					if ts, ok := shardings[dst]; ok {
						if ts.AddUnreduced(axis) {
							shardings[dst] = ts
						}
					}
				}
			case needsReduced:
				key := in + "|" + axis + "|" + op.IDOrName()
				_, alreadyDeferred := u.deferred[key]
				rec := u.Defer(in, axis, op.IDOrName(), "consumer "+string(op.Kind)+" requires complete "+in, op.Outputs)
				if !alreadyDeferred {
					out = append(out, UnreducedEvent{Tensor: in, Axis: axis, Source: op.IDOrName(), Action: "deferred", Detail: rec.Reason})
				}
			}
		}
	}
	u.events = append(u.events, out...)
	return out
}

func sanitizeKey(s string) string {
	if s == "" {
		return "x"
	}
	var b strings.Builder
	for _, r := range s {
		switch {
		case r >= 'a' && r <= 'z', r >= 'A' && r <= 'Z', r >= '0' && r <= '9', r == '_', r == '-':
			b.WriteRune(r)
		default:
			b.WriteByte('_')
		}
	}
	return b.String()
}

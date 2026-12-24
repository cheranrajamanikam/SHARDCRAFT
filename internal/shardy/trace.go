package shardy

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"sort"
	"strings"
)

// TraceAction identifies the mutation or decision recorded in a trace step.
type TraceAction string

const (
	TraceSeed         TraceAction = "seed"
	TraceConstraint   TraceAction = "constraint"
	TraceForward      TraceAction = "forward"
	TraceBackward     TraceAction = "backward"
	TraceBlocked      TraceAction = "barrier_block"
	TraceGroupSync    TraceAction = "group_sync"
	TraceUnreduced    TraceAction = "unreduced_mark"
	TraceDeferred     TraceAction = "deferred_reduction"
	TraceRoundStart   TraceAction = "round_start"
	TraceRoundEnd     TraceAction = "round_end"
	TraceIteration    TraceAction = "iteration"
	TraceConverged    TraceAction = "converged"
	TraceUnreducedRSC TraceAction = "unreduced_reduce_scatter"
)

// TraceStep is one immutable, deterministic origin event in the sharding
// propagation history. Steps are designed for the studio's step-by-step debug
// timeline and for stable snapshot testing.
type TraceStep struct {
	Seq       int         `json:"seq"`
	Iteration int         `json:"iteration"`
	Round     string      `json:"round,omitempty"`
	Action    TraceAction `json:"action"`
	Tensor    string      `json:"tensor,omitempty"`
	Op        string      `json:"op,omitempty"`
	Source    string      `json:"source,omitempty"`
	Dim       int         `json:"dim,omitempty"`
	Axis      string      `json:"axis,omitempty"`
	Before    string      `json:"before,omitempty"`
	After     string      `json:"after,omitempty"`
	Detail    string      `json:"detail,omitempty"`
}

// String renders a compact single-line log entry.
func (s TraceStep) String() string {
	target := s.Tensor
	if target == "" {
		target = s.Op
	}
	axis := ""
	if s.Axis != "" {
		axis = " axis=" + s.Axis
	}
	dim := ""
	if s.Dim != 0 {
		dim = fmt.Sprintf(" dim=%d", s.Dim)
	}
	return fmt.Sprintf("#%03d [%s/%s] %s %s%s%s: %s -> %s (%s)", s.Seq, s.Round, s.Action, target, s.Op, dim, axis, s.Before, s.After, s.Detail)
}

// TraceRecorder accumulates propagation events in deterministic order.
type TraceRecorder struct {
	enabled bool
	steps   []TraceStep
	nextSeq int
}

// NewTraceRecorder creates a recorder. A disabled recorder ignores writes.
func NewTraceRecorder(enabled bool) *TraceRecorder {
	return &TraceRecorder{enabled: enabled, nextSeq: 1}
}

// Record appends a copy of step, assigning sequence and iteration metadata.
func (r *TraceRecorder) Record(step TraceStep) {
	if r == nil || !r.enabled {
		return
	}
	if step.Seq == 0 {
		step.Seq = r.nextSeq
		r.nextSeq++
	} else if step.Seq >= r.nextSeq {
		r.nextSeq = step.Seq + 1
	}
	r.steps = append(r.steps, step)
}

// Enabled reports whether steps are being captured.
func (r *TraceRecorder) Enabled() bool { return r != nil && r.enabled }

// Len returns the number of captured steps.
func (r *TraceRecorder) Len() int {
	if r == nil {
		return 0
	}
	return len(r.steps)
}

// Steps returns a defensive copy of all captured steps.
func (r *TraceRecorder) Steps() []TraceStep {
	if r == nil {
		return nil
	}
	out := make([]TraceStep, len(r.steps))
	copy(out, r.steps)
	return out
}

// ForTensor returns all steps touching tensor, preserving order.
func (r *TraceRecorder) ForTensor(tensor string) []TraceStep {
	if r == nil {
		return nil
	}
	var out []TraceStep
	for _, s := range r.steps {
		if s.Tensor == tensor {
			out = append(out, s)
		}
	}
	return out
}

// ForAxis returns all steps that touched axis.
func (r *TraceRecorder) ForAxis(axis string) []TraceStep {
	if r == nil {
		return nil
	}
	var out []TraceStep
	for _, s := range r.steps {
		if s.Axis == axis {
			out = append(out, s)
		}
	}
	return out
}

// RootOrigin follows source links backwards to find the first step that
// introduced a tensor's axis. It returns false when no origin is recorded.
func (r *TraceRecorder) RootOrigin(tensor, axis string) (TraceStep, bool) {
	if r == nil {
		return TraceStep{}, false
	}
	for i := len(r.steps) - 1; i >= 0; i-- {
		s := r.steps[i]
		if s.Tensor == tensor && (axis == "" || s.Axis == axis) && s.Action != TraceBlocked && s.After != "" {
			return s, true
		}
	}
	return TraceStep{}, false
}

// TraceSnapshot is a serializable point-in-time view of a trace.
type TraceSnapshot struct {
	Steps    []TraceStep            `json:"steps"`
	ByTensor map[string][]TraceStep `json:"by_tensor"`
	ByAction map[string]int         `json:"by_action"`
	Digest   string                 `json:"digest"`
	Count    int                    `json:"count"`
}

// Snapshot builds a canonical snapshot with a stable SHA-256 digest. Timestamps
// are intentionally absent so repeated runs produce identical snapshots.
func (r *TraceRecorder) Snapshot() TraceSnapshot {
	snap := TraceSnapshot{
		Steps:    r.Steps(),
		ByTensor: map[string][]TraceStep{},
		ByAction: map[string]int{},
	}
	lines := make([]string, 0, len(snap.Steps))
	for _, s := range snap.Steps {
		if s.Tensor != "" {
			snap.ByTensor[s.Tensor] = append(snap.ByTensor[s.Tensor], s)
		}
		snap.ByAction[string(s.Action)]++
		lines = append(lines, strings.Join([]string{
			fmt.Sprint(s.Seq), fmt.Sprint(s.Iteration), s.Round, string(s.Action),
			s.Tensor, s.Op, s.Source, fmt.Sprint(s.Dim), s.Axis, s.Before, s.After, s.Detail,
		}, "|"))
	}
	for k := range snap.ByTensor {
		steps := snap.ByTensor[k]
		sort.SliceStable(steps, func(i, j int) bool { return steps[i].Seq < steps[j].Seq })
		snap.ByTensor[k] = steps
	}
	sum := sha256.Sum256([]byte(strings.Join(lines, "\n")))
	snap.Digest = hex.EncodeToString(sum[:])
	snap.Count = len(snap.Steps)
	return snap
}

// JSON serializes a snapshot deterministically (maps are encoded sorted by
// encoding/json).
func (s TraceSnapshot) JSON() string {
	data, err := json.MarshalIndent(s, "", "  ")
	if err != nil {
		return "{}"
	}
	return string(data)
}

// Render renders the full trace as compact, human-readable lines.
func (r *TraceRecorder) Render() string {
	var b strings.Builder
	for _, s := range r.Steps() {
		b.WriteString(s.String())
		b.WriteByte('\n')
	}
	return b.String()
}

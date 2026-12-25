package scheduler

import (
	"encoding/json"
	"fmt"

	"github.com/cheranrajamanikam/shardcraft/pkg/ir"
)

// TraceEvent is one Chrome-Trace / Perfetto JSON event.
type TraceEvent struct {
	Name string         `json:"name"`
	Cat  string         `json:"cat,omitempty"`
	Ph   string         `json:"ph"`
	Ts   float64        `json:"ts"`
	Dur  float64        `json:"dur,omitempty"`
	Pid  int            `json:"pid"`
	Tid  int            `json:"tid"`
	Args map[string]any `json:"args,omitempty"`
}

// PerfettoTrace is a Chrome-Trace-compatible document.
type PerfettoTrace struct {
	TraceEvents     []TraceEvent   `json:"traceEvents"`
	DisplayTimeUnit string         `json:"displayTimeUnit"`
	Metadata        map[string]any `json:"metadata,omitempty"`
}

// NewPerfettoTrace creates a trace with microsecond display units.
func NewPerfettoTrace() *PerfettoTrace {
	return &PerfettoTrace{TraceEvents: []TraceEvent{}, DisplayTimeUnit: "us", Metadata: map[string]any{}}
}

// AddComplete appends a duration ("X") event.
func (t *PerfettoTrace) AddComplete(name, cat string, startUs, durUs float64, pid, tid int, args map[string]any) {
	t.TraceEvents = append(t.TraceEvents, TraceEvent{
		Name: name, Cat: cat, Ph: "X", Ts: startUs, Dur: durUs, Pid: pid, Tid: tid, Args: args,
	})
}

// AddInstant appends an instant ("i") event.
func (t *PerfettoTrace) AddInstant(name, cat string, tsUs float64, pid, tid int, args map[string]any) {
	t.TraceEvents = append(t.TraceEvents, TraceEvent{
		Name: name, Cat: cat, Ph: "i", Ts: tsUs, Pid: pid, Tid: tid, Args: args,
	})
}

// AddCounter appends a counter ("C") sample.
func (t *PerfettoTrace) AddCounter(name, cat string, tsUs float64, pid, tid int, value float64, args map[string]any) {
	if args == nil {
		args = map[string]any{}
	}
	args["value"] = value
	t.TraceEvents = append(t.TraceEvents, TraceEvent{
		Name: name, Cat: cat, Ph: "C", Ts: tsUs, Pid: pid, Tid: tid, Args: args,
	})
}

// Marshal serializes the trace as indented Chrome-Trace JSON.
func (t *PerfettoTrace) Marshal() ([]byte, error) {
	if t == nil {
		return nil, fmt.Errorf("nil Perfetto trace")
	}
	if t.DisplayTimeUnit == "" {
		t.DisplayTimeUnit = "us"
	}
	return json.MarshalIndent(t, "", "  ")
}

// ParsePerfettoTrace decodes a Chrome-Trace JSON document.
func ParsePerfettoTrace(data []byte) (*PerfettoTrace, error) {
	var trace PerfettoTrace
	if err := json.Unmarshal(data, &trace); err != nil {
		return nil, fmt.Errorf("decode Perfetto trace: %w", err)
	}
	if len(trace.TraceEvents) == 0 && trace.DisplayTimeUnit == "" {
		return nil, fmt.Errorf("empty or invalid Perfetto trace")
	}
	return &trace, nil
}

// ExportDAGPerfetto emits compute and collective lanes for every rank.
func ExportDAGPerfetto(sched *DAGSchedule, ranks []int, meta map[string]any) *PerfettoTrace {
	trace := NewPerfettoTrace()
	if trace.Metadata == nil {
		trace.Metadata = map[string]any{}
	}
	for k, v := range meta {
		trace.Metadata[k] = v
	}
	if sched == nil {
		return trace
	}
	trace.Metadata["makespan_ms"] = sched.MakespanMs
	trace.Metadata["exposed_comm_ms"] = sched.ExposedCommMs
	if len(ranks) == 0 {
		ranks = []int{0}
	}
	for _, ev := range sched.Events {
		for _, rank := range ranks {
			tid := 0
			cat := "compute"
			if ev.Stream == StreamCollective {
				tid = 1
				cat = "collective"
			}
			args := map[string]any{"rank": rank, "stream": string(ev.Stream)}
			if ev.Algorithm != "" {
				args["algorithm"] = ev.Algorithm
			}
			if ev.Bytes > 0 {
				args["bytes"] = ev.Bytes
			}
			if ev.OverlapMode != "" {
				args["overlap_mode"] = string(ev.OverlapMode)
			}
			trace.AddComplete(ev.Name, cat, ev.StartMs*1000, ev.DurationMs*1000, rank+1, tid, args)
		}
	}
	return trace
}

// ExportPipelinePerfetto emits per-stage compute/comm lanes for every rank.
func ExportPipelinePerfetto(pipe *PipelineSchedule, ranks []int, trace *PerfettoTrace) *PerfettoTrace {
	if trace == nil {
		trace = NewPerfettoTrace()
	}
	if pipe == nil {
		return trace
	}
	if len(ranks) == 0 {
		ranks = []int{0}
	}
	for _, rank := range ranks {
		for _, op := range pipe.Ops {
			tid := 10 + op.Stage
			cat := "pipeline"
			if op.Bubble {
				cat = "bubble"
			}
			args := map[string]any{
				"rank": rank, "stage": op.Stage, "microbatch": op.Microbatch,
			}
			trace.AddComplete(op.Phase, cat, op.StartMs*1000, op.DurationMs*1000, rank+1, tid, args)
		}
	}
	return trace
}

// TraceFromGraphAndSchedule is a convenience wrapper combining graph metadata.
func TraceFromGraphAndSchedule(g *ir.ComputationGraph, sched *DAGSchedule, ranks []int) *PerfettoTrace {
	meta := map[string]any{}
	if g != nil {
		meta["graph"] = g.Name
		meta["mesh"] = meshString(g.Mesh)
	}
	return ExportDAGPerfetto(sched, ranks, meta)
}

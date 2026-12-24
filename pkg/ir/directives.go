package ir

import "fmt"

// DirectiveKind identifies a Shardy compiler directive.
type DirectiveKind string

const (
	DirectiveShardingConstraint DirectiveKind = "sharding_constraint"
	DirectiveShardingGroup      DirectiveKind = "sharding_group"
	DirectivePropagationBarrier DirectiveKind = "propagation_barrier"
	DirectiveManualComputation  DirectiveKind = "manual_computation"
	DirectiveReshard            DirectiveKind = "reshard"
)

// BarrierDirection controls which propagation direction is blocked.
type BarrierDirection string

const (
	BarrierForward  BarrierDirection = "forward"
	BarrierBackward BarrierDirection = "backward"
	BarrierNone     BarrierDirection = "none"
)

// ParseBarrierDirection normalizes barrier direction spellings.
func ParseBarrierDirection(s string) (BarrierDirection, error) {
	switch BarrierDirection(s) {
	case BarrierForward, BarrierBackward, BarrierNone, "":
		if s == "" {
			return BarrierNone, nil
		}
		return BarrierDirection(s), nil
	default:
		return "", fmt.Errorf("invalid propagation_barrier direction %q (want forward, backward, or none)", s)
	}
}

// BlocksForward reports whether propagation from operands to results is blocked.
func (d BarrierDirection) BlocksForward() bool {
	return d == BarrierForward || d == BarrierNone
}

// BlocksBackward reports whether propagation from results to operands is blocked.
func (d BarrierDirection) BlocksBackward() bool {
	return d == BarrierBackward || d == BarrierNone
}

// Directive is one compiler directive attached to the graph.
type Directive struct {
	ID        string           `json:"id" yaml:"id"`
	Kind      DirectiveKind    `json:"kind" yaml:"kind"`
	Target    string           `json:"target,omitempty" yaml:"target,omitempty"`
	Targets   []string         `json:"targets,omitempty" yaml:"targets,omitempty"`
	Group     string           `json:"group,omitempty" yaml:"group,omitempty"`
	Sharding  *TensorSharding  `json:"sharding,omitempty" yaml:"sharding,omitempty"`
	Shardings []TensorSharding `json:"shardings,omitempty" yaml:"shardings,omitempty"`
	Direction BarrierDirection `json:"direction,omitempty" yaml:"direction,omitempty"`
	Inputs    []string         `json:"inputs,omitempty" yaml:"inputs,omitempty"`
	Outputs   []string         `json:"outputs,omitempty" yaml:"outputs,omitempty"`
	Attrs     map[string]any   `json:"attrs,omitempty" yaml:"attrs,omitempty"`
}

// ShardingGroups returns grouped targets for sharding_group directives.
func (g *ComputationGraph) ShardingGroups() map[string][]string {
	out := map[string][]string{}
	for _, d := range g.Directives {
		if d.Kind == DirectiveShardingGroup {
			key := d.Group
			if key == "" {
				key = d.ID
			}
			out[key] = append(append([]string(nil), out[key]...), d.Targets...)
		}
	}
	return out
}

// Constraints returns explicit sharding constraint directives in order.
func (g *ComputationGraph) Constraints() []Directive {
	var out []Directive
	for _, d := range g.Directives {
		if d.Kind == DirectiveShardingConstraint && d.Sharding != nil {
			out = append(out, d)
		}
	}
	return out
}

// Barriers returns the barrier direction applying to the named tensor, or
// (BarrierNone, false) when no barrier exists. Barrier directives may target an
// op name, tensor name, or use an empty target to block the whole graph.
func (g *ComputationGraph) BarrierFor(tensor string) (BarrierDirection, bool) {
	opID := ""
	if t, ok := g.Tensors[tensor]; ok {
		opID = t.Producer
	}
	for _, d := range g.Directives {
		if d.Kind != DirectivePropagationBarrier {
			continue
		}
		if d.Target == "" || d.Target == tensor || (opID != "" && d.Target == opID) {
			dir := d.Direction
			if dir == "" {
				dir = BarrierNone
			}
			return dir, true
		}
	}
	return BarrierNone, false
}

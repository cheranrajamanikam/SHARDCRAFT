package ir

import "fmt"

// ExplicitCollectiveKind enumerates the sdy collective dialect ops.
type ExplicitCollectiveKind string

const (
	CollectiveAllReduce         ExplicitCollectiveKind = "all_reduce"
	CollectiveAllGather         ExplicitCollectiveKind = "all_gather"
	CollectiveReduceScatter     ExplicitCollectiveKind = "reduce_scatter"
	CollectiveAllSlice          ExplicitCollectiveKind = "all_slice"
	CollectiveAllToAll          ExplicitCollectiveKind = "all_to_all"
	CollectiveCollectivePermute ExplicitCollectiveKind = "collective_permute"
)

// ExplicitCollective is an explicit collective op written in the input module.
type ExplicitCollective struct {
	Name          string                 `json:"name" yaml:"name"`
	Kind          ExplicitCollectiveKind `json:"kind" yaml:"kind"`
	Inputs        []string               `json:"inputs" yaml:"inputs"`
	Outputs       []string               `json:"outputs" yaml:"outputs"`
	Axis          string                 `json:"axis,omitempty" yaml:"axis,omitempty"`
	Axes          []string               `json:"axes,omitempty" yaml:"axes,omitempty"`
	Group         []string               `json:"group,omitempty" yaml:"group,omitempty"`
	Reduction     string                 `json:"reduction,omitempty" yaml:"reduction,omitempty"`
	InSharding    *TensorSharding        `json:"in_sharding,omitempty" yaml:"in_sharding,omitempty"`
	OutSharding   *TensorSharding        `json:"out_sharding,omitempty" yaml:"out_sharding,omitempty"`
	SourceTargets [][2]int               `json:"source_targets,omitempty" yaml:"source_targets,omitempty"`
	Attrs         map[string]any         `json:"attrs,omitempty" yaml:"attrs,omitempty"`
}

// ParseExplicitCollectiveKind resolves a collective name.
func ParseExplicitCollectiveKind(s string) (ExplicitCollectiveKind, error) {
	switch ExplicitCollectiveKind(s) {
	case CollectiveAllReduce, CollectiveAllGather, CollectiveReduceScatter, CollectiveAllSlice, CollectiveAllToAll, CollectiveCollectivePermute:
		return ExplicitCollectiveKind(s), nil
	default:
		return "", fmt.Errorf("unknown explicit collective %q", s)
	}
}

// IsCollectiveKind reports whether a plain string names a supported collective.
func IsCollectiveKind(s string) bool {
	_, err := ParseExplicitCollectiveKind(s)
	return err == nil
}

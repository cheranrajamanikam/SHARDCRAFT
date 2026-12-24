package shardy

import (
	"fmt"
	"sort"
	"strings"

	"github.com/cheranrajamanikam/shardcraft/pkg/ir"
)

// PriorityRound names a user-visible propagation priority round. Rounds run in
// ascending Priority order: DP -> TP -> ZeRO -> EP -> PP.
type PriorityRound string

const (
	RoundDP   PriorityRound = "DP"
	RoundTP   PriorityRound = "TP"
	RoundZeRO PriorityRound = "ZeRO"
	RoundEP   PriorityRound = "EP"
	RoundPP   PriorityRound = "PP"
)

// CanonicalRoundOrder is the default round order. PP is only inserted when the
// mesh has a pipeline axis, but is always accepted in user-defined schedules.
var CanonicalRoundOrder = []PriorityRound{RoundDP, RoundTP, RoundZeRO, RoundEP, RoundPP}

// RoundSpec pins a set of mesh axes to a priority round.
type RoundSpec struct {
	Round    PriorityRound `json:"round"`
	Priority int           `json:"priority"`
	Axes     []string      `json:"axes"`
}

// DefaultRoundSpecs maps canonical mesh axis families onto the four core
// rounds (DP -> TP -> ZeRO -> EP) and appends PP when a pipeline axis exists.
func DefaultRoundSpecs(mesh ir.DeviceMesh) []RoundSpec {
	order := []PriorityRound{RoundDP, RoundTP, RoundZeRO, RoundEP}
	hasPP := false
	for _, ax := range mesh.Axes {
		if roundForAxisName(ax.Name) == RoundPP {
			hasPP = true
			break
		}
	}
	if hasPP {
		order = append(order, RoundPP)
	}
	specs := make([]RoundSpec, 0, len(order))
	for _, round := range order {
		spec := RoundSpec{Round: round, Priority: len(specs)}
		for _, ax := range mesh.Axes {
			if roundForAxisName(ax.Name) == round {
				spec.Axes = append(spec.Axes, ax.Name)
			}
		}
		if spec.Axes == nil {
			spec.Axes = []string{}
		}
		specs = append(specs, spec)
	}
	return specs
}

// RoundForAxis classifies a mesh axis name into its canonical priority round.
func RoundForAxis(axis string) PriorityRound { return roundForAxisName(axis) }

func roundForAxisName(axis string) PriorityRound {
	n := strings.ToLower(strings.TrimSpace(axis))
	switch n {
	case "data", "dp", "batch", "replica", "replicas":
		return RoundDP
	case "tensor", "tp", "model", "hidden", "head":
		return RoundTP
	case "zero", "fsdp", "shard", "shards":
		return RoundZeRO
	case "expert", "ep", "moe", "experts":
		return RoundEP
	case "pipeline", "pp", "stage", "stages":
		return RoundPP
	default:
		return RoundDP
	}
}

// ParsePriorityRound accepts canonical names and common aliases.
func ParsePriorityRound(s string) (PriorityRound, error) {
	switch strings.ToLower(strings.TrimSpace(s)) {
	case "dp", "data":
		return RoundDP, nil
	case "tp", "tensor":
		return RoundTP, nil
	case "zero", "fsdp", "zero3":
		return RoundZeRO, nil
	case "ep", "expert":
		return RoundEP, nil
	case "pp", "pipeline":
		return RoundPP, nil
	default:
		return "", fmt.Errorf("unknown priority round %q (want DP, TP, ZeRO, EP, or PP)", s)
	}
}

// NormalizeRoundSpecs sorts specs by Priority, merges duplicate rounds, fills
// missing priorities, and deduplicates axes while preserving order.
func NormalizeRoundSpecs(specs []RoundSpec) []RoundSpec {
	type merged struct {
		round    PriorityRound
		priority int
		axes     []string
		index    int
	}
	byRound := map[PriorityRound]*merged{}
	var order []*merged
	for i, s := range specs {
		r := PriorityRound(strings.TrimSpace(string(s.Round)))
		if r == "" {
			continue
		}
		m, ok := byRound[r]
		if !ok {
			m = &merged{round: r, priority: s.Priority, index: i}
			byRound[r] = m
			order = append(order, m)
		}
		if s.Priority != 0 && (m.priority == 0 || s.Priority < m.priority) {
			m.priority = s.Priority
		}
		for _, ax := range s.Axes {
			if ax != "" && !containsString(m.axes, ax) {
				m.axes = append(m.axes, ax)
			}
		}
	}
	if len(order) == 0 {
		return nil
	}
	// Priorities: honor explicit distinct priorities, otherwise canonical order.
	canonical := map[PriorityRound]int{RoundDP: 0, RoundTP: 1, RoundZeRO: 2, RoundEP: 3, RoundPP: 4}
	sort.SliceStable(order, func(i, j int) bool {
		pi, pj := order[i].priority, order[j].priority
		if pi != pj {
			return pi < pj
		}
		ci, cj := canonical[order[i].round], canonical[order[j].round]
		if ci != cj {
			return ci < cj
		}
		return order[i].index < order[j].index
	})
	out := make([]RoundSpec, 0, len(order))
	for i, m := range order {
		axes := append([]string(nil), m.axes...)
		if axes == nil {
			axes = []string{}
		}
		out = append(out, RoundSpec{Round: m.round, Priority: i, Axes: axes})
	}
	return out
}

// ResolveRoundSpecs normalizes user-defined specs, fills empty axis lists from
// the canonical family mapping for the mesh, and adds uncovered mesh axes only
// to rounds already present in the schedule. A schedule containing only DP
// therefore remains a DP-only schedule.
func ResolveRoundSpecs(mesh ir.DeviceMesh, specs []RoundSpec) []RoundSpec {
	out := NormalizeRoundSpecs(specs)
	if len(out) == 0 {
		out = DefaultRoundSpecs(mesh)
	}
	defaults := DefaultRoundSpecs(mesh)
	// Fill empty rounds from canonical defaults.
	for i := range out {
		if len(out[i].Axes) != 0 {
			continue
		}
		for _, d := range defaults {
			if d.Round == out[i].Round {
				out[i].Axes = append([]string(nil), d.Axes...)
				break
			}
		}
	}
	// Assign mesh axes not covered by any spec to an existing matching round.
	named := map[string]bool{}
	for _, s := range out {
		for _, ax := range s.Axes {
			named[ax] = true
		}
	}
	for _, ax := range mesh.Axes {
		if named[ax.Name] {
			continue
		}
		round := roundForAxisName(ax.Name)
		for i := range out {
			if out[i].Round == round {
				out[i].Axes = append(out[i].Axes, ax.Name)
				named[ax.Name] = true
				break
			}
		}
	}
	return out
}

// EnsureAllAxesCovered resolves specs (see ResolveRoundSpecs).
func EnsureAllAxesCovered(mesh ir.DeviceMesh, specs []RoundSpec) []RoundSpec {
	return ResolveRoundSpecs(mesh, specs)
}

// AllowedAxesForRound returns the axis allow-list for one round. A nil map
// means every axis is permitted (used when priority rounds are disabled).
func AllowedAxesForRound(specs []RoundSpec, round PriorityRound) map[string]bool {
	out := map[string]bool{}
	found := false
	for _, s := range specs {
		if s.Round != round {
			continue
		}
		found = true
		for _, ax := range s.Axes {
			out[ax] = true
		}
	}
	if !found {
		return map[string]bool{}
	}
	return out
}

// AxisRoundRank returns the round priority rank containing axis.
func AxisRoundRank(axis string, specs []RoundSpec) (int, PriorityRound, bool) {
	for i, s := range specs {
		for _, ax := range s.Axes {
			if ax == axis {
				return i, s.Round, true
			}
		}
	}
	return -1, "", false
}

// RoundScheduleString renders a compact human-readable schedule.
func RoundScheduleString(specs []RoundSpec) string {
	parts := make([]string, 0, len(specs))
	for _, s := range specs {
		parts = append(parts, string(s.Round)+"["+strings.Join(s.Axes, ",")+"]")
	}
	return strings.Join(parts, " -> ")
}

package shardy

import (
	"fmt"
	"sort"

	"github.com/cheranrajamanikam/shardcraft/pkg/ir"
)

// OOMGuardOptions configures automatic FSDP/ZeRO-style weight promotion when
// the HBM footprint exceeds device capacity.
type OOMGuardOptions struct {
	CapacityGB    float64  `json:"capacity_gb"`
	PreferredAxes []string `json:"preferred_axes,omitempty"`
	MaxSteps      int      `json:"max_steps"`
	IncludeParams bool     `json:"include_params"`
}

// DefaultOOMGuardOptions returns guard settings using the supplied capacity.
func DefaultOOMGuardOptions(capacityGB float64) OOMGuardOptions {
	return OOMGuardOptions{CapacityGB: capacityGB, MaxSteps: 64, IncludeParams: true}
}

// OOMGuardStep records one weight-sharding promotion.
type OOMGuardStep struct {
	Tensor      string  `json:"tensor"`
	Axis        string  `json:"axis"`
	Dim         int     `json:"dim"`
	BeforeGB    float64 `json:"before_gb"`
	AfterGB     float64 `json:"after_gb"`
	SavedBytes  float64 `json:"saved_bytes"`
	SavedGB     float64 `json:"saved_gb"`
	ShardingKey string  `json:"sharding_key"`
	Reason      string  `json:"reason"`
}

// OOMGuardReport explains every promotion the guard applied.
type OOMGuardReport struct {
	CapacityGB   float64        `json:"capacity_gb"`
	Applied      bool           `json:"applied"`
	Steps        []OOMGuardStep `json:"steps,omitempty"`
	StepsApplied int            `json:"steps_applied"`
	BeforeGB     float64        `json:"before_gb"`
	AfterGB      float64        `json:"after_gb"`
	SavedGB      float64        `json:"saved_gb"`
	OOMBefore    bool           `json:"oom_before"`
	OOMAfter     bool           `json:"oom_after"`
	StopReason   string         `json:"stop_reason"`
}

func cloneShardingMap(in map[string]ir.TensorSharding) map[string]ir.TensorSharding {
	out := make(map[string]ir.TensorSharding, len(in))
	for k, v := range in {
		out[k] = v.Clone()
	}
	return out
}

func (o OOMGuardOptions) preferredAxes(mesh ir.DeviceMesh) []string {
	seen := map[string]bool{}
	var out []string
	add := func(a string) {
		if a == "" || seen[a] {
			return
		}
		if _, ok := mesh.Axis(a); ok {
			seen[a] = true
			out = append(out, a)
		}
	}
	for _, a := range o.PreferredAxes {
		add(a)
	}
	for _, a := range []string{"data", "zero", "fsdp", "dp", "replica", "batch", "tensor", "tp", "expert", "ep", "pipeline", "pp"} {
		add(a)
	}
	for _, ax := range mesh.Axes {
		add(ax.Name)
	}
	return out
}

// ApplyOOMGuard checks whether shardings exceed opts.CapacityGB and, if so,
// greedily promotes weight sharding on the preferred FSDP/ZeRO axis. It never
// mutates the input map; the updated copy is returned with a detailed report.
func ApplyOOMGuard(g *ir.ComputationGraph, shardings map[string]ir.TensorSharding, opts OOMGuardOptions) (*OOMGuardReport, map[string]ir.TensorSharding) {
	if g == nil {
		return &OOMGuardReport{Applied: false, StopReason: "nil graph"}, cloneShardingMap(shardings)
	}
	if opts.MaxSteps <= 0 {
		opts.MaxSteps = 64
	}
	if opts.CapacityGB <= 0 {
		opts.CapacityGB = 288
	}
	current := cloneShardingMap(shardings)
	// Normalize missing tensor shardings to replicated.
	for name, t := range g.Tensors {
		ts, ok := current[name]
		if !ok {
			ts = ir.TensorSharding{Mesh: g.Mesh.Name}
		}
		if ts.Mesh == "" {
			ts.Mesh = g.Mesh.Name
		}
		ts.EnsureDims(t.Shape.Rank())
		current[name] = ts
	}
	before := ir.AnalyzeHBM(g, current, opts.CapacityGB)
	report := &OOMGuardReport{CapacityGB: opts.CapacityGB, BeforeGB: before.PerChip.GB(), OOMBefore: before.OOM, AfterGB: before.PerChip.GB(), OOMAfter: before.OOM, StopReason: "no OOM"}
	if !before.OOM {
		return report, current
	}
	axisOrder := opts.preferredAxes(g.Mesh)
	names := make([]string, 0, len(g.Tensors))
	for name := range g.Tensors {
		names = append(names, name)
	}
	sort.Strings(names)
	curAnalysis := before
	for step := 0; step < opts.MaxSteps && curAnalysis.OOM; step++ {
		bestName, bestDim, bestAxis := "", -1, ""
		bestSaving := 0.0
		var bestSharding ir.TensorSharding
		for _, name := range names {
			t := g.Tensors[name]
			if t == nil {
				continue
			}
			role := t.Role
			if role == "" {
				role = ir.RoleActivation
			}
			if role != ir.RoleWeight && !(opts.IncludeParams && role == ir.RoleParameter) {
				continue
			}
			ts := current[name]
			beforeLocal := ts.LocalBytes(g.Mesh, t.Shape, t.DType)
			for d := 0; d < t.Shape.Rank(); d++ {
				if d >= len(ts.Dims) || ts.Dims[d].Closed {
					continue
				}
				prod, err := ts.AxisProduct(g.Mesh, d)
				if err != nil {
					prod = 1
				}
				for _, axis := range axisOrder {
					if _, used := AxisAlreadyUsed(ts, axis); used {
						continue
					}
					ax, ok := g.Mesh.Axis(axis)
					if !ok || t.Shape[d]%int64(prod*ax.Size) != 0 {
						continue
					}
					// Respect closed constraints on any other dim already pinned.
					cand := ts.Clone()
					cand.EnsureDims(t.Shape.Rank())
					cand.Dims[d].Axes = append(cand.Dims[d].Axes, ir.AxisRef{Name: axis})
					if err := cand.ValidateShape(g.Mesh, t.Shape); err != nil {
						continue
					}
					afterLocal := cand.LocalBytes(g.Mesh, t.Shape, t.DType)
					saving := beforeLocal - afterLocal
					if saving <= bestSaving+1e-9 {
						continue
					}
					bestSaving = saving
					bestName, bestDim, bestAxis = name, d, axis
					bestSharding = cand
				}
			}
		}
		if bestName == "" {
			report.StopReason = "no promotable weight sharding remains"
			break
		}
		prev := curAnalysis
		current[bestName] = bestSharding
		curAnalysis = ir.AnalyzeHBM(g, current, opts.CapacityGB)
		report.Steps = append(report.Steps, OOMGuardStep{
			Tensor:      bestName,
			Axis:        bestAxis,
			Dim:         bestDim,
			BeforeGB:    prev.PerChip.GB(),
			AfterGB:     curAnalysis.PerChip.GB(),
			SavedBytes:  bestSaving,
			SavedGB:     bestSaving / 1e9,
			ShardingKey: bestSharding.Key(),
			Reason:      fmt.Sprintf("HBM %.3f GB exceeded %.3f GB capacity; promote weight on %s", prev.PerChip.GB(), opts.CapacityGB, bestAxis),
		})
	}
	report.StepsApplied = len(report.Steps)
	report.Applied = report.StepsApplied > 0
	report.AfterGB = curAnalysis.PerChip.GB()
	report.SavedGB = report.BeforeGB - report.AfterGB
	report.OOMAfter = curAnalysis.OOM
	if !report.OOMAfter {
		report.StopReason = "fits within capacity after weight promotions"
	}
	return report, current
}

// FitsHBM reports whether shardings fit within capacityGB.
func FitsHBM(g *ir.ComputationGraph, shardings map[string]ir.TensorSharding, capacityGB float64) bool {
	return !ir.AnalyzeHBM(g, shardings, capacityGB).OOM
}

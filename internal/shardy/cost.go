package shardy

import (
	"fmt"
	"sort"

	"github.com/cheranrajamanikam/shardcraft/pkg/ir"
)

// AxisLinkSpec describes modeled bandwidth and latency for one mesh axis.
type AxisLinkSpec struct {
	Axis         string  `json:"axis"`
	Size         int     `json:"size"`
	BandwidthGBs float64 `json:"bandwidth_gbs"`
	LatencyUs    float64 `json:"latency_us"`
}

// MeshCostModel combines byte volume with per-axis link bandwidth and latency.
type MeshCostModel struct {
	MeshName            string                  `json:"mesh_name"`
	Axes                map[string]AxisLinkSpec `json:"axes"`
	AlphaMs             float64                 `json:"alpha_ms"`
	DefaultBandwidthGBs float64                 `json:"default_bandwidth_gbs"`
	DefaultLatencyUs    float64                 `json:"default_latency_us"`
}

// Default bandwidths in GB/s used when a mesh is modeled without an explicit
// topology profile.
const (
	CostBWDataGBs     = 50.0
	CostBWTensorGBs   = 900.0
	CostBWExpertGBs   = 50.0
	CostBWPipelineGBs = 50.0
	CostBWDefaultGBs  = 100.0
)

// DefaultMeshCostModel builds a link model from mesh axis names. Intra-node
// tensor/model-parallel axes get NVLink-class bandwidth; data/expert/pipeline
// axes get scale-out InfiniBand-class bandwidth.
func DefaultMeshCostModel(mesh ir.DeviceMesh) MeshCostModel {
	m := MeshCostModel{
		MeshName:            mesh.Name,
		Axes:                map[string]AxisLinkSpec{},
		AlphaMs:             0.002,
		DefaultBandwidthGBs: CostBWDefaultGBs,
		DefaultLatencyUs:    5.0,
	}
	for _, ax := range mesh.Axes {
		bw := CostBWDefaultGBs
		lat := 5.0
		switch roundForAxisName(ax.Name) {
		case RoundTP:
			bw = CostBWTensorGBs
			lat = 1.5
		case RoundDP:
			bw = CostBWDataGBs
			lat = 5.0
		case RoundZeRO:
			bw = CostBWDataGBs
			lat = 5.0
		case RoundEP:
			bw = CostBWExpertGBs
			lat = 6.0
		case RoundPP:
			bw = CostBWPipelineGBs
			lat = 6.0
		}
		m.Axes[ax.Name] = AxisLinkSpec{Axis: ax.Name, Size: ax.Size, BandwidthGBs: bw, LatencyUs: lat}
	}
	return m
}

// WithAxis returns a copy of the model with a customized axis link profile.
func (m MeshCostModel) WithAxis(axis string, bandwidthGBs, latencyUs float64) MeshCostModel {
	out := m
	out.Axes = map[string]AxisLinkSpec{}
	for k, v := range m.Axes {
		out.Axes[k] = v
	}
	spec := out.Axes[axis]
	spec.Axis = axis
	if bandwidthGBs > 0 {
		spec.BandwidthGBs = bandwidthGBs
	}
	if latencyUs >= 0 {
		spec.LatencyUs = latencyUs
	}
	out.Axes[axis] = spec
	return out
}

// Link returns the modeled link properties for axis, falling back to defaults.
func (m MeshCostModel) Link(axis string) AxisLinkSpec {
	if spec, ok := m.Axes[axis]; ok {
		if spec.BandwidthGBs <= 0 {
			spec.BandwidthGBs = m.DefaultBandwidthGBs
		}
		if spec.BandwidthGBs <= 0 {
			spec.BandwidthGBs = CostBWDefaultGBs
		}
		return spec
	}
	bw := m.DefaultBandwidthGBs
	if bw <= 0 {
		bw = CostBWDefaultGBs
	}
	lat := m.DefaultLatencyUs
	if lat <= 0 {
		lat = 5.0
	}
	return AxisLinkSpec{Axis: axis, BandwidthGBs: bw, LatencyUs: lat}
}

// TransitBytes is the per-rank wire volume for a collective over groupSize
// ranks moving tensorBytes: bytes * (P-1)/P.
func TransitBytes(tensorBytes float64, groupSize int) float64 {
	if tensorBytes <= 0 || groupSize <= 1 {
		return 0
	}
	p := float64(groupSize)
	return tensorBytes * (p - 1.0) / p
}

// TransferMs converts wire bytes to milliseconds over a GB/s link.
func TransferMs(volumeBytes, bandwidthGBs float64) float64 {
	if volumeBytes <= 0 || bandwidthGBs <= 0 {
		return 0
	}
	return volumeBytes / (bandwidthGBs * 1e9) * 1000.0
}

// CostTerm explains one component of a reshard cost estimate.
type CostTerm struct {
	Kind         string  `json:"kind"`
	Action       string  `json:"action"`
	Axis         string  `json:"axis"`
	GroupSize    int     `json:"group_size"`
	TensorBytes  float64 `json:"tensor_bytes"`
	VolumeBytes  float64 `json:"volume_bytes"`
	BandwidthGBs float64 `json:"bandwidth_gbs"`
	LatencyUs    float64 `json:"latency_us"`
	TimeMs       float64 `json:"time_ms"`
	Formula      string  `json:"formula"`
}

// ReshardCost summarizes the minimum collective volume and time to transform
// one tensor from sharding From to sharding To.
type ReshardCost struct {
	From        ir.TensorSharding `json:"from"`
	To          ir.TensorSharding `json:"to"`
	TensorBytes float64           `json:"tensor_bytes"`
	VolumeBytes float64           `json:"volume_bytes"`
	LatencyMs   float64           `json:"latency_ms"`
	BandwidthMs float64           `json:"bandwidth_ms"`
	TimeMs      float64           `json:"time_ms"`
	Terms       []CostTerm        `json:"terms,omitempty"`
	Feasible    bool              `json:"feasible"`
	NoOp        bool              `json:"noop"`
	Description string            `json:"description"`
}

func (m MeshCostModel) makeTerm(kind, action, axis, formula string, groupSize int, tensorBytes, factor float64) CostTerm {
	link := m.Link(axis)
	vol := TransitBytes(tensorBytes, groupSize) * factor
	latMs := link.LatencyUs / 1000.0
	bwMs := TransferMs(vol, link.BandwidthGBs)
	return CostTerm{
		Kind:         kind,
		Action:       action,
		Axis:         axis,
		GroupSize:    groupSize,
		TensorBytes:  tensorBytes,
		VolumeBytes:  vol,
		BandwidthGBs: link.BandwidthGBs,
		LatencyUs:    link.LatencyUs,
		TimeMs:       m.AlphaMs + latMs + bwMs,
		Formula:      formula,
	}
}

func axisLocations(ts ir.TensorSharding) map[string]int {
	out := map[string]int{}
	for d, dim := range ts.Dims {
		for _, a := range dim.Axes {
			name := a.Name
			if name == "" && len(a.SubAxes) > 0 {
				name = a.SubAxes[0]
			}
			if name == "" {
				continue
			}
			if _, exists := out[name]; !exists {
				out[name] = d
			}
		}
	}
	return out
}

// EstimateReshard computes the cost of transforming a tensor from `from` to
// `to`. Dropping a sharding needs an all-gather (or all-reduce for unreduced
// partial sums), moving an axis between dimensions needs all-to-all, and
// resolving an unreduced partial sum without dropping sharding needs a
// reduce-scatter.
func (m MeshCostModel) EstimateReshard(shape ir.TensorShape, dtype ir.DType, from, to ir.TensorSharding) ReshardCost {
	elements := shape.NumElements()
	if elements < 0 {
		elements = 0
	}
	bytes := float64(elements) * dtype.Bytes()
	cost := ReshardCost{From: from, To: to, TensorBytes: bytes, Feasible: true}
	fromLoc := axisLocations(from)
	toLoc := axisLocations(to)
	fromUnred := map[string]bool{}
	for _, a := range from.Unreduced {
		fromUnred[a.Name] = true
	}
	toUnred := map[string]bool{}
	for _, a := range to.Unreduced {
		toUnred[a.Name] = true
	}
	axisSet := map[string]bool{}
	for a := range fromLoc {
		axisSet[a] = true
	}
	for a := range toLoc {
		axisSet[a] = true
	}
	for a := range fromUnred {
		axisSet[a] = true
	}
	for a := range toUnred {
		axisSet[a] = true
	}
	axes := make([]string, 0, len(axisSet))
	for a := range axisSet {
		axes = append(axes, a)
	}
	sort.Strings(axes)
	for _, axis := range axes {
		link := m.Link(axis)
		if link.Size <= 0 {
			// Axis may be missing from the model's mesh snapshot; look at the
			// shardings' declared mesh is outside this model, so treat as
			// unsupported only when no bandwidth fallback is usable.
			if _, ok := m.Axes[axis]; !ok {
				cost.Feasible = false
				cost.Terms = append(cost.Terms, CostTerm{Kind: "error", Action: "unknown_axis", Axis: axis, Formula: "axis not present in cost model"})
				continue
			}
		}
		group := link.Size
		if group <= 1 {
			continue
		}
		fd, fSharded := fromLoc[axis]
		td, tSharded := toLoc[axis]
		fU, tU := fromUnred[axis], toUnred[axis]
		switch {
		case fSharded && !tSharded:
			if fU {
				cost.Terms = append(cost.Terms, m.makeTerm("collective", "all_reduce", axis, "2*bytes*(P-1)/P", group, bytes, 2))
			} else {
				cost.Terms = append(cost.Terms, m.makeTerm("collective", "all_gather", axis, "bytes*(P-1)/P", group, bytes, 1))
			}
		case !fSharded && tSharded:
			// Replicated -> sharded is a local slice; no inter-device traffic.
			term := m.makeTerm("local", "slice", axis, "0", group, bytes, 0)
			term.TimeMs = 0
			cost.Terms = append(cost.Terms, term)
		case fSharded && tSharded:
			if fd != td {
				cost.Terms = append(cost.Terms, m.makeTerm("collective", "all_to_all", axis, "bytes*(P-1)/P", group, bytes, 1))
			} else if fU && !tU {
				cost.Terms = append(cost.Terms, m.makeTerm("collective", "reduce_scatter", axis, "bytes*(P-1)/P", group, bytes, 1))
			}
		default:
			if fU && !tU {
				// Partial sum replicated across axis must be fully reduced.
				cost.Terms = append(cost.Terms, m.makeTerm("collective", "all_reduce", axis, "2*bytes*(P-1)/P", group, bytes, 2))
			}
		}
	}
	for _, term := range cost.Terms {
		if term.Kind == "error" {
			continue
		}
		cost.VolumeBytes += term.VolumeBytes
		cost.TimeMs += term.TimeMs
		cost.BandwidthMs += TransferMs(term.VolumeBytes, term.BandwidthGBs)
		cost.LatencyMs += (m.AlphaMs + term.LatencyUs/1000.0)
	}
	cost.NoOp = len(cost.Terms) == 0 || cost.VolumeBytes == 0 && cost.TimeMs == 0
	if cost.NoOp {
		cost.Description = "no inter-device transition"
	} else {
		actions := make([]string, 0, len(cost.Terms))
		for _, term := range cost.Terms {
			if term.VolumeBytes > 0 {
				actions = append(actions, term.Action+"@"+term.Axis)
			}
		}
		cost.Description = fmt.Sprintf("%.3f ms, %.0f bytes (%s)", cost.TimeMs, cost.VolumeBytes, joinComma(actions))
	}
	return cost
}

// EstimateAllGather returns the standalone cost of gathering a tensor sharded
// on axis back to a copy that is unsharded on that axis.
func (m MeshCostModel) EstimateAllGather(shape ir.TensorShape, dtype ir.DType, ts ir.TensorSharding, axis string) ReshardCost {
	to := ts.Clone()
	for i := range to.Dims {
		filtered := to.Dims[i].Axes[:0]
		for _, a := range to.Dims[i].Axes {
			if a.Name != axis {
				filtered = append(filtered, a)
			}
		}
		to.Dims[i].Axes = filtered
	}
	return m.EstimateReshard(shape, dtype, ts, to)
}

// EstimateAllReduce returns the cost of reducing an unreduced axis to complete.
func (m MeshCostModel) EstimateAllReduce(shape ir.TensorShape, dtype ir.DType, ts ir.TensorSharding, axis string) ReshardCost {
	to := ts.Clone()
	to.Unreduced = nil
	for _, a := range ts.Unreduced {
		if a.Name != axis {
			to.Unreduced = append(to.Unreduced, a)
		}
	}
	return m.EstimateReshard(shape, dtype, ts, to)
}

// EstimateGraphReshard estimates each tensor present in either sharding map.
// Missing entries default to replicated shardings on the model mesh.
func (m MeshCostModel) EstimateGraphReshard(g *ir.ComputationGraph, from, to map[string]ir.TensorSharding) map[string]ReshardCost {
	out := map[string]ReshardCost{}
	if g == nil {
		return out
	}
	for name, t := range g.Tensors {
		f, fok := from[name]
		if !fok {
			f = ir.TensorSharding{Mesh: m.MeshName}
			f.EnsureDims(t.Shape.Rank())
		}
		toS, tok := to[name]
		if !tok {
			toS = ir.TensorSharding{Mesh: m.MeshName}
			toS.EnsureDims(t.Shape.Rank())
		}
		if f.Key() == toS.Key() {
			continue
		}
		out[name] = m.EstimateReshard(t.Shape, t.DType, f, toS)
	}
	return out
}

// TotalCostMs sums the estimated transition time across a graph reshard map.
func TotalCostMs(costs map[string]ReshardCost) float64 {
	total := 0.0
	for _, c := range costs {
		total += c.TimeMs
	}
	return total
}

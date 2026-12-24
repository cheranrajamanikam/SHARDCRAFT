package shardy

import (
	"fmt"
	"sort"
	"strings"

	"github.com/cheranrajamanikam/shardcraft/pkg/ir"
)

// SyntheticCollective is one compiler-synthesized sdy collective operation.
type SyntheticCollective struct {
	ID             string                    `json:"id"`
	Order          int                       `json:"order"`
	Kind           ir.ExplicitCollectiveKind `json:"kind"`
	Tensor         string                    `json:"tensor"`
	Input          string                    `json:"input"`
	Output         string                    `json:"output"`
	Axis           string                    `json:"axis,omitempty"`
	Axes           []string                  `json:"axes,omitempty"`
	Dim            int                       `json:"dim,omitempty"`
	ToDim          int                       `json:"to_dim,omitempty"`
	Reason         string                    `json:"reason"`
	FromOp         string                    `json:"from_op,omitempty"`
	Consumer       string                    `json:"consumer,omitempty"`
	Phase          string                    `json:"phase,omitempty"`
	Stage          int                       `json:"stage,omitempty"`
	Bytes          float64                   `json:"bytes,omitempty"`
	InputSharding  *ir.TensorSharding        `json:"input_sharding,omitempty"`
	OutputSharding *ir.TensorSharding        `json:"output_sharding,omitempty"`
	SourceTargets  [][2]int                  `json:"source_targets,omitempty"`
	Fused          bool                      `json:"fused,omitempty"`
	FusedFrom      []string                  `json:"fused_from,omitempty"`
}

// SynthesisOptions controls which collective families are synthesized.
type SynthesisOptions struct {
	EnableAllReduce     bool `json:"enable_all_reduce"`
	EnableZeRO          bool `json:"enable_zero"`
	EnableAllGather     bool `json:"enable_all_gather"`
	EnableAllToAll      bool `json:"enable_all_to_all"`
	EnablePermute       bool `json:"enable_permute"`
	EnableFusion        bool `json:"enable_fusion"`
	PreferReduceScatter bool `json:"prefer_reduce_scatter"`
}

// DefaultSynthesisOptions enables every synthesis pass and fusion.
func DefaultSynthesisOptions() SynthesisOptions {
	return SynthesisOptions{
		EnableAllReduce: true,
		EnableZeRO:      true,
		EnableAllGather: true,
		EnableAllToAll:  true,
		EnablePermute:   true,
		EnableFusion:    true,
	}
}

func normalizeSynthesisOptions(o SynthesisOptions) SynthesisOptions {
	if !o.EnableAllReduce && !o.EnableZeRO && !o.EnableAllGather && !o.EnableAllToAll && !o.EnablePermute && !o.EnableFusion {
		return DefaultSynthesisOptions()
	}
	return o
}

// SynthesisPlan is the ordered result of collective synthesis.
type SynthesisPlan struct {
	Collectives []SyntheticCollective            `json:"collectives"`
	ByTensor    map[string][]SyntheticCollective `json:"by_tensor,omitempty"`
	Counts      map[string]int                   `json:"counts"`
	Fused       int                              `json:"fused"`
	Notes       []string                         `json:"notes,omitempty"`
}

// NewSynthesisPlan initializes an empty plan.
func NewSynthesisPlan() *SynthesisPlan {
	return &SynthesisPlan{
		Collectives: []SyntheticCollective{},
		ByTensor:    map[string][]SyntheticCollective{},
		Counts:      map[string]int{},
	}
}

func (p *SynthesisPlan) nextID(kind ir.ExplicitCollectiveKind, tensor string) string {
	prefix := "synth_" + string(kind) + "_" + sanitizeKey(tensor)
	for i := 1; ; i++ {
		id := fmt.Sprintf("%s_%d", prefix, i)
		exists := false
		for _, c := range p.Collectives {
			if c.ID == id {
				exists = true
				break
			}
		}
		if !exists {
			return id
		}
	}
}

// Add appends a collective, assigning its deterministic ID and order.
func (p *SynthesisPlan) Add(c SyntheticCollective) {
	if p.ByTensor == nil {
		p.ByTensor = map[string][]SyntheticCollective{}
	}
	if p.Counts == nil {
		p.Counts = map[string]int{}
	}
	if c.ID == "" {
		c.ID = p.nextID(c.Kind, c.Tensor)
	}
	if c.Input == "" {
		c.Input = c.Tensor
	}
	if c.Output == "" {
		c.Output = c.Tensor
	}
	if len(c.Axes) > 0 && c.Axis == "" {
		c.Axis = c.Axes[0]
	}
	if c.Axis != "" && len(c.Axes) == 0 {
		c.Axes = []string{c.Axis}
	}
	c.Order = len(p.Collectives)
	p.Collectives = append(p.Collectives, c)
	if c.Tensor != "" {
		p.ByTensor[c.Tensor] = append(p.ByTensor[c.Tensor], c)
	}
}

// Reindex rebuilds Order, Counts, and ByTensor after passes mutate the plan.
func (p *SynthesisPlan) Reindex() {
	p.ByTensor = map[string][]SyntheticCollective{}
	p.Counts = map[string]int{}
	for i := range p.Collectives {
		p.Collectives[i].Order = i
		c := p.Collectives[i]
		if c.Tensor != "" {
			p.ByTensor[c.Tensor] = append(p.ByTensor[c.Tensor], c)
		}
		p.Counts[string(c.Kind)]++
	}
}

// ByKind returns collectives of one explicit collective kind.
func (p *SynthesisPlan) ByKind(kind ir.ExplicitCollectiveKind) []SyntheticCollective {
	var out []SyntheticCollective
	for _, c := range p.Collectives {
		if c.Kind == kind {
			out = append(out, c)
		}
	}
	return out
}

// ForTensor returns collectives attached to tensor.
func (p *SynthesisPlan) ForTensor(tensor string) []SyntheticCollective {
	var out []SyntheticCollective
	for _, c := range p.Collectives {
		if c.Tensor == tensor {
			out = append(out, c)
		}
	}
	return out
}

// Clone returns a deep-enough copy for transformation tests.
func (p *SynthesisPlan) Clone() *SynthesisPlan {
	out := NewSynthesisPlan()
	out.Collectives = make([]SyntheticCollective, len(p.Collectives))
	for i, c := range p.Collectives {
		cp := c
		cp.Axes = append([]string(nil), c.Axes...)
		cp.SourceTargets = append([][2]int(nil), c.SourceTargets...)
		cp.FusedFrom = append([]string(nil), c.FusedFrom...)
		if c.InputSharding != nil {
			sh := c.InputSharding.Clone()
			cp.InputSharding = &sh
		}
		if c.OutputSharding != nil {
			sh := c.OutputSharding.Clone()
			cp.OutputSharding = &sh
		}
		out.Collectives[i] = cp
	}
	out.Fused = p.Fused
	out.Notes = append([]string(nil), p.Notes...)
	out.Reindex()
	return out
}

// ToExplicitCollectives lowers synthetic collectives to IR explicit
// collective ops suitable for insertion into a ComputationGraph.
func (p *SynthesisPlan) ToExplicitCollectives() []ir.ExplicitCollective {
	out := make([]ir.ExplicitCollective, 0, len(p.Collectives))
	for _, c := range p.Collectives {
		oc := ir.ExplicitCollective{
			Name:          c.ID,
			Kind:          c.Kind,
			Inputs:        []string{c.Input},
			Outputs:       []string{c.Output},
			Axis:          c.Axis,
			Axes:          append([]string(nil), c.Axes...),
			SourceTargets: append([][2]int(nil), c.SourceTargets...),
			Attrs: map[string]any{
				"reason": c.Reason,
				"phase":  c.Phase,
				"order":  c.Order,
			},
		}
		if c.InputSharding != nil {
			sh := c.InputSharding.Clone()
			oc.InSharding = &sh
		}
		if c.OutputSharding != nil {
			sh := c.OutputSharding.Clone()
			oc.OutSharding = &sh
		}
		if c.Kind == ir.CollectiveAllReduce {
			oc.Reduction = "sum"
		}
		out = append(out, oc)
	}
	return out
}

// Summary renders a one-line description of plan contents.
func (p *SynthesisPlan) Summary() string {
	if len(p.Collectives) == 0 {
		return "no collectives synthesized"
	}
	kinds := make([]string, 0)
	for k, n := range p.Counts {
		kinds = append(kinds, fmt.Sprintf("%s=%d", k, n))
	}
	sort.Strings(kinds)
	return fmt.Sprintf("%d collectives (%s), fused=%d", len(p.Collectives), strings.Join(kinds, ", "), p.Fused)
}

// Synthesize runs every enabled synthesis pass over a solved graph and returns
// the ordered plan. If result is nil, shardings are read from tensor
// annotations (default replicated).
func Synthesize(g *ir.ComputationGraph, result *PropagationResult, opts SynthesisOptions) *SynthesisPlan {
	opts = normalizeSynthesisOptions(opts)
	plan := NewSynthesisPlan()
	if g == nil {
		return plan
	}
	shardings := map[string]ir.TensorSharding{}
	if result != nil {
		for k, v := range result.Shardings {
			shardings[k] = v.Clone()
		}
	}
	for name, t := range g.Tensors {
		if _, ok := shardings[name]; ok {
			continue
		}
		ts := ir.TensorSharding{Mesh: g.Mesh.Name}
		if t.Sharding != nil {
			ts = t.Sharding.Clone()
		}
		ts.EnsureDims(t.Shape.Rank())
		shardings[name] = ts
	}
	synthesizeAllReduce(g, shardings, opts, plan)
	if opts.EnableZeRO || opts.EnableAllGather {
		SynthesizeZeROCollectives(g, shardings, opts, plan)
	}
	if opts.EnableAllToAll {
		SynthesizeAllToAll(g, shardings, opts, plan)
	}
	if opts.EnablePermute {
		SynthesizeCollectivePermute(g, shardings, opts, plan)
	}
	plan.Reindex()
	if opts.EnableFusion {
		FuseCollectives(plan)
	}
	plan.Reindex()
	return plan
}

// SynthesizeCollectives is a convenience wrapper taking only shardings.
func SynthesizeCollectives(g *ir.ComputationGraph, shardings map[string]ir.TensorSharding, opts SynthesisOptions) *SynthesisPlan {
	return Synthesize(g, &PropagationResult{Shardings: shardings}, opts)
}

// synthesizeAllReduce promotes unreduced contracting axes into explicit
// sdy.all_reduce operations, or reduce_scatter when the consumer already keeps
// the same axis sharded and PreferReduceScatter is enabled.
func synthesizeAllReduce(g *ir.ComputationGraph, shardings map[string]ir.TensorSharding, opts SynthesisOptions, plan *SynthesisPlan) {
	if !opts.EnableAllReduce {
		return
	}
	// Promotion heuristics inspect the pre-pass layouts so clearing unreduced
	// axes on an earlier tensor (sorted order) cannot hide a later producer's
	// consumer layout.
	original := cloneShardingMap(shardings)
	names := make([]string, 0, len(g.Tensors))
	for name := range g.Tensors {
		names = append(names, name)
	}
	sort.Strings(names)
	for _, name := range names {
		t := g.Tensors[name]
		ts, ok := original[name]
		if t == nil || !ok {
			continue
		}
		unred := ts.SortedUnreduced()
		if len(unred) == 0 {
			continue
		}
		remaining := append([]string(nil), unred...)
		// Optional promotion: if a consumer output keeps an unreduced axis on
		// one of its dimensions, reduce_scatter produces the sharded result
		// directly instead of all-reducing to a full tensor.
		if opts.PreferReduceScatter {
			if axis, consumer, ok := reduceScatterPromotion(g, original, name, unred); ok {
				in := ts.Clone()
				out := ts.Clone()
				out.Unreduced = removeAxisRefs(out.Unreduced, axis)
				shardings[name] = out
				remaining = removeString(remaining, axis)
				plan.Add(SyntheticCollective{
					Kind:           ir.CollectiveReduceScatter,
					Tensor:         name,
					Input:          name,
					Output:         name,
					Axis:           axis,
					Axes:           []string{axis},
					Reason:         fmt.Sprintf("promote unreduced axis %s directly into consumer %s sharded layout", axis, consumer),
					FromOp:         consumer,
					Consumer:       consumer,
					Phase:          "forward",
					Bytes:          t.Bytes(),
					InputSharding:  &in,
					OutputSharding: &out,
				})
			}
		}
		if len(remaining) == 0 {
			continue
		}
		consumerIDs := append([]string(nil), t.Consumers...)
		sort.Strings(consumerIDs)
		consumerLabel := "graph output"
		if len(consumerIDs) > 0 {
			consumerLabel = strings.Join(consumerIDs, ",")
		}
		in := ts.Clone()
		out := ts.Clone()
		out.Unreduced = removeAxisRefs(out.Unreduced, remaining...)
		shardings[name] = out
		plan.Add(SyntheticCollective{
			Kind:           ir.CollectiveAllReduce,
			Tensor:         name,
			Input:          name,
			Output:         name,
			Axis:           remaining[0],
			Axes:           append([]string(nil), remaining...),
			Reason:         fmt.Sprintf("unreduced contracting axes %v consumed by %s", remaining, consumerLabel),
			Consumer:       consumerLabel,
			Phase:          "forward",
			Bytes:          t.Bytes(),
			InputSharding:  &in,
			OutputSharding: &out,
		})
	}
}

func reduceScatterPromotion(g *ir.ComputationGraph, shardings map[string]ir.TensorSharding, tensor string, unred []string) (axis, consumer string, ok bool) {
	t := g.Tensors[tensor]
	if t == nil {
		return "", "", false
	}
	unredSet := map[string]bool{}
	for _, a := range unred {
		unredSet[a] = true
	}
	consumers := append([]string(nil), t.Consumers...)
	sort.Strings(consumers)
	for _, cid := range consumers {
		op, exists := g.Op(cid)
		if !exists {
			continue
		}
		// Only ops that produce an ordinary sharded activation are candidates.
		if op.Kind == ir.OpReduce || op.Kind == ir.OpMoERouter {
			continue
		}
		for _, out := range op.Outputs {
			ots, exists := shardings[out]
			if !exists {
				continue
			}
			for _, a := range ots.SortedUnreduced() {
				if unredSet[a] {
					return a, op.IDOrName(), true
				}
			}
			for d, dim := range ots.Dims {
				for _, ar := range dim.Axes {
					if unredSet[ar.Name] && !dim.Closed {
						return ar.Name, op.IDOrName(), true
					}
					_ = d
				}
			}
		}
	}
	return "", "", false
}

func removeAxisRefs(list []ir.AxisRef, axes ...string) []ir.AxisRef {
	drop := map[string]bool{}
	for _, a := range axes {
		drop[a] = true
	}
	out := make([]ir.AxisRef, 0, len(list))
	for _, a := range list {
		if !drop[a.Name] {
			out = append(out, a)
		}
	}
	return out
}

func removeString(list []string, target string) []string {
	out := make([]string, 0, len(list))
	for _, s := range list {
		if s != target {
			out = append(out, s)
		}
	}
	return out
}

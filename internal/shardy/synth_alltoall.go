package shardy

import (
	"fmt"
	"sort"
	"strings"

	"github.com/cheranrajamanikam/shardcraft/pkg/ir"
)

func expertAxesFor(g *ir.ComputationGraph, ts ir.TensorSharding, op *ir.GraphOp) []string {
	seen := map[string]bool{}
	var axes []string
	add := func(a string) {
		if a == "" || seen[a] {
			return
		}
		if _, ok := g.Mesh.Axis(a); !ok {
			return
		}
		seen[a] = true
		axes = append(axes, a)
	}
	for _, a := range ts.AllAxes() {
		if RoundForAxis(a) == RoundEP {
			add(a)
		}
	}
	if op != nil {
		for _, a := range op.AttrStrings("expert_axes") {
			add(a)
		}
		if a := op.AttrString("expert_axis", ""); a != "" {
			add(a)
		}
	}
	if len(axes) == 0 {
		for _, ax := range g.Mesh.Axes {
			if RoundForAxis(ax.Name) == RoundEP {
				add(ax.Name)
			}
		}
	}
	if len(axes) == 0 {
		add("expert")
		add("ep")
	}
	sort.Strings(axes)
	return axes
}

func isMoERouterOp(op *ir.GraphOp) bool {
	if op == nil {
		return false
	}
	if op.Kind == ir.OpMoERouter {
		return true
	}
	if op.AttrBool("moe_router", false) || op.AttrBool("router", false) {
		return true
	}
	name := strings.ToLower(op.Name + " " + op.ID)
	return strings.Contains(name, "moe_router") || strings.Contains(name, "moe_dispatch")
}

func isMoEExpertOp(op *ir.GraphOp) bool {
	if op == nil {
		return false
	}
	if op.AttrBool("moe", false) || op.AttrBool("expert_ffn", false) || op.AttrBool("expert_parallel", false) {
		return true
	}
	name := strings.ToLower(op.Name + " " + op.ID)
	return strings.Contains(name, "expert") || strings.Contains(name, "moe_ffn") || strings.Contains(name, "moe_mlp")
}

func dispatchShardingFor(ts ir.TensorSharding, axes []string) (tokenLayout, expertLayout ir.TensorSharding) {
	drop := map[string]bool{}
	for _, a := range axes {
		drop[a] = true
	}
	tokenLayout = unshardAxes(ts, drop)
	expertLayout = ts.Clone()
	return tokenLayout, expertLayout
}

// SynthesizeAllToAll inserts dispatch and combine all-to-all collectives around
// MoE router ops and expert-parallel FFN ops. One dispatch and one combine are
// emitted per router, using explicit `combine_tensor` / `dispatch_tensor`
// attributes when present.
func SynthesizeAllToAll(g *ir.ComputationGraph, shardings map[string]ir.TensorSharding, opts SynthesisOptions, plan *SynthesisPlan) {
	if g == nil || plan == nil || !opts.EnableAllToAll {
		return
	}
	// Deterministic op order.
	ops := make([]*ir.GraphOp, len(g.Ops))
	copy(ops, g.Ops)
	sort.SliceStable(ops, func(i, j int) bool { return ops[i].IDOrName() < ops[j].IDOrName() })

	// Build a map from each tensor to its first expert consumer (for combine).
	expertOutputFor := func(router *ir.GraphOp, routerTensor string) (tensor, consumer string) {
		if name := router.AttrString("combine_tensor", ""); name != "" {
			if _, ok := g.Tensors[name]; ok {
				return name, router.IDOrName()
			}
		}
		// Search direct consumers and their consumers for an expert op.
		queue := append([]string(nil), routerTensor)
		seen := map[string]bool{}
		for depth := 0; depth < 4 && len(queue) > 0; depth++ {
			var next []string
			for _, tn := range queue {
				if seen[tn] {
					continue
				}
				seen[tn] = true
				t := g.Tensors[tn]
				if t == nil {
					continue
				}
				cons := append([]string(nil), t.Consumers...)
				sort.Strings(cons)
				for _, cid := range cons {
					op, ok := g.Op(cid)
					if !ok {
						continue
					}
					if isMoEExpertOp(op) && len(op.Outputs) > 0 {
						return op.Outputs[0], op.IDOrName()
					}
					next = append(next, op.Outputs...)
				}
			}
			queue = next
		}
		for _, op := range ops {
			if isMoEExpertOp(op) && len(op.Outputs) > 0 {
				return op.Outputs[0], op.IDOrName()
			}
		}
		return routerTensor, router.IDOrName()
	}

	emittedDispatch := map[string]bool{}
	for _, op := range ops {
		if !isMoERouterOp(op) {
			continue
		}
		if len(op.Outputs) == 0 && len(op.Inputs) == 0 {
			continue
		}
		dispatchTensor := ""
		if len(op.Outputs) > 0 {
			dispatchTensor = op.Outputs[0]
		} else {
			dispatchTensor = op.Inputs[0]
		}
		if explicit := op.AttrString("dispatch_tensor", ""); explicit != "" {
			if _, ok := g.Tensors[explicit]; ok {
				dispatchTensor = explicit
			}
		}
		if _, ok := g.Tensors[dispatchTensor]; !ok {
			continue
		}
		if emittedDispatch[dispatchTensor] {
			continue
		}
		emittedDispatch[dispatchTensor] = true
		dt := g.Tensors[dispatchTensor]
		dts := shardings[dispatchTensor]
		if dts.Mesh == "" {
			dts.Mesh = g.Mesh.Name
		}
		dts.EnsureDims(dt.Shape.Rank())
		axes := expertAxesFor(g, dts, op)
		if len(axes) == 0 {
			continue
		}
		tokenLayout, expertLayout := dispatchShardingFor(dts, axes)
		// If the current tensor has no expert axis, synthesize the target
		// expert layout by placing the expert axis on the token dimension when
		// divisible; otherwise keep the current layout annotated by the axis.
		hasExpertAxis := false
		for _, ax := range axes {
			if _, used := AxisAlreadyUsed(expertLayout, ax); used {
				hasExpertAxis = true
				break
			}
		}
		if !hasExpertAxis && dt.Shape.Rank() > 0 {
			for _, ax := range axes {
				if axSpec, ok := g.Mesh.Axis(ax); ok && dt.Shape[0]%int64(axSpec.Size) == 0 {
					expertLayout.Dims[0].Axes = append(expertLayout.Dims[0].Axes, ir.AxisRef{Name: ax})
					break
				}
			}
		}
		combineTensor, combineConsumer := expertOutputFor(op, dispatchTensor)
		inDispatch := tokenLayout.Clone()
		outDispatch := expertLayout.Clone()
		plan.Add(SyntheticCollective{
			Kind:           ir.CollectiveAllToAll,
			Tensor:         dispatchTensor,
			Input:          dispatchTensor,
			Output:         dispatchTensor,
			Axis:           axes[0],
			Axes:           append([]string(nil), axes...),
			Reason:         fmt.Sprintf("MoE dispatch: route tokens on router %s from token-parallel to expert-parallel layout", op.IDOrName()),
			FromOp:         op.IDOrName(),
			Consumer:       combineConsumer,
			Phase:          "dispatch",
			Bytes:          dt.Bytes(),
			InputSharding:  &inDispatch,
			OutputSharding: &outDispatch,
		})

		ct := g.Tensors[combineTensor]
		if ct == nil {
			ct = dt
			combineTensor = dispatchTensor
		}
		cts := shardings[combineTensor]
		if cts.Mesh == "" {
			cts.Mesh = g.Mesh.Name
		}
		cts.EnsureDims(ct.Shape.Rank())
		inCombine := cts.Clone()
		outCombine := tokenLayout.Clone()
		if combineTensor != dispatchTensor {
			outCombine = unshardAxes(cts, func() map[string]bool {
				m := map[string]bool{}
				for _, a := range axes {
					m[a] = true
				}
				return m
			}())
		}
		plan.Add(SyntheticCollective{
			Kind:           ir.CollectiveAllToAll,
			Tensor:         combineTensor,
			Input:          combineTensor,
			Output:         combineTensor,
			Axis:           axes[0],
			Axes:           append([]string(nil), axes...),
			Reason:         fmt.Sprintf("MoE combine: return expert outputs from %s to token-parallel layout", combineConsumer),
			FromOp:         combineConsumer,
			Consumer:       op.IDOrName(),
			Phase:          "combine",
			Bytes:          ct.Bytes(),
			InputSharding:  &inCombine,
			OutputSharding: &outCombine,
		})
	}

	// Expert-parallel ops without a preceding router still require combine
	// transitions for their expert-sharded outputs.
	for _, op := range ops {
		if !isMoEExpertOp(op) || len(op.Outputs) == 0 {
			continue
		}
		out := op.Outputs[0]
		if planHasKindForTensor(plan, out, ir.CollectiveAllToAll) {
			continue
		}
		ts := shardings[out]
		axes := expertAxesFor(g, ts, op)
		if len(axes) == 0 {
			continue
		}
		hasExpert := false
		for _, a := range ts.AllAxes() {
			for _, ax := range axes {
				if a == ax {
					hasExpert = true
				}
			}
		}
		if !hasExpert {
			continue
		}
		t := g.Tensors[out]
		in := ts.Clone()
		outSh := unshardAxes(ts, func() map[string]bool {
			m := map[string]bool{}
			for _, a := range axes {
				m[a] = true
			}
			return m
		}())
		plan.Add(SyntheticCollective{
			Kind:           ir.CollectiveAllToAll,
			Tensor:         out,
			Input:          out,
			Output:         out,
			Axis:           axes[0],
			Axes:           append([]string(nil), axes...),
			Reason:         fmt.Sprintf("MoE expert output from %s returns to token-parallel layout", op.IDOrName()),
			FromOp:         op.IDOrName(),
			Consumer:       op.IDOrName(),
			Phase:          "combine",
			Bytes:          t.Bytes(),
			InputSharding:  &in,
			OutputSharding: &outSh,
		})
	}
}

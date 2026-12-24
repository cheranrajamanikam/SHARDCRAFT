package shardy

import (
	"fmt"
	"sort"
	"strings"

	"github.com/cheranrajamanikam/shardcraft/pkg/ir"
)

func unshardAxes(ts ir.TensorSharding, axes map[string]bool) ir.TensorSharding {
	out := ts.Clone()
	out.EnsureDims(len(out.Dims))
	for d := range out.Dims {
		filtered := make([]ir.AxisRef, 0, len(out.Dims[d].Axes))
		for _, a := range out.Dims[d].Axes {
			if axes[a.Name] {
				continue
			}
			filtered = append(filtered, a)
		}
		out.Dims[d].Axes = filtered
		if len(filtered) == 0 {
			out.Dims[d].Closed = false
		}
	}
	return out
}

func planHasKindForTensor(plan *SynthesisPlan, tensor string, kind ir.ExplicitCollectiveKind) bool {
	if plan == nil {
		return false
	}
	for _, c := range plan.Collectives {
		if c.Tensor == tensor && c.Kind == kind {
			return true
		}
	}
	return false
}

// SynthesizeZeROCollectives inserts all-gathers for ZeRO/FSDP weights before
// their consumers and reduce-scatters for unreduced TP boundaries when the
// main all-reduce pass has not already resolved them.
func SynthesizeZeROCollectives(g *ir.ComputationGraph, shardings map[string]ir.TensorSharding, opts SynthesisOptions, plan *SynthesisPlan) {
	if g == nil || plan == nil {
		return
	}
	if !opts.EnableZeRO && !opts.EnableAllGather && !opts.PreferReduceScatter {
		return
	}
	names := make([]string, 0, len(g.Tensors))
	for name := range g.Tensors {
		names = append(names, name)
	}
	sort.Strings(names)
	// 1. ZeRO/FSDP weight all-gather before each consumer.
	if opts.EnableAllGather || opts.EnableZeRO {
		for _, name := range names {
			t := g.Tensors[name]
			if t == nil {
				continue
			}
			if t.Role != ir.RoleWeight && t.Role != ir.RoleParameter {
				continue
			}
			ts, ok := shardings[name]
			if !ok {
				continue
			}
			zeroAxes := map[string]bool{}
			var axisList []string
			for _, axis := range ts.AllAxes() {
				if RoundForAxis(axis) == RoundZeRO || RoundForAxis(axis) == RoundDP {
					zeroAxes[axis] = true
					axisList = append(axisList, axis)
				}
			}
			if len(axisList) == 0 {
				continue
			}
			if planHasKindForTensor(plan, name, ir.CollectiveAllGather) {
				continue
			}
			in := ts.Clone()
			out := unshardAxes(ts, zeroAxes)
			consumers := append([]string(nil), t.Consumers...)
			sort.Strings(consumers)
			consumerLabel := strings.Join(consumers, ",")
			if consumerLabel == "" {
				consumerLabel = "graph output"
			}
			plan.Add(SyntheticCollective{
				Kind:           ir.CollectiveAllGather,
				Tensor:         name,
				Input:          name,
				Output:         name,
				Axis:           axisList[0],
				Axes:           axisList,
				Reason:         fmt.Sprintf("ZeRO/FSDP all-gather weight shards %v before consuming op(s) %s", axisList, consumerLabel),
				Consumer:       consumerLabel,
				Phase:          "pre-forward",
				Bytes:          t.Bytes(),
				InputSharding:  &in,
				OutputSharding: &out,
			})
		}
	}
	// 2. Reduce-scatter for unreduced TP boundary axes that still carry a
	// sharded consumer output and were not all-reduced by the first pass.
	if opts.PreferReduceScatter || opts.EnableZeRO {
		for _, name := range names {
			t := g.Tensors[name]
			ts, ok := shardings[name]
			if t == nil || !ok {
				continue
			}
			unred := ts.SortedUnreduced()
			if len(unred) == 0 {
				continue
			}
			if planHasKindForTensor(plan, name, ir.CollectiveAllReduce) || planHasKindForTensor(plan, name, ir.CollectiveReduceScatter) {
				continue
			}
			axis, consumer, found := reduceScatterPromotion(g, shardings, name, unred)
			if !found {
				continue
			}
			in := ts.Clone()
			out := ts.Clone()
			out.Unreduced = removeAxisRefs(out.Unreduced, axis)
			shardings[name] = out
			plan.Add(SyntheticCollective{
				Kind:           ir.CollectiveReduceScatter,
				Tensor:         name,
				Input:          name,
				Output:         name,
				Axis:           axis,
				Axes:           []string{axis},
				Reason:         fmt.Sprintf("TP boundary reduce-scatter of unreduced axis %s into consumer %s layout", axis, consumer),
				FromOp:         consumer,
				Consumer:       consumer,
				Phase:          "forward",
				Bytes:          t.Bytes(),
				InputSharding:  &in,
				OutputSharding: &out,
			})
		}
	}
}

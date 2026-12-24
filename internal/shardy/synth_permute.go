package shardy

import (
	"fmt"
	"sort"

	"github.com/cheranrajamanikam/shardcraft/pkg/ir"
)

func axisDimMap(ts ir.TensorSharding) map[string][]int {
	out := map[string][]int{}
	for d, dim := range ts.Dims {
		for _, a := range dim.Axes {
			if a.Name != "" {
				out[a.Name] = append(out[a.Name], d)
			}
		}
	}
	return out
}

func cyclicPermutePairs(size int, shift int) [][2]int {
	if size <= 1 {
		return nil
	}
	out := make([][2]int, 0, size)
	for i := 0; i < size; i++ {
		out = append(out, [2]int{i, (i + shift + size) % size})
	}
	return out
}

func pipelineStagePairs(size int) [][2]int {
	if size <= 1 {
		return nil
	}
	out := make([][2]int, 0, size)
	for i := 0; i+1 < size; i++ {
		out = append(out, [2]int{i, i + 1})
	}
	return out
}

// SynthesizeCollectivePermute inserts collective_permute operations for
// pipeline-stage transfers and for mesh axes that move to a different tensor
// dimension across an op (axis swaps). It is deterministic and never emits the
// same (tensor, axis, phase) twice.
func SynthesizeCollectivePermute(g *ir.ComputationGraph, shardings map[string]ir.TensorSharding, opts SynthesisOptions, plan *SynthesisPlan) {
	if g == nil || plan == nil || !opts.EnablePermute {
		return
	}
	type permKey struct {
		tensor, axis, phase string
	}
	emitted := map[permKey]bool{}
	emit := func(key permKey, c SyntheticCollective) {
		if emitted[key] {
			return
		}
		emitted[key] = true
		plan.Add(c)
	}
	axisSize := func(axis string) int {
		if ax, ok := g.Mesh.Axis(axis); ok {
			return ax.Size
		}
		return 2
	}
	ops := make([]*ir.GraphOp, len(g.Ops))
	copy(ops, g.Ops)
	// Graph order preserves producer-before-consumer for pipeline transfers.
	for _, op := range ops {
		if op == nil {
			continue
		}
		// Axis swaps: same mesh axis lives on a different dimension in an input
		// versus an output tensor.
		for _, inName := range op.Inputs {
			inT := g.Tensors[inName]
			inS, ok := shardings[inName]
			if inT == nil || !ok {
				continue
			}
			inMap := axisDimMap(inS)
			for _, outName := range op.Outputs {
				outT := g.Tensors[outName]
				outS, ok := shardings[outName]
				if outT == nil || !ok {
					continue
				}
				outMap := axisDimMap(outS)
				axesSet := map[string]bool{}
				for ax := range inMap {
					if _, exists := outMap[ax]; exists {
						axesSet[ax] = true
					}
				}
				axes := make([]string, 0, len(axesSet))
				for ax := range axesSet {
					axes = append(axes, ax)
				}
				sort.Strings(axes)
				for _, ax := range axes {
					fromDim, toDim := -1, -1
					for _, d := range inMap[ax] {
						for _, od := range outMap[ax] {
							if d != od {
								fromDim, toDim = d, od
								break
							}
						}
						if fromDim >= 0 {
							break
						}
					}
					if fromDim < 0 {
						continue
					}
					size := axisSize(ax)
					pairs := [][2]int{}
					if size == 2 {
						pairs = [][2]int{{0, 1}, {1, 0}}
					} else {
						pairs = cyclicPermutePairs(size, 1)
					}
					in := inS.Clone()
					out := outS.Clone()
					emit(permKey{outName, ax, "swap"}, SyntheticCollective{
						Kind:           ir.CollectiveCollectivePermute,
						Tensor:         outName,
						Input:          inName,
						Output:         outName,
						Axis:           ax,
						Axes:           []string{ax},
						Dim:            fromDim,
						ToDim:          toDim,
						SourceTargets:  pairs,
						Reason:         fmt.Sprintf("axis swap: %s moves from dim %d to dim %d across %s", ax, fromDim, toDim, op.IDOrName()),
						FromOp:         op.IDOrName(),
						Consumer:       op.IDOrName(),
						Phase:          "swap",
						Stage:          fromDim,
						Bytes:          outT.Bytes(),
						InputSharding:  &in,
						OutputSharding: &out,
					})
				}
			}
		}
		// Pipeline stage transfers: any output carrying a pipeline-classified
		// mesh axis is staged forward to the next pipeline stage.
		for _, outName := range op.Outputs {
			outT := g.Tensors[outName]
			outS, ok := shardings[outName]
			if outT == nil || !ok {
				continue
			}
			var ppAxes []string
			for _, ax := range outS.AllAxes() {
				if RoundForAxis(ax) == RoundPP {
					ppAxes = append(ppAxes, ax)
				}
			}
			if len(ppAxes) == 0 {
				continue
			}
			sort.Strings(ppAxes)
			for _, ax := range ppAxes {
				size := axisSize(ax)
				pairs := pipelineStagePairs(size)
				if len(pairs) == 0 {
					continue
				}
				var inputName string
				if len(op.Inputs) > 0 {
					inputName = op.Inputs[0]
				} else {
					inputName = outName
				}
				inTs := outS.Clone()
				if inS, exists := shardings[inputName]; exists {
					inTs = inS.Clone()
				}
				outTs := outS.Clone()
				emit(permKey{outName, ax, "pipeline"}, SyntheticCollective{
					Kind:           ir.CollectiveCollectivePermute,
					Tensor:         outName,
					Input:          inputName,
					Output:         outName,
					Axis:           ax,
					Axes:           []string{ax},
					SourceTargets:  pairs,
					Reason:         fmt.Sprintf("pipeline stage transfer on axis %s for %s", ax, op.IDOrName()),
					FromOp:         op.IDOrName(),
					Consumer:       op.IDOrName(),
					Phase:          "pipeline",
					Stage:          len(pairs),
					Bytes:          outT.Bytes(),
					InputSharding:  &inTs,
					OutputSharding: &outTs,
				})
			}
		}
		// Explicit stage transfer annotation.
		fromStage := op.AttrInt("stage_from", -1)
		toStage := op.AttrInt("stage_to", -1)
		if fromStage >= 0 && toStage >= 0 && toStage != fromStage && len(op.Outputs) > 0 {
			outName := op.Outputs[0]
			if outT := g.Tensors[outName]; outT != nil {
				axis := "pipeline"
				if len(ppPipelineAxes(g.Mesh)) > 0 {
					axis = ppPipelineAxes(g.Mesh)[0]
				}
				var inName string
				if len(op.Inputs) > 0 {
					inName = op.Inputs[0]
				} else {
					inName = outName
				}
				inS := shardings[inName]
				outS := shardings[outName]
				outS.EnsureDims(outT.Shape.Rank())
				emit(permKey{outName, axis, "pipeline"}, SyntheticCollective{
					Kind:           ir.CollectiveCollectivePermute,
					Tensor:         outName,
					Input:          inName,
					Output:         outName,
					Axis:           axis,
					Axes:           []string{axis},
					SourceTargets:  [][2]int{{fromStage, toStage}},
					Reason:         fmt.Sprintf("explicit pipeline transfer stage %d -> %d for %s", fromStage, toStage, op.IDOrName()),
					FromOp:         op.IDOrName(),
					Consumer:       op.IDOrName(),
					Phase:          "pipeline",
					Stage:          fromStage,
					Bytes:          outT.Bytes(),
					InputSharding:  &inS,
					OutputSharding: &outS,
				})
			}
		}
	}
}

func ppPipelineAxes(mesh ir.DeviceMesh) []string {
	var out []string
	for _, ax := range mesh.Axes {
		if RoundForAxis(ax.Name) == RoundPP {
			out = append(out, ax.Name)
		}
	}
	sort.Strings(out)
	return out
}

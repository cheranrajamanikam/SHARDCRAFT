package shardy

import (
	"fmt"
	"strings"

	"github.com/cheranrajamanikam/shardcraft/pkg/ir"
)

func isReductionCollective(kind ir.ExplicitCollectiveKind) bool {
	return kind == ir.CollectiveAllReduce || kind == ir.CollectiveReduceScatter
}

func mergeAxes(a, b []string) []string {
	seen := map[string]bool{}
	out := make([]string, 0, len(a)+len(b))
	for _, x := range a {
		if x != "" && !seen[x] {
			seen[x] = true
			out = append(out, x)
		}
	}
	for _, x := range b {
		if x != "" && !seen[x] {
			seen[x] = true
			out = append(out, x)
		}
	}
	return out
}

// FuseCollectives merges adjacent identical all-reduce or reduce-scatter
// collectives in the plan. Two reductions are fusible when they have the same
// kind and tensor (duplicate emission), or when the second consumes the first
// output in a chain with the same reduction kind and overlapping axis. The
// first collective keeps its ID, accumulates axes, bytes, and FusedFrom IDs.
// It returns the number of collectives removed and updates plan.Fused.
func FuseCollectives(plan *SynthesisPlan) int {
	if plan == nil || len(plan.Collectives) < 2 {
		return 0
	}
	fused := 0
	out := make([]SyntheticCollective, 0, len(plan.Collectives))
	for _, cur := range plan.Collectives {
		merged := false
		if len(out) > 0 && isReductionCollective(cur.Kind) {
			last := &out[len(out)-1]
			if last.Kind == cur.Kind && isReductionCollective(last.Kind) {
				sameTarget := last.Tensor == cur.Tensor && last.Input == cur.Input && last.Output == cur.Output
				chained := last.Output == cur.Input && axesOverlap(last.Axes, cur.Axes)
				if sameTarget || chained {
					before := last.Axes
					last.Axes = mergeAxes(last.Axes, cur.Axes)
					if last.Axis == "" && len(last.Axes) > 0 {
						last.Axis = last.Axes[0]
					}
					if chained && !sameTarget {
						last.Output = cur.Output
						last.OutputSharding = cur.OutputSharding
					}
					if cur.OutputSharding != nil && !sameTarget {
						last.OutputSharding = cur.OutputSharding
					}
					last.Bytes += cur.Bytes
					last.Fused = true
					if !containsString(last.FusedFrom, cur.ID) {
						last.FusedFrom = append(last.FusedFrom, cur.ID)
					}
					if len(last.Axes) > len(before) {
						last.Reason += "; fused axes " + strings.Join(mergeAxes(before, cur.Axes), ",")
					} else {
						last.Reason += "; fused identical reduction " + cur.ID
					}
					fused++
					merged = true
				}
			}
		}
		if !merged {
			out = append(out, cur)
		}
	}
	if fused == 0 {
		return 0
	}
	plan.Collectives = out
	plan.Fused += fused
	plan.Reindex()
	plan.Notes = append(plan.Notes, fmt.Sprintf("collective fusion merged %d adjacent reduction(s)", fused))
	return fused
}

func axesOverlap(a, b []string) bool {
	if len(a) == 0 || len(b) == 0 {
		return false
	}
	seen := map[string]bool{}
	for _, x := range a {
		seen[x] = true
	}
	for _, x := range b {
		if seen[x] {
			return true
		}
	}
	return false
}

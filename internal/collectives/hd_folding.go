package collectives

import "fmt"

// HDVirtualRankCount returns the smallest power of two that can host a
// halving-doubling group of p ranks.
func HDVirtualRankCount(p int) int {
	if p <= 1 {
		return 1
	}
	return NextPowerOfTwo(p)
}

// FoldVirtualRank maps a virtual halving-doubling rank onto a physical rank
// position by wrapping the virtual space around the real group.
func FoldVirtualRank(virtualRank, physicalRanks int) int {
	if physicalRanks <= 0 {
		return 0
	}
	r := virtualRank % physicalRanks
	if r < 0 {
		r += physicalRanks
	}
	return r
}

// HDVirtualIterations returns log2(nextPow2(p)), i.e. the number of
// reduce-scatter (and all-gather) steps in a halving-doubling pass.
func HDVirtualIterations(p int) int {
	return Log2Int(HDVirtualRankCount(p))
}

// FoldedRankMap returns the virtual-to-physical folding map for p ranks.
func FoldedRankMap(p int) []int {
	q := HDVirtualRankCount(p)
	out := make([]int, q)
	for v := 0; v < q; v++ {
		out[v] = FoldVirtualRank(v, p)
	}
	return out
}

// buildFoldedHDAllReduce handles non-power-of-two rank counts by embedding
// the physical group into the next power-of-two virtual group. Virtual ranks
// beyond p fold back onto physical ranks (v mod p); self transfers implied by
// folding are skipped, while remaining exchanges keep the logarithmic depth.
func buildFoldedHDAllReduce(ctx *PlanContext, order *RingOrder) *AlgoPlan {
	plan := ctx.NewPlan(AlgoHalvingDoubling)
	P := ctx.P
	Q := HDVirtualRankCount(P)
	L := Log2Int(Q)
	plan.RingOrder = append([]int(nil), order.Ranks...)
	plan.Slices = P
	plan.Metadata["folded"] = fmt.Sprintf("%t", Q != P)
	plan.Metadata["folded_ranks"] = fmt.Sprintf("%d", P)
	plan.Metadata["virtual_ranks"] = fmt.Sprintf("%d", Q)
	plan.Metadata["padding_ranks"] = fmt.Sprintf("%d", Q-P)
	plan.Metadata["log_ranks"] = fmt.Sprintf("%d", L)
	plan.Metadata["folding"] = "virtual rank v -> physical position v mod P"
	if P <= 1 {
		FinalizePlan(plan)
		plan.Metadata["slice_unit_bytes"] = fmt.Sprintf("%g", ctx.Bytes)
		plan.Notes = append(plan.Notes, "single-rank folded halving-doubling is a no-op")
		return plan
	}
	pos := orderPositions(ctx, order)
	fold := FoldedRankMap(P)
	addPass := func(phase, flowKind, tagPrefix string, k int, ascending bool) {
		bit := 1 << k
		chunk := ctx.Bytes / float64(2*bit)
		slices := Q / (2 * bit)
		transfers := make([]FlowTransfer, 0, Q)
		for v := 0; v < Q; v++ {
			partnerV := v ^ bit
			srcPos := pos[fold[v]]
			dstPos := pos[fold[partnerV]]
			if srcPos == dstPos {
				continue
			}
			t := ctx.Flow(phase, flowKind, srcPos, dstPos, chunk, 0)
			t.SliceCount = slices
			t.SliceIndexBase = 0
			t.Tag = fmt.Sprintf("%s-k%d", tagPrefix, k)
			transfers = append(transfers, t)
		}
		if len(transfers) > 0 {
			plan.AddRound(phase, transfers)
		}
	}
	for k := 0; k < L; k++ {
		addPass(PhaseReduceScatter, "hd-reduce-send", "hd-fold-rs", k, true)
	}
	for k := L - 1; k >= 0; k-- {
		addPass(PhaseAllGather, "hd-gather-send", "hd-fold-ag", k, false)
	}
	FinalizePlan(plan)
	plan.Metadata["slice_unit_bytes"] = fmt.Sprintf("%g", ctx.Bytes/float64(P))
	plan.Metadata["traffic_model"] = "folded virtual power-of-two schedule; physical container ranks absorb extra virtual slices"
	plan.Notes = append(plan.Notes, fmt.Sprintf("folded halving-doubling AllReduce: %d ranks on %d virtual ranks, %d rounds", P, Q, len(plan.Rounds)))
	return plan
}

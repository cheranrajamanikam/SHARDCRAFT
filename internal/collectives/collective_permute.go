package collectives

import (
	"fmt"

	"github.com/cheranrajamanikam/shardcraft/internal/topology"
)

// CollectivePermute algorithm and phase names.
const (
	AlgoCollectivePermute  = "collective-permute"
	PhaseCollectivePermute = "permute"
)

// CollectivePermutePlanner plans point-to-point pipeline transfers described
// by CollectiveOp.SourceTargets. Each pair pipeline is split into
// PlanOptions.PipelineChunks stages (default 1); all active pairs advance one
// chunk per round on their routed physical paths.
type CollectivePermutePlanner struct{}

// NewCollectivePermutePlanner returns a CollectivePermute planner.
func NewCollectivePermutePlanner() *CollectivePermutePlanner { return &CollectivePermutePlanner{} }

func (p *CollectivePermutePlanner) Name() string { return AlgoCollectivePermute }

func (p *CollectivePermutePlanner) SupportedKinds() []OpKind { return []OpKind{OpCollectivePermute} }

func (p *CollectivePermutePlanner) Supports(kind OpKind) bool { return kind == OpCollectivePermute }

func (p *CollectivePermutePlanner) Plan(op CollectiveOp, topo *topology.TopologyGraph, opts PlanOptions) (*AlgoPlan, error) {
	if op.Kind != OpCollectivePermute {
		return nil, fmt.Errorf("collective-permute planner only supports %s, got %s", OpCollectivePermute, op.Kind)
	}
	ctx, err := ResolveContext(op, topo, opts)
	if err != nil {
		return nil, err
	}
	chunks := opts.PipelineChunks
	if chunks < 0 {
		return nil, fmt.Errorf("pipeline chunks must be positive, got %d", chunks)
	}
	if chunks == 0 {
		chunks = 1
	}
	plan := ctx.NewPlan(AlgoCollectivePermute)
	plan.Slices = chunks
	plan.Metadata["pair_count"] = fmt.Sprintf("%d", len(op.SourceTargets))
	plan.Metadata["pipeline_chunks"] = fmt.Sprintf("%d", chunks)
	plan.Metadata["bytes_per_pair"] = fmt.Sprintf("%g", ctx.Bytes)
	plan.Metadata["chunk_bytes"] = fmt.Sprintf("%g", ctx.Bytes/float64(chunks))
	type pair struct {
		srcPos int
		dstPos int
		src    int
		dst    int
	}
	pairs := make([]pair, 0, len(op.SourceTargets))
	seen := map[[2]int]bool{}
	identities := 0
	for _, st := range op.SourceTargets {
		src, dst := st[0], st[1]
		if seen[st] {
			return nil, fmt.Errorf("duplicate collective permute source-target pair (%d -> %d)", src, dst)
		}
		seen[st] = true
		srcPos := ctx.RankPosition(src)
		dstPos := ctx.RankPosition(dst)
		if srcPos < 0 || dstPos < 0 {
			return nil, fmt.Errorf("collective permute pair (%d -> %d) references a rank outside the participant list", src, dst)
		}
		if src == dst {
			identities++
			continue
		}
		pairs = append(pairs, pair{srcPos: srcPos, dstPos: dstPos, src: src, dst: dst})
	}
	plan.Metadata["identity_pairs"] = fmt.Sprintf("%d", identities)
	plan.Metadata["transport_pairs"] = fmt.Sprintf("%d", len(pairs))
	plan.Metadata["total_transfer_bytes"] = fmt.Sprintf("%g", ctx.Bytes*float64(len(pairs)))
	if len(pairs) == 0 {
		FinalizePlan(plan)
		plan.Metadata["traffic_model"] = "identity or empty permute requires no network transfers"
		plan.Notes = append(plan.Notes, "collective permute has no non-identity source-target pairs")
		return plan, nil
	}
	chunkBytes := ctx.Bytes / float64(chunks)
	for chunk := 0; chunk < chunks; chunk++ {
		transfers := make([]FlowTransfer, 0, len(pairs))
		for pi, pr := range pairs {
			t := ctx.Flow(PhaseCollectivePermute, "permute-pipeline-send", pr.srcPos, pr.dstPos, chunkBytes, 0)
			t.SliceStart = chunk
			t.SliceCount = 1
			t.SliceIndexBase = 0
			t.Tag = fmt.Sprintf("permute-p%d-c%d", pi, chunk)
			t.Direction = 1
			transfers = append(transfers, t)
		}
		plan.AddRound(PhaseCollectivePermute, transfers)
	}
	FinalizePlan(plan)
	plan.Metadata["traffic_model"] = "per-pair point-to-point pipelines split into chunk stages"
	plan.Notes = append(plan.Notes, fmt.Sprintf("collective permute: %d transport pairs (+%d identity), %d chunks, %d rounds", len(pairs), identities, chunks, len(plan.Rounds)))
	return plan, nil
}

// PlanCollectivePermute is a convenience wrapper for CollectivePermute.
func PlanCollectivePermute(op CollectiveOp, topo *topology.TopologyGraph, opts ...PlanOptions) (*AlgoPlan, error) {
	var o PlanOptions
	if len(opts) > 0 {
		o = opts[0]
	}
	return NewCollectivePermutePlanner().Plan(op, topo, o)
}

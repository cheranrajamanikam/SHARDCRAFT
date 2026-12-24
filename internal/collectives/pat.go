package collectives

import (
	"fmt"
	"strconv"

	"github.com/cheranrajamanikam/shardcraft/internal/topology"
)

// Algorithm identifiers for the PAT family.
const (
	AlgoPAT              = "pat"
	AlgoPATAllReduce     = "pat-allreduce"
	AlgoPATAllGather     = "pat-allgather"
	AlgoPATReduceScatter = "pat-reducescatter"
)

// PATStep is one rank's action in a binomial PAT round. The binomial exchange
// pairs rank r with r ^ Bit and moves a contiguous block of ChunkCount chunks
// beginning at ChunkStart. Step rounds are zero-based within the generated
// schedule.
type PATStep struct {
	Round      int     `json:"round"`
	Phase      string  `json:"phase"`
	Bit        int     `json:"bit"`
	RankPos    int     `json:"rank_pos"`
	PartnerPos int     `json:"partner_pos"`
	ChunkStart int     `json:"chunk_start"`
	ChunkCount int     `json:"chunk_count"`
	Bytes      float64 `json:"bytes"`
	Tag        string  `json:"tag"`
}

// GeneratePATSteps generates the full per-rank binomial schedule. AllGather
// steps run from low to high bits with geometrically growing blocks; the
// ReduceScatter mirror runs high to low with shrinking blocks so a rank never
// overwrites the slice it retains. AllReduce concatenates ReduceScatter then
// AllGather.
func GeneratePATSteps(ranks int, bytes float64, kind OpKind) ([]PATStep, error) {
	if ranks <= 0 {
		return nil, fmt.Errorf("pat requires at least one rank")
	}
	if !IsPowerOfTwo(ranks) {
		return nil, fmt.Errorf("pat requires a power-of-two rank count, got %d", ranks)
	}
	if !finitePositive(bytes) {
		return nil, fmt.Errorf("pat bytes must be positive and finite, got %v", bytes)
	}
	if kind != OpAllReduce && kind != OpAllGather && kind != OpReduceScatter {
		return nil, fmt.Errorf("pat schedule does not support %s", kind)
	}
	L := Log2Int(ranks)
	chunk := bytes / float64(ranks)
	steps := make([]PATStep, 0, 2*L*ranks)
	appendRound := func(phase string, bit int, ag bool, round int) {
		count := bit
		blockBytes := float64(count) * chunk
		for r := 0; r < ranks; r++ {
			partner := r ^ bit
			start := 0
			tag := ""
			if ag {
				start = r & ^(bit - 1)
				tag = fmt.Sprintf("pat-ag-k%d", Log2Int(bit))
			} else {
				start = partner & ^(bit - 1)
				tag = fmt.Sprintf("pat-rs-k%d", Log2Int(bit))
			}
			steps = append(steps, PATStep{
				Round:      round,
				Phase:      phase,
				Bit:        bit,
				RankPos:    r,
				PartnerPos: partner,
				ChunkStart: start,
				ChunkCount: count,
				Bytes:      blockBytes,
				Tag:        tag,
			})
		}
	}
	round := 0
	switch kind {
	case OpAllGather:
		for k := 0; k < L; k++ {
			appendRound(PhaseAllGather, 1<<k, true, round)
			round++
		}
	case OpReduceScatter:
		for k := L - 1; k >= 0; k-- {
			appendRound(PhaseReduceScatter, 1<<k, false, round)
			round++
		}
	case OpAllReduce:
		for k := L - 1; k >= 0; k-- {
			appendRound(PhaseReduceScatter, 1<<k, false, round)
			round++
		}
		for k := 0; k < L; k++ {
			appendRound(PhaseAllGather, 1<<k, true, round)
			round++
		}
	}
	return steps, nil
}

// PATRankRounds returns the number of rounds for a PAT collective kind.
func PATRankRounds(ranks int, kind OpKind) int {
	if ranks <= 1 || !IsPowerOfTwo(ranks) {
		return 0
	}
	l := Log2Int(ranks)
	if kind == OpAllReduce {
		return 2 * l
	}
	return l
}

// PATDoubleBuffer reports whether a PAT schedule avoids in-place clobbering.
// The mirror ReduceScatter only transmits chunks outside the retained slice,
// and AllGather only transmits already-owned blocks, so no extra copy is
// required.
func PATDoubleBuffer() bool { return false }

func resolvePATContext(op CollectiveOp, topo *topology.TopologyGraph, opts PlanOptions, expected OpKind) (*PlanContext, error) {
	if op.Kind != expected {
		return nil, fmt.Errorf("pat planner for %s only supports %s, got %s", expected, expected, op.Kind)
	}
	ctx, err := ResolveContext(op, topo, opts)
	if err != nil {
		return nil, err
	}
	ctx.Op.Reduction = NormalizeReduction(ctx.Op.Reduction)
	if !IsPowerOfTwo(ctx.P) {
		return nil, fmt.Errorf("pat requires a power-of-two rank count, got %d", ctx.P)
	}
	return ctx, nil
}

func patAlgorithm(kind OpKind) string {
	switch kind {
	case OpAllReduce:
		return AlgoPATAllReduce
	case OpAllGather:
		return AlgoPATAllGather
	case OpReduceScatter:
		return AlgoPATReduceScatter
	}
	return AlgoPAT
}

func buildPATPlan(ctx *PlanContext, kind OpKind) *AlgoPlan {
	P := ctx.P
	L := Log2Int(P)
	plan := ctx.NewPlan(patAlgorithm(kind))
	plan.Slices = P
	plan.Channels = 1
	plan.Metadata["schedule"] = "binomial-parallel-aggregated-trees"
	plan.Metadata["log_ranks"] = strconv.Itoa(L)
	plan.Metadata["collective"] = string(kind)
	plan.Metadata["phase_order"] = "reduce-scatter-then-all-gather"
	if kind != OpAllReduce {
		plan.Metadata["phase_order"] = string(kind)
	}
	if P <= 1 {
		FinalizePlan(plan)
		plan.Metadata["traffic_model"] = "single-rank no-op"
		plan.Notes = append(plan.Notes, "single-rank pat collective is a no-op")
		return plan
	}
	steps, err := GeneratePATSteps(P, ctx.Bytes, kind)
	if err != nil {
		// ResolveContext and the power-of-two guard make this unreachable.
		FinalizePlan(plan)
		plan.Notes = append(plan.Notes, err.Error())
		return plan
	}
	byRound := map[int][]FlowTransfer{}
	for _, step := range steps {
		flowKind := "pat-gather-send"
		dir := 1
		if step.Phase == PhaseReduceScatter {
			flowKind = "pat-reduce-send"
		}
		if step.PartnerPos < step.RankPos {
			dir = -1
		}
		t := ctx.Flow(step.Phase, flowKind, step.RankPos, step.PartnerPos, step.Bytes, 0)
		t.SliceStart = step.ChunkStart
		t.SliceCount = step.ChunkCount
		t.SliceIndexBase = 0
		t.Tag = step.Tag
		t.Direction = dir
		byRound[step.Round] = append(byRound[step.Round], t)
	}
	for r := 0; r < PATRankRounds(P, kind); r++ {
		ts := byRound[r]
		if len(ts) == 0 {
			continue
		}
		phase := ts[0].Phase
		plan.AddRound(phase, ts)
	}
	FinalizePlan(plan)
	plan.Metadata["traffic_model"] = "log2(P) rounds with geometric blocks; (P-1)/P*bytes per rank per pass"
	if kind == OpAllReduce {
		plan.Metadata["traffic_model"] = "2*log2(P) rounds; 2*(P-1)/P*bytes per rank"
	}
	plan.Notes = append(plan.Notes, fmt.Sprintf("PAT %s: %d ranks, %d rounds", kind, P, len(plan.Rounds)))
	return plan
}

// PATAllReducePlanner plans PAT AllReduce as a mirror ReduceScatter pass
// followed by an AllGather pass.
type PATAllReducePlanner struct{}

// NewPATAllReducePlanner returns a PAT AllReduce planner.
func NewPATAllReducePlanner() *PATAllReducePlanner { return &PATAllReducePlanner{} }

func (p *PATAllReducePlanner) Name() string { return AlgoPATAllReduce }

func (p *PATAllReducePlanner) SupportedKinds() []OpKind { return []OpKind{OpAllReduce} }

func (p *PATAllReducePlanner) Supports(kind OpKind) bool { return kind == OpAllReduce }

func (p *PATAllReducePlanner) Plan(op CollectiveOp, topo *topology.TopologyGraph, opts PlanOptions) (*AlgoPlan, error) {
	ctx, err := resolvePATContext(op, topo, opts, OpAllReduce)
	if err != nil {
		return nil, err
	}
	return buildPATPlan(ctx, OpAllReduce), nil
}

// PlanPATAllReduce is a convenience wrapper for PAT AllReduce.
func PlanPATAllReduce(op CollectiveOp, topo *topology.TopologyGraph, opts ...PlanOptions) (*AlgoPlan, error) {
	var o PlanOptions
	if len(opts) > 0 {
		o = opts[0]
	}
	return NewPATAllReducePlanner().Plan(op, topo, o)
}

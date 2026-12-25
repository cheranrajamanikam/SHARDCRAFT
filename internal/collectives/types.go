package collectives

import (
	"fmt"
	"math"
	"sort"
	"strings"
)

// OpKind identifies a collective operation planned by this package.
type OpKind string

const (
	OpAllReduce         OpKind = "all_reduce"
	OpAllGather         OpKind = "all_gather"
	OpReduceScatter     OpKind = "reduce_scatter"
	OpAllToAll          OpKind = "all_to_all"
	OpBroadcast         OpKind = "broadcast"
	OpReduce            OpKind = "reduce"
	OpCollectivePermute OpKind = "collective_permute"
)

// IsAllToAll reports whether the kind is an all-to-all family operation.
func (k OpKind) IsAllToAll() bool { return k == OpAllToAll }

// IsAllReduce reports whether the kind reduces and distributes a full buffer.
func (k OpKind) IsAllReduce() bool { return k == OpAllReduce }

// Valid reports whether k is a supported collective kind.
func (k OpKind) Valid() bool {
	switch k {
	case OpAllReduce, OpAllGather, OpReduceScatter, OpAllToAll, OpBroadcast, OpReduce, OpCollectivePermute:
		return true
	}
	return false
}

// ReductionOp is the reduction performed by a collective.
type ReductionOp string

const (
	ReduceSum  ReductionOp = "sum"
	ReduceMax  ReductionOp = "max"
	ReduceMin  ReductionOp = "min"
	ReduceAvg  ReductionOp = "avg"
	ReduceProd ReductionOp = "prod"
)

// NormalizeReduction fills the default reduction (sum).
func NormalizeReduction(r ReductionOp) ReductionOp {
	if r == "" {
		return ReduceSum
	}
	return r
}

// CollectiveOp is the logical operation to be planned on a physical fabric.
type CollectiveOp struct {
	ID            string            `json:"id,omitempty"`
	Kind          OpKind            `json:"kind"`
	Ranks         []int             `json:"ranks,omitempty"`
	Devices       []string          `json:"devices,omitempty"`
	Bytes         float64           `json:"bytes"`
	DType         string            `json:"dtype,omitempty"`
	Reduction     ReductionOp       `json:"reduction,omitempty"`
	Root          int               `json:"root,omitempty"`
	SourceTargets [][2]int          `json:"source_targets,omitempty"`
	Metadata      map[string]string `json:"metadata,omitempty"`
}

// RankCount returns the number of ranks declared on the op.
func (op CollectiveOp) RankCount() int { return len(op.Ranks) }

// FlowTransfer is one point-to-point or multicast transfer inside a round.
type FlowTransfer struct {
	ID             string   `json:"id,omitempty"`
	Round          int      `json:"round"`
	Phase          string   `json:"phase,omitempty"`
	Kind           string   `json:"kind,omitempty"`
	SrcRank        int      `json:"src_rank"`
	DstRank        int      `json:"dst_rank"`
	DstRanks       []int    `json:"dst_ranks,omitempty"`
	SrcDevice      string   `json:"src_device,omitempty"`
	DstDevice      string   `json:"dst_device,omitempty"`
	DstDevices     []string `json:"dst_devices,omitempty"`
	Bytes          float64  `json:"bytes"`
	Links          []string `json:"links,omitempty"`
	Hops           int      `json:"hops,omitempty"`
	LatencyNs      float64  `json:"latency_ns,omitempty"`
	Channel        int      `json:"channel,omitempty"`
	Direction      int      `json:"direction,omitempty"`
	SliceStart     int      `json:"slice_start,omitempty"`
	SliceCount     int      `json:"slice_count,omitempty"`
	SliceIndexBase int      `json:"slice_index_base,omitempty"`
	Tag            string   `json:"tag,omitempty"`
	Multicast      bool     `json:"multicast,omitempty"`
}

// IsMulticast reports whether this flow fans out to several destination ranks.
func (f FlowTransfer) IsMulticast() bool { return f.Multicast || len(f.DstRanks) > 0 }

// Recipients returns the destination ranks of the transfer (one or many).
func (f FlowTransfer) Recipients() []int {
	if len(f.DstRanks) > 0 {
		out := make([]int, len(f.DstRanks))
		copy(out, f.DstRanks)
		return out
	}
	if f.DstRank >= 0 {
		return []int{f.DstRank}
	}
	return nil
}

// StepRound is one synchronized step of an algorithm plan.
type StepRound struct {
	Index     int            `json:"index"`
	Phase     string         `json:"phase,omitempty"`
	Transfers []FlowTransfer `json:"transfers"`
}

// AlgoPlan is the executable step-by-step schedule of a collective algorithm.
type AlgoPlan struct {
	ID               string            `json:"id,omitempty"`
	Algorithm        string            `json:"algorithm"`
	Op               CollectiveOp      `json:"op"`
	Ranks            []int             `json:"ranks"`
	Devices          []string          `json:"devices,omitempty"`
	Rounds           []StepRound       `json:"rounds"`
	Channels         int               `json:"channels,omitempty"`
	Slices           int               `json:"slices,omitempty"`
	Phases           []string          `json:"phases,omitempty"`
	RingOrder        []int             `json:"ring_order,omitempty"`
	BytesPerRankSent float64           `json:"bytes_per_rank_sent"`
	BytesPerRankRecv float64           `json:"bytes_per_rank_recv"`
	PerRankSent      map[int]float64   `json:"per_rank_sent,omitempty"`
	PerRankRecv      map[int]float64   `json:"per_rank_recv,omitempty"`
	TotalBytes       float64           `json:"total_bytes"`
	WireBytes        float64           `json:"wire_bytes"`
	TopologyName     string            `json:"topology_name,omitempty"`
	Metadata         map[string]string `json:"metadata,omitempty"`
	Notes            []string          `json:"notes,omitempty"`
}

// NumRanks returns how many ranks participate in the plan.
func (p *AlgoPlan) NumRanks() int {
	if p == nil {
		return 0
	}
	return len(p.Ranks)
}

// TotalRounds returns the number of step rounds.
func (p *AlgoPlan) TotalRounds() int {
	if p == nil {
		return 0
	}
	return len(p.Rounds)
}

// TransferCount returns the total number of flow transfers across rounds.
func (p *AlgoPlan) TransferCount() int {
	n := 0
	for _, r := range p.Rounds {
		n += len(r.Transfers)
	}
	return n
}

// RankPosition returns the index of rank inside p.Ranks, or -1.
func (p *AlgoPlan) RankPosition(rank int) int {
	if p == nil {
		return -1
	}
	for i, r := range p.Ranks {
		if r == rank {
			return i
		}
	}
	return -1
}

// DeviceForRank returns the device bound to rank, or "".
func (p *AlgoPlan) DeviceForRank(rank int) string {
	pos := p.RankPosition(rank)
	if pos < 0 || pos >= len(p.Devices) {
		return ""
	}
	return p.Devices[pos]
}

// SentBy returns bytes sent by rank according to the finalized totals.
func (p *AlgoPlan) SentBy(rank int) float64 {
	if p == nil {
		return 0
	}
	return p.PerRankSent[rank]
}

// RecvBy returns bytes received by rank according to the finalized totals.
func (p *AlgoPlan) RecvBy(rank int) float64 {
	if p == nil {
		return 0
	}
	return p.PerRankRecv[rank]
}

// AddRound appends a round of transfers (round index is assigned here).
func (p *AlgoPlan) AddRound(phase string, transfers []FlowTransfer) {
	idx := len(p.Rounds)
	if len(transfers) == 0 {
		return
	}
	out := make([]FlowTransfer, len(transfers))
	for i, t := range transfers {
		t.Round = idx
		out[i] = t
	}
	p.Rounds = append(p.Rounds, StepRound{Index: idx, Phase: phase, Transfers: out})
}

// FinalizePlan assigns indices and flow IDs, computes byte totals, and
// collects the ordered phase list.
func FinalizePlan(p *AlgoPlan) {
	if p == nil {
		return
	}
	if p.ID == "" {
		prefix := p.Algorithm
		if prefix == "" {
			prefix = "plan"
		}
		p.ID = prefix + "-" + string(p.Op.Kind)
	}
	sent := make(map[int]float64)
	recv := make(map[int]float64)
	for i := range p.Ranks {
		sent[p.Ranks[i]] = 0
		recv[p.Ranks[i]] = 0
	}
	phases := make([]string, 0, 4)
	seenPhase := map[string]bool{}
	total := 0.0
	wire := 0.0
	for ri := range p.Rounds {
		r := &p.Rounds[ri]
		r.Index = ri
		if r.Phase != "" && !seenPhase[r.Phase] {
			seenPhase[r.Phase] = true
			phases = append(phases, r.Phase)
		}
		for fi := range r.Transfers {
			t := &r.Transfers[fi]
			t.Round = ri
			if t.ID == "" {
				prefix := p.ID
				if prefix == "" {
					prefix = "flow"
				}
				t.ID = fmt.Sprintf("%s-r%03d-f%03d", prefix, ri, fi)
			}
			total += t.Bytes
			recs := t.Recipients()
			fanout := len(recs)
			if fanout == 0 {
				fanout = 1
			}
			wire += t.Bytes * float64(fanout)
			if !t.Multicast {
				if _, ok := sent[t.SrcRank]; ok {
					sent[t.SrcRank] += t.Bytes
				}
			}
			if t.Multicast {
				for _, rk := range t.DstRanks {
					if _, ok := recv[rk]; ok {
						recv[rk] += t.Bytes
					}
				}
			} else if t.DstRank >= 0 {
				if _, ok := recv[t.DstRank]; ok {
					recv[t.DstRank] += t.Bytes
				}
			}
		}
	}
	p.Phases = phases
	p.PerRankSent = sent
	p.PerRankRecv = recv
	p.TotalBytes = total
	p.WireBytes = wire
	p.BytesPerRankSent = 0
	p.BytesPerRankRecv = 0
	for _, v := range sent {
		if v > p.BytesPerRankSent {
			p.BytesPerRankSent = v
		}
	}
	for _, v := range recv {
		if v > p.BytesPerRankRecv {
			p.BytesPerRankRecv = v
		}
	}
}

// ClonePlan returns a deep copy of p.
func ClonePlan(p *AlgoPlan) *AlgoPlan {
	if p == nil {
		return nil
	}
	out := *p
	out.Ranks = append([]int(nil), p.Ranks...)
	out.Devices = append([]string(nil), p.Devices...)
	out.Phases = append([]string(nil), p.Phases...)
	out.RingOrder = append([]int(nil), p.RingOrder...)
	out.Notes = append([]string(nil), p.Notes...)
	out.Rounds = make([]StepRound, len(p.Rounds))
	for i, r := range p.Rounds {
		nr := StepRound{Index: r.Index, Phase: r.Phase, Transfers: make([]FlowTransfer, len(r.Transfers))}
		for j, t := range r.Transfers {
			nt := t
			nt.DstRanks = append([]int(nil), t.DstRanks...)
			nt.DstDevices = append([]string(nil), t.DstDevices...)
			nt.Links = append([]string(nil), t.Links...)
			nr.Transfers[j] = nt
		}
		out.Rounds[i] = nr
	}
	if p.Metadata != nil {
		out.Metadata = make(map[string]string, len(p.Metadata))
		for k, v := range p.Metadata {
			out.Metadata[k] = v
		}
	}
	if p.PerRankSent != nil {
		out.PerRankSent = make(map[int]float64, len(p.PerRankSent))
		for k, v := range p.PerRankSent {
			out.PerRankSent[k] = v
		}
	}
	if p.PerRankRecv != nil {
		out.PerRankRecv = make(map[int]float64, len(p.PerRankRecv))
		for k, v := range p.PerRankRecv {
			out.PerRankRecv[k] = v
		}
	}
	return &out
}

// PlanSummary returns a compact human-readable plan description.
func PlanSummary(p *AlgoPlan) string {
	if p == nil {
		return "<nil plan>"
	}
	return fmt.Sprintf("%s %s ranks=%d rounds=%d transfers=%d bytes=%.0f total=%.0f",
		p.Algorithm, p.Op.Kind, len(p.Ranks), len(p.Rounds), p.TransferCount(), p.Op.Bytes, p.TotalBytes)
}

// SortedRanks returns a sorted copy of ranks.
func SortedRanks(ranks []int) []int {
	out := append([]int(nil), ranks...)
	sort.Ints(out)
	return out
}

// IsPowerOfTwo reports whether n is a positive power of two.
func IsPowerOfTwo(n int) bool { return n > 0 && n&(n-1) == 0 }

// NextPowerOfTwo returns the smallest power of two >= n (1 for n <= 1).
func NextPowerOfTwo(n int) int {
	if n <= 1 {
		return 1
	}
	p := 1
	for p < n {
		p <<= 1
	}
	return p
}

// Log2Int returns log2(n) for positive powers of two.
func Log2Int(n int) int {
	k := 0
	for n > 1 {
		n >>= 1
		k++
	}
	return k
}

func finitePositive(v float64) bool {
	return v > 0 && !math.IsNaN(v) && !math.IsInf(v, 0)
}

func normalizePhase(s string) string { return strings.ToLower(strings.TrimSpace(s)) }

// ValidatePlanBasics checks structural invariants shared by all planners.
func ValidatePlanBasics(p *AlgoPlan) error {
	if p == nil {
		return fmt.Errorf("nil plan")
	}
	if p.Algorithm == "" {
		return fmt.Errorf("plan has empty algorithm")
	}
	if !p.Op.Kind.Valid() {
		return fmt.Errorf("plan has invalid op kind %q", p.Op.Kind)
	}
	if len(p.Ranks) == 0 {
		return fmt.Errorf("plan has no ranks")
	}
	seen := map[int]bool{}
	for _, r := range p.Ranks {
		if r < 0 {
			return fmt.Errorf("negative rank %d", r)
		}
		if seen[r] {
			return fmt.Errorf("duplicate rank %d", r)
		}
		seen[r] = true
	}
	for _, r := range p.Rounds {
		for _, t := range r.Transfers {
			if !finitePositive(t.Bytes) {
				return fmt.Errorf("flow %s has invalid bytes %v", t.ID, t.Bytes)
			}
			if t.SrcRank >= 0 && !seen[t.SrcRank] {
				return fmt.Errorf("flow %s has unknown source rank %d", t.ID, t.SrcRank)
			}
			for _, dst := range t.Recipients() {
				if !seen[dst] {
					return fmt.Errorf("flow %s has unknown destination rank %d", t.ID, dst)
				}
			}
		}
	}
	return nil
}

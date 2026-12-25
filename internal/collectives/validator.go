package collectives

import (
	"fmt"
	"math"
	"strings"
)

// ValidationOptions tunes step-level plan validation.
type ValidationOptions struct {
	// Tolerance is the relative tolerance used for floating-point byte
	// equality checks. Zero selects the default 1e-6.
	Tolerance float64
	// SkipCompletion disables algorithm-specific completion checks while
	// retaining structural and flow-conservation checks.
	SkipCompletion bool
}

// ValidationReport is the result of inspecting a collective plan.
type ValidationReport struct {
	Valid            bool            `json:"valid"`
	Tolerance        float64         `json:"tolerance"`
	PlanID           string          `json:"plan_id"`
	Algorithm        string          `json:"algorithm"`
	Kind             OpKind          `json:"kind"`
	Rounds           int             `json:"rounds"`
	Transfers        int             `json:"transfers"`
	TotalBytes       float64         `json:"total_bytes"`
	WireBytes        float64         `json:"wire_bytes"`
	BytesPerRankSent float64         `json:"bytes_per_rank_sent"`
	BytesPerRankRecv float64         `json:"bytes_per_rank_recv"`
	SentByRank       map[int]float64 `json:"sent_by_rank"`
	RecvByRank       map[int]float64 `json:"recv_by_rank"`
	Errors           []string        `json:"errors,omitempty"`
	Warnings         []string        `json:"warnings,omitempty"`
}

// Err returns a single error summarizing all validation failures, or nil.
func (r *ValidationReport) Err() error {
	if r == nil || r.Valid {
		return nil
	}
	return fmt.Errorf("collective plan validation failed: %s", strings.Join(r.Errors, "; "))
}

// ValidatePlanDetailed checks round sequencing, flow IDs, per-link byte
// conservation, cached plan totals, and algorithm completion invariants.
func ValidatePlanDetailed(plan *AlgoPlan, options ...ValidationOptions) *ValidationReport {
	rep := &ValidationReport{
		Valid:      true,
		SentByRank: map[int]float64{},
		RecvByRank: map[int]float64{},
	}
	if len(options) > 0 {
		rep.Tolerance = options[0].Tolerance
	}
	if rep.Tolerance <= 0 {
		rep.Tolerance = 1e-6
	}
	addErr := func(format string, args ...any) {
		rep.Valid = false
		rep.Errors = append(rep.Errors, fmt.Sprintf(format, args...))
	}
	addWarn := func(format string, args ...any) {
		rep.Warnings = append(rep.Warnings, fmt.Sprintf(format, args...))
	}
	if plan == nil {
		addErr("nil plan")
		return rep
	}
	rep.PlanID = plan.ID
	rep.Algorithm = plan.Algorithm
	rep.Kind = plan.Op.Kind
	rep.Rounds = len(plan.Rounds)
	if err := ValidatePlanBasics(plan); err != nil {
		addErr("%v", err)
		return rep
	}
	for _, r := range plan.Ranks {
		rep.SentByRank[r] = 0
		rep.RecvByRank[r] = 0
	}
	seenIDs := map[string]bool{}
	pairBytes := map[[2]int]float64{}
	total, wire := 0.0, 0.0
	transfers := 0
	for ri, r := range plan.Rounds {
		if r.Index != ri {
			addErr("round %d has index %d", ri, r.Index)
		}
		if len(r.Transfers) == 0 {
			addErr("round %d has no transfers", ri)
			continue
		}
		for ti, t := range r.Transfers {
			transfers++
			if t.ID == "" {
				addErr("round %d transfer %d has empty ID", ri, ti)
			} else if seenIDs[t.ID] {
				addErr("duplicate flow ID %q", t.ID)
			} else {
				seenIDs[t.ID] = true
			}
			if t.Round != ri {
				addErr("flow %s has round %d, want %d", t.ID, t.Round, ri)
			}
			if t.Phase != "" && r.Phase != "" && t.Phase != r.Phase {
				addErr("flow %s phase %q does not match round phase %q", t.ID, t.Phase, r.Phase)
			}
			if !finitePositive(t.Bytes) {
				addErr("flow %s has non-positive or non-finite bytes %v", t.ID, t.Bytes)
				continue
			}
			recs := t.Recipients()
			if t.Multicast {
				if len(recs) == 0 {
					addErr("multicast flow %s has no recipients", t.ID)
				}
				if len(t.DstDevices) > 0 && len(t.DstDevices) != len(recs) {
					addErr("multicast flow %s has %d devices for %d rank recipients", t.ID, len(t.DstDevices), len(recs))
				}
				for _, dst := range recs {
					if dst == t.SrcRank && t.SrcRank >= 0 {
						addErr("flow %s sends from rank %d to itself", t.ID, t.SrcRank)
					}
				}
			} else if t.SrcRank >= 0 && t.DstRank == t.SrcRank {
				addErr("flow %s sends from rank %d to itself", t.ID, t.SrcRank)
			}
			if t.SliceCount > 0 && plan.Slices > 0 && t.SliceStart >= 0 {
				if t.SliceStart+t.SliceCount > plan.Slices {
					addErr("flow %s slice [%d,%d) exceeds plan slice count %d", t.ID, t.SliceStart, t.SliceStart+t.SliceCount, plan.Slices)
				}
			}
			total += t.Bytes
			fanout := len(recs)
			if fanout == 0 {
				fanout = 1
			}
			wire += t.Bytes * float64(fanout)
			if t.SrcRank >= 0 {
				rep.SentByRank[t.SrcRank] += t.Bytes
			}
			if t.Multicast {
				for _, dst := range recs {
					rep.RecvByRank[dst] += t.Bytes
				}
			} else if t.DstRank >= 0 {
				rep.RecvByRank[t.DstRank] += t.Bytes
				if t.SrcRank >= 0 {
					pairBytes[[2]int{t.SrcRank, t.DstRank}] += t.Bytes
				}
			}
		}
	}
	rep.Transfers = transfers
	rep.TotalBytes = total
	rep.WireBytes = wire
	tol := rep.Tolerance
	near := func(a, b float64) bool {
		return math.Abs(a-b) <= tol*math.Max(1, math.Max(math.Abs(a), math.Abs(b)))
	}
	if !near(plan.TotalBytes, total) {
		addErr("cached TotalBytes %v differs from recomputed %v", plan.TotalBytes, total)
	}
	if !near(plan.WireBytes, wire) {
		addErr("cached WireBytes %v differs from recomputed %v", plan.WireBytes, wire)
	}
	for r, v := range plan.PerRankSent {
		if !near(v, rep.SentByRank[r]) {
			addErr("cached sent bytes for rank %d (%v) differ from recomputed %v", r, v, rep.SentByRank[r])
		}
	}
	for r, v := range plan.PerRankRecv {
		if !near(v, rep.RecvByRank[r]) {
			addErr("cached recv bytes for rank %d (%v) differ from recomputed %v", r, v, rep.RecvByRank[r])
		}
	}
	maxSent, maxRecv := 0.0, 0.0
	sumSent, sumRecv := 0.0, 0.0
	for _, v := range rep.SentByRank {
		sumSent += v
		if v > maxSent {
			maxSent = v
		}
	}
	for _, v := range rep.RecvByRank {
		sumRecv += v
		if v > maxRecv {
			maxRecv = v
		}
	}
	rep.BytesPerRankSent = maxSent
	rep.BytesPerRankRecv = maxRecv
	if !near(plan.BytesPerRankSent, maxSent) {
		addErr("cached BytesPerRankSent %v differs from recomputed %v", plan.BytesPerRankSent, maxSent)
	}
	if !near(plan.BytesPerRankRecv, maxRecv) {
		addErr("cached BytesPerRankRecv %v differs from recomputed %v", plan.BytesPerRankRecv, maxRecv)
	}
	if !near(sumSent, sumRecv) {
		addErr("flow byte conservation violated: ranks sent %v but received %v", sumSent, sumRecv)
	}
	demandSkew := plan.Metadata["demand_matrix"] == "true"
	if !demandSkew && plan.Op.Kind != OpCollectivePermute {
		for _, r := range plan.Ranks {
			if !near(rep.SentByRank[r], rep.RecvByRank[r]) {
				addErr("rank %d sent %v bytes but received %v", r, rep.SentByRank[r], rep.RecvByRank[r])
			}
		}
	}
	if plan.Metadata["link_disjoint"] == "false" {
		addWarn("double binary tree routes share physical links")
	}
	if !optionsFirst(options).SkipCompletion {
		validateCompletion(plan, rep, pairBytes, tol, addErr)
	}
	return rep
}

func optionsFirst(options []ValidationOptions) ValidationOptions {
	if len(options) > 0 {
		return options[0]
	}
	return ValidationOptions{}
}

func validateCompletion(plan *AlgoPlan, rep *ValidationReport, pairBytes map[[2]int]float64, tol float64, addErr func(string, ...any)) {
	P := len(plan.Ranks)
	B := plan.Op.Bytes
	if P <= 1 {
		return
	}
	nearGE := func(actual, want float64) bool {
		return actual >= want-tol*math.Max(1, want)
	}
	switch plan.Op.Kind {
	case OpAllReduce:
		for _, r := range plan.Ranks {
			if !nearGE(rep.SentByRank[r], B) {
				addErr("AllReduce rank %d sent %v bytes, below the one-copy minimum %v", r, rep.SentByRank[r], B)
			}
			if !nearGE(rep.RecvByRank[r], B) {
				addErr("AllReduce rank %d received %v bytes, below the one-copy minimum %v", r, rep.RecvByRank[r], B)
			}
		}
	case OpAllGather:
		want := B * float64(P-1) / float64(P)
		for _, r := range plan.Ranks {
			if !nearGE(rep.RecvByRank[r], want) {
				addErr("AllGather rank %d received %v bytes, below expected %v", r, rep.RecvByRank[r], want)
			}
		}
	case OpReduceScatter:
		want := B * float64(P-1) / float64(P)
		for _, r := range plan.Ranks {
			if !nearGE(rep.SentByRank[r], want) {
				addErr("ReduceScatter rank %d sent %v bytes, below expected %v", r, rep.SentByRank[r], want)
			}
		}
	case OpAllToAll:
		if plan.Metadata["demand_matrix"] == "true" {
			return
		}
		want := B * float64(P-1) / float64(P)
		for _, r := range plan.Ranks {
			if !nearGE(rep.SentByRank[r], want) {
				addErr("AllToAll rank %d sent %v bytes, below expected %v", r, rep.SentByRank[r], want)
			}
			if !nearGE(rep.RecvByRank[r], want) {
				addErr("AllToAll rank %d received %v bytes, below expected %v", r, rep.RecvByRank[r], want)
			}
		}
	case OpCollectivePermute:
		for _, st := range plan.Op.SourceTargets {
			if st[0] == st[1] {
				continue
			}
			if got := pairBytes[[2]int{st[0], st[1]}]; !nearGE(got, B) {
				addErr("CollectivePermute pair (%d -> %d) delivered %v bytes, want %v", st[0], st[1], got, B)
			}
		}
	}
}

// ValidatePlan checks a plan and returns an aggregated error on failure.
func ValidatePlan(plan *AlgoPlan, options ...ValidationOptions) error {
	return ValidatePlanDetailed(plan, options...).Err()
}

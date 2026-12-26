package collectives

import (
	"fmt"
	"math"
	"math/rand"
	"testing"
	"testing/quick"

	"github.com/cheranrajamanikam/shardcraft/internal/topology"
)

type conservationFixture struct {
	name string
	topo *topology.TopologyGraph
}

func conservationTopologies(t *testing.T) []conservationFixture {
	t.Helper()
	fixtures := make([]conservationFixture, 0, len(topology.PresetNames())+2)
	for _, name := range topology.PresetNames() {
		topo, err := topology.BuildPreset(name)
		if err != nil {
			t.Fatalf("BuildPreset(%s): %v", name, err)
		}
		fixtures = append(fixtures, conservationFixture{name: name, topo: topo})
	}
	fixtures = append(fixtures,
		conservationFixture{name: "custom-line-16", topo: lineTestTopology(16)},
		conservationFixture{name: "custom-multirack-3x4", topo: smallMultiRackTopology(3, 4)},
	)
	return fixtures
}

func positiveMod(v, n int) int {
	if n <= 0 {
		return 0
	}
	m := v % n
	if m < 0 {
		m += n
	}
	return m
}

func trafficNear(a, b float64) bool {
	scale := math.Max(1, math.Max(math.Abs(a), math.Abs(b)))
	return math.Abs(a-b) <= 1e-6*scale
}

// verifyTrafficConservation independently recomputes every byte counter from
// the plan's individual flow transfers and checks that it matches both the
// cached plan totals and the link-level aggregation.
func verifyTrafficConservation(topo *topology.TopologyGraph, op CollectiveOp, plan *AlgoPlan) error {
	if plan == nil {
		return fmt.Errorf("planner returned nil plan")
	}
	if rep := ValidatePlanDetailed(plan); !rep.Valid {
		return fmt.Errorf("ValidatePlanDetailed rejected plan: %v", rep.Err())
	}
	if plan.ID == "" {
		return fmt.Errorf("plan has an empty ID")
	}
	if plan.Algorithm == "" {
		return fmt.Errorf("plan has an empty algorithm")
	}
	if plan.Op.Kind != op.Kind {
		return fmt.Errorf("plan op kind = %q, want %q", plan.Op.Kind, op.Kind)
	}
	demandSkew := plan.Metadata["demand_matrix"] == "true"
	if !demandSkew && plan.Op.Bytes != op.Bytes {
		return fmt.Errorf("plan op bytes = %v, want %v", plan.Op.Bytes, op.Bytes)
	}

	rankSet := make(map[int]bool, len(op.Ranks))
	for _, r := range op.Ranks {
		rankSet[r] = true
	}
	if len(plan.Ranks) != len(rankSet) {
		return fmt.Errorf("plan ranks = %d, want %d", len(plan.Ranks), len(rankSet))
	}
	planRankSet := make(map[int]bool, len(plan.Ranks))
	for _, r := range plan.Ranks {
		if !rankSet[r] {
			return fmt.Errorf("plan contains rank %d outside the op rank set", r)
		}
		if planRankSet[r] {
			return fmt.Errorf("plan contains duplicate rank %d", r)
		}
		planRankSet[r] = true
	}
	if len(op.Devices) != len(plan.Ranks) {
		return fmt.Errorf("op has %d devices for %d plan ranks", len(op.Devices), len(plan.Ranks))
	}
	for i, r := range plan.Ranks {
		if got := plan.DeviceForRank(r); got != op.Devices[i] {
			return fmt.Errorf("plan device for rank %d = %q, want %q", r, got, op.Devices[i])
		}
	}

	sent := make(map[int]float64, len(plan.Ranks))
	recv := make(map[int]float64, len(plan.Ranks))
	for _, r := range plan.Ranks {
		sent[r] = 0
		recv[r] = 0
	}
	seenFlowIDs := make(map[string]bool)
	totalBytes, wireBytes := 0.0, 0.0
	transfers := 0
	unroutedFlows := 0
	linkBytes := map[string]float64{}
	linkFlows := map[string]int{}

	for ri, round := range plan.Rounds {
		if round.Index != ri {
			return fmt.Errorf("round %d has mismatched index %d", ri, round.Index)
		}
		if len(round.Transfers) == 0 {
			return fmt.Errorf("round %d has no transfers", ri)
		}
		for ti, f := range round.Transfers {
			transfers++
			label := fmt.Sprintf("round %d transfer %d (%s)", ri, ti, f.ID)
			if f.ID == "" {
				return fmt.Errorf("%s has an empty flow ID", label)
			}
			if seenFlowIDs[f.ID] {
				return fmt.Errorf("duplicate flow ID %q", f.ID)
			}
			seenFlowIDs[f.ID] = true
			if f.Round != ri {
				return fmt.Errorf("%s carries round %d", label, f.Round)
			}
			if !finitePositive(f.Bytes) {
				return fmt.Errorf("%s has non-positive or non-finite bytes %v", label, f.Bytes)
			}
			if f.SrcRank >= 0 && !planRankSet[f.SrcRank] {
				return fmt.Errorf("%s sources from unknown rank %d", label, f.SrcRank)
			}
			if f.Multicast && f.SrcRank >= 0 {
				return fmt.Errorf("%s multicast flow carries a rank source %d", label, f.SrcRank)
			}
			recipients := f.Recipients()
			if f.Multicast {
				if len(recipients) == 0 {
					return fmt.Errorf("%s multicast flow has no recipients", label)
				}
				if len(f.DstDevices) > 0 && len(f.DstDevices) != len(recipients) {
					return fmt.Errorf("%s lists %d recipient devices for %d ranks", label, len(f.DstDevices), len(recipients))
				}
			} else if f.DstRank < 0 && !f.IsMulticast() {
				// Sender-side flows to a switch or NIC have no rank recipient.
				recipients = nil
			}
			fanout := len(recipients)
			if fanout == 0 {
				fanout = 1
			}
			totalBytes += f.Bytes
			wireBytes += f.Bytes * float64(fanout)

			if !f.Multicast && f.SrcRank >= 0 {
				if !planRankSet[f.SrcRank] {
					return fmt.Errorf("%s sender rank %d is not in the plan", label, f.SrcRank)
				}
				sent[f.SrcRank] += f.Bytes
			}
			if f.Multicast {
				for _, dst := range f.DstRanks {
					if !planRankSet[dst] {
						return fmt.Errorf("%s multicast recipient rank %d is not in the plan", label, dst)
					}
					if dst == f.SrcRank {
						return fmt.Errorf("%s multicast sends rank %d to itself", label, dst)
					}
					recv[dst] += f.Bytes
				}
			} else if f.DstRank >= 0 {
				if !planRankSet[f.DstRank] {
					return fmt.Errorf("%s destination rank %d is not in the plan", label, f.DstRank)
				}
				if f.DstRank == f.SrcRank {
					return fmt.Errorf("%s sends rank %d to itself", label, f.SrcRank)
				}
				recv[f.DstRank] += f.Bytes
			}

			if len(f.Links) == 0 {
				unroutedFlows++
			} else {
				for _, lid := range f.Links {
					if lid == "" {
						continue
					}
					linkBytes[lid] += f.Bytes
					linkFlows[lid]++
				}
			}
		}
	}

	if transfers != plan.TransferCount() {
		return fmt.Errorf("counted %d transfers, plan.TransferCount() = %d", transfers, plan.TransferCount())
	}
	if !trafficNear(plan.TotalBytes, totalBytes) {
		return fmt.Errorf("cached TotalBytes %v differs from recomputed %v", plan.TotalBytes, totalBytes)
	}
	if demandSkew && !trafficNear(plan.Op.Bytes, totalBytes) {
		return fmt.Errorf("demand plan op bytes %v differs from network bytes %v", plan.Op.Bytes, totalBytes)
	}
	if !trafficNear(plan.WireBytes, wireBytes) {
		return fmt.Errorf("cached WireBytes %v differs from recomputed %v", plan.WireBytes, wireBytes)
	}
	if wireBytes < totalBytes && !trafficNear(wireBytes, totalBytes) {
		return fmt.Errorf("wire bytes %v below flow bytes %v", wireBytes, totalBytes)
	}

	if len(plan.PerRankSent) != len(plan.Ranks) {
		return fmt.Errorf("PerRankSent has %d entries for %d ranks", len(plan.PerRankSent), len(plan.Ranks))
	}
	if len(plan.PerRankRecv) != len(plan.Ranks) {
		return fmt.Errorf("PerRankRecv has %d entries for %d ranks", len(plan.PerRankRecv), len(plan.Ranks))
	}
	sumSent, sumRecv := 0.0, 0.0
	maxSent, maxRecv := 0.0, 0.0
	for _, r := range plan.Ranks {
		gotSent, ok := plan.PerRankSent[r]
		if !ok {
			return fmt.Errorf("PerRankSent is missing rank %d", r)
		}
		if !trafficNear(gotSent, sent[r]) {
			return fmt.Errorf("rank %d cached sent bytes %v differ from recomputed %v", r, gotSent, sent[r])
		}
		gotRecv, ok := plan.PerRankRecv[r]
		if !ok {
			return fmt.Errorf("PerRankRecv is missing rank %d", r)
		}
		if !trafficNear(gotRecv, recv[r]) {
			return fmt.Errorf("rank %d cached recv bytes %v differ from recomputed %v", r, gotRecv, recv[r])
		}
		if sent[r] <= 0 {
			return fmt.Errorf("rank %d sent no traffic in a %s plan", r, plan.Op.Kind)
		}
		if recv[r] <= 0 {
			return fmt.Errorf("rank %d received no traffic in a %s plan", r, plan.Op.Kind)
		}
		sumSent += sent[r]
		sumRecv += recv[r]
		if sent[r] > maxSent {
			maxSent = sent[r]
		}
		if recv[r] > maxRecv {
			maxRecv = recv[r]
		}
	}
	if !trafficNear(sumSent, sumRecv) {
		return fmt.Errorf("global flow conservation violated: total sent %v != total received %v", sumSent, sumRecv)
	}
	if !trafficNear(plan.BytesPerRankSent, maxSent) {
		return fmt.Errorf("cached BytesPerRankSent %v differs from max recomputed %v", plan.BytesPerRankSent, maxSent)
	}
	if !trafficNear(plan.BytesPerRankRecv, maxRecv) {
		return fmt.Errorf("cached BytesPerRankRecv %v differs from max recomputed %v", plan.BytesPerRankRecv, maxRecv)
	}
	demandSkew = plan.Metadata["demand_matrix"] == "true"
	if !demandSkew && plan.Op.Kind != OpCollectivePermute {
		for _, r := range plan.Ranks {
			if !trafficNear(sent[r], recv[r]) {
				return fmt.Errorf("rank %d flow conservation violated: sent %v != received %v", r, sent[r], recv[r])
			}
		}
	}

	agg := AggregatePlanLinks(plan, topo)
	if agg == nil {
		return fmt.Errorf("AggregatePlanLinks returned nil")
	}
	if !trafficNear(agg.TotalFlowBytes, totalBytes) {
		return fmt.Errorf("aggregated flow bytes %v differ from recomputed %v", agg.TotalFlowBytes, totalBytes)
	}
	hopTransfers := 0
	hopBytes := 0.0
	for _, entry := range agg.HopHistogram {
		if entry.Transfers <= 0 {
			return fmt.Errorf("hop histogram entry with %d transfers at %d hops", entry.Transfers, entry.Hops)
		}
		hopTransfers += entry.Transfers
		hopBytes += entry.Bytes
	}
	if hopTransfers != transfers {
		return fmt.Errorf("hop histogram accounts for %d transfers, want %d", hopTransfers, transfers)
	}
	if !trafficNear(hopBytes, totalBytes) {
		return fmt.Errorf("hop histogram bytes %v differ from recomputed %v", hopBytes, totalBytes)
	}
	if agg.UnroutedFlows != unroutedFlows {
		return fmt.Errorf("aggregated unrouted flows = %d, want %d", agg.UnroutedFlows, unroutedFlows)
	}
	if len(agg.Links) != len(linkBytes) {
		return fmt.Errorf("aggregated %d links, want %d", len(agg.Links), len(linkBytes))
	}
	expectedLinkBytes := 0.0
	for lid, wantBytes := range linkBytes {
		load := agg.Links[lid]
		if load == nil {
			return fmt.Errorf("aggregation is missing link %s", lid)
		}
		if !trafficNear(load.Bytes, wantBytes) {
			return fmt.Errorf("link %s aggregated %v bytes, want %v", lid, load.Bytes, wantBytes)
		}
		if load.Flows != linkFlows[lid] {
			return fmt.Errorf("link %s aggregated %d flows, want %d", lid, load.Flows, linkFlows[lid])
		}
		if load.Bytes <= 0 || load.Flows <= 0 {
			return fmt.Errorf("link %s has non-positive aggregated load: %+v", lid, load)
		}
		if load.ActiveRounds <= 0 || load.ActiveRounds > len(plan.Rounds) {
			return fmt.Errorf("link %s active rounds = %d, want 1..%d", lid, load.ActiveRounds, len(plan.Rounds))
		}
		if load.PeakRoundBytes <= 0 || load.PeakRoundBytes > load.Bytes+toleranceFor(load.Bytes) {
			return fmt.Errorf("link %s peak round bytes %v invalid for total %v", lid, load.PeakRoundBytes, load.Bytes)
		}
		if topo != nil {
			if pl := topo.Link(lid); pl != nil && pl.BandwidthGBs > 0 {
				wantLoadNs := load.Bytes / pl.BandwidthGBs
				if !trafficNear(load.LoadNs, wantLoadNs) {
					return fmt.Errorf("link %s load ns %v differs from expected %v", lid, load.LoadNs, wantLoadNs)
				}
			}
		}
		expectedLinkBytes += load.Bytes
	}
	if !trafficNear(agg.TotalLinkBytes, expectedLinkBytes) {
		return fmt.Errorf("total link bytes %v differ from summed links %v", agg.TotalLinkBytes, expectedLinkBytes)
	}
	if len(agg.OrderedLinks) != len(agg.Links) {
		return fmt.Errorf("ordered links = %d, map links = %d", len(agg.OrderedLinks), len(agg.Links))
	}
	orderedBytes := 0.0
	for i, l := range agg.OrderedLinks {
		orderedBytes += l.Bytes
		if i > 0 {
			prev := agg.OrderedLinks[i-1]
			if l.Bytes > prev.Bytes+toleranceFor(prev.Bytes) {
				return fmt.Errorf("ordered links not sorted by bytes at index %d", i)
			}
			if trafficNear(l.Bytes, prev.Bytes) && l.LoadNs > prev.LoadNs+toleranceFor(prev.LoadNs) {
				return fmt.Errorf("ordered links not sorted by load at index %d", i)
			}
			if trafficNear(l.Bytes, prev.Bytes) && trafficNear(l.LoadNs, prev.LoadNs) && l.LinkID < prev.LinkID {
				return fmt.Errorf("ordered links not sorted by ID at index %d", i)
			}
		}
	}
	if !trafficNear(orderedBytes, agg.TotalLinkBytes) {
		return fmt.Errorf("ordered link bytes %v differ from total %v", orderedBytes, agg.TotalLinkBytes)
	}
	if len(agg.OrderedLinks) > 0 {
		first := agg.OrderedLinks[0]
		if agg.HottestLink != first.LinkID {
			return fmt.Errorf("hottest link = %q, want %q", agg.HottestLink, first.LinkID)
		}
		if !trafficNear(agg.MaxLinkBytes, first.Bytes) {
			return fmt.Errorf("max link bytes %v differs from hottest %v", agg.MaxLinkBytes, first.Bytes)
		}
	}
	if len(agg.OrderedLinks) > 1 {
		if !trafficNear(agg.MeanLinkBytes, agg.TotalLinkBytes/float64(len(agg.OrderedLinks))) {
			return fmt.Errorf("mean link bytes %v differs from total/count", agg.MeanLinkBytes)
		}
	}
	congested := 0
	for _, l := range agg.Links {
		if l.Congested {
			congested++
			if l.MeanRatio < DefaultHotSpotRatio {
				return fmt.Errorf("link %s marked congested with ratio %v", l.LinkID, l.MeanRatio)
			}
		} else if l.MeanRatio >= DefaultHotSpotRatio {
			return fmt.Errorf("link %s not marked congested at ratio %v", l.LinkID, l.MeanRatio)
		}
	}
	if congested != agg.CongestedLinks {
		return fmt.Errorf("congested link count = %d, want %d", agg.CongestedLinks, congested)
	}
	hist := HopCountHistogram(plan)
	if len(hist) != len(agg.HopHistogram) {
		return fmt.Errorf("HopCountHistogram returned %d buckets, want %d", len(hist), len(agg.HopHistogram))
	}
	for i := range hist {
		if hist[i] != agg.HopHistogram[i] {
			return fmt.Errorf("HopCountHistogram bucket %d = %+v, want %+v", i, hist[i], agg.HopHistogram[i])
		}
	}
	return nil
}

func toleranceFor(v float64) float64 {
	return 1e-6 * math.Max(1, math.Abs(v))
}

// TestTrafficConservationPropertyAcrossTopologies is a property-based test:
// for randomly selected fabric, rank count, rank subset, payload size, and
// collective planner/kind, every emitted plan must conserve traffic across
// ranks, links, hops, cached totals, and symmetry constraints.
func TestTrafficConservationPropertyAcrossTopologies(t *testing.T) {
	fixtures := conservationTopologies(t)
	allPlanners := AllPlanners()
	rankChoices := []int{2, 3, 4, 5, 6, 7, 8, 9, 12}

	plannedByPlanner := map[string]int{}
	plannedByTopology := map[string]int{}
	plannedByKind := map[OpKind]int{}
	skippedUnsupported := map[string]int{}
	planned := 0

	var detail string
	property := func(topoSel, rankSel, plannerSel, kindSel, offsetSel, shiftSel int, rawBytes float64) bool {
		fixture := fixtures[positiveMod(topoSel, len(fixtures))]
		planner := allPlanners[positiveMod(plannerSel, len(allPlanners))]
		rankCount := rankChoices[positiveMod(rankSel, len(rankChoices))]
		if rankCount > len(fixture.topo.Devices) {
			rankCount = len(fixture.topo.Devices)
		}
		maxOffset := len(fixture.topo.Devices) - rankCount
		offset := positiveMod(offsetSel+plannerSel, maxOffset+1)
		devices := make([]string, rankCount)
		for i := range devices {
			devices[i] = fixture.topo.Devices[offset+i].ID
		}
		kinds := planner.SupportedKinds()
		kind := kinds[positiveMod(kindSel, len(kinds))]

		payload := math.Abs(rawBytes)
		if math.IsNaN(payload) || math.IsInf(payload, 0) {
			payload = 1
		}
		payload = 1 + math.Mod(payload, 1<<30)

		op := CollectiveOp{
			ID:        fmt.Sprintf("property-%s-%s-%d", planner.Name(), kind, rankCount),
			Kind:      kind,
			Bytes:     payload,
			DType:     "bf16",
			Reduction: ReduceSum,
		}
		for r := 0; r < rankCount; r++ {
			op.Ranks = append(op.Ranks, r)
		}
		op.Devices = devices
		if kind == OpCollectivePermute {
			shift := 1 + positiveMod(shiftSel, rankCount-1)
			for r := 0; r < rankCount; r++ {
				op.SourceTargets = append(op.SourceTargets, [2]int{r, (r + shift) % rankCount})
			}
		}

		plan, err := planner.Plan(op, fixture.topo, PlanOptions{})
		if err != nil {
			expected := false
			switch {
			case planner.Name() == AlgoPATAllReduce || planner.Name() == AlgoPATAllGather || planner.Name() == AlgoPATReduceScatter:
				expected = !IsPowerOfTwo(rankCount)
			case planner.Name() == AlgoNVLS || planner.Name() == AlgoHierarchicalNVLS:
				expected = true // NVSwitch availability is topology-dependent; dedicated tests cover both branches.
			}
			if expected {
				skippedUnsupported[planner.Name()]++
				return true
			}
			detail = fmt.Sprintf("%s/%s on %s ranks=%d devices=%v bytes=%g: unexpected planner error: %v",
				planner.Name(), kind, fixture.name, rankCount, devices, payload, err)
			return false
		}
		if err := verifyTrafficConservation(fixture.topo, op, plan); err != nil {
			detail = fmt.Sprintf("%s/%s on %s ranks=%d devices=%v bytes=%g: %v",
				planner.Name(), kind, fixture.name, rankCount, devices, payload, err)
			return false
		}
		planned++
		plannedByPlanner[planner.Name()]++
		plannedByTopology[fixture.name]++
		plannedByKind[kind]++
		return true
	}

	cfg := &quick.Config{
		MaxCount: 180,
		Rand:     rand.New(rand.NewSource(0x5A17C0DE)),
	}
	if err := quick.Check(property, cfg); err != nil {
		t.Fatalf("traffic conservation property failed: %v: %s", err, detail)
	}
	if planned < 120 {
		t.Fatalf("property test planned only %d cases, want at least 120", planned)
	}
	for _, planner := range allPlanners {
		if plannedByPlanner[planner.Name()] == 0 {
			t.Errorf("property test never planned a %s collective", planner.Name())
		}
	}
	for _, fixture := range fixtures {
		if plannedByTopology[fixture.name] == 0 {
			t.Errorf("property test never planned on topology %s", fixture.name)
		}
	}
	for _, kind := range []OpKind{OpAllReduce, OpAllGather, OpReduceScatter, OpAllToAll, OpCollectivePermute} {
		if plannedByKind[kind] == 0 {
			t.Errorf("property test never planned a %s collective", kind)
		}
	}
	t.Logf("verified %d plans across %d topologies and %d planners (skipped unsupported NVLS/PAT cases: %v)",
		planned, len(fixtures), len(allPlanners), skippedUnsupported)
}

// TestTrafficConservationDemandWeightedAllToAll exercises skewed MoE demand
// matrices on every topology while checking byte conservation at every layer.
func TestTrafficConservationDemandWeightedAllToAll(t *testing.T) {
	fixtures := conservationTopologies(t)
	for _, fixture := range fixtures {
		t.Run(fixture.name, func(t *testing.T) {
			rankCount := 8
			if len(fixture.topo.Devices) < rankCount {
				rankCount = len(fixture.topo.Devices)
			}
			payload := 65536.0
			demand, err := ZipfDemandMatrix(rankCount, payload, 1.25)
			if err != nil {
				t.Fatalf("ZipfDemandMatrix: %v", err)
			}
			op := collectiveOp(OpAllToAll, rankCount, payload)
			op.Devices = make([]string, rankCount)
			for i := 0; i < rankCount; i++ {
				op.Devices[i] = fixture.topo.Devices[i].ID
			}
			planner := NewPairwiseAllToAllPlanner()
			plan, err := planner.Plan(op, fixture.topo, PlanOptions{Demand: demand, DemandScale: 1})
			if err != nil {
				t.Fatalf("%s on %s: %v", planner.Name(), fixture.name, err)
			}
			if plan.Metadata["demand_matrix"] != "true" {
				t.Fatalf("%s did not flag demand matrix usage", planner.Name())
			}
			if err := verifyTrafficConservation(fixture.topo, op, plan); err != nil {
				t.Fatalf("%s on %s: %v", planner.Name(), fixture.name, err)
			}
		})
	}
}

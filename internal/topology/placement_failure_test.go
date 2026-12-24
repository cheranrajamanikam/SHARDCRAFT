package topology

import (
	"math"
	"testing"

	"github.com/cheranrajamanikam/shardcraft/pkg/ir"
)

// buildRackStarTopology builds a small custom topology with rackCount racks,
// devicesPerRack devices per rack, a per-rack switch, and a core switch.
// Declaration order interleaves racks so rank 0..N-1 cycles across racks.
func buildRackStarTopology(rackCount, devicesPerRack int) *TopologyGraph {
	g := &TopologyGraph{
		Name: "multi-rack-star",
		Kind: TopologyKindCustom,
	}
	spec := ProfileB200Spec()
	// Interleave declaration order: local slot outer, rack inner.
	for slot := 0; slot < devicesPerRack; slot++ {
		for rack := 0; rack < rackCount; rack++ {
			idx := len(g.Devices)
			id := rackDeviceID(rack, slot)
			sp := spec
			sp.Notes = append([]string(nil), spec.Notes...)
			d := &ChipNode{
				ID:      id,
				Name:    id,
				Profile: ProfileB200,
				Spec:    sp,
				Index:   idx,
				Rack:    rack,
				Tray:    slot,
				Domain:  rack,
				Rail:    0,
				Coord:   Vec3{X: float64(rack) * 4, Y: float64(slot), Z: 0},
				Labels:  map[string]string{"rack": string(rune('0' + rack))},
			}
			if err := g.AddDevice(d); err != nil {
				panic(err)
			}
		}
	}
	for rack := 0; rack < rackCount; rack++ {
		sw := &SwitchNode{
			ID:           rackSwitchID(rack),
			Name:         rackSwitchID(rack),
			Kind:         "tor",
			Rack:         rack,
			Domain:       rack,
			BandwidthGBs: 400,
			LatencyNs:    500,
			Ports:        devicesPerRack + 1,
			Coord:        Vec3{X: float64(rack)*4 + 2, Y: 2, Z: 0},
		}
		if err := g.AddSwitch(sw); err != nil {
			panic(err)
		}
	}
	core := &SwitchNode{
		ID: "core", Name: "core", Kind: "core", BandwidthGBs: 1600, LatencyNs: 1000,
		Ports: rackCount, Coord: Vec3{X: 6, Y: 6, Z: 0},
	}
	if err := g.AddSwitch(core); err != nil {
		panic(err)
	}
	for rack := 0; rack < rackCount; rack++ {
		for slot := 0; slot < devicesPerRack; slot++ {
			id := rackDeviceID(rack, slot)
			if err := g.AddLink(&PhysicalLink{
				ID: "link-" + id, Src: id, Dst: rackSwitchID(rack),
				Kind: LinkKindEthernet, BandwidthGBs: 100, LatencyNs: 500,
			}); err != nil {
				panic(err)
			}
		}
		if err := g.AddLink(&PhysicalLink{
			ID: "uplink-" + rackSwitchID(rack), Src: rackSwitchID(rack), Dst: "core",
			Kind: LinkKindEthernet, BandwidthGBs: 400, LatencyNs: 1000,
		}); err != nil {
			panic(err)
		}
	}
	return g
}

func rackDeviceID(rack, slot int) string {
	return "n-" + string(rune('0'+rack)) + "-" + string(rune('0'+slot))
}

func rackSwitchID(rack int) string {
	return "sw-" + string(rune('0'+rack))
}

func mesh4x2() ir.DeviceMesh {
	return ir.DeviceMesh{
		Name: "mesh-4x2",
		Axes: []ir.MeshAxis{{Name: "data", Size: 4}, {Name: "model", Size: 2}},
	}
}

func TestMeshRankMappingAndPlacement(t *testing.T) {
	mesh := mesh4x2()
	if err := mesh.Validate(); err != nil {
		t.Fatalf("mesh Validate: %v", err)
	}
	if mesh.NumDevices() != 8 || len(mesh.AxisNames()) != 2 {
		t.Fatalf("mesh num devices = %d", mesh.NumDevices())
	}
	strides := MeshAxisStrides(mesh)
	if len(strides) != 2 || strides[0] != 2 || strides[1] != 1 {
		t.Fatalf("strides = %v, want [2 1]", strides)
	}
	// Row-major decoding: last axis fastest.
	wantCoords := [][]int{{0, 0}, {0, 1}, {1, 0}, {1, 1}, {2, 0}, {2, 1}, {3, 0}, {3, 1}}
	for rank, want := range wantCoords {
		got := MeshCoordForRank(mesh, rank)
		if len(got) != 2 || got[0] != want[0] || got[1] != want[1] {
			t.Fatalf("MeshCoordForRank(%d) = %v, want %v", rank, got, want)
		}
		back, err := MeshRankForCoord(mesh, got)
		if err != nil || back != rank {
			t.Fatalf("MeshRankForCoord(%v) = %d, err=%v, want %d", got, back, err, rank)
		}
	}
	if _, err := MeshRankForCoord(mesh, []int{4, 0}); err == nil {
		t.Fatal("expected error for out-of-range coordinate")
	}
	if _, err := MeshRankForCoord(mesh, []int{0}); err == nil {
		t.Fatal("expected error for wrong coordinate count")
	}
	// Neighbour pairs: 4x2 grid has 6 data-axis edges + 4 model-axis edges.
	pairs := MeshNeighborPairs(mesh)
	if len(pairs) != 10 {
		t.Fatalf("MeshNeighborPairs count = %d, want 10", len(pairs))
	}
	seen := map[[2]int]bool{}
	for _, p := range pairs {
		if seen[p] {
			t.Fatalf("duplicate mesh pair %v", p)
		}
		seen[p] = true
		if p[0] > p[1] {
			t.Fatalf("pair not oriented low->high: %v", p)
		}
		ca := MeshCoordForRank(mesh, p[0])
		cb := MeshCoordForRank(mesh, p[1])
		diff := 0
		for i := range ca {
			if ca[i] != cb[i] {
				diff++
			}
		}
		if diff != 1 {
			t.Fatalf("pair %v differs on %d axes", p, diff)
		}
	}
	for _, want := range [][2]int{{0, 2}, {1, 3}, {2, 4}, {3, 5}, {4, 6}, {5, 7}, {0, 1}, {2, 3}, {4, 5}, {6, 7}} {
		// MeshNeighborPairs emits lower rank first; normalize for lookup.
		if !seen[want] && !seen[[2]int{want[1], want[0]}] {
			t.Fatalf("missing expected mesh edge %v in %v", want, pairs)
		}
	}
	// A single-axis mesh with size 1 has no edges.
	one := ir.DeviceMesh{Name: "one", Axes: []ir.MeshAxis{{Name: "only", Size: 1}}}
	if got := MeshNeighborPairs(one); len(got) != 0 {
		t.Fatalf("single-device mesh pairs = %v", got)
	}
	if got := MeshCoordForRank(one, 0); len(got) != 1 || got[0] != 0 {
		t.Fatalf("single-device coords = %v", got)
	}

	g := buildRackStarTopology(4, 2)
	if err := ValidateTopology(g); err != nil {
		t.Fatalf("custom topology validation: %v", err)
	}
	if len(g.Devices) != 8 {
		t.Fatalf("devices = %d, want 8", len(g.Devices))
	}
	// Linear mapping: rank i -> declaration order device i.
	plan, err := MapMeshRanks(g, &mesh)
	if err != nil {
		t.Fatalf("MapMeshRanks: %v", err)
	}
	if plan.MeshName != "mesh-4x2" || plan.TopologyName != g.Name || plan.Strategy != PlacementLinear || plan.TotalRanks != 8 {
		t.Fatalf("plan header = %+v", plan)
	}
	if len(plan.AxisNames) != 2 || plan.AxisNames[0] != "data" || plan.AxisNames[1] != "model" {
		t.Fatalf("plan axis names = %v", plan.AxisNames)
	}
	if len(plan.AxisSizes) != 2 || plan.AxisSizes[0] != 4 || plan.AxisSizes[1] != 2 {
		t.Fatalf("plan axis sizes = %v", plan.AxisSizes)
	}
	if len(plan.UnusedDevices) != 0 {
		t.Fatalf("unused devices = %v", plan.UnusedDevices)
	}
	wantLinear := []string{"n-0-0", "n-1-0", "n-2-0", "n-3-0", "n-0-1", "n-1-1", "n-2-1", "n-3-1"}
	for rank, wantID := range wantLinear {
		pl, ok := plan.DevicePlacement(rank)
		if !ok || pl.Rank != rank || pl.DeviceID != wantID {
			t.Fatalf("linear placement rank %d = %+v, want %q", rank, pl, wantID)
		}
		if pl.Rack != rank%4 || pl.Domain != rank%4 || pl.Tray != rank/4 {
			t.Fatalf("rank %d placement rack/domain/tray = %d/%d/%d", rank, pl.Rack, pl.Domain, pl.Tray)
		}
		wantCoords := MeshCoordForRank(mesh, rank)
		if len(pl.Coords) != 2 || pl.Coords[0] != wantCoords[0] || pl.Coords[1] != wantCoords[1] {
			t.Fatalf("rank %d placement coords = %v, want %v", rank, pl.Coords, wantCoords)
		}
		if plan.ByRank[rank] != wantID {
			t.Fatalf("ByRank[%d] = %q, want %q", rank, plan.ByRank[rank], wantID)
		}
		if back, ok := plan.RankOfDevice(wantID); !ok || back != rank {
			t.Fatalf("RankOfDevice(%q) = %d, ok=%v, want %d", wantID, back, ok, rank)
		}
		if pl.DeviceIndex != g.Device(wantID).Index {
			t.Fatalf("rank %d DeviceIndex = %d", rank, pl.DeviceIndex)
		}
	}
	if ids := plan.DeviceIDsInRankOrder(); len(ids) != 8 || ids[0] != "n-0-0" || ids[7] != "n-3-1" {
		t.Fatalf("DeviceIDsInRankOrder = %v", ids)
	}
	if err := ValidatePlacementPlan(g, &mesh, plan); err != nil {
		t.Fatalf("ValidatePlacementPlan(linear): %v", err)
	}
	if _, ok := plan.DevicePlacement(8); ok {
		t.Fatal("out-of-range DevicePlacement should fail")
	}
	if _, ok := plan.DevicePlacement(-1); ok {
		t.Fatal("negative DevicePlacement should fail")
	}
	if _, ok := plan.RankOfDevice("missing"); ok {
		t.Fatal("RankOfDevice should be false for unknown device")
	}

	// Domain-grouped mapping orders racks together: rack0 slots, rack1 slots, ...
	grouped, err := MapMeshRanksWithStrategy(g, &mesh, PlacementDomainGrouped)
	if err != nil {
		t.Fatalf("MapMeshRanksWithStrategy: %v", err)
	}
	if grouped.Strategy != PlacementDomainGrouped {
		t.Fatalf("grouped strategy = %q", grouped.Strategy)
	}
	wantGrouped := []string{"n-0-0", "n-0-1", "n-1-0", "n-1-1", "n-2-0", "n-2-1", "n-3-0", "n-3-1"}
	for rank, wantID := range wantGrouped {
		if grouped.Placements[rank].DeviceID != wantID {
			t.Fatalf("grouped rank %d = %q, want %q", rank, grouped.Placements[rank].DeviceID, wantID)
		}
	}
	if err := ValidatePlacementPlan(g, &mesh, grouped); err != nil {
		t.Fatalf("ValidatePlacementPlan(grouped): %v", err)
	}
	if _, err := MapMeshRanksWithStrategy(g, &mesh, PlacementLocality); err == nil {
		t.Fatal("expected MapMeshRanksWithStrategy(PlacementLocality) to direct callers to OptimizeLocality")
	}
	if _, err := MapMeshRanksWithStrategy(g, &mesh, "bogus"); err == nil {
		t.Fatal("expected error for unknown placement strategy")
	}

	// Mapping onto more devices than the mesh needs leaves unused devices.
	smallMesh := ir.DeviceMesh{Name: "half", Axes: []ir.MeshAxis{{Name: "m", Size: 4}}}
	halfPlan, err := MapMeshRanks(g, &smallMesh)
	if err != nil {
		t.Fatal(err)
	}
	if len(halfPlan.UnusedDevices) != 4 || halfPlan.UnusedDevices[0] != "n-0-1" {
		t.Fatalf("unused devices = %v", halfPlan.UnusedDevices)
	}
	if err := ValidatePlacementPlan(g, &smallMesh, halfPlan); err != nil {
		t.Fatalf("ValidatePlacementPlan(half): %v", err)
	}

	// Error paths.
	if _, err := MapMeshRanks(nil, &mesh); err == nil {
		t.Fatal("expected error for nil graph")
	}
	if _, err := MapMeshRanks(g, nil); err == nil {
		t.Fatal("expected error for nil mesh")
	}
	badMesh := ir.DeviceMesh{Name: "bad", Axes: []ir.MeshAxis{{Name: "x", Size: 3}, {Name: "x", Size: 3}}}
	if _, err := MapMeshRanks(g, &badMesh); err == nil {
		t.Fatal("expected error for duplicate mesh axis")
	}
	tooBig := ir.DeviceMesh{Name: "too-big", Axes: []ir.MeshAxis{{Name: "a", Size: 4}, {Name: "b", Size: 4}}}
	if _, err := MapMeshRanks(g, &tooBig); err == nil {
		t.Fatal("expected error when mesh requires more devices than topology has")
	}
	if err := ValidatePlacementPlan(g, &mesh, nil); err == nil {
		t.Fatal("expected error for nil plan")
	}
	if err := ValidatePlacementPlan(nil, &mesh, plan); err == nil {
		t.Fatal("expected error for nil graph")
	}
	if err := ValidatePlacementPlan(g, &mesh, plan); err != nil {
		t.Fatalf("valid plan rejected: %v", err)
	}
	// Tampered plans fail validation.
	badDevice := *plan
	badDevice.Placements = append([]RankPlacement(nil), plan.Placements...)
	badDevice.Placements[0].DeviceID = "missing"
	if err := ValidatePlacementPlan(g, &mesh, &badDevice); err == nil {
		t.Fatal("expected unknown device validation error")
	}
	dup := *plan
	dup.Placements = append([]RankPlacement(nil), plan.Placements...)
	dup.Placements[1].DeviceID = dup.Placements[0].DeviceID
	if err := ValidatePlacementPlan(g, &mesh, &dup); err == nil {
		t.Fatal("expected duplicate device validation error")
	}
	badCoords := *plan
	badCoords.Placements = append([]RankPlacement(nil), plan.Placements...)
	badCoords.Placements[0].Coords = []int{9, 9}
	if err := ValidatePlacementPlan(g, &mesh, &badCoords); err == nil {
		t.Fatal("expected coordinate mismatch validation error")
	}
	badRank := *plan
	badRank.Placements = append([]RankPlacement(nil), plan.Placements...)
	badRank.Placements[0].Rank = 7
	if err := ValidatePlacementPlan(g, &mesh, &badRank); err == nil {
		t.Fatal("expected rank mismatch validation error")
	}
}

func TestLocalityOptimizer(t *testing.T) {
	g := buildRackStarTopology(4, 2)
	mesh := mesh4x2()
	opts := DefaultLocalityOptions()
	if opts.CrossRackPenalty <= 0 || opts.MaxPasses <= 0 {
		t.Fatalf("default locality options = %+v", opts)
	}
	// Linear interleaved placement crosses a rack on every mesh edge:
	// 10 edges * 4 hops = 40 hops, all 10 cross-rack.
	linearPlan, linearCost, err := LocalityScoreForStrategy(g, &mesh, PlacementLinear, opts)
	if err != nil {
		t.Fatalf("LocalityScoreForStrategy(linear): %v", err)
	}
	if linearPlan.Strategy != PlacementLinear {
		t.Fatalf("linear plan strategy = %q", linearPlan.Strategy)
	}
	if linearCost.MeshEdges != 10 || linearCost.CrossRackEdges != 10 || linearCost.CrossDomainEdges != 10 {
		t.Fatalf("linear edge counts = %+v", linearCost)
	}
	if linearCost.TotalHops != 40 || linearCost.AverageHops != 4 || linearCost.MaxHops != 4 {
		t.Fatalf("linear hops = %+v", linearCost)
	}
	if linearCost.CrossRackHops != 40 || linearCost.UnreachableEdges != 0 {
		t.Fatalf("linear cross-rack hops = %+v", linearCost)
	}
	wantLinearScore := 40 + opts.CrossRackPenalty*10
	if math.Abs(linearCost.Score-wantLinearScore) > 1e-9 {
		t.Fatalf("linear score = %v, want %v", linearCost.Score, wantLinearScore)
	}
	if math.Abs(linearCost.WeightedHops-40) > 1e-9 {
		t.Fatalf("linear weighted hops = %v, want 40", linearCost.WeightedHops)
	}

	// Domain-grouped places each rack's two devices on adjacent ranks.
	groupedPlan, groupedCost, err := LocalityScoreForStrategy(g, &mesh, PlacementDomainGrouped, opts)
	if err != nil {
		t.Fatalf("grouped locality: %v", err)
	}
	if groupedPlan.Strategy != PlacementDomainGrouped {
		t.Fatalf("grouped plan strategy = %q", groupedPlan.Strategy)
	}
	if groupedCost.CrossRackEdges != 6 || groupedCost.CrossDomainEdges != 6 || groupedCost.CrossRackHops != 24 {
		t.Fatalf("grouped cross-rack stats = %+v", groupedCost)
	}
	if groupedCost.TotalHops != 32 || math.Abs(groupedCost.AverageHops-3.2) > 1e-9 {
		t.Fatalf("grouped hops = %+v", groupedCost)
	}
	// Score = total hops (32) + penalty 4 * 6 cross-rack edges (24) = 56.
	if math.Abs(groupedCost.Score-56) > 1e-9 {
		t.Fatalf("grouped score = %v, want 56", groupedCost.Score)
	}

	// The locality optimizer must find a placement at least as good as the
	// best heuristic seed and strictly better than the interleaved linear map.
	optPlan, err := OptimizeLocality(g, &mesh, opts)
	if err != nil {
		t.Fatalf("OptimizeLocality: %v", err)
	}
	if optPlan.Strategy != PlacementLocality {
		t.Fatalf("optimized strategy = %q, want %q", optPlan.Strategy, PlacementLocality)
	}
	if err := ValidatePlacementPlan(g, &mesh, optPlan); err != nil {
		t.Fatalf("ValidatePlacementPlan(optimized): %v", err)
	}
	optCost, err := EvaluateLocality(g, &mesh, optPlan, opts)
	if err != nil {
		t.Fatalf("EvaluateLocality(optimized): %v", err)
	}
	if optCost.Score >= linearCost.Score {
		t.Fatalf("optimized score %v not better than linear %v", optCost.Score, linearCost.Score)
	}
	if optCost.Score > groupedCost.Score+1e-9 {
		t.Fatalf("optimized score %v worse than grouped seed %v", optCost.Score, groupedCost.Score)
	}
	if optCost.TotalHops > linearCost.TotalHops {
		t.Fatalf("optimized hops %v > linear %v", optCost.TotalHops, linearCost.TotalHops)
	}
	if optCost.CrossRackEdges > linearCost.CrossRackEdges {
		t.Fatalf("optimized cross-rack edges %d > linear %d", optCost.CrossRackEdges, linearCost.CrossRackEdges)
	}
	if optCost.CrossRackEdges != 6 {
		t.Fatalf("optimized cross-rack edges = %d, want 6", optCost.CrossRackEdges)
	}
	if optCost.UnreachableEdges != 0 || optCost.MeshEdges != 10 {
		t.Fatalf("optimized graph stats = %+v", optCost)
	}
	// Deterministic: repeated optimization yields identical plans and costs.
	optPlan2, err := OptimizeLocality(g, &mesh, opts)
	if err != nil {
		t.Fatal(err)
	}
	optCost2, err := EvaluateLocality(g, &mesh, optPlan2, opts)
	if err != nil {
		t.Fatal(err)
	}
	if optCost2.Score != optCost.Score || optPlan2.Placements[0].DeviceID != optPlan.Placements[0].DeviceID {
		t.Fatalf("OptimizeLocality not deterministic: %+v vs %+v", optCost, optCost2)
	}
	for i := range optPlan.Placements {
		if optPlan.Placements[i].DeviceID != optPlan2.Placements[i].DeviceID {
			t.Fatalf("optimized plan differs at rank %d: %q vs %q", i, optPlan.Placements[i].DeviceID, optPlan2.Placements[i].DeviceID)
		}
	}

	// LocalityScoreForStrategy(locality) wraps OptimizeLocality.
	viaStrategy, viaCost, err := LocalityScoreForStrategy(g, &mesh, PlacementLocality, opts)
	if err != nil {
		t.Fatal(err)
	}
	if viaStrategy.Strategy != PlacementLocality || viaCost.Score != optCost.Score {
		t.Fatalf("LocalityScoreForStrategy(locality) = %+v / %+v, want score %v", viaStrategy, viaCost, optCost.Score)
	}

	// Heavier cross-rack penalty keeps the optimum rack-compact and never
	// increases cross-rack edge count relative to the linear placement.
	heavy := opts
	heavy.CrossRackPenalty = 50
	heavyPlan, err := OptimizeLocality(g, &mesh, heavy)
	if err != nil {
		t.Fatal(err)
	}
	heavyCost, err := EvaluateLocality(g, &mesh, heavyPlan, opts)
	if err != nil {
		t.Fatal(err)
	}
	if heavyCost.CrossRackEdges != 6 || heavyCost.TotalHops != 32 {
		t.Fatalf("heavy-penalty placement = %+v", heavyCost)
	}
	// Axis weights scale weighted hop cost (model axis doubled).
	weighted := opts
	weighted.AxisWeights = map[string]float64{"model": 2.0}
	wCost, err := EvaluateLocality(g, &mesh, optPlan, weighted)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(wCost.WeightedHops-wCost.TotalHops) < 1e-9 {
		t.Fatalf("weighted hops %v did not reflect axis weighting (total %v)", wCost.WeightedHops, wCost.TotalHops)
	}
	wOpt, err := OptimizeLocality(g, &mesh, weighted)
	if err != nil {
		t.Fatal(err)
	}
	if err := ValidatePlacementPlan(g, &mesh, wOpt); err != nil {
		t.Fatal(err)
	}

	// Larger 16-device placement on FatTree-64 uses only the mesh size and
	// produces a valid plan with all ranks assigned distinct hosts.
	ft := BuildFatTree64()
	bigMesh := ir.DeviceMesh{Name: "big", Axes: []ir.MeshAxis{{Name: "rows", Size: 4}, {Name: "cols", Size: 4}}}
	bigPlan, err := OptimizeLocality(ft, &bigMesh, opts)
	if err != nil {
		t.Fatalf("OptimizeLocality(FatTree-64): %v", err)
	}
	if err := ValidatePlacementPlan(ft, &bigMesh, bigPlan); err != nil {
		t.Fatalf("ValidatePlacementPlan(FatTree-64): %v", err)
	}
	if len(bigPlan.UnusedDevices) != 48 {
		t.Fatalf("FatTree-64 unused devices = %d, want 48", len(bigPlan.UnusedDevices))
	}
	bigCost, err := EvaluateLocality(ft, &bigMesh, bigPlan, opts)
	if err != nil {
		t.Fatal(err)
	}
	if bigCost.MeshEdges != 24 || bigCost.UnreachableEdges != 0 {
		t.Fatalf("FatTree-64 locality cost = %+v", bigCost)
	}
	if bigCost.CrossRackEdges >= 24 {
		t.Fatalf("optimizer placed every edge cross-rack on FatTree-64: %+v", bigCost)
	}

	// Tiny seeds: one-device mesh and empty mesh handling.
	single := ir.DeviceMesh{Name: "single", Axes: []ir.MeshAxis{{Name: "x", Size: 1}}}
	singlePlan, err := OptimizeLocality(g, &single, opts)
	if err != nil {
		t.Fatalf("OptimizeLocality(single): %v", err)
	}
	if len(singlePlan.Placements) != 1 || singlePlan.Placements[0].DeviceID != "n-0-0" {
		t.Fatalf("single plan = %+v", singlePlan.Placements)
	}
	singleCost, err := EvaluateLocality(g, &single, singlePlan, opts)
	if err != nil {
		t.Fatal(err)
	}
	if singleCost.MeshEdges != 0 || singleCost.Score != 0 {
		t.Fatalf("single cost = %+v", singleCost)
	}

	// Error paths.
	if _, err := OptimizeLocality(nil, &mesh, opts); err == nil {
		t.Fatal("expected error for nil graph")
	}
	if _, err := OptimizeLocality(g, nil, opts); err == nil {
		t.Fatal("expected error for nil mesh")
	}
	badMesh := ir.DeviceMesh{Name: "bad", Axes: []ir.MeshAxis{{Name: "x", Size: 9}}}
	if _, err := OptimizeLocality(g, &badMesh, opts); err == nil {
		t.Fatal("expected error for mesh larger than topology")
	}
	if _, err := EvaluateLocality(g, &mesh, linearPlan, LocalityOptions{AxisWeights: map[string]float64{"data": -1}}); err == nil {
		t.Fatal("expected error for negative axis weight")
	}
	badLinear := *linearPlan
	badLinear.Placements = append([]RankPlacement(nil), linearPlan.Placements...)
	badLinear.Placements[0].DeviceID = "missing"
	if _, err := EvaluateLocality(g, &mesh, &badLinear, opts); err == nil {
		t.Fatal("expected validation error from EvaluateLocality")
	}
	if _, err := EvaluateLocality(nil, &mesh, linearPlan, opts); err == nil {
		t.Fatal("expected error for nil graph in EvaluateLocality")
	}
	if _, _, err := LocalityScoreForStrategy(g, &mesh, "bogus", opts); err == nil {
		t.Fatal("expected error for bogus strategy in LocalityScoreForStrategy")
	}
}

func TestFailureEngineLinkAndSwitchFailures(t *testing.T) {
	g := BuildFatTree(DefaultFatTreeConfig())
	if err := ValidateTopology(g); err != nil {
		t.Fatal(err)
	}
	eng := NewFailureEngine(g, MetricLatency)
	if eng.Metric != MetricLatency {
		t.Fatalf("metric = %q", eng.Metric)
	}
	flows := []FlowSpec{
		{ID: "f1", Src: FatTreeHostID(0), Dst: FatTreeHostID(8)},
		{ID: "f2", Src: FatTreeHostID(0), Dst: FatTreeHostID(1)},
		{ID: "f3", Src: FatTreeHostID(2), Dst: FatTreeHostID(15), FlowKey: "flow-f3", MaxPaths: 8},
	}
	for _, f := range flows {
		if err := eng.AddFlow(f); err != nil {
			t.Fatalf("AddFlow(%s): %v", f.ID, err)
		}
	}
	if err := eng.AddFlow(flows[0]); err == nil {
		t.Fatal("expected duplicate flow ID error")
	}
	if err := eng.AddFlow(FlowSpec{ID: "", Src: FatTreeHostID(0), Dst: FatTreeHostID(8)}); err == nil {
		t.Fatal("expected empty ID error")
	}
	if err := eng.AddFlow(FlowSpec{ID: "bad-src", Src: "missing", Dst: FatTreeHostID(8)}); err == nil {
		t.Fatal("expected unknown source error")
	}
	if err := eng.AddFlow(FlowSpec{ID: "bad-dst", Src: FatTreeHostID(0), Dst: "missing"}); err == nil {
		t.Fatal("expected unknown destination error")
	}
	nilEng := NewFailureEngine(nil, MetricLatency)
	if err := nilEng.AddFlow(flows[0]); err == nil {
		t.Fatal("expected AddFlow error on nil graph engine")
	}
	if _, err := nilEng.FailLink("x"); err == nil {
		t.Fatal("expected FailLink error on nil graph engine")
	}

	rep := eng.ComputeAll()
	if rep.TotalFlows != 3 || rep.Routed != 3 || rep.Rerouted != 0 || rep.Unreachable != 0 || len(rep.Changed) != 0 {
		t.Fatalf("initial report = %+v", rep)
	}
	states := eng.States()
	if len(states) != 3 || states[0].ID != "f1" || states[1].ID != "f2" || states[2].ID != "f3" {
		t.Fatalf("States order = %+v", states)
	}
	stF1, ok := eng.State("f1")
	if !ok || !stF1.Routed || stF1.Rerouted || stF1.Unreachable || stF1.RerouteCount != 0 {
		t.Fatalf("initial f1 state = %+v, ok=%v", stF1, ok)
	}
	if len(stF1.Baseline.Nodes) == 0 || stF1.Path.Fingerprint() != stF1.Baseline.Fingerprint() {
		t.Fatalf("initial baseline mismatch: path=%s baseline=%s", stF1.Path.Fingerprint(), stF1.Baseline.Fingerprint())
	}
	if stF1.Path.Hops != 6 || stF1.Path.Src != FatTreeHostID(0) || stF1.Path.Dst != FatTreeHostID(8) {
		t.Fatalf("initial f1 path = %+v", stF1.Path)
	}
	stF2, _ := eng.State("f2")
	if stF2.Path.Hops != 2 {
		t.Fatalf("f2 (intra-ToR) hops = %d, want 2", stF2.Path.Hops)
	}
	if _, ok := eng.State("nope"); ok {
		t.Fatal("State(unknown) should be false")
	}
	// Steady state: recomputing with no changes reports no changes.
	repStable := eng.ComputeAll()
	if repStable.Routed != 3 || len(repStable.Changed) != 0 || repStable.Rerouted != 0 {
		t.Fatalf("steady-state report = %+v", repStable)
	}

	// Fail the aggregation-to-spine link on f1's current path. Another spine
	// in the same pod provides an equal-cost path, so f1 reroutes.
	f1Path := stF1.Path.Clone()
	aggSpineLink := ""
	for _, lid := range f1Path.Links {
		l := g.Link(lid)
		if l != nil && l.Labels["tier"] == "agg-spine" {
			aggSpineLink = lid
			break
		}
	}
	if aggSpineLink == "" {
		t.Fatalf("no agg-spine link on f1 path %v", f1Path.Links)
	}
	repFail, err := eng.FailLink(aggSpineLink)
	if err != nil {
		t.Fatalf("engine.FailLink: %v", err)
	}
	if repFail.TotalFlows != 3 || repFail.Routed != 3 || repFail.Unreachable != 0 {
		t.Fatalf("report after link failure = %+v", repFail)
	}
	if repFail.Rerouted < 1 {
		t.Fatalf("expected at least f1 to reroute, report = %+v", repFail)
	}
	if len(repFail.Changed) == 0 || repFail.Changed[0] > repFail.Changed[len(repFail.Changed)-1] {
		t.Fatalf("Changed not sorted/populated: %v", repFail.Changed)
	}
	stF1, _ = eng.State("f1")
	if !stF1.Rerouted || stF1.RerouteCount != 1 || !stF1.Routed || stF1.Unreachable {
		t.Fatalf("f1 state after link failure = %+v", stF1)
	}
	if stF1.Path.Fingerprint() == f1Path.Fingerprint() {
		t.Fatalf("f1 path did not change after failing its link %s", aggSpineLink)
	}
	if stF1.Baseline.Fingerprint() != f1Path.Fingerprint() {
		t.Fatal("baseline should remain the original route")
	}
	for _, lid := range stF1.Path.Links {
		if g.Link(lid).Down {
			t.Fatalf("f1 reroute uses failed link %s", lid)
		}
	}
	stF2, _ = eng.State("f2")
	if stF2.Rerouted || stF2.RerouteCount != 0 {
		t.Fatalf("f2 should be unaffected by spine link failure: %+v", stF2)
	}
	if len(stF2.Baseline.Nodes) == 0 {
		t.Fatal("f2 baseline missing")
	}
	// Recomputing again is stable even while the flow remains rerouted.
	repStable2 := eng.ComputeAll()
	if len(repStable2.Changed) != 0 || repStable2.Rerouted < 1 {
		t.Fatalf("post-failure steady report = %+v", repStable2)
	}
	stF1, _ = eng.State("f1")
	if stF1.RerouteCount != 1 {
		t.Fatalf("reroute count drifted without topology changes: %d", stF1.RerouteCount)
	}

	// Restoring all failures returns f1 to its baseline route.
	repRestore, err := eng.Restore()
	if err != nil {
		t.Fatalf("Restore: %v", err)
	}
	if repRestore.Routed != 3 || repRestore.Unreachable != 0 || repRestore.Rerouted != 0 {
		t.Fatalf("report after restore = %+v", repRestore)
	}
	if g.Link(aggSpineLink).Down {
		t.Fatal("link still down after Restore")
	}
	stF1, _ = eng.State("f1")
	if stF1.Rerouted || !stF1.Routed || stF1.Path.Fingerprint() != stF1.Baseline.Fingerprint() {
		t.Fatalf("f1 state after restore = %+v", stF1)
	}
	if stF1.RerouteCount < 1 {
		t.Fatalf("reroute history lost after restore: %d", stF1.RerouteCount)
	}
	if stF2, _ = eng.State("f2"); len(stF2.Baseline.Nodes) == 0 {
		t.Fatal("f2 baseline lost after restore")
	}

	// Failing the source ToR switch makes f1 (src host-00) and f2 (host-00 &
	// host-01) unreachable, while f3 (hosts 2 and 15) still routes.
	toR := "tor-r0-p0-0"
	repSwitch, err := eng.FailSwitch(toR)
	if err != nil {
		t.Fatalf("engine.FailSwitch: %v", err)
	}
	if repSwitch.Unreachable != 2 || repSwitch.Routed != 1 || repSwitch.TotalFlows != 3 {
		t.Fatalf("report after ToR failure = %+v", repSwitch)
	}
	for _, id := range []string{"f1", "f2"} {
		st, _ := eng.State(id)
		if st.Routed || !st.Unreachable || st.Rerouted || len(st.Path.Nodes) != 0 {
			t.Fatalf("%s state after switch failure = %+v", id, st)
		}
	}
	if st, _ := eng.State("f3"); !st.Routed || st.Unreachable {
		t.Fatalf("f3 state after ToR failure = %+v", st)
	}
	// Unreachable flow has no path; recompute stays unreachable without
	// spurious changes.
	repSwitch2 := eng.ComputeAll()
	if repSwitch2.Unreachable != 2 || len(repSwitch2.Changed) != 0 {
		t.Fatalf("post-failure steady report = %+v", repSwitch2)
	}
	// RestoreSwitch alone then ComputeAll restores routing for f1/f2.
	if err := RestoreSwitch(g, toR); err != nil {
		t.Fatalf("RestoreSwitch: %v", err)
	}
	repRecovered := eng.ComputeAll()
	if repRecovered.Routed != 3 || repRecovered.Unreachable != 0 {
		t.Fatalf("report after switch recovery = %+v", repRecovered)
	}
	if st, _ := eng.State("f1"); !st.Routed || st.Unreachable || st.Rerouted {
		t.Fatalf("f1 after switch recovery = %+v", st)
	}
	if st, _ := eng.State("f2"); !st.Routed || st.Unreachable || st.Rerouted {
		t.Fatalf("f2 after switch recovery = %+v", st)
	}

	// Engine with hop metric also routes the same flow table.
	hopEng := NewFailureEngine(g, MetricHops)
	for _, f := range flows {
		if err := hopEng.AddFlow(f); err != nil {
			t.Fatal(err)
		}
	}
	if rep := hopEng.ComputeAll(); rep.Routed != 3 || rep.Unreachable != 0 {
		t.Fatalf("hop-metric engine report = %+v", rep)
	}
}

func TestFailureGraphAPIAndDegradation(t *testing.T) {
	// Graph-level link/switch failure API.
	g := BuildFatTree(DefaultFatTreeConfig())
	linkID := g.Links[0].ID
	if err := SetLinkDown(g, linkID, true); err != nil {
		t.Fatalf("SetLinkDown: %v", err)
	}
	if !g.Link(linkID).Down || g.ActiveLinks() == nil {
		t.Fatalf("link %s not marked down", linkID)
	}
	if err := SetLinkDown(g, "missing", true); err == nil {
		t.Fatal("expected error for unknown link")
	}
	if err := SetLinkDown(nil, linkID, true); err == nil {
		t.Fatal("expected error for nil graph")
	}
	if err := RestoreLink(g, linkID); err != nil || g.Link(linkID).Down {
		t.Fatalf("RestoreLink failed: %v", err)
	}
	if err := FailSwitch(g, "tor-r0-p0-0"); err != nil {
		t.Fatalf("FailSwitch: %v", err)
	}
	if !g.Switch("tor-r0-p0-0").Down || !g.NodeDown("tor-r0-p0-0") {
		t.Fatal("switch not marked down")
	}
	if err := FailSwitch(g, "missing"); err == nil {
		t.Fatal("expected error for unknown switch")
	}
	if err := FailSwitch(nil, "x"); err == nil {
		t.Fatal("expected error for nil graph")
	}
	if err := RestoreSwitch(g, "tor-r0-p0-0"); err != nil || g.Switch("tor-r0-p0-0").Down {
		t.Fatalf("RestoreSwitch failed: %v", err)
	}
	if err := RestoreSwitch(g, "missing"); err == nil {
		t.Fatal("expected error for unknown switch on restore")
	}

	// Link degradation remembers and restores original bandwidth.
	l := g.Link(linkID)
	origBW := l.BandwidthGBs
	if err := DegradeLink(g, linkID, origBW/2); err != nil {
		t.Fatalf("DegradeLink: %v", err)
	}
	if l.BandwidthGBs != origBW/2 {
		t.Fatalf("degraded bandwidth = %v, want %v", l.BandwidthGBs, origBW/2)
	}
	if l.Labels[origBandwidthLabel] != "100" {
		t.Fatalf("original bandwidth label = %q, want 100", l.Labels[origBandwidthLabel])
	}
	// Degrading again below the original succeeds and keeps the original
	// recorded value.
	if err := DegradeLink(g, linkID, origBW/4); err != nil {
		t.Fatalf("second DegradeLink: %v", err)
	}
	if l.Labels[origBandwidthLabel] != "100" || l.BandwidthGBs != origBW/4 {
		t.Fatalf("second degradation state: bw=%v label=%q", l.BandwidthGBs, l.Labels[origBandwidthLabel])
	}
	// RestoreLink (down flag) does not clear degradation.
	if err := DegradeLink(g, linkID, origBW*2); err == nil {
		t.Fatal("expected error degrading above original capacity")
	}
	if err := RestoreLinkBandwidth(g, linkID); err != nil {
		t.Fatalf("RestoreLinkBandwidth: %v", err)
	}
	if l.BandwidthGBs != origBW {
		t.Fatalf("restored bandwidth = %v, want %v", l.BandwidthGBs, origBW)
	}
	if _, ok := l.Labels[origBandwidthLabel]; ok {
		t.Fatal("original bandwidth label should be removed after restore")
	}
	if err := RestoreLinkBandwidth(g, linkID); err != nil {
		t.Fatalf("idempotent RestoreLinkBandwidth: %v", err)
	}
	if err := RestoreLinkBandwidth(g, "missing"); err == nil {
		t.Fatal("expected error for unknown link restore")
	}
	if err := DegradeLink(g, "missing", 10); err == nil {
		t.Fatal("expected error for unknown link degrade")
	}
	if err := DegradeLink(nil, linkID, 10); err == nil {
		t.Fatal("expected error for nil graph degrade")
	}
	for _, bad := range []float64{0, -1, math.NaN(), math.Inf(1), math.Inf(-1)} {
		if err := DegradeLink(g, linkID, bad); err == nil {
			t.Fatalf("expected error for invalid degradation %v", bad)
		}
	}

	// FailureEngine degradation keeps routes unchanged under the latency
	// metric and restores capacity via Restore.
	eng := NewFailureEngine(g, MetricLatency)
	if err := eng.AddFlow(FlowSpec{ID: "deg", Src: FatTreeHostID(0), Dst: FatTreeHostID(8)}); err != nil {
		t.Fatal(err)
	}
	if rep := eng.ComputeAll(); rep.Routed != 1 {
		t.Fatalf("initial report = %+v", rep)
	}
	before, _ := eng.State("deg")
	pathLink := ""
	for _, lid := range before.Path.Links {
		if g.Link(lid).Labels["tier"] == "agg-spine" {
			pathLink = lid
			break
		}
	}
	if pathLink == "" {
		t.Fatalf("no agg-spine link on path %v", before.Path.Links)
	}
	repDeg, err := eng.DegradeLink(pathLink, 10)
	if err != nil {
		t.Fatalf("engine.DegradeLink: %v", err)
	}
	if repDeg.Routed != 1 || repDeg.Unreachable != 0 {
		t.Fatalf("report after degradation = %+v", repDeg)
	}
	after, _ := eng.State("deg")
	if after.Routed != true || after.Unreachable {
		t.Fatalf("state after degradation = %+v", after)
	}
	if g.Link(pathLink).BandwidthGBs != 10 {
		t.Fatalf("link bandwidth after degradation = %v, want 10", g.Link(pathLink).BandwidthGBs)
	}
	if after.Path.BandwidthGBs != 10 {
		t.Fatalf("path bandwidth after degradation = %v, want 10", after.Path.BandwidthGBs)
	}
	if _, err := eng.DegradeLink("missing", 5); err == nil {
		t.Fatal("expected unknown link error from engine degradation")
	}
	// Fail the same degraded link, ensure unreachable/recovery semantics work.
	if _, err := eng.FailLink(pathLink); err != nil {
		t.Fatal(err)
	}
	if st, _ := eng.State("deg"); !st.Routed || st.Unreachable {
		t.Fatalf("flow should route around a single failed spine link: %+v", st)
	}
	repAll, err := eng.Restore()
	if err != nil {
		t.Fatalf("Restore: %v", err)
	}
	if repAll.Routed != 1 || repAll.Unreachable != 0 {
		t.Fatalf("report after full restore = %+v", repAll)
	}
	if g.Link(pathLink).BandwidthGBs != origBW {
		t.Fatalf("bandwidth after full restore = %v, want %v", g.Link(pathLink).BandwidthGBs, origBW)
	}
	if g.Link(pathLink).Down {
		t.Fatal("link still down after full restore")
	}
	if _, ok := g.Link(pathLink).Labels[origBandwidthLabel]; ok {
		t.Fatal("original bandwidth label left behind by RestoreAllFailures")
	}

	// Multiple simultaneous failures: down link + down switch + degradation,
	// then RestoreAllFailures clears everything.
	secondLink := g.Links[1].ID
	if err := FailLink(g, secondLink); err != nil {
		t.Fatal(err)
	}
	if err := FailSwitch(g, "spine-r0-0"); err != nil {
		t.Fatal(err)
	}
	if err := DegradeLink(g, pathLink, 25); err != nil {
		t.Fatal(err)
	}
	RestoreAllFailures(g)
	for _, l := range g.Links {
		if l.Down || l.BandwidthGBs != origBW {
			t.Fatalf("link %s not fully restored: down=%v bw=%v", l.ID, l.Down, l.BandwidthGBs)
		}
		if _, ok := l.Labels[origBandwidthLabel]; ok {
			t.Fatalf("link %s left degradation label", l.ID)
		}
	}
	for _, sw := range g.Switches {
		if sw.Down {
			t.Fatalf("switch %s still down after RestoreAllFailures", sw.ID)
		}
	}
	RestoreAllFailures(nil) // must be nil-safe

	// ReroutePath helper picks a reachable path around a failed link.
	src, dst := FatTreeHostID(0), FatTreeHostID(8)
	basePath, err := ReroutePath(g, src, dst, MetricLatency)
	if err != nil {
		t.Fatalf("ReroutePath: %v", err)
	}
	if basePath.Hops != 6 {
		t.Fatalf("base path hops = %d, want 6", basePath.Hops)
	}
	viaDefault, err := ReroutePath(g, src, dst, "")
	if err != nil || viaDefault.Fingerprint() != basePath.Fingerprint() {
		t.Fatalf("ReroutePath default metric mismatch: %v", err)
	}
	pathLink = ""
	for _, lid := range basePath.Links {
		if g.Link(lid).Labels["tier"] == "agg-spine" {
			pathLink = lid
			break
		}
	}
	if err := FailLink(g, pathLink); err != nil {
		t.Fatal(err)
	}
	rerouted, err := ReroutePath(g, src, dst, MetricLatency)
	if err != nil {
		t.Fatalf("ReroutePath after failure: %v", err)
	}
	if rerouted.Fingerprint() == basePath.Fingerprint() {
		t.Fatal("ReroutePath returned the failed path")
	}
	for _, lid := range rerouted.Links {
		if g.Link(lid).Down {
			t.Fatalf("rerouted path uses down link %s", lid)
		}
	}
	if _, err := ReroutePath(g, src, "missing", MetricLatency); err == nil {
		t.Fatal("expected error for unknown destination")
	}
	if _, err := ReroutePath(nil, src, dst, MetricLatency); err == nil {
		t.Fatal("expected error for nil graph")
	}
	if err := RestoreLink(g, pathLink); err != nil {
		t.Fatal(err)
	}
}

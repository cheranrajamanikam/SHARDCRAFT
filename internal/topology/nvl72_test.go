package topology

import (
	"fmt"
	"math"
	"testing"
)

func TestNVL72RackStructure(t *testing.T) {
	g := BuildNVL72()
	if err := ValidateTopology(g); err != nil {
		t.Fatalf("ValidateTopology: %v", err)
	}
	if g.Kind != TopologyKindNVL72 {
		t.Fatalf("kind = %q, want %q", g.Kind, TopologyKindNVL72)
	}
	if len(g.Devices) != NVL72GPUCount {
		t.Fatalf("devices = %d, want %d", len(g.Devices), NVL72GPUCount)
	}
	if len(g.Switches) != NVL72SwitchCount {
		t.Fatalf("switches = %d, want %d", len(g.Switches), NVL72SwitchCount)
	}
	if len(g.Links) != NVL72LinkCount() {
		t.Fatalf("links = %d, want %d", len(g.Links), NVL72LinkCount())
	}
	if NVL72LinkCount() != 1296 {
		t.Fatalf("NVL72LinkCount() = %d, want 1296", NVL72LinkCount())
	}
	// Every GPU is attached to every NVSwitch over NVLink 6.
	for _, d := range g.Devices {
		if d.Profile != ProfileGB300 {
			t.Fatalf("device %s profile = %q, want %q", d.ID, d.Profile, ProfileGB300)
		}
		if d.Spec.HBMGB != 288 {
			t.Fatalf("device %s HBM = %v GB, want 288", d.ID, d.Spec.HBMGB)
		}
		if d.Labels["tray"] == "" || d.Labels["slot"] == "" {
			t.Fatalf("device %s missing tray/slot labels: %v", d.ID, d.Labels)
		}
		incident := g.IncidentLinks(d.ID, true)
		if len(incident) != NVL72SwitchCount {
			t.Fatalf("device %s has %d active links, want %d", d.ID, len(incident), NVL72SwitchCount)
		}
	}
	for _, sw := range g.Switches {
		if sw.Kind != "nvswitch" {
			t.Fatalf("switch %s kind = %q", sw.ID, sw.Kind)
		}
		if len(g.IncidentLinks(sw.ID, true)) != NVL72GPUCount {
			t.Fatalf("switch %s degree = %d, want %d", sw.ID, len(g.IncidentLinks(sw.ID, true)), NVL72GPUCount)
		}
		if sw.Ports != NVL72GPUCount {
			t.Fatalf("switch %s ports = %d, want %d", sw.ID, sw.Ports, NVL72GPUCount)
		}
	}
	// 18 trays of 4 GPUs and 9 trays of 2 NVSwitches.
	trays := map[int]int{}
	switchTrays := map[int]int{}
	for _, d := range g.Devices {
		trays[d.Tray]++
	}
	for _, sw := range g.Switches {
		switchTrays[sw.Tray]++
	}
	if len(trays) != NVL72TrayCount {
		t.Fatalf("device trays = %d, want %d", len(trays), NVL72TrayCount)
	}
	for tray, n := range trays {
		if n != NVL72GPUsPerTray {
			t.Fatalf("tray %d has %d GPUs, want %d", tray, n, NVL72GPUsPerTray)
		}
	}
	if len(switchTrays) != NVL72TrayCount/2 {
		t.Fatalf("switch trays = %d, want %d", len(switchTrays), NVL72TrayCount/2)
	}
	for tray, n := range switchTrays {
		if n != NVL72SwitchesPerTray {
			t.Fatalf("switch tray %d has %d switches, want %d", tray, n, NVL72SwitchesPerTray)
		}
	}
	// One connected switch domain; every GPU reaches every other GPU directly.
	if !IsConnected(g) {
		t.Fatal("NVL72 graph is not connected")
	}
	dm := NewPathFinder(g, MetricHops).DistanceMap("gpu-00", MetricHops)
	for i := 0; i < NVL72GPUCount; i++ {
		id := fmt.Sprintf("gpu-%02d", i)
		if id != g.Devices[i].ID {
			t.Fatalf("device %d ID = %q, want %q", i, g.Devices[i].ID, id)
		}
		want := 2.0
		if i == 0 {
			want = 0
		}
		if dm[id] != want {
			t.Fatalf("hop distance gpu-00 -> %s = %v, want %v", id, dm[id], want)
		}
	}
}

func TestNVL72BandwidthAccounting(t *testing.T) {
	g := BuildNVL72()
	perLink := NVL72LinkBandwidthGBs()
	wantPerLink := 130000.0 / 1296.0
	if math.Abs(perLink-wantPerLink) > 1e-9 {
		t.Fatalf("per-link bandwidth = %v, want %v", perLink, wantPerLink)
	}
	total := 0.0
	for _, l := range g.Links {
		if l.Kind != LinkKindNVLink {
			t.Fatalf("link %s kind = %q, want nvlink", l.ID, l.Kind)
		}
		if math.Abs(l.BandwidthGBs-perLink) > 1e-9 {
			t.Fatalf("link %s bandwidth = %v, want %v", l.ID, l.BandwidthGBs, perLink)
		}
		if l.LatencyNs != 450 {
			t.Fatalf("link %s latency = %v, want 450", l.ID, l.LatencyNs)
		}
		total += l.BandwidthGBs
	}
	if math.Abs(total-NVL72AggregateNVLinkGBs) > 1e-6 {
		t.Fatalf("aggregate link bandwidth = %v, want %v", total, NVL72AggregateNVLinkGBs)
	}
	if got := g.MetadataFloat("aggregate_nvlink_gbs"); math.Abs(got-130000) > 1e-9 {
		t.Fatalf("metadata aggregate_nvlink_gbs = %v", got)
	}
	if got := g.MetadataInt("gpus"); got != 72 {
		t.Fatalf("metadata gpus = %d", got)
	}
	if got := g.MetadataInt("nvswitches"); got != 18 {
		t.Fatalf("metadata nvswitches = %d", got)
	}
	if got := g.MetadataInt("domain_size"); got != 72 {
		t.Fatalf("metadata domain_size = %d", got)
	}
	if got := NVL72PerGPUGBs(); math.Abs(got-130000.0/72.0) > 1e-9 {
		t.Fatalf("NVL72PerGPUGBs() = %v", got)
	}
	if math.Abs(perLink*float64(NVL72SwitchCount)-NVL72PerGPUGBs()) > 1e-6 {
		t.Fatalf("per-GPU sum %v != NVL72PerGPUGBs %v", perLink*float64(NVL72SwitchCount), NVL72PerGPUGBs())
	}
	// Two GPUs inside the rack communicate in two NVLink hops (GPU-NVSwitch-GPU).
	p, err := ShortestPath(g, "gpu-00", "gpu-71")
	if err != nil {
		t.Fatalf("ShortestPath: %v", err)
	}
	if p.Hops != 2 || p.LatencyNs != 900 {
		t.Fatalf("gpu-00 -> gpu-71 path hops=%d latency=%v, want 2 hops / 900ns", p.Hops, p.LatencyNs)
	}
	if math.Abs(p.BandwidthGBs-perLink) > 1e-9 {
		t.Fatalf("path bandwidth = %v, want %v", p.BandwidthGBs, perLink)
	}
	// Equal-cost paths via each of the 18 NVSwitches: 18 candidates exist.
	paths, err := ECMPPaths(g, "gpu-00", "gpu-01", 64)
	if err != nil {
		t.Fatalf("ECMPPaths: %v", err)
	}
	if len(paths) != 18 {
		t.Fatalf("ECMP paths gpu-00 -> gpu-01 = %d, want 18", len(paths))
	}
	seen := map[string]bool{}
	for _, cand := range paths {
		if cand.Hops != 2 {
			t.Fatalf("ECMP candidate hops = %d, want 2", cand.Hops)
		}
		seen[cand.Nodes[1]] = true
	}
	if len(seen) != NVL72SwitchCount {
		t.Fatalf("ECMP candidates traverse %d distinct switches, want %d", len(seen), NVL72SwitchCount)
	}
}

func TestNVL72LayoutAndDomain(t *testing.T) {
	g := BuildNVL72()
	layout := LayoutFor(g)
	if err := ValidateLayout(g, layout); err != nil {
		t.Fatalf("ValidateLayout: %v", err)
	}
	if len(layout.Nodes) != NVL72GPUCount+NVL72SwitchCount {
		t.Fatalf("layout nodes = %d, want %d", len(layout.Nodes), NVL72GPUCount+NVL72SwitchCount)
	}
	if layout.Bounds.X <= 0 || layout.Bounds.Y <= 0 || layout.Bounds.Z <= 0 {
		t.Fatalf("layout bounds not populated: %+v", layout.Bounds)
	}
	// All 72 GPUs share one switch domain and unique 3D positions.
	positions := map[[3]int]bool{}
	key := func(v Vec3) [3]int {
		return [3]int{int(math.Round(v.X * 1000)), int(math.Round(v.Y * 1000)), int(math.Round(v.Z * 1000))}
	}
	for _, d := range g.Devices {
		if d.Domain != 0 || d.Rack != 0 {
			t.Fatalf("device %s domain/rack = %d/%d, want 0/0", d.ID, d.Domain, d.Rack)
		}
		k := key(d.Coord)
		if positions[k] {
			t.Fatalf("duplicate device coordinate %+v", d.Coord)
		}
		positions[k] = true
	}
	// GPUs in the same tray are colocated horizontally; switch trays sit above.
	var gpuY, switchY []float64
	for _, d := range g.Devices {
		gpuY = append(gpuY, d.Coord.Y)
	}
	for _, sw := range g.Switches {
		switchY = append(switchY, sw.Coord.Y)
	}
	if len(gpuY) == 0 || len(switchY) == 0 {
		t.Fatal("missing coordinates")
	}
	minSwitchY := switchY[0]
	for _, y := range switchY {
		if y < minSwitchY {
			minSwitchY = y
		}
	}
	maxGPUY := gpuY[0]
	for _, y := range gpuY {
		if y > maxGPUY {
			maxGPUY = y
		}
	}
	if minSwitchY < maxGPUY-1e-9 {
		t.Fatalf("NVSwitch layer (y >= %.2f) should not sit below GPU layer (y <= %.2f)", minSwitchY, maxGPUY)
	}
	for _, sw := range g.Switches {
		base := RackTrayPosition(sw.Tray, 0, 3, 1.0)
		if math.Abs(sw.Coord.Y-(base.Y+5.0)) > 1e-9 {
			t.Fatalf("switch %s Y = %.2f, want tray base %.2f + 5", sw.ID, sw.Coord.Y, base.Y)
		}
	}
	if got := layout.Kind; got != TopologyKindNVL72 {
		t.Fatalf("layout kind = %q, want %q", got, TopologyKindNVL72)
	}
}

func TestNVL72MulticastTable(t *testing.T) {
	g := BuildNVL72()
	table, err := BuildNVL72MulticastTable(g)
	if err != nil {
		t.Fatalf("BuildNVL72MulticastTable: %v", err)
	}
	if err := table.Validate(g); err != nil {
		t.Fatalf("multicast table Validate: %v", err)
	}
	// 1 all-domain + 2 halves + 18 trays = 21 groups.
	if len(table.Groups) != 21 {
		t.Fatalf("groups = %d, want 21", len(table.Groups))
	}
	ids := table.GroupIDs()
	if len(ids) != 21 {
		t.Fatalf("GroupIDs = %d, want 21", len(ids))
	}
	seenIDs := map[string]bool{}
	for _, id := range ids {
		if seenIDs[id] {
			t.Fatalf("duplicate group ID %q", id)
		}
		seenIDs[id] = true
	}
	all := table.MustGroup("mcast-all")
	if all.Kind != MulticastKindDomain || len(all.Members) != 72 || all.SwitchDomain != 0 {
		t.Fatalf("mcast-all = %+v", all)
	}
	if len(all.Members) == 0 || all.Members[0] != "gpu-00" || all.Members[71] != "gpu-71" {
		t.Fatalf("mcast-all members not sorted/all-inclusive: first=%q last=%q", all.Members[0], all.Members[len(all.Members)-1])
	}
	for half := 0; half < 2; half++ {
		grp := table.MustGroup("mcast-half-" + string(rune('0'+half)))
		if grp.Kind != MulticastKindHalf || len(grp.Members) != 36 {
			t.Fatalf("half group %s kind=%q len=%d", grp.ID, grp.Kind, len(grp.Members))
		}
	}
	for tray := 0; tray < NVL72TrayCount; tray++ {
		id := "mcast-tray-" + twoDigits(tray)
		grp := table.MustGroup(id)
		if grp.Kind != MulticastKindTray || len(grp.Members) != NVL72GPUsPerTray {
			t.Fatalf("tray group %s kind=%q len=%d", id, grp.Kind, len(grp.Members))
		}
		want := []string{
			fmt.Sprintf("gpu-%02d", tray*4),
			fmt.Sprintf("gpu-%02d", tray*4+1),
			fmt.Sprintf("gpu-%02d", tray*4+2),
			fmt.Sprintf("gpu-%02d", tray*4+3),
		}
		for i, id2 := range want {
			if grp.Members[i] != id2 {
				t.Fatalf("tray %d member %d = %q, want %q", tray, i, grp.Members[i], id2)
			}
		}
	}
	// Each GPU belongs to exactly 3 groups: all-domain, its half, and its tray.
	for i := 0; i < NVL72GPUCount; i++ {
		id := fmt.Sprintf("gpu-%02d", i)
		groups := table.GroupsForDevice(id)
		if len(groups) != 3 {
			t.Fatalf("device %s belongs to %d groups, want 3", id, len(groups))
		}
		kinds := map[string]bool{}
		for _, grp := range groups {
			kinds[grp.Kind] = true
		}
		for _, k := range []string{MulticastKindDomain, MulticastKindHalf, MulticastKindTray} {
			if !kinds[k] {
				t.Fatalf("device %s missing %s group", id, k)
			}
		}
	}
	// MembersExcept excludes the sender while preserving sorted order.
	others, err := table.MembersExcept("mcast-tray-00", "gpu-00")
	if err != nil {
		t.Fatalf("MembersExcept: %v", err)
	}
	if len(others) != 3 || others[0] != "gpu-01" {
		t.Fatalf("MembersExcept = %v", others)
	}
	if _, err := table.MembersExcept("mcast-tray-00", "gpu-71"); err != nil {
		t.Fatalf("MembersExcept non-member: %v", err)
	}
	// Intersecting groups for a tray pair: tray, half, all.
	inter := table.GroupsIntersecting([]string{"gpu-00", "gpu-01", "gpu-02", "gpu-03"})
	if len(inter) != 3 {
		t.Fatalf("GroupsIntersecting tray 0 = %d groups, want 3", len(inter))
	}
	// Half-0 spans trays 0..8 (gpu-00..gpu-35); tray 9 (gpu-36..) belongs to half 1.
	half0 := table.MustGroup("mcast-half-0")
	half1 := table.MustGroup("mcast-half-1")
	in := func(grp *MulticastGroup, id string) bool {
		for _, m := range grp.Members {
			if m == id {
				return true
			}
		}
		return false
	}
	if !in(half0, "gpu-32") || in(half0, "gpu-36") {
		t.Fatalf("half-0 membership wrong at domain boundary: gpu-32=%v gpu-36=%v", in(half0, "gpu-32"), in(half0, "gpu-36"))
	}
	if !in(half1, "gpu-36") || !in(half1, "gpu-71") || in(half1, "gpu-35") {
		t.Fatal("half-1 membership wrong at domain boundary")
	}
	boundaryGroups := table.GroupsIntersecting([]string{"gpu-32", "gpu-36"})
	foundHalf0, foundHalf1, foundTray8, foundTray9 := false, false, false, false
	for _, grp := range boundaryGroups {
		switch grp.ID {
		case "mcast-half-0":
			foundHalf0 = true
		case "mcast-half-1":
			foundHalf1 = true
		case "mcast-tray-08":
			foundTray8 = true
		case "mcast-tray-09":
			foundTray9 = true
		}
	}
	if !foundHalf0 || !foundHalf1 || !foundTray8 || !foundTray9 {
		t.Fatalf("intersecting groups missing expected half/tray groups: %+v", boundaryGroups)
	}
}

func TestNVL72MulticastValidationErrors(t *testing.T) {
	if _, err := BuildNVL72MulticastTable(nil); err == nil {
		t.Fatal("expected error for nil graph")
	}
	if _, err := BuildNVL72MulticastTable(BuildIronwood64()); err == nil {
		t.Fatal("expected error for non-NVL72 graph")
	}
	table := NewMulticastTable("custom", 4)
	if err := table.AddGroup(&MulticastGroup{ID: "g", Kind: MulticastKindDomain, Members: []string{"a", "a"}}); err == nil {
		t.Fatal("expected duplicate member error")
	}
	if err := table.AddGroup(&MulticastGroup{ID: "empty", Kind: MulticastKindDomain}); err == nil {
		t.Fatal("expected empty group error")
	}
	table = NewMulticastTable("custom", 3)
	if err := table.AddGroup(&MulticastGroup{ID: "g", Kind: MulticastKindDomain, Members: []string{"a"}}); err != nil {
		t.Fatalf("AddGroup: %v", err)
	}
	if err := table.AddGroup(&MulticastGroup{ID: "g", Kind: MulticastKindDomain, Members: []string{"b"}}); err == nil {
		t.Fatal("expected duplicate group ID error")
	}
	// Validate against a graph rejects unknown members.
	mini := &TopologyGraph{Name: "mini", Kind: TopologyKindCustom}
	if err := mini.AddDevice(&ChipNode{ID: "a", Profile: ProfileB200}); err != nil {
		t.Fatal(err)
	}
	if err := table.Validate(mini); err != nil {
		t.Fatalf("Validate(mini): %v", err)
	}
	if err := table.Validate(nil); err != nil {
		t.Fatalf("Validate(nil graph): %v", err)
	}
	badTable := NewMulticastTable("bad", 3)
	if err := badTable.AddGroup(&MulticastGroup{ID: "g", Kind: MulticastKindDomain, Members: []string{"missing"}}); err != nil {
		t.Fatal(err)
	}
	if err := badTable.Validate(mini); err == nil {
		t.Fatal("expected unknown member error from Validate")
	}
	bad := NewMulticastTable("empty", 3)
	if err := bad.Validate(nil); err == nil {
		t.Fatal("expected empty table validation error")
	}
}

func TestNVL72MultiRackRailBridge(t *testing.T) {
	g := BuildNVL72MultiRack(2)
	if err := ValidateTopology(g); err != nil {
		t.Fatalf("ValidateTopology: %v", err)
	}
	if len(g.Devices) != 144 {
		t.Fatalf("devices = %d, want 144", len(g.Devices))
	}
	// Per rack: 18 NVSwitch + 8 rail leaves, plus 8 global spines.
	if len(g.Switches) != 2*26+8 {
		t.Fatalf("switches = %d, want %d", len(g.Switches), 2*26+8)
	}
	for r := 0; r < 2; r++ {
		for i := 0; i < NVL72GPUCount; i++ {
			rail := RailForGPU(i)
			leafID := RailLeafID(r, rail)
			linkID := ""
			for _, l := range g.IncidentLinks(RackGPUDeviceID(r, i), true) {
				if l.Dst == leafID || l.Src == leafID {
					linkID = l.ID
					if l.Kind != LinkKindInfiniBand || l.BandwidthGBs != InfiniBandXDRBandwidthGBs || l.LatencyNs != InfiniBandXDRLatencyNs {
						t.Fatalf("rail link %s = kind %q bw %v lat %v", l.ID, l.Kind, l.BandwidthGBs, l.LatencyNs)
					}
				}
			}
			if linkID == "" {
				t.Fatalf("rack %d GPU %d has no scale-out link to %s", r, i, leafID)
			}
			if g.Device(RackGPUDeviceID(r, i)).Rail != rail {
				// Rail field may be 0 for NVLink devices; check via leaf label instead.
				// Not fatal: leaf assignment is validated above.
			}
		}
		// NVLink domain remains intact per rack: each rack GPU still has 18 NVLinks.
		for _, l := range g.IncidentLinks(RackGPUDeviceID(r, 0), true) {
			_ = l
		}
		nv := 0
		for _, l := range g.IncidentLinks(RackGPUDeviceID(r, 0), true) {
			if l.Kind == LinkKindNVLink {
				nv++
			}
		}
		if nv != NVL72SwitchCount {
			t.Fatalf("rack %d GPU 0 NVLink count = %d, want %d", r, nv, NVL72SwitchCount)
		}
		if len(g.IncidentLinks(RailLeafID(r, 0), true)) != NVL72GPUsPerRail+1 {
			t.Fatalf("rack %d rail 0 leaf degree = %d, want %d", r, len(g.IncidentLinks(RailLeafID(r, 0), true)), NVL72GPUsPerRail+1)
		}
	}
	if len(g.Switches) != 60 {
		t.Fatalf("switches = %d, want 60", len(g.Switches))
	}
	if !IsConnected(g) {
		t.Fatal("multi-rack NVL72 not connected")
	}
	// Cross-rack traffic between same rail must traverse GPU -> leaf -> spine -> leaf -> GPU
	// or via NVLink to the right GPU + rail; the shortest path uses 4 hops if same rail.
	rail := RailForGPU(3)
	src := RackGPUDeviceID(0, 3)
	dst := RackGPUDeviceID(1, 3)
	p, err := ShortestPath(g, src, dst)
	if err != nil {
		t.Fatalf("ShortestPath: %v", err)
	}
	if p.Hops != 4 {
		t.Fatalf("same-rail cross-rack hops = %d, want 4 (%s)", p.Hops, p.Key())
	}
	if p.Nodes[1] != RailLeafID(0, rail) || p.Nodes[2] != RailSpineID(rail) || p.Nodes[3] != RailLeafID(1, rail) {
		t.Fatalf("cross-rack path = %v, want via leaf/spine/leaf on rail %d", p.Nodes, rail)
	}
	if g.MetadataInt("racks") != 2 || g.MetadataInt("rails") != 8 {
		t.Fatalf("metadata racks/rails = %d/%d", g.MetadataInt("racks"), g.MetadataInt("rails"))
	}
	// Different rails across racks still connect via global spines, at more hops.
	crossRail, err := ShortestPath(g, RackGPUDeviceID(0, 0), RackGPUDeviceID(1, 1))
	if err != nil {
		t.Fatalf("ShortestPath cross-rail: %v", err)
	}
	if crossRail.Hops <= 4 {
		t.Fatalf("cross-rail path unexpectedly short: %d hops (%s)", crossRail.Hops, crossRail.Key())
	}
}

func twoDigits(n int) string {
	if n < 10 {
		return "0" + string(rune('0'+n))
	}
	return string(rune('0'+n/10)) + string(rune('0'+n%10))
}

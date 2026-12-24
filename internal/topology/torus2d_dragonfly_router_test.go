package topology

import (
	"fmt"
	"math"
	"sort"
	"testing"
)

func TestTorus2DTopologyAndWraparound(t *testing.T) {
	g, err := BuildTorus2DWithConfig(DefaultTorus2DConfig(4, 4))
	if err != nil {
		t.Fatalf("BuildTorus2DWithConfig: %v", err)
	}
	if err := ValidateTopology(g); err != nil {
		t.Fatalf("ValidateTopology: %v", err)
	}
	if g.Kind != TopologyKindTorus2D {
		t.Fatalf("kind = %q", g.Kind)
	}
	if len(g.Devices) != 16 || len(g.Links) != 32 {
		t.Fatalf("devices/links = %d/%d, want 16/32", len(g.Devices), len(g.Links))
	}
	if g.MetadataInt("dims_x") != 4 || g.MetadataInt("dims_y") != 4 || g.MetadataInt("chips") != 16 {
		t.Fatalf("metadata dims/chips mismatch: %v", g.Metadata)
	}
	if got := g.MetadataInts("dims"); len(got) != 2 || got[0] != 4 || got[1] != 4 {
		t.Fatalf("metadata dims = %v", got)
	}
	if g.MetadataString("profile") != ProfileTrillium || g.MetadataString("topology") != "2d-torus" {
		t.Fatalf("metadata profile/topology = %q/%q", g.MetadataString("profile"), g.MetadataString("topology"))
	}
	perLink := g.Links[0].BandwidthGBs
	if perLink <= 0 {
		t.Fatalf("non-positive link bandwidth %v", perLink)
	}
	if math.Abs(perLink*4-ProfileTrilliumSpec().LinkBandwidthGBs) > 1e-6 {
		t.Fatalf("per-link BW %v * 4 != Trillium ICI %v", perLink, ProfileTrilliumSpec().LinkBandwidthGBs)
	}
	for _, d := range g.Devices {
		if d.Profile != ProfileTrillium {
			t.Fatalf("device %s profile = %q", d.ID, d.Profile)
		}
		if d.Spec.HBMGB <= 0 || d.Spec.Name != ProfileTrillium {
			t.Fatalf("device %s spec not resolved: %+v", d.ID, d.Spec)
		}
		inc := g.IncidentLinks(d.ID, true)
		if len(inc) != 4 {
			t.Fatalf("device %s degree = %d, want 4", d.ID, len(inc))
		}
		for _, l := range inc {
			if l.Kind != LinkKindICI || l.LatencyNs != ProfileTrilliumSpec().LinkLatencyNs {
				t.Fatalf("link %s kind=%q latency=%v", l.ID, l.Kind, l.LatencyNs)
			}
		}
	}
	if !IsConnected(g) {
		t.Fatal("2D torus is not connected")
	}
	if err := ValidateLayout(g, LayoutFor(g)); err != nil {
		t.Fatalf("ValidateLayout: %v", err)
	}
	wrapLabels := 0
	for _, l := range g.Links {
		if l.Labels["wrap"] == "true" {
			wrapLabels++
		}
	}
	// Each axis ring of 4 has one closing link: 4 rings per axis * 2 axes.
	if wrapLabels != 8 {
		t.Fatalf("wrap links = %d, want 8", wrapLabels)
	}
	// Index layout: x fastest.
	for i, d := range g.Devices {
		if d.ID != Torus2DDeviceID(i) {
			t.Fatalf("device %d ID = %q, want %q", i, d.ID, Torus2DDeviceID(i))
		}
		if d.Grid != [3]int{i % 4, i / 4, 0} {
			t.Fatalf("device %s grid = %v", d.ID, d.Grid)
		}
	}

	// Router: 8x8 coordinates and wrap-around.
	r := NewTorus2DRouter(8, 8)
	if r.NumNodes() != 64 {
		t.Fatalf("NumNodes = %d, want 64", r.NumNodes())
	}
	if r.Dims != [2]int{8, 8} {
		t.Fatalf("router dims = %v", r.Dims)
	}
	hopCases := []struct {
		src, dst Torus2DCoord
		want     int
	}{
		{Torus2DCoord{0, 0}, Torus2DCoord{0, 0}, 0},
		{Torus2DCoord{0, 0}, Torus2DCoord{1, 0}, 1},
		{Torus2DCoord{0, 0}, Torus2DCoord{7, 0}, 1},
		{Torus2DCoord{7, 0}, Torus2DCoord{0, 0}, 1},
		{Torus2DCoord{0, 7}, Torus2DCoord{0, 0}, 1},
		{Torus2DCoord{0, 0}, Torus2DCoord{4, 0}, 4},
		{Torus2DCoord{0, 0}, Torus2DCoord{6, 6}, 4},
		{Torus2DCoord{1, 2}, Torus2DCoord{3, 5}, 5},
	}
	for _, tc := range hopCases {
		if got := r.HopDistance(tc.src, tc.dst); got != tc.want {
			t.Fatalf("HopDistance(%v -> %v) = %d, want %d", tc.src, tc.dst, got, tc.want)
		}
		steps := r.Route(tc.src, tc.dst)
		if len(steps) != tc.want {
			t.Fatalf("Route(%v -> %v) = %d steps, want %d", tc.src, tc.dst, len(steps), tc.want)
		}
		if len(steps) > 0 && steps[len(steps)-1].Coord != tc.dst {
			t.Fatalf("route ends at %v, want %v", steps[len(steps)-1].Coord, tc.dst)
		}
	}
	// 0,0 -> 7,6 wraps x (1 hop) then walks y forward 6 hops? y delta=6 > 2 => wraps -2 (2 hops).
	// Total 3 hops, X steps precede Y steps.
	steps := r.Route(Torus2DCoord{0, 0}, Torus2DCoord{7, 6})
	if len(steps) != 3 {
		t.Fatalf("route 0,0 -> 7,6 has %d steps, want 3", len(steps))
	}
	if steps[0].Axis != 0 || steps[0].Direction != -1 || !steps[0].Wrapped || steps[0].Coord != (Torus2DCoord{7, 0}) {
		t.Fatalf("step 0 = %+v", steps[0])
	}
	if steps[1].Axis != 1 || steps[1].Direction != -1 || !steps[1].Wrapped || steps[1].Coord != (Torus2DCoord{7, 7}) {
		t.Fatalf("step 1 = %+v", steps[1])
	}
	if steps[2].Axis != 1 || steps[2].Direction != -1 || steps[2].Wrapped || steps[2].Coord != (Torus2DCoord{7, 6}) {
		t.Fatalf("step 2 = %+v", steps[2])
	}
	if got := r.WrapCount(Torus2DCoord{0, 0}, Torus2DCoord{7, 6}); got != 2 {
		t.Fatalf("WrapCount = %d, want 2", got)
	}
	if got := r.WrapCount(Torus2DCoord{7, 7}, Torus2DCoord{0, 0}); got != 2 {
		t.Fatalf("WrapCount corner-to-corner = %d, want 2", got)
	}
	// Index <-> coord mapping and normalization.
	for idx := 0; idx < 64; idx++ {
		c := r.CoordOf(idx)
		if r.IndexOf(c) != idx {
			t.Fatalf("IndexOf(CoordOf(%d)) = %d", idx, r.IndexOf(c))
		}
	}
	if c := r.Normalize(Torus2DCoord{-1, 9}); c != (Torus2DCoord{7, 1}) {
		t.Fatalf("Normalize = %v", c)
	}

	// On-graph routing in the 4x4 topology: (0,0) -> (3,3) wraps both axes.
	p, err := Torus2DRouteOnGraph(g, "tpu2d-000", "tpu2d-015")
	if err != nil {
		t.Fatalf("Torus2DRouteOnGraph: %v", err)
	}
	if p.Hops != 2 || len(p.Nodes) != 3 {
		t.Fatalf("hops=%d nodes=%v, want 2 hops", p.Hops, p.Nodes)
	}
	wantNodes := []string{"tpu2d-000", "tpu2d-003", "tpu2d-015"}
	for i, id := range wantNodes {
		if p.Nodes[i] != id {
			t.Fatalf("path node %d = %q, want %q", i, p.Nodes[i], id)
		}
	}
	if math.Abs(p.LatencyNs-2*ProfileTrilliumSpec().LinkLatencyNs) > 1e-9 {
		t.Fatalf("path latency = %v", p.LatencyNs)
	}
	if math.Abs(p.BandwidthGBs-perLink) > 1e-9 {
		t.Fatalf("path bandwidth = %v, want %v", p.BandwidthGBs, perLink)
	}
	for _, lid := range p.Links {
		if g.Link(lid).Labels["wrap"] != "true" {
			t.Fatalf("expected wrapping link, got %s", lid)
		}
	}
	// On-graph route matches the hop-shortest PathFinder distance for every pair.
	pf := NewPathFinder(g, MetricHops)
	dist := pf.DistanceMap("tpu2d-000", MetricHops)
	for i := 0; i < 16; i++ {
		id := Torus2DDeviceID(i)
		router, err := Torus2DRouterFromGraph(g)
		if err != nil {
			t.Fatal(err)
		}
		want := float64(router.HopDistance(Torus2DCoord{0, 0}, router.CoordOf(i)))
		if dist[id] != want {
			t.Fatalf("hop distance to %s = %v, want %v", id, dist[id], want)
		}
		rp, err := Torus2DRouteOnGraph(g, "tpu2d-000", id)
		if err != nil {
			t.Fatalf("route to %s: %v", id, err)
		}
		if float64(rp.Hops) != want {
			t.Fatalf("route to %s hops=%d, want %v", id, rp.Hops, want)
		}
	}

	// A failed wrapping link breaks the deterministic wrap route.
	wrapLink := ""
	for _, l := range g.Links {
		if (l.Src == "tpu2d-000" && l.Dst == "tpu2d-003") || (l.Src == "tpu2d-003" && l.Dst == "tpu2d-000") {
			wrapLink = l.ID
		}
	}
	if wrapLink == "" {
		t.Fatal("wrap link between tpu2d-000 and tpu2d-003 not found")
	}
	if err := FailLink(g, wrapLink); err != nil {
		t.Fatal(err)
	}
	if _, err := Torus2DRouteOnGraph(g, "tpu2d-000", "tpu2d-015"); err == nil {
		t.Fatal("expected error when wrap link is down")
	}
	if err := RestoreLink(g, wrapLink); err != nil {
		t.Fatal(err)
	}
	if p2, err := Torus2DRouteOnGraph(g, "tpu2d-000", "tpu2d-000"); err != nil || p2.Hops != 0 || len(p2.Nodes) != 1 {
		t.Fatalf("self route = %+v, err=%v", p2, err)
	}
	if _, err := Torus2DRouteOnGraph(g, "tpu2d-000", "missing"); err == nil {
		t.Fatal("expected error for unknown device")
	}
}

func TestTorus64AndConfigValidation(t *testing.T) {
	g := BuildTorus64()
	if err := ValidateTopology(g); err != nil {
		t.Fatalf("ValidateTopology: %v", err)
	}
	if len(g.Devices) != 64 || len(g.Links) != 128 {
		t.Fatalf("Torus-64 devices/links = %d/%d", len(g.Devices), len(g.Links))
	}
	if g.Name != "Torus-64" {
		t.Fatalf("name = %q", g.Name)
	}
	router, err := Torus2DRouterFromGraph(g)
	if err != nil {
		t.Fatal(err)
	}
	if router.Dims != [2]int{8, 8} {
		t.Fatalf("router dims = %v", router.Dims)
	}
	// 8x8 torus diameter: 4 hops per axis => 8.
	m := AnalyzeTopology(g)
	if !m.Connected || m.DiameterHops != 8 {
		t.Fatalf("connected=%v diameter=%d, want true/8", m.Connected, m.DiameterHops)
	}
	// Wrap corner-to-corner across the 8x8 fabric.
	p, err := Torus2DRouteOnGraph(g, "tpu2d-000", "tpu2d-063")
	if err != nil {
		t.Fatal(err)
	}
	if p.Hops != 2 {
		t.Fatalf("corner-to-corner hops = %d, want 2", p.Hops)
	}
	// Zero dimensions default to 8x8.
	if def := BuildTorus2D(0, 0); len(def.Devices) != 64 || len(def.Links) != 128 {
		t.Fatalf("default BuildTorus2D devices/links = %d/%d", len(def.Devices), len(def.Links))
	}
	// 2x2 torus still produces a connected ring on each axis.
	small, err := BuildTorus2DWithConfig(DefaultTorus2DConfig(2, 2))
	if err != nil {
		t.Fatal(err)
	}
	if len(small.Devices) != 4 || len(small.Links) != 8 {
		t.Fatalf("2x2 devices/links = %d/%d", len(small.Devices), len(small.Links))
	}
	if !IsConnected(small) {
		t.Fatal("2x2 torus disconnected")
	}
	if _, err := BuildTorus2DWithConfig(Torus2DConfig{X: 1, Y: 4}); err == nil {
		t.Fatal("expected error for X=1")
	}
	if _, err := BuildTorus2DWithConfig(Torus2DConfig{X: 4, Y: 0}); err == nil {
		t.Fatal("expected error for Y=0")
	}
	if _, err := BuildTorus2DWithConfig(Torus2DConfig{X: 4, Y: 4, Profile: "NoSuchChip"}); err == nil {
		t.Fatal("expected error for unknown profile")
	}
	cfg := DefaultTorus2DConfig(4, 4)
	cfg.Profile = "no-such-profile"
	if _, err := BuildTorus2DWithConfig(cfg); err == nil {
		t.Fatal("expected error for unknown profile via default config")
	}
	if _, err := Torus2DRouterFromGraph(nil); err == nil {
		t.Fatal("expected error for nil graph")
	}
	// Ironwood metadata exposes dims_x/dims_y, so the 2D router reads a 4x4
	// slice; a graph without 2D dimension metadata is rejected.
	if r3, err := Torus2DRouterFromGraph(BuildIronwood64()); err != nil || r3.Dims != [2]int{4, 4} {
		t.Fatalf("Torus2DRouterFromGraph(ironwood) = %+v, err=%v", r3, err)
	}
	if _, err := Torus2DRouterFromGraph(BuildNVL72()); err == nil {
		t.Fatal("expected error for graph without 2D torus dimension metadata")
	}
	if _, err := Torus2DRouteOnGraph(nil, "a", "b"); err == nil {
		t.Fatal("expected error for nil graph")
	}
	// Custom bandwidth/latency overrides are honored.
	custom := DefaultTorus2DConfig(4, 4)
	custom.Name = "CustomTorus"
	custom.LinkBandwidthGBs = 321
	custom.LatencyNs = 77
	customG, err := BuildTorus2DWithConfig(custom)
	if err != nil {
		t.Fatal(err)
	}
	if customG.Name != "CustomTorus" || customG.Links[0].BandwidthGBs != 321 || customG.Links[0].LatencyNs != 77 {
		t.Fatalf("custom overrides not applied: %+v", customG.Links[0])
	}
}

func TestDragonflyTopology(t *testing.T) {
	g := BuildDragonfly64()
	if err := ValidateTopology(g); err != nil {
		t.Fatalf("ValidateTopology: %v", err)
	}
	if g.Kind != TopologyKindDragonfly {
		t.Fatalf("kind = %q", g.Kind)
	}
	if len(g.Devices) != 64 {
		t.Fatalf("devices = %d, want 64", len(g.Devices))
	}
	if len(g.Switches) != 16 {
		t.Fatalf("routers = %d, want 16", len(g.Switches))
	}
	roles := map[string]int{}
	for _, l := range g.Links {
		roles[l.Labels["role"]]++
	}
	if roles["host"] != 64 || roles["local"] != 24 || roles["global"] != 24 || len(g.Links) != 112 {
		t.Fatalf("link role counts = %v (total %d), want host=64 local=24 global=24", roles, len(g.Links))
	}
	for _, l := range g.Links {
		switch l.Labels["role"] {
		case "host":
			if l.Kind != LinkKindDragonflyMesh || l.BandwidthGBs != DragonflyHostBandwidthGBs || l.LatencyNs != DragonflyHostLatencyNs {
				t.Fatalf("host link %s = kind %q bw %v lat %v", l.ID, l.Kind, l.BandwidthGBs, l.LatencyNs)
			}
		case "local":
			if l.Kind != LinkKindDragonflyMesh || l.BandwidthGBs != DragonflyLocalBandwidthGBs || l.LatencyNs != DragonflyLocalLatencyNs {
				t.Fatalf("local link %s = kind %q bw %v lat %v", l.ID, l.Kind, l.BandwidthGBs, l.LatencyNs)
			}
		case "global":
			if l.Kind != LinkKindOptical || l.BandwidthGBs != DragonflyGlobalBandwidthGBs || l.LatencyNs != DragonflyGlobalLatencyNs {
				t.Fatalf("global link %s = kind %q bw %v lat %v", l.ID, l.Kind, l.BandwidthGBs, l.LatencyNs)
			}
		default:
			t.Fatalf("link %s has unexpected role %q", l.ID, l.Labels["role"])
		}
	}
	if g.MetadataInt("groups") != 4 || g.MetadataInt("routers_per_group") != 4 ||
		g.MetadataInt("hosts_per_router") != 4 || g.MetadataInt("hosts") != 64 ||
		g.MetadataInt("routers") != 16 || g.MetadataInt("local_links") != 24 ||
		g.MetadataInt("global_links") != 24 {
		t.Fatalf("metadata counts wrong: %v", g.Metadata)
	}
	if g.MetadataString("profile") != ProfileB200 || g.MetadataString("topology") != "dragonfly" {
		t.Fatalf("metadata profile/topology = %q/%q", g.MetadataString("profile"), g.MetadataString("topology"))
	}
	// Each router has H host links, R-1 local links and G-1 global links.
	for _, sw := range g.Switches {
		if sw.Kind != DragonflyRouterKind {
			t.Fatalf("switch %s kind = %q", sw.ID, sw.Kind)
		}
		if sw.Ports != 10 {
			t.Fatalf("router %s ports = %d, want 10", sw.ID, sw.Ports)
		}
		if len(g.IncidentLinks(sw.ID, true)) != 10 {
			t.Fatalf("router %s degree = %d, want 10", sw.ID, len(g.IncidentLinks(sw.ID, true)))
		}
	}
	for i, d := range g.Devices {
		grp, r, h := i/16, (i/4)%4, i%4
		wantID := DragonflyDeviceID(grp, r, h)
		if d.ID != wantID {
			t.Fatalf("device %d ID = %q, want %q", i, d.ID, wantID)
		}
		if d.Index != i || d.Domain != grp || d.Rack != r || d.Tray != h {
			t.Fatalf("device %s fields index/domain/rack/tray = %d/%d/%d/%d", d.ID, d.Index, d.Domain, d.Rack, d.Tray)
		}
		if d.Profile != ProfileB200 {
			t.Fatalf("device %s profile = %q", d.ID, d.Profile)
		}
		if len(g.IncidentLinks(d.ID, true)) != 1 {
			t.Fatalf("device %s degree = %d, want 1", d.ID, len(g.IncidentLinks(d.ID, true)))
		}
	}
	if !IsConnected(g) {
		t.Fatal("dragonfly not connected")
	}
	if err := ValidateLayout(g, LayoutFor(g)); err != nil {
		t.Fatalf("ValidateLayout: %v", err)
	}
	// Group helpers.
	if got := DragonflyGroupOf(g, "df-dev-1-2-3"); got != 1 {
		t.Fatalf("group of host = %d, want 1", got)
	}
	if got := DragonflyGroupOf(g, DragonflyRouterID(3, 0)); got != 3 {
		t.Fatalf("group of router = %d, want 3", got)
	}
	if got := DragonflyGroupOf(g, "bogus"); got != -1 {
		t.Fatalf("group of bogus = %d, want -1", got)
	}
	if got := DragonflyGroupOf(nil, "x"); got != -1 {
		t.Fatalf("group on nil graph = %d, want -1", got)
	}
	hosts := DragonflyGroupHosts(g, 2)
	if len(hosts) != 16 {
		t.Fatalf("group 2 hosts = %d, want 16", len(hosts))
	}
	if !sort.StringsAreSorted(hosts) {
		t.Fatalf("group hosts not sorted: %v", hosts)
	}
	if hosts[0] != "df-dev-2-0-0" || hosts[15] != "df-dev-2-3-3" {
		t.Fatalf("group hosts endpoints = %q .. %q", hosts[0], hosts[15])
	}
	// Direct all-to-all connectivity within a group (router clique).
	for i := 0; i < 4; i++ {
		for j := i + 1; j < 4; j++ {
			if l := findActiveLinkBetween(g, DragonflyRouterID(0, i), DragonflyRouterID(0, j)); l == nil || l.Labels["role"] != "local" {
				t.Fatalf("missing local link between routers 0-%d and 0-%d", i, j)
			}
		}
	}
	// Every pair of groups has an optical link for each router index.
	for ga := 0; ga < 4; ga++ {
		for gb := ga + 1; gb < 4; gb++ {
			for r := 0; r < 4; r++ {
				l := findActiveLinkBetween(g, DragonflyRouterID(ga, r), DragonflyRouterID(gb, r))
				if l == nil || l.Kind != LinkKindOptical {
					t.Fatalf("missing global optical link g%d-g%d r%d", ga, gb, r)
				}
			}
		}
	}
}

func TestDragonflyRoutingMinimalAndValiant(t *testing.T) {
	g := BuildDragonfly64()
	eng, err := NewDragonflyRouteEngine(g)
	if err != nil {
		t.Fatalf("NewDragonflyRouteEngine: %v", err)
	}
	if eng.Groups != 4 || eng.RoutersPerGroup != 4 || eng.HostsPerRouter != 4 {
		t.Fatalf("engine dims = %d/%d/%d", eng.Groups, eng.RoutersPerGroup, eng.HostsPerRouter)
	}
	if got := eng.SortedGroups(); len(got) != 4 || got[0] != 0 || got[3] != 3 {
		t.Fatalf("SortedGroups = %v", got)
	}
	if _, err := eng.RouterID(0, 4); err == nil {
		t.Fatal("expected error for out-of-range router")
	}
	if _, err := eng.RouterID(4, 0); err == nil {
		t.Fatal("expected error for out-of-range group")
	}
	if _, err := eng.HostLocation("nope"); err == nil {
		t.Fatal("expected error for unknown host")
	}
	if loc, err := eng.HostLocation("df-dev-2-1-3"); err != nil || loc != [3]int{2, 1, 3} {
		t.Fatalf("HostLocation = %v, err=%v", loc, err)
	}

	// Same-router intra-group path: host -> router -> host (2 host links).
	same1, same2 := DragonflyDeviceID(0, 0, 0), DragonflyDeviceID(0, 0, 2)
	p, err := eng.Route(same1, same2, DragonflyPolicyMinimal, "")
	if err != nil {
		t.Fatalf("same-router route: %v", err)
	}
	if p.Hops != 2 || len(p.Nodes) != 3 {
		t.Fatalf("same-router hops=%d nodes=%v, want 2", p.Hops, p.Nodes)
	}
	if p.Nodes[1] != DragonflyRouterID(0, 0) {
		t.Fatalf("same-router path midpoint = %q", p.Nodes[1])
	}
	if p.LatencyNs != 800 || p.BandwidthGBs != DragonflyHostBandwidthGBs {
		t.Fatalf("same-router latency=%v bw=%v, want 800 / 200", p.LatencyNs, p.BandwidthGBs)
	}
	if DragonflyPathGlobalHops(g, p) != 0 || DragonflyPathLocalHops(g, p) != 0 {
		t.Fatalf("same-router global/local hops = %d/%d", DragonflyPathGlobalHops(g, p), DragonflyPathLocalHops(g, p))
	}

	// Intra-group, different routers: host -> router A -> local -> router B -> host.
	diff := DragonflyDeviceID(0, 1, 2)
	p, err = eng.MinimalRoute(same1, diff)
	if err != nil {
		t.Fatalf("intra-group minimal: %v", err)
	}
	wantNodes := []string{same1, DragonflyRouterID(0, 0), DragonflyRouterID(0, 1), diff}
	if p.Hops != 3 || len(p.Nodes) != 4 {
		t.Fatalf("intra-group minimal hops=%d nodes=%v, want 3", p.Hops, p.Nodes)
	}
	for i, id := range wantNodes {
		if p.Nodes[i] != id {
			t.Fatalf("intra-group node %d = %q, want %q", i, p.Nodes[i], id)
		}
	}
	if p.LatencyNs != 400+500+400 {
		t.Fatalf("intra-group latency = %v, want 1300", p.LatencyNs)
	}
	if p.BandwidthGBs != DragonflyHostBandwidthGBs {
		t.Fatalf("intra-group bandwidth = %v, want 200", p.BandwidthGBs)
	}
	if DragonflyPathGlobalHops(g, p) != 0 || DragonflyPathLocalHops(g, p) != 1 {
		t.Fatalf("intra-group global/local hops = %d/%d, want 0/1", DragonflyPathGlobalHops(g, p), DragonflyPathLocalHops(g, p))
	}
	// Valiant routing never leaves the group for intra-group traffic.
	pv, err := eng.Route(same1, diff, DragonflyPolicyValiant, "flow-intra")
	if err != nil {
		t.Fatalf("intra-group valiant: %v", err)
	}
	if DragonflyPathGlobalHops(g, pv) != 0 || pv.LatencyNs != 1300 {
		t.Fatalf("intra-group valiant global hops=%d latency=%v", DragonflyPathGlobalHops(g, pv), pv.LatencyNs)
	}

	// Inter-group minimal with matching router index: host -> global -> host.
	src := DragonflyDeviceID(0, 1, 0)
	dstSameR := DragonflyDeviceID(2, 1, 3)
	p, err = eng.MinimalRoute(src, dstSameR)
	if err != nil {
		t.Fatalf("inter-group same-router minimal: %v", err)
	}
	if p.Hops != 3 || len(p.Nodes) != 4 {
		t.Fatalf("inter-group same-router hops=%d nodes=%v, want 3", p.Hops, p.Nodes)
	}
	wantNodes = []string{src, DragonflyRouterID(0, 1), DragonflyRouterID(2, 1), dstSameR}
	for i, id := range wantNodes {
		if p.Nodes[i] != id {
			t.Fatalf("inter-group same-router node %d = %q, want %q", i, p.Nodes[i], id)
		}
	}
	if p.LatencyNs != 400+1800+400 {
		t.Fatalf("inter-group minimal latency = %v, want 2600", p.LatencyNs)
	}
	if DragonflyPathGlobalHops(g, p) != 1 || DragonflyPathLocalHops(g, p) != 0 {
		t.Fatalf("inter-group minimal global/local hops = %d/%d, want 1/0", DragonflyPathGlobalHops(g, p), DragonflyPathLocalHops(g, p))
	}

	// Inter-group minimal with different router indices requires one local
	// hop onto the destination router index in the source group.
	dstDiffR := DragonflyDeviceID(1, 2, 0)
	p, err = eng.MinimalRoute(src, dstDiffR)
	if err != nil {
		t.Fatalf("inter-group minimal: %v", err)
	}
	wantNodes = []string{src, DragonflyRouterID(0, 1), DragonflyRouterID(0, 2), DragonflyRouterID(1, 2), dstDiffR}
	if p.Hops != 4 || len(p.Nodes) != 5 {
		t.Fatalf("inter-group minimal hops=%d nodes=%v, want 4", p.Hops, p.Nodes)
	}
	for i, id := range wantNodes {
		if p.Nodes[i] != id {
			t.Fatalf("inter-group minimal node %d = %q, want %q", i, p.Nodes[i], id)
		}
	}
	if p.LatencyNs != 400+500+1800+400 {
		t.Fatalf("inter-group minimal latency = %v, want 3100", p.LatencyNs)
	}
	if p.BandwidthGBs != DragonflyHostBandwidthGBs {
		t.Fatalf("inter-group minimal bandwidth = %v", p.BandwidthGBs)
	}
	if DragonflyPathGlobalHops(g, p) != 1 || DragonflyPathLocalHops(g, p) != 1 {
		t.Fatalf("inter-group minimal global/local hops = %d/%d, want 1/1", DragonflyPathGlobalHops(g, p), DragonflyPathLocalHops(g, p))
	}

	// Intermediate group selection is deterministic, hashed, and never picks
	// the source or destination group.
	if _, err := eng.IntermediateGroup(-1, 1, "k"); err == nil {
		t.Fatal("expected error for negative src group")
	}
	if _, err := eng.IntermediateGroup(0, 4, "k"); err == nil {
		t.Fatal("expected error for out-of-range dst group")
	}
	seenMids := map[int]bool{}
	for i := 0; i < 64; i++ {
		key := fmt.Sprintf("flow-%d", i)
		mid1, err := eng.IntermediateGroup(0, 1, key)
		if err != nil {
			t.Fatalf("IntermediateGroup: %v", err)
		}
		mid2, _ := eng.IntermediateGroup(0, 1, key)
		if mid1 != mid2 {
			t.Fatalf("IntermediateGroup not deterministic for key %q: %d vs %d", key, mid1, mid2)
		}
		if mid1 == 0 || mid1 == 1 || mid1 < 2 || mid1 > 3 {
			t.Fatalf("IntermediateGroup(%q) = %d, must be 2 or 3", key, mid1)
		}
		seenMids[mid1] = true
	}
	if !seenMids[2] || !seenMids[3] {
		t.Fatalf("IntermediateGroup did not spread over both candidates: %v", seenMids)
	}

	// Valiant adaptive routing across groups: two global optical hops through a
	// hashed intermediate group, with a local hop between router indices when
	// the source and destination router indices differ.
	valKeys := []string{"flow-a", "flow-b", "flow-c", "flow-d", "flow-e", "flow-f"}
	for _, key := range valKeys {
		mid, _ := eng.IntermediateGroup(0, 1, key)
		pv, err := eng.Route(src, dstDiffR, DragonflyPolicyValiant, key)
		if err != nil {
			t.Fatalf("valiant route key %q: %v", key, err)
		}
		wantV := []string{
			src,
			DragonflyRouterID(0, 1),
			DragonflyRouterID(mid, 1),
			DragonflyRouterID(mid, 2),
			DragonflyRouterID(1, 2),
			dstDiffR,
		}
		if pv.Hops != 5 || len(pv.Nodes) != 6 {
			t.Fatalf("valiant hops=%d nodes=%v, want 5 hops", pv.Hops, pv.Nodes)
		}
		for i, id := range wantV {
			if pv.Nodes[i] != id {
				t.Fatalf("valiant node %d = %q, want %q", i, pv.Nodes[i], id)
			}
		}
		if pv.LatencyNs != 400+1800+500+1800+400 {
			t.Fatalf("valiant latency = %v, want 4900", pv.LatencyNs)
		}
		if pv.BandwidthGBs != DragonflyHostBandwidthGBs {
			t.Fatalf("valiant bandwidth = %v, want 200 (host links)", pv.BandwidthGBs)
		}
		if DragonflyPathGlobalHops(g, pv) != 2 || DragonflyPathLocalHops(g, pv) != 1 {
			t.Fatalf("valiant global/local hops = %d/%d, want 2/1", DragonflyPathGlobalHops(g, pv), DragonflyPathLocalHops(g, pv))
		}
		if pv.Fingerprint() == "" {
			t.Fatal("empty path fingerprint")
		}
		// Valiant uses twice as many global optical hops as minimal.
		if DragonflyPathGlobalHops(g, pv) != 2*DragonflyPathGlobalHops(g, p) {
			t.Fatalf("valiant global hops %d != 2 * minimal %d", DragonflyPathGlobalHops(g, pv), 2*DragonflyPathGlobalHops(g, p))
		}
	}
	// Valiant with equal router indices needs no local hop at the midpoint.
	pvSame, err := eng.Route(src, dstSameR, DragonflyPolicyValiant, "same-r")
	if err != nil {
		t.Fatal(err)
	}
	if pvSame.Hops != 4 || len(pvSame.Nodes) != 5 {
		t.Fatalf("valiant same-router hops=%d nodes=%v, want 4", pvSame.Hops, pvSame.Nodes)
	}
	if pvSame.LatencyNs != 400+1800+1800+400 {
		t.Fatalf("valiant same-router latency = %v, want 4400", pvSame.LatencyNs)
	}
	if DragonflyPathGlobalHops(g, pvSame) != 2 || DragonflyPathLocalHops(g, pvSame) != 0 {
		t.Fatalf("valiant same-router global/local hops = %d/%d", DragonflyPathGlobalHops(g, pvSame), DragonflyPathLocalHops(g, pvSame))
	}

	// Policy dispatch and error paths.
	pmin, err := eng.Route(src, dstDiffR, DragonflyPolicyMinimal, "k")
	if err != nil {
		t.Fatal(err)
	}
	if pmin.Fingerprint() != p.Fingerprint() {
		t.Fatalf("minimal route not deterministic: %s vs %s", pmin.Fingerprint(), p.Fingerprint())
	}
	pdefault, err := eng.Route(src, dstDiffR, "", "k")
	if err != nil || pdefault.Fingerprint() != pmin.Fingerprint() {
		t.Fatalf("empty policy should dispatch to minimal (err=%v)", err)
	}
	if _, err := eng.Route(src, dstDiffR, "adaptive-unknown", "k"); err == nil {
		t.Fatal("expected unknown policy error")
	}
	if _, err := eng.Route("unknown", dstDiffR, DragonflyPolicyMinimal, ""); err == nil {
		t.Fatal("expected unknown source error")
	}
	if _, err := eng.Route(src, "unknown", DragonflyPolicyMinimal, ""); err == nil {
		t.Fatal("expected unknown destination error")
	}
	if pself, err := eng.MinimalRoute(src, src); err != nil || pself.Hops != 0 || len(pself.Nodes) != 1 {
		t.Fatalf("self route = %+v, err=%v", pself, err)
	}
	if _, err := NewDragonflyRouteEngine(nil); err == nil {
		t.Fatal("expected error for nil graph")
	}
	if _, err := NewDragonflyRouteEngine(BuildNVL72()); err == nil {
		t.Fatal("expected error for graph without dragonfly routers")
	}

	// Failing the optical link on the destination router index breaks the
	// minimal route but Valiant traffic through unaffected groups still flows.
	optID := "df-global-g0-g1-r2"
	if g.Link(optID) == nil {
		t.Fatal("expected optical link df-global-g0-g1-r2")
	}
	if err := FailLink(g, optID); err != nil {
		t.Fatal(err)
	}
	if _, err := eng.MinimalRoute(src, dstDiffR); err == nil {
		t.Fatal("expected minimal route to fail with its optical link down")
	}
	// Pick a flow key whose intermediate group is 3; it avoids the g0-g1-r2 link.
	for _, key := range []string{"val-key-1", "val-key-2", "val-key-3", "val-key-4", "val-key-5", "val-key-6", "val-key-7", "val-key-8"} {
		mid, _ := eng.IntermediateGroup(0, 1, key)
		if mid == 2 {
			continue
		}
		if _, err := eng.ValiantRoute(src, dstDiffR, key); err != nil {
			t.Fatalf("valiant via group 3 should survive g0-g1-r2 failure: %v", err)
		}
	}
	if err := RestoreLink(g, optID); err != nil {
		t.Fatal(err)
	}
	if _, err := eng.MinimalRoute(src, dstDiffR); err != nil {
		t.Fatalf("minimal route after restore: %v", err)
	}
	// A failed router removes all paths transiting it.
	if err := FailSwitch(g, DragonflyRouterID(0, 1)); err != nil {
		t.Fatal(err)
	}
	if _, err := eng.MinimalRoute(src, dstDiffR); err == nil {
		t.Fatal("expected route failure through failed source router")
	}
	if err := RestoreSwitch(g, DragonflyRouterID(0, 1)); err != nil {
		t.Fatal(err)
	}
}

func TestDragonflySmallConfigs(t *testing.T) {
	// Two groups: Valiant has no intermediate group and must fall back to
	// minimal rather than fail.
	g2 := BuildDragonfly(DragonflyConfig{Name: "DF-two", Groups: 2, RoutersPerGroup: 2, HostsPerRouter: 2})
	if err := ValidateTopology(g2); err != nil {
		t.Fatalf("ValidateTopology df2: %v", err)
	}
	if len(g2.Devices) != 8 || len(g2.Switches) != 4 || len(g2.Links) != 12 {
		t.Fatalf("df2 devices/switches/links = %d/%d/%d, want 8/4/12", len(g2.Devices), len(g2.Switches), len(g2.Links))
	}
	eng2, err := NewDragonflyRouteEngine(g2)
	if err != nil {
		t.Fatal(err)
	}
	src, dst := DragonflyDeviceID(0, 0, 0), DragonflyDeviceID(1, 1, 1)
	pMin, err := eng2.MinimalRoute(src, dst)
	if err != nil {
		t.Fatal(err)
	}
	pVal, err := eng2.ValiantRoute(src, dst, "two-group-flow")
	if err != nil {
		t.Fatalf("ValiantRoute on 2-group dragonfly: %v", err)
	}
	if pVal.Fingerprint() != pMin.Fingerprint() {
		t.Fatalf("2-group Valiant should fall back to minimal:\n%s\nvs\n%s", pVal.Key(), pMin.Key())
	}
	if _, err := eng2.IntermediateGroup(0, 1, "k"); err == nil {
		t.Fatal("expected error when no intermediate group exists")
	}

	// 3 groups: exactly one intermediate group, always chosen.
	g3 := BuildDragonfly(DragonflyConfig{Groups: 3, RoutersPerGroup: 2, HostsPerRouter: 1})
	eng3, err := NewDragonflyRouteEngine(g3)
	if err != nil {
		t.Fatal(err)
	}
	mid, err := eng3.IntermediateGroup(0, 2, "k")
	if err != nil || mid != 1 {
		t.Fatalf("IntermediateGroup(0,2) = %d, err=%v, want 1", mid, err)
	}
	p3, err := eng3.ValiantRoute(DragonflyDeviceID(0, 0, 0), DragonflyDeviceID(2, 1, 0), "k")
	if err != nil {
		t.Fatal(err)
	}
	if DragonflyPathGlobalHops(g3, p3) != 2 {
		t.Fatalf("3-group valiant global hops = %d, want 2", DragonflyPathGlobalHops(g3, p3))
	}

	// Invalid configs panic on construction.
	mustPanic := func(name string, fn func()) {
		defer func() {
			if r := recover(); r == nil {
				t.Fatalf("%s: expected panic", name)
			}
		}()
		fn()
	}
	mustPanic("negative groups", func() { BuildDragonfly(DragonflyConfig{Groups: -1}) })
	mustPanic("negative routers", func() { BuildDragonfly(DragonflyConfig{RoutersPerGroup: -2}) })
	mustPanic("negative hosts", func() { BuildDragonfly(DragonflyConfig{HostsPerRouter: -1}) })
	mustPanic("unknown profile", func() { BuildDragonfly(DragonflyConfig{Profile: "NoSuchGPU"}) })
	// Default config normalizes to 4x4x4.
	cfg := NormalizeDragonflyConfig(DragonflyConfig{Profile: ProfileB200})
	if cfg.Groups != 4 || cfg.RoutersPerGroup != 4 || cfg.HostsPerRouter != 4 || cfg.Profile != ProfileB200 {
		t.Fatalf("normalized defaults = %+v", cfg)
	}
	if cfg.LocalBandwidthGBs != DragonflyLocalBandwidthGBs || cfg.GlobalLatencyNs != DragonflyGlobalLatencyNs {
		t.Fatalf("normalized link defaults = %+v", cfg)
	}
}

package topology

import (
	"fmt"
	"math"
	"testing"
)

func TestIronwood64Structure(t *testing.T) {
	g := BuildIronwood64()
	if err := ValidateTopology(g); err != nil {
		t.Fatalf("ValidateTopology: %v", err)
	}
	if g.Kind != TopologyKindIronwood3D {
		t.Fatalf("kind = %q, want %q", g.Kind, TopologyKindIronwood3D)
	}
	if len(g.Devices) != 64 {
		t.Fatalf("devices = %d, want 64", len(g.Devices))
	}
	if len(g.Switches) != 0 {
		t.Fatalf("switches = %d, want 0 (direct ICI torus)", len(g.Switches))
	}
	if len(g.Links) != 64*3 {
		t.Fatalf("links = %d, want %d", len(g.Links), 64*3)
	}
	perLink := IronwoodICILinkBandwidthGBs()
	if math.Abs(perLink-200) > 1e-9 {
		t.Fatalf("per-link ICI = %v, want 200", perLink)
	}
	for _, d := range g.Devices {
		if d.Profile != ProfileIronwood {
			t.Fatalf("device %s profile = %q", d.ID, d.Profile)
		}
		if d.Spec.HBMGB != 192 || d.Spec.BF16TFLOPS != 2300 {
			t.Fatalf("device %s spec HBM=%v BF16=%v", d.ID, d.Spec.HBMGB, d.Spec.BF16TFLOPS)
		}
		incident := g.IncidentLinks(d.ID, true)
		if len(incident) != IronwoodICILinksPerChip {
			t.Fatalf("device %s degree = %d, want %d", d.ID, len(incident), IronwoodICILinksPerChip)
		}
		perChip := 0.0
		for _, l := range incident {
			perChip += l.BandwidthGBs
		}
		if math.Abs(perChip-IronwoodICIBidirectionalGBs) > 1e-6 {
			t.Fatalf("device %s aggregate ICI = %v, want %v", d.ID, perChip, IronwoodICIBidirectionalGBs)
		}
	}
	for i, l := range g.Links {
		if l.Kind != LinkKindICI {
			t.Fatalf("link %d kind = %q, want ici", i, l.Kind)
		}
		if math.Abs(l.BandwidthGBs-200) > 1e-9 || l.LatencyNs != 1500 {
			t.Fatalf("link %s bw=%v latency=%v", l.ID, l.BandwidthGBs, l.LatencyNs)
		}
		if l.Labels["topology"] != "3d-torus" || l.Labels["axis"] == "" || l.Labels["wrap"] == "" {
			t.Fatalf("link %s missing labels: %v", l.ID, l.Labels)
		}
	}
	// Linear X-fastest indexing: index = x + 4*y + 16*z.
	cases := []struct {
		x, y, z, want int
	}{
		{0, 0, 0, 0},
		{3, 0, 0, 3},
		{0, 1, 0, 4},
		{2, 3, 1, 2 + 12 + 16},
		{3, 3, 3, 63},
	}
	for _, tc := range cases {
		if got := IronwoodLinearIndex(tc.x, tc.y, tc.z, 4, 4); got != tc.want {
			t.Fatalf("IronwoodLinearIndex(%d,%d,%d) = %d, want %d", tc.x, tc.y, tc.z, got, tc.want)
		}
		id := IronwoodDeviceID(tc.want)
		if id != fmt.Sprintf("tpu-%03d", tc.want) {
			t.Fatalf("IronwoodDeviceID(%d) = %q", tc.want, id)
		}
		d := g.Device(id)
		if d == nil {
			t.Fatalf("missing device %q", id)
		}
		if d.Index != tc.want {
			t.Fatalf("device %s index = %d, want %d", id, d.Index, tc.want)
		}
		if d.Grid != [3]int{tc.x, tc.y, tc.z} {
			t.Fatalf("device %s grid = %v, want {%d %d %d}", id, d.Grid, tc.x, tc.y, tc.z)
		}
	}
	// Centered 2.2-spaced coordinates.
	const spacing = 2.2
	for _, d := range g.Devices {
		wantX := (float64(d.Grid[0]) - 1.5) * spacing
		wantY := (float64(d.Grid[1]) - 1.5) * spacing
		wantZ := (float64(d.Grid[2]) - 1.5) * spacing
		if math.Abs(d.Coord.X-wantX) > 1e-9 || math.Abs(d.Coord.Y-wantY) > 1e-9 || math.Abs(d.Coord.Z-wantZ) > 1e-9 {
			t.Fatalf("device %s coord = %+v, want (%.2f, %.2f, %.2f)", d.ID, d.Coord, wantX, wantY, wantZ)
		}
	}
	if err := ValidateLayout(g, LayoutFor(g)); err != nil {
		t.Fatalf("ValidateLayout: %v", err)
	}
	// Dimensions are recorded in metadata and read back by the router.
	dims := g.MetadataInts("dims")
	if len(dims) != 3 || dims[0] != 4 || dims[1] != 4 || dims[2] != 4 {
		t.Fatalf("metadata dims = %v", dims)
	}
	if g.MetadataInt("chips") != 64 || g.MetadataString("profile") != ProfileIronwood {
		t.Fatalf("metadata chips/profile = %d/%q", g.MetadataInt("chips"), g.MetadataString("profile"))
	}
	if math.Abs(g.MetadataFloat("ici_link_gbs")-200) > 1e-9 {
		t.Fatalf("metadata ici_link_gbs = %v", g.MetadataFloat("ici_link_gbs"))
	}
	router, err := TorusRouterFromGraph(g)
	if err != nil {
		t.Fatalf("TorusRouterFromGraph: %v", err)
	}
	if router.Dims != [3]int{4, 4, 4} || router.NumNodes() != 64 {
		t.Fatalf("router dims=%v nodes=%d", router.Dims, router.NumNodes())
	}
	if !IsConnected(g) {
		t.Fatal("Ironwood torus is not connected")
	}
}

func TestIronwoodTorusWrapAroundAndDimensionOrder(t *testing.T) {
	r := NewTorusRouter([3]int{4, 4, 4})
	cases := []struct {
		src, dst TorusCoord
		hops     [3]int
		total    int
	}{
		{TorusCoord{0, 0, 0}, TorusCoord{0, 0, 0}, [3]int{0, 0, 0}, 0},
		{TorusCoord{0, 0, 0}, TorusCoord{1, 0, 0}, [3]int{1, 0, 0}, 1},
		{TorusCoord{0, 0, 0}, TorusCoord{3, 0, 0}, [3]int{1, 0, 0}, 1}, // wrap -x
		{TorusCoord{3, 0, 0}, TorusCoord{0, 0, 0}, [3]int{1, 0, 0}, 1}, // wrap +x
		{TorusCoord{0, 0, 0}, TorusCoord{2, 0, 0}, [3]int{2, 0, 0}, 2}, // antipodal
		{TorusCoord{0, 0, 0}, TorusCoord{3, 3, 3}, [3]int{1, 1, 1}, 3},
		{TorusCoord{1, 2, 3}, TorusCoord{2, 0, 0}, [3]int{1, 2, 1}, 4},
	}
	for _, tc := range cases {
		got := r.PerAxisHops(tc.src, tc.dst)
		if got != tc.hops {
			t.Fatalf("PerAxisHops(%v -> %v) = %v, want %v", tc.src, tc.dst, got, tc.hops)
		}
		if h := r.HopDistance(tc.src, tc.dst); h != tc.total {
			t.Fatalf("HopDistance(%v -> %v) = %d, want %d", tc.src, tc.dst, h, tc.total)
		}
		steps := r.Route(tc.src, tc.dst)
		if len(steps) != tc.total {
			t.Fatalf("Route(%v -> %v) returned %d steps, want %d", tc.src, tc.dst, len(steps), tc.total)
		}
		// The route is symmetric in hop count and ends at dst.
		if len(steps) > 0 {
			last := steps[len(steps)-1]
			if last.Coord != tc.dst {
				t.Fatalf("route %v -> %v ends at %v", tc.src, tc.dst, last.Coord)
			}
			rev := r.Route(tc.dst, tc.src)
			if len(rev) != len(steps) {
				t.Fatalf("reverse route hop count differs: %d vs %d", len(rev), len(steps))
			}
		}
	}

	// Diminishing X then Y then Z ordering: x steps precede y steps, which
	// precede z steps.
	steps := r.Route(TorusCoord{0, 0, 0}, TorusCoord{3, 3, 2})
	if len(steps) != 4 {
		t.Fatalf("steps = %d, want 4", len(steps))
	}
	wantAxes := []int{0, 1, 2, 2}
	wantDirs := []int{-1, -1, 1, 1}
	wantWrap := []bool{true, true, false, false}
	wantCoords := []TorusCoord{{3, 0, 0}, {3, 3, 0}, {3, 3, 1}, {3, 3, 2}}
	for i, st := range steps {
		if st.Axis != wantAxes[i] {
			t.Fatalf("step %d axis = %d, want %d", i, st.Axis, wantAxes[i])
		}
		if st.Direction != wantDirs[i] {
			t.Fatalf("step %d direction = %d, want %d", i, st.Direction, wantDirs[i])
		}
		if st.Wrapped != wantWrap[i] {
			t.Fatalf("step %d wrapped = %v, want %v", i, st.Wrapped, wantWrap[i])
		}
		if st.Coord != wantCoords[i] {
			t.Fatalf("step %d coord = %v, want %v", i, st.Coord, wantCoords[i])
		}
		if st.Index != r.IndexOf(st.Coord) {
			t.Fatalf("step %d index = %d, want %d", i, st.Index, r.IndexOf(st.Coord))
		}
	}
	if steps[0].AxisName != "x" || steps[1].AxisName != "y" || steps[2].AxisName != "z" {
		t.Fatalf("axis names = %q/%q/%q", steps[0].AxisName, steps[1].AxisName, steps[2].AxisName)
	}
	// Per-axis wrap counting.
	if w := r.WrapCount(TorusCoord{0, 0, 0}, TorusCoord{3, 3, 2}); w != 2 {
		t.Fatalf("WrapCount(0,0,0 -> 3,3,2) = %d, want 2", w)
	}
	if w := r.WrapCount(TorusCoord{0, 0, 0}, TorusCoord{2, 2, 2}); w != 0 {
		t.Fatalf("WrapCount antipodal = %d, want 0", w)
	}
	if w := r.WrapCount(TorusCoord{3, 3, 3}, TorusCoord{0, 0, 0}); w != 3 {
		t.Fatalf("WrapCount(3,3,3 -> 0,0,0) = %d, want 3", w)
	}
	if rs := r.RouteString(TorusCoord{0, 0, 0}, TorusCoord{3, 0, 0}); rs == "" {
		t.Fatal("RouteString empty")
	}
	// Coordinates are normalized modulo dimensions.
	if c := r.Normalize(TorusCoord{-1, 5, 4}); c != (TorusCoord{3, 1, 0}) {
		t.Fatalf("Normalize(-1,5,4) = %v", c)
	}
	// Index <-> coordinate round trip.
	for idx := 0; idx < r.NumNodes(); idx++ {
		c := r.CoordOf(idx)
		if r.IndexOf(c) != idx {
			t.Fatalf("IndexOf(CoordOf(%d)) = %d", idx, r.IndexOf(c))
		}
	}
}

func TestIronwoodOnGraphRouting(t *testing.T) {
	g := BuildIronwood64()
	// Antipodal corners: (0,0,0) -> (3,3,3) wraps once on each axis => 3 hops.
	p, err := TorusRouteOnGraph(g, "tpu-000", "tpu-063")
	if err != nil {
		t.Fatalf("TorusRouteOnGraph: %v", err)
	}
	if p.Hops != 3 || len(p.Nodes) != 4 {
		t.Fatalf("tpu-000 -> tpu-063 hops=%d nodes=%v, want 3 hops", p.Hops, p.Nodes)
	}
	wantNodes := []string{"tpu-000", "tpu-003", "tpu-015", "tpu-063"}
	for i, id := range wantNodes {
		if p.Nodes[i] != id {
			t.Fatalf("node %d = %q, want %q", i, p.Nodes[i], id)
		}
	}
	if math.Abs(p.LatencyNs-3*1500) > 1e-9 {
		t.Fatalf("latency = %v, want 4500", p.LatencyNs)
	}
	if math.Abs(p.BandwidthGBs-200) > 1e-9 {
		t.Fatalf("bandwidth = %v, want 200", p.BandwidthGBs)
	}
	for _, lid := range p.Links {
		l := g.Link(lid)
		if l == nil || l.Kind != LinkKindICI {
			t.Fatalf("bad link %q", lid)
		}
		if l.Labels["wrap"] != "true" {
			t.Fatalf("expected wrap link, got %s labels=%v", l.ID, l.Labels)
		}
	}
	// Every wrap step crosses exactly one torus boundary.
	wrapLinks := 0
	for _, l := range g.Links {
		if l.Labels["wrap"] == "true" {
			wrapLinks++
		}
	}
	// Per axis, dim=4: 16 lines each contribute 1 wrap edge => 3*16=48.
	if wrapLinks != 48 {
		t.Fatalf("wrap links = %d, want 48", wrapLinks)
	}

	// A route with a mix of direct and wrapping segments in dimension order.
	p2, err := TorusRouteOnGraph(g, "tpu-000", "tpu-010") // (0,0,0) -> (2,2,0)
	if err != nil {
		t.Fatalf("TorusRouteOnGraph 010: %v", err)
	}
	// Antipodal along x and y: positive direction two steps each = 4 hops.
	want2 := []string{"tpu-000", "tpu-001", "tpu-002", "tpu-006", "tpu-010"}
	if p2.Hops != 4 || len(p2.Nodes) != len(want2) {
		t.Fatalf("tpu-000 -> tpu-010 hops=%d nodes=%v", p2.Hops, p2.Nodes)
	}
	for i, id := range want2 {
		if p2.Nodes[i] != id {
			t.Fatalf("node %d = %q, want %q", i, p2.Nodes[i], id)
		}
	}
	for _, lid := range p2.Links {
		if g.Link(lid).Labels["wrap"] != "false" {
			t.Fatalf("unexpected wrap on antipodal route link %s", lid)
		}
	}

	// The dimension-order route is the shortest path in hops on the torus.
	pf := NewPathFinder(g, MetricHops)
	dm := pf.DistanceMap("tpu-000", MetricHops)
	for i := 0; i < 64; i++ {
		id := IronwoodDeviceID(i)
		router, _ := TorusRouterFromGraph(g)
		want := float64(router.HopDistance(TorusCoord{0, 0, 0}, router.CoordOf(i)))
		if dm[id] != want {
			t.Fatalf("hop distance tpu-000 -> %s = %v, want %v", id, dm[id], want)
		}
		rp, err := TorusRouteOnGraph(g, "tpu-000", id)
		if err != nil {
			t.Fatalf("TorusRouteOnGraph to %s: %v", id, err)
		}
		if float64(rp.Hops) != want {
			t.Fatalf("route to %s has %d hops, want %v", id, rp.Hops, want)
		}
	}

	// Failing the wrap link forces the deterministic dimension-order engine to
	// report an error rather than silently deviating.
	wrapID := "ici-x-000-003"
	if g.Link(wrapID) == nil {
		// Fallback to whatever link connects tpu-000 and tpu-003.
		l := findActiveLinkBetween(g, "tpu-000", "tpu-003")
		if l == nil {
			t.Fatal("no link between tpu-000 and tpu-003")
		}
		wrapID = l.ID
	}
	if err := FailLink(g, wrapID); err != nil {
		t.Fatalf("FailLink: %v", err)
	}
	if _, err := TorusRouteOnGraph(g, "tpu-000", "tpu-063"); err == nil {
		t.Fatal("expected route error when wrap link is down")
	}
	if err := RestoreLink(g, wrapID); err != nil {
		t.Fatalf("RestoreLink: %v", err)
	}
	if _, err := TorusRouteOnGraph(g, "tpu-000", "tpu-063"); err != nil {
		t.Fatalf("route after restore: %v", err)
	}
	// Down switch endpoints are never selected as active links.
	if sw := findActiveLinkBetween(g, "tpu-000", "tpu-063"); sw != nil {
		t.Fatal("non-adjacent torus nodes should have no direct link")
	}
	if _, err := TorusRouteOnGraph(g, "tpu-000", "missing"); err == nil {
		t.Fatal("expected error for unknown destination")
	}
	if _, err := TorusRouteOnGraph(BuildNVL72(), "gpu-00", "gpu-71"); err == nil {
		t.Fatal("expected error for non-torus graph")
	}
	if _, err := TorusRouterFromGraph(nil); err == nil {
		t.Fatal("expected error for nil graph")
	}
}

func TestIronwoodBisectionAndVariants(t *testing.T) {
	g := BuildIronwood64()
	metrics := AnalyzeTopology(g)
	if !metrics.Connected || metrics.ComponentCount != 1 {
		t.Fatalf("connected=%v components=%d", metrics.Connected, metrics.ComponentCount)
	}
	if metrics.TotalDevices != 64 || metrics.TotalLinks != 192 || metrics.ActiveLinks != 192 {
		t.Fatalf("devices/links/active = %d/%d/%d", metrics.TotalDevices, metrics.TotalLinks, metrics.ActiveLinks)
	}
	// 4x4x4 torus diameter is 2+2+2 = 6 hops.
	if metrics.DiameterHops != 6 {
		t.Fatalf("diameter = %d hops, want 6", metrics.DiameterHops)
	}
	if math.Abs(metrics.DiameterNs-6*1500) > 1e-9 {
		t.Fatalf("diameter latency = %v, want 9000", metrics.DiameterNs)
	}
	if math.Abs(metrics.AggregateBandwidthGBs-192*200) > 1e-6 {
		t.Fatalf("aggregate bandwidth = %v, want %v", metrics.AggregateBandwidthGBs, 192*200.0)
	}
	// Every symmetric axis cut crosses 32 links (16 forward + 16 wrap) for
	// 32 * 200 GB/s = 6400 GB/s; the analyzer reports the largest candidate
	// bisection, which must be at least that and no more than the aggregate.
	if metrics.BisectionBandwidthGBs < 6400-1e-6 {
		t.Fatalf("bisection bandwidth = %v, want >= 6400", metrics.BisectionBandwidthGBs)
	}
	if metrics.BisectionBandwidthGBs > metrics.AggregateBandwidthGBs+1e-6 {
		t.Fatalf("bisection %v exceeds aggregate %v", metrics.BisectionBandwidthGBs, metrics.AggregateBandwidthGBs)
	}
	if len(metrics.Bisection.Side0) != 32 || len(metrics.Bisection.Side1) != 32 {
		t.Fatalf("bisection sides = %d/%d, want 32/32", len(metrics.Bisection.Side0), len(metrics.Bisection.Side1))
	}
	wantCutSum := float64(metrics.Bisection.CutLinks) * 200
	if math.Abs(metrics.Bisection.CutLinkBandwidthGBs-wantCutSum) > 1e-6 {
		t.Fatalf("cut link bandwidth = %v, want %v", metrics.Bisection.CutLinkBandwidthGBs, wantCutSum)
	}
	wantBW := math.Min(metrics.Bisection.CutLinkBandwidthGBs, metrics.Bisection.SideCapacityGBs)
	if math.Abs(metrics.Bisection.BandwidthGBs-wantBW) > 1e-6 {
		t.Fatalf("bisection bandwidth = %v, want min(cut, side) = %v", metrics.Bisection.BandwidthGBs, wantBW)
	}
	if math.Abs(BisectionBandwidth(g)-metrics.BisectionBandwidthGBs) > 1e-6 {
		t.Fatalf("BisectionBandwidth wrapper = %v", BisectionBandwidth(g))
	}
	if d, lat := Diameter(g); d != 6 || math.Abs(lat-9000) > 1e-9 {
		t.Fatalf("Diameter = (%d, %v), want (6, 9000)", d, lat)
	}
	if metrics.MinLinksPerDevice != 6 || metrics.MaxLinksPerDevice != 6 {
		t.Fatalf("degree range = %d..%d, want 6..6", metrics.MinLinksPerDevice, metrics.MaxLinksPerDevice)
	}
	// Failing one link that crosses the selected bisection partition lowers the
	// reported bisection by that link's capacity while the torus remains
	// connected via alternate wrap-around routes.
	side0 := map[string]bool{}
	for _, id := range metrics.Bisection.Side0 {
		side0[id] = true
	}
	var crossed []string
	for _, l := range g.Links {
		if side0[l.Src] != side0[l.Dst] {
			crossed = append(crossed, l.ID)
		}
	}
	if len(crossed) != metrics.Bisection.CutLinks {
		t.Fatalf("crossing links = %d, want %d", len(crossed), metrics.Bisection.CutLinks)
	}
	if err := FailLink(g, crossed[0]); err != nil {
		t.Fatal(err)
	}
	after := AnalyzeTopology(g)
	if !after.Connected {
		t.Fatal("single bisection link failure should not disconnect the torus")
	}
	if after.BisectionBandwidthGBs >= metrics.BisectionBandwidthGBs {
		t.Fatalf("bisection did not drop after link failure: %v -> %v", metrics.BisectionBandwidthGBs, after.BisectionBandwidthGBs)
	}
	if after.ActiveLinks != metrics.ActiveLinks-1 {
		t.Fatalf("active links after failure = %d, want %d", after.ActiveLinks, metrics.ActiveLinks-1)
	}
	if err := RestoreLink(g, crossed[0]); err != nil {
		t.Fatal(err)
	}
	if got := BisectionBandwidth(g); math.Abs(got-metrics.BisectionBandwidthGBs) > 1e-6 {
		t.Fatalf("bisection after restore = %v, want %v", got, metrics.BisectionBandwidthGBs)
	}

	// 128-chip 4x4x8 variant.
	g128 := BuildIronwood128()
	if err := ValidateTopology(g128); err != nil {
		t.Fatalf("ValidateTopology 128: %v", err)
	}
	if len(g128.Devices) != 128 || len(g128.Links) != 128*3 {
		t.Fatalf("ironwood-128 devices/links = %d/%d", len(g128.Devices), len(g128.Links))
	}
	dims128 := g128.MetadataInts("dims")
	if len(dims128) != 3 || dims128[0] != 4 || dims128[1] != 4 || dims128[2] != 8 {
		t.Fatalf("ironwood-128 dims = %v", dims128)
	}
	r128, err := TorusRouterFromGraph(g128)
	if err != nil {
		t.Fatal(err)
	}
	if r128.Dims != [3]int{4, 4, 8} || r128.NumNodes() != 128 {
		t.Fatalf("ironwood-128 router = %+v", r128)
	}
	// Diameter of 4x4x8 torus: 2 + 2 + 4 = 8 hops.
	if d := AnalyzeTopology(g128).DiameterHops; d != 8 {
		t.Fatalf("ironwood-128 diameter = %d, want 8", d)
	}
	if p, err := TorusRouteOnGraph(g128, "tpu-000", "tpu-003"); err != nil || p.Hops != 1 {
		t.Fatalf("x-wrap on 128: hops=%d err=%v", p.Hops, err)
	}
	if p, err := TorusRouteOnGraph(g128, "tpu-000", "tpu-063"); err != nil || p.Hops != 5 {
		t.Fatalf("route to (3,3,3) on 128: hops=%d err=%v, want 5", p.Hops, err)
	}
	// tpu-112 is coordinate (0,0,7): one wrap hop along the 8-deep z axis.
	if p, err := TorusRouteOnGraph(g128, "tpu-000", "tpu-112"); err != nil || p.Hops != 1 {
		t.Fatalf("z-wrap route on 128: hops=%d err=%v, want 1", p.Hops, err)
	}

	// 2D slice: z dimension of 1 drops z links entirely.
	slice := BuildIronwood3DTorus(4, 4, 1)
	if err := ValidateTopology(slice); err != nil {
		t.Fatalf("ValidateTopology slice: %v", err)
	}
	if len(slice.Devices) != 16 || len(slice.Links) != 32 {
		t.Fatalf("4x4x1 slice devices/links = %d/%d, want 16/32", len(slice.Devices), len(slice.Links))
	}
	for _, d := range slice.Devices {
		if len(slice.IncidentLinks(d.ID, true)) != 4 {
			t.Fatalf("slice device %s degree = %d, want 4", d.ID, len(slice.IncidentLinks(d.ID, true)))
		}
	}
	// Non-positive dimensions default to 4.
	if def := BuildIronwood3DTorus(0, 0, 0); len(def.Devices) != 64 {
		t.Fatalf("default dims devices = %d, want 64", len(def.Devices))
	}
	// Dimension of 2 produces parallel forward/backward links per axis pair.
	small := BuildIronwood3DTorus(2, 2, 2)
	if len(small.Devices) != 8 || len(small.Links) != 24 {
		t.Fatalf("2x2x2 devices/links = %d/%d, want 8/24", len(small.Devices), len(small.Links))
	}
}

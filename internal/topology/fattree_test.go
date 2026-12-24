package topology

import (
	"fmt"
	"math"
	"strings"
	"testing"
)

func TestFatTree64Structure(t *testing.T) {
	g := BuildFatTree64()
	if err := ValidateTopology(g); err != nil {
		t.Fatalf("ValidateTopology: %v", err)
	}
	if g.Kind != TopologyKindFatTree {
		t.Fatalf("kind = %q, want %q", g.Kind, TopologyKindFatTree)
	}
	if len(g.Devices) != 64 {
		t.Fatalf("devices = %d, want 64", len(g.Devices))
	}
	if len(g.Switches) != 36 {
		t.Fatalf("switches = %d, want 36", len(g.Switches))
	}
	if len(g.Links) != 192 {
		t.Fatalf("links = %d, want 192", len(g.Links))
	}
	if g.MetadataInt("rails") != 2 || g.MetadataInt("pods") != 4 ||
		g.MetadataInt("tors_per_pod") != 2 || g.MetadataInt("aggs_per_pod") != 2 ||
		g.MetadataInt("spines") != 2 || g.MetadataInt("hosts_per_tor") != 8 ||
		g.MetadataInt("hosts") != 64 || g.MetadataInt("switches") != 36 ||
		g.MetadataInt("links") != 192 {
		t.Fatalf("metadata counts wrong: %v", g.Metadata)
	}
	if math.Abs(g.MetadataFloat("oversubscription")-4.0) > 1e-9 {
		t.Fatalf("metadata oversubscription = %v, want 4", g.MetadataFloat("oversubscription"))
	}
	if g.MetadataString("profile") != ProfileB200 || g.MetadataString("topology") != "fat-tree" {
		t.Fatalf("metadata profile/topology = %q/%q", g.MetadataString("profile"), g.MetadataString("topology"))
	}

	// Tier and rail composition.
	allPerRail := map[int]map[string]int{0: {}, 1: {}}
	for _, sw := range g.Switches {
		if sw.Labels["rail"] == "" {
			t.Fatalf("switch %s missing rail label", sw.ID)
		}
		switch sw.Kind {
		case FatTreeSpineKind, FatTreeAggKind, FatTreeToRKind:
		default:
			t.Fatalf("switch %s has unexpected kind %q", sw.ID, sw.Kind)
		}
		allPerRail[sw.Rail][sw.Kind]++
	}
	for rail := 0; rail < 2; rail++ {
		counts := allPerRail[rail]
		if counts[FatTreeSpineKind] != 2 || counts[FatTreeAggKind] != 8 || counts[FatTreeToRKind] != 8 {
			t.Fatalf("rail %d switch counts = %v, want spine=2 agg=8 tor=8", rail, counts)
		}
	}
	tiers := map[string]int{}
	for _, l := range g.Links {
		tiers[l.Labels["tier"]]++
		if l.Kind != LinkKindEthernet || l.BandwidthGBs != FatTreeLinkBandwidthGBs || l.LatencyNs != FatTreeLinkLatencyNs {
			t.Fatalf("link %s kind=%q bw=%v latency=%v", l.ID, l.Kind, l.BandwidthGBs, l.LatencyNs)
		}
		if l.Labels["rail"] == "" || l.Labels["pod"] == "" {
			t.Fatalf("link %s missing rail/pod labels: %v", l.ID, l.Labels)
		}
	}
	if tiers["host"] != 128 || tiers["tor-agg"] != 32 || tiers["agg-spine"] != 32 || len(tiers) != 3 {
		t.Fatalf("link tiers = %v, want host=128 tor-agg=32 agg-spine=32", tiers)
	}

	// Hosts and switch degrees.
	for h := 0; h < 64; h++ {
		id := FatTreeHostID(h)
		d := g.Device(id)
		if d == nil {
			t.Fatalf("missing host %q", id)
		}
		if d.Profile != ProfileB200 {
			t.Fatalf("host %s profile = %q", id, d.Profile)
		}
		leaf := h / 8
		pod := leaf / 2
		torInPod := leaf % 2
		if d.Domain != pod || d.Rack != pod || d.Tray != torInPod || d.Index != h {
			t.Fatalf("host %s domain/rack/tray/index = %d/%d/%d/%d, want %d/%d/%d/%d", id, d.Domain, d.Rack, d.Tray, d.Index, pod, pod, torInPod, h)
		}
		inc := g.IncidentLinks(id, true)
		if len(inc) != 2 {
			t.Fatalf("host %s degree = %d, want 2 (one per rail)", id, len(inc))
		}
		rails := map[string]bool{}
		for _, l := range inc {
			rails[l.Labels["rail"]] = true
		}
		if !rails["0"] || !rails["1"] {
			t.Fatalf("host %s rails = %v, want both 0 and 1", id, rails)
		}
	}
	for _, sw := range g.Switches {
		want := 0
		switch sw.Kind {
		case FatTreeSpineKind:
			want = 8 // Pods * AggsPerPod
		case FatTreeAggKind:
			want = 4 // Spines + ToRsPerPod
		case FatTreeToRKind:
			want = 10 // HostsPerToR + AggsPerPod
		}
		if sw.Ports != want {
			t.Fatalf("switch %s (%s) ports = %d, want %d", sw.ID, sw.Kind, sw.Ports, want)
		}
		if got := len(g.IncidentLinks(sw.ID, true)); got != want {
			t.Fatalf("switch %s (%s) degree = %d, want %d", sw.ID, sw.Kind, got, want)
		}
	}
	if !IsConnected(g) {
		t.Fatal("FatTree-64 is not connected")
	}
	if err := ValidateLayout(g, LayoutFor(g)); err != nil {
		t.Fatalf("ValidateLayout: %v", err)
	}

	// Rail subgraphs isolate one 3-tier plane.
	for rail := 0; rail < 2; rail++ {
		sub, err := FatTreeRailSubgraph(g, rail)
		if err != nil {
			t.Fatalf("FatTreeRailSubgraph(%d): %v", rail, err)
		}
		if len(sub.Devices) != 64 || len(sub.Switches) != 18 || len(sub.Links) != 96 {
			t.Fatalf("rail %d subgraph devices/switches/links = %d/%d/%d, want 64/18/96", rail, len(sub.Devices), len(sub.Switches), len(sub.Links))
		}
		want := fmt.Sprintf("%d", rail)
		for _, sw := range sub.Switches {
			if sw.Labels["rail"] != want {
				t.Fatalf("rail %d subgraph contains switch on rail %q", rail, sw.Labels["rail"])
			}
		}
		for _, l := range sub.Links {
			if l.Labels["rail"] != want {
				t.Fatalf("rail %d subgraph contains link on rail %q", rail, l.Labels["rail"])
			}
		}
		if !IsConnected(sub) {
			t.Fatalf("rail %d subgraph is disconnected", rail)
		}
		if err := ValidateTopology(sub); err != nil {
			t.Fatalf("rail %d subgraph validation: %v", rail, err)
		}
	}
	if _, err := FatTreeRailSubgraph(g, 2); err == nil {
		t.Fatal("expected error for out-of-range rail 2")
	}
	if _, err := FatTreeRailSubgraph(g, -1); err == nil {
		t.Fatal("expected error for negative rail")
	}
	if _, err := FatTreeRailSubgraph(nil, 0); err == nil {
		t.Fatal("expected error for nil graph")
	}

	// Classic non-blocking 4-ary single-rail fat-tree defaults.
	def := BuildFatTree(DefaultFatTreeConfig())
	if err := ValidateTopology(def); err != nil {
		t.Fatalf("default fat-tree validation: %v", err)
	}
	if len(def.Devices) != 16 || len(def.Switches) != 18 || len(def.Links) != 48 {
		t.Fatalf("default fat-tree devices/switches/links = %d/%d/%d, want 16/18/48", len(def.Devices), len(def.Switches), len(def.Links))
	}
	if def.MetadataInt("rails") != 1 {
		t.Fatalf("default rails = %d, want 1", def.MetadataInt("rails"))
	}
	if cfg := DefaultFatTreeConfig(); cfg.HostCount() != 16 || cfg.LeavesPerRail() != 8 || math.Abs(cfg.TheoryOversubscription()-1.0) > 1e-9 {
		t.Fatalf("default config = %+v hosts=%d leaves=%d theory=%v", cfg, cfg.HostCount(), cfg.LeavesPerRail(), cfg.TheoryOversubscription())
	}
	// Ports=1 normalizes ToRsPerPod/AggsPerPod/Spines to 0 and is rejected.
	if _, err := BuildFatTreeWithConfig(FatTreeConfig{Ports: 1}); err == nil {
		t.Fatal("expected error for Ports=1 fat-tree config")
	}
	if err := ValidateFatTreeConfig(FatTreeConfig{}); err == nil {
		t.Fatal("expected error for zero fat-tree config")
	}
	norm := NormalizeFatTreeConfig(FatTreeConfig{Ports: 6, Name: "six"})
	if norm.Pods != 6 || norm.ToRsPerPod != 3 || norm.AggsPerPod != 3 || norm.Spines != 3 || norm.HostsPerToR != 3 || norm.Rails != 1 {
		t.Fatalf("normalized 6-ary config = %+v", norm)
	}
}

func TestFatTreeOversubscriptionAndECMP(t *testing.T) {
	// Non-blocking 1:1 classic fat-tree: 16 hosts, 16 tor-agg links, 16
	// agg-spine links at 100 GB/s each => ratio 1.0 everywhere.
	def := BuildFatTree(DefaultFatTreeConfig())
	rep, err := FatTreeOversubscriptionReport(def)
	if err != nil {
		t.Fatalf("report default: %v", err)
	}
	if rep.Topology != def.Name || rep.Rails != 1 || !rep.NonBlocking {
		t.Fatalf("default report = %+v", rep)
	}
	if rep.HostBandwidthGBs != 1600 || rep.FabricBandwidthGBs != 1600 || rep.SpineBandwidthGBs != 1600 {
		t.Fatalf("default bandwidth totals = host %v fabric %v spine %v", rep.HostBandwidthGBs, rep.FabricBandwidthGBs, rep.SpineBandwidthGBs)
	}
	if math.Abs(rep.Ratio-1) > 1e-9 || math.Abs(rep.SpineRatio-1) > 1e-9 || math.Abs(FatTreeOversubscription(def)-1) > 1e-9 {
		t.Fatalf("default ratios: %+v", rep)
	}
	if math.Abs(rep.MinRatio-1) > 1e-9 || math.Abs(rep.MaxRatio-1) > 1e-9 || len(rep.PerToRRatio) != 8 {
		t.Fatalf("default per-ToR ratios: min=%v max=%v count=%d", rep.MinRatio, rep.MaxRatio, len(rep.PerToRRatio))
	}
	if math.Abs(rep.PerRailRatio[0]-1) > 1e-9 {
		t.Fatalf("default rail 0 ratio = %v", rep.PerRailRatio[0])
	}

	// FatTree-64: 8 hosts per ToR across 2 uplinks => 4:1 oversubscription.
	g := BuildFatTree64()
	rep64, err := FatTreeOversubscriptionReport(g)
	if err != nil {
		t.Fatalf("report FatTree-64: %v", err)
	}
	if rep64.Rails != 2 || rep64.NonBlocking {
		t.Fatalf("FatTree-64 report flags = %+v", rep64)
	}
	if rep64.HostBandwidthGBs != 12800 || rep64.FabricBandwidthGBs != 3200 || rep64.SpineBandwidthGBs != 3200 {
		t.Fatalf("FatTree-64 totals = host %v fabric %v spine %v", rep64.HostBandwidthGBs, rep64.FabricBandwidthGBs, rep64.SpineBandwidthGBs)
	}
	if math.Abs(rep64.Ratio-4) > 1e-9 || math.Abs(rep64.SpineRatio-1) > 1e-9 {
		t.Fatalf("FatTree-64 ratio=%v spineRatio=%v, want 4 / 1", rep64.Ratio, rep64.SpineRatio)
	}
	if math.Abs(rep64.MinRatio-4) > 1e-9 || math.Abs(rep64.MaxRatio-4) > 1e-9 {
		t.Fatalf("FatTree-64 min/max ratio = %v/%v, want 4/4", rep64.MinRatio, rep64.MaxRatio)
	}
	if len(rep64.PerToRRatio) != 16 {
		t.Fatalf("FatTree-64 per-ToR ratio entries = %d, want 16", len(rep64.PerToRRatio))
	}
	for id, r := range rep64.PerToRRatio {
		if math.Abs(r-4) > 1e-9 {
			t.Fatalf("ToR %s ratio = %v, want 4", id, r)
		}
	}
	if math.Abs(rep64.PerRailRatio[0]-4) > 1e-9 || math.Abs(rep64.PerRailRatio[1]-4) > 1e-9 {
		t.Fatalf("FatTree-64 per-rail ratios = %v", rep64.PerRailRatio)
	}
	if math.Abs(FatTreeOversubscription(g)-4) > 1e-9 {
		t.Fatalf("FatTreeOversubscription = %v, want 4", FatTreeOversubscription(g))
	}
	util := FatTreeLinkUtilization(g)
	if util["host"] != 128 || util["tor-agg"] != 32 || util["agg-spine"] != 32 {
		t.Fatalf("FatTreeLinkUtilization = %v", util)
	}

	// Degrading one ToR uplink raises that ToR's ratio to 8:1 and the aggregate
	// host/fabric ratio above 4.
	var torAggLink string
	for _, l := range g.Links {
		if l.Labels["tier"] == "tor-agg" {
			torAggLink = l.ID
			break
		}
	}
	if torAggLink == "" {
		t.Fatal("no tor-agg link found")
	}
	if err := FailLink(g, torAggLink); err != nil {
		t.Fatal(err)
	}
	repDown, err := FatTreeOversubscriptionReport(g)
	if err != nil {
		t.Fatal(err)
	}
	if repDown.HostBandwidthGBs != 12800 || repDown.FabricBandwidthGBs != 3100 {
		t.Fatalf("failed-uplink totals = host %v fabric %v", repDown.HostBandwidthGBs, repDown.FabricBandwidthGBs)
	}
	if math.Abs(repDown.Ratio-12800.0/3100.0) > 1e-9 {
		t.Fatalf("failed-uplink aggregate ratio = %v", repDown.Ratio)
	}
	if math.Abs(repDown.MinRatio-4) > 1e-9 || math.Abs(repDown.MaxRatio-8) > 1e-9 {
		t.Fatalf("failed-uplink min/max = %v/%v, want 4/8", repDown.MinRatio, repDown.MaxRatio)
	}
	if util := FatTreeLinkUtilization(g); util["tor-agg"] != 31 {
		t.Fatalf("tor-agg active links after failure = %d, want 31", util["tor-agg"])
	}
	if err := RestoreLink(g, torAggLink); err != nil {
		t.Fatal(err)
	}
	if got := FatTreeOversubscription(g); math.Abs(got-4) > 1e-9 {
		t.Fatalf("oversubscription after restore = %v, want 4", got)
	}

	// Reports reject non-fat-tree graphs.
	if _, err := FatTreeOversubscriptionReport(BuildNVL72()); err == nil {
		t.Fatal("expected error for non-fat-tree graph")
	}
	if _, err := FatTreeOversubscriptionReport(nil); err == nil {
		t.Fatal("expected error for nil graph")
	}
	if got := FatTreeOversubscription(BuildNVL72()); got != 0 {
		t.Fatalf("FatTreeOversubscription(non-fat-tree) = %v, want 0", got)
	}

	// Rail and ECMP hashing.
	if FatTreeRailForFlow("any", 0) != 0 || FatTreeRailForFlow("any", -1) != 0 {
		t.Fatal("rail hashing with non-positive rails should return 0")
	}
	railsSeen := map[int]bool{}
	for i := 0; i < 64; i++ {
		key := fmt.Sprintf("flow-%d", i)
		r1 := FatTreeRailForFlow(key, 2)
		r2 := FatTreeRailForFlow(key, 2)
		if r1 != r2 {
			t.Fatalf("FatTreeRailForFlow not deterministic for %q", key)
		}
		if r1 != 0 && r1 != 1 {
			t.Fatalf("rail %d out of range", r1)
		}
		railsSeen[r1] = true
	}
	if !railsSeen[0] || !railsSeen[1] {
		t.Fatalf("rail hashing did not use both rails: %v", railsSeen)
	}

	// Flow h0 -> h16 crosses pods within a rail and has 8 equal-cost paths per
	// rail (2 aggs in src pod * 2 spines * 2 aggs in dst pod).
	src, dst := FatTreeHostID(0), FatTreeHostID(16)
	flowKey := "flow-v2"
	wantRail := FatTreeRailForFlow(flowKey, 2)
	fr, err := RouteFatTreeFlow(g, src, dst, flowKey)
	if err != nil {
		t.Fatalf("RouteFatTreeFlow: %v", err)
	}
	if fr.FlowKey != flowKey || fr.Rail != wantRail {
		t.Fatalf("flow route key/rail = %q/%d, want %q/%d", fr.FlowKey, fr.Rail, flowKey, wantRail)
	}
	if fr.CandidatePaths != 8 {
		t.Fatalf("candidate paths = %d, want 8", fr.CandidatePaths)
	}
	if fr.Path.Hops != 6 || len(fr.Path.Nodes) != 7 {
		t.Fatalf("rail flow path hops=%d nodes=%v, want 6 hops", fr.Path.Hops, fr.Path.Nodes)
	}
	if fr.Path.LatencyNs != 6000 {
		t.Fatalf("rail flow latency = %v, want 6000", fr.Path.LatencyNs)
	}
	if rail, err := FatTreePathRail(g, fr.Path); err != nil || rail != wantRail {
		t.Fatalf("FatTreePathRail = %d, err=%v, want %d", rail, err, wantRail)
	}
	// The path stays within the selected rail subgraph and reaches the dst.
	sub, err := FatTreeRailSubgraph(g, wantRail)
	if err != nil {
		t.Fatal(err)
	}
	subPF := NewPathFinder(sub, MetricHops)
	if _, err := subPF.ShortestPath(src, dst); err != nil {
		t.Fatalf("rail subgraph cannot reach %s -> %s: %v", src, dst, err)
	}
	for _, lid := range fr.Path.Links {
		if sub.Link(lid) == nil {
			t.Fatalf("rail flow path link %q not in rail %d subgraph", lid, wantRail)
		}
	}
	// Same flow key yields the same selected path.
	fr2, err := RouteFatTreeFlow(g, src, dst, flowKey)
	if err != nil {
		t.Fatal(err)
	}
	if fr2.Path.Fingerprint() != fr.Path.Fingerprint() {
		t.Fatalf("non-deterministic flow route: %s vs %s", fr.Path.Fingerprint(), fr2.Path.Fingerprint())
	}
	if p, err := FatTreeECMPRoute(g, src, dst, flowKey); err != nil || p.Fingerprint() != fr.Path.Fingerprint() {
		t.Fatalf("FatTreeECMPRoute mismatch: err=%v", err)
	}
	if fr.FlowKey == "" {
		t.Fatal("empty flow key")
	}
	// Empty flow key defaults deterministically to src->dst.
	frDefault, err := RouteFatTreeFlow(g, src, dst, "")
	if err != nil {
		t.Fatal(err)
	}
	if frDefault.FlowKey != src+"->"+dst || frDefault.Rail != FatTreeRailForFlow(src+"->"+dst, 2) {
		t.Fatalf("default flow key route = %+v", frDefault)
	}
	// Both rails carry flows and every flow stays on one rail.
	for i := 0; i < 32; i++ {
		key := fmt.Sprintf("ecmp-key-%d", i)
		r, err := RouteFatTreeFlow(g, src, dst, key)
		if err != nil {
			t.Fatalf("flow %q: %v", key, err)
		}
		if r.Rail != FatTreeRailForFlow(key, 2) {
			t.Fatalf("flow %q rail = %d, want %d", key, r.Rail, FatTreeRailForFlow(key, 2))
		}
		gotRail, err := FatTreePathRail(g, r.Path)
		if err != nil || gotRail != r.Rail {
			t.Fatalf("flow %q path rail = %d err=%v, want %d", key, gotRail, err, r.Rail)
		}
	}
	// Intra-ToR traffic has a single path per rail (host -> tor -> host).
	sameToR, err := RouteFatTreeFlow(g, FatTreeHostID(0), FatTreeHostID(1), "same-tor")
	if err != nil {
		t.Fatal(err)
	}
	if sameToR.CandidatePaths != 1 || sameToR.Path.Hops != 2 {
		t.Fatalf("intra-ToR flow = candidates %d hops %d, want 1/2", sameToR.CandidatePaths, sameToR.Path.Hops)
	}
	// Self-flow: zero hops, still assigned to the hashed rail.
	selfFlow, err := RouteFatTreeFlow(g, src, src, "self")
	if err != nil {
		t.Fatal(err)
	}
	if selfFlow.Path.Hops != 0 || selfFlow.CandidatePaths != 1 || selfFlow.Rail != FatTreeRailForFlow("self", 2) {
		t.Fatalf("self flow = %+v", selfFlow)
	}
	// Errors.
	if _, err := RouteFatTreeFlow(nil, src, dst, "k"); err == nil {
		t.Fatal("expected error for nil graph")
	}
	if _, err := RouteFatTreeFlow(BuildNVL72(), "gpu-00", "gpu-01", "k"); err == nil {
		t.Fatal("expected error for non-fat-tree graph")
	}
	if _, err := RouteFatTreeFlow(g, "unknown", dst, "k"); err == nil {
		t.Fatal("expected error for unknown source host")
	}
	if _, err := FatTreeECMPRoute(g, src, "unknown", "k"); err == nil {
		t.Fatal("expected error for unknown destination host")
	}
	if _, err := FatTreePathRail(nil, fr.Path); err == nil {
		t.Fatal("expected error for nil graph")
	}
	if _, err := FatTreePathRail(g, Path{}); err == nil {
		t.Fatal("expected error for empty path")
	}
	if _, err := FatTreePathRail(g, Path{Links: []string{"no-such-link"}}); err == nil {
		t.Fatal("expected error for unknown link")
	}
	// Mixed-rail path detection.
	var rail0Link, rail1Link string
	for _, l := range g.Links {
		if l.Labels["rail"] == "0" && rail0Link == "" {
			rail0Link = l.ID
		}
		if l.Labels["rail"] == "1" && rail1Link == "" {
			rail1Link = l.ID
		}
	}
	if _, err := FatTreePathRail(g, Path{Links: []string{rail0Link, rail1Link}}); err == nil || !strings.Contains(err.Error(), "mixes rail") {
		t.Fatalf("expected mixed-rail error, got %v", err)
	}
	// Link without rail label is rejected.
	gap := g.Clone()
	gap.Links[0].Labels = map[string]string{}
	if _, err := FatTreePathRail(gap, Path{Links: []string{gap.Links[0].ID}}); err == nil {
		t.Fatal("expected error for link without rail label")
	}

	// Spine failures narrow the path set and can isolate a rail for cross-pod
	// traffic while the other rail continues serving flows.
	var rail0Key, rail1Key string
	for i := 0; i < 64 && (rail0Key == "" || rail1Key == ""); i++ {
		key := fmt.Sprintf("spine-key-%d", i)
		switch FatTreeRailForFlow(key, 2) {
		case 0:
			if rail0Key == "" {
				rail0Key = key
			}
		case 1:
			if rail1Key == "" {
				rail1Key = key
			}
		}
	}
	if rail0Key == "" || rail1Key == "" {
		t.Fatalf("failed to find keys for both rails: %q %q", rail0Key, rail1Key)
	}
	if err := FailSwitch(g, FatTreeSpineID(0, 0)); err != nil {
		t.Fatal(err)
	}
	afterOne, err := RouteFatTreeFlow(g, src, dst, rail0Key)
	if err != nil {
		t.Fatalf("rail 0 flow with one spine down: %v", err)
	}
	if afterOne.CandidatePaths != 4 {
		t.Fatalf("rail 0 candidate paths with one spine down = %d, want 4", afterOne.CandidatePaths)
	}
	if err := FailSwitch(g, FatTreeSpineID(0, 1)); err != nil {
		t.Fatal(err)
	}
	if _, err := RouteFatTreeFlow(g, src, dst, rail0Key); err == nil {
		t.Fatal("expected rail 0 cross-pod flow to fail with both rail-0 spines down")
	}
	// Rail 1 is unaffected and still routes cross-pod flows.
	if ok, err := RouteFatTreeFlow(g, src, dst, rail1Key); err != nil || ok.Rail != 1 || ok.Path.Hops != 6 {
		t.Fatalf("rail 1 flow with rail-0 spines down: %+v err=%v", ok, err)
	}
	// Same-pod traffic in rail 0 still succeeds without ANY spine by going
	// through the pod aggregation switches (host-00 pod0 -> host-08 pod0).
	samePod, err := RouteFatTreeFlow(g, FatTreeHostID(0), FatTreeHostID(8), rail0Key)
	if err != nil {
		t.Fatalf("same-pod rail 0 flow with spines down: %v", err)
	}
	if samePod.Path.Hops != 4 {
		t.Fatalf("same-pod hop count = %d, want 4 (host-tor-agg-tor-host)", samePod.Path.Hops)
	}
	// Restoring switches restores full rail 0 ECMP set.
	if err := RestoreSwitch(g, FatTreeSpineID(0, 0)); err != nil {
		t.Fatal(err)
	}
	if err := RestoreSwitch(g, FatTreeSpineID(0, 1)); err != nil {
		t.Fatal(err)
	}
	restored, err := RouteFatTreeFlow(g, src, dst, rail0Key)
	if err != nil || restored.CandidatePaths != 8 {
		t.Fatalf("rail 0 after spine restore: candidates=%d err=%v, want 8", restored.CandidatePaths, err)
	}
}

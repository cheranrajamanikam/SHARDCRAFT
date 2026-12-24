package topology

import (
	"strings"
	"testing"
)

func TestPresetRegistry(t *testing.T) {
	wantNames := []string{"NVL72", "Ironwood-64", "Ironwood-128", "Torus-64", "Dragonfly-64", "FatTree-64"}
	names := PresetNames()
	if len(names) != len(wantNames) {
		t.Fatalf("PresetNames = %v, want %v", names, wantNames)
	}
	for i, n := range wantNames {
		if names[i] != n {
			t.Fatalf("PresetNames[%d] = %q, want %q", i, names[i], n)
		}
	}
	// Returned slices are copies.
	names[0] = "mutated"
	if PresetNames()[0] != "NVL72" {
		t.Fatal("PresetNames did not return a copy")
	}
	infos := Presets()
	if len(infos) != len(wantNames) {
		t.Fatalf("Presets len = %d", len(infos))
	}
	for i, info := range infos {
		if info.Name != wantNames[i] {
			t.Fatalf("Presets[%d].Name = %q, want %q", i, info.Name, wantNames[i])
		}
		if info.Kind == "" || info.Profile == "" || info.Description == "" || info.Devices <= 0 {
			t.Fatalf("incomplete preset info: %+v", info)
		}
		byName, ok := PresetInfoByName(info.Name)
		if !ok || byName != info {
			t.Fatalf("PresetInfoByName(%q) = %+v, %v", info.Name, byName, ok)
		}
	}
	aliases := map[string]string{
		"nvl72":           "NVL72",
		"NVL72":           "NVL72",
		"  nvl72  ":       "NVL72",
		"gb300":           "NVL72",
		"GB300-NVL72":     "NVL72",
		"nvidia-nvl72":    "NVL72",
		"ironwood-64":     "Ironwood-64",
		"ironwood64":      "Ironwood-64",
		"Ironwood_64":     "Ironwood-64",
		"tpu-ironwood-64": "Ironwood-64",
		"ironwood-128":    "Ironwood-128",
		"ironwood128":     "Ironwood-128",
		"ironwood-3d-128": "Ironwood-128",
		"torus-64":        "Torus-64",
		"torus64":         "Torus-64",
		"torus2d-64":      "Torus-64",
		"2d-torus-64":     "Torus-64",
		"torus_2d_64":     "Torus-64",
		"dragonfly-64":    "Dragonfly-64",
		"dragonfly64":     "Dragonfly-64",
		"df-64":           "Dragonfly-64",
		"fattree-64":      "FatTree-64",
		"fat-tree-64":     "FatTree-64",
		"fattree64":       "FatTree-64",
		"fat-tree":        "FatTree-64",
		"FAT TREE":        "FatTree-64",
	}
	for alias, want := range aliases {
		info, ok := PresetInfoByName(alias)
		if !ok || info.Name != want {
			t.Fatalf("PresetInfoByName(%q) = %q, %v; want %q", alias, info.Name, ok, want)
		}
	}
	for _, bad := range []string{"", "   ", "unknown", "nvl73", "h100", "ironwood-32", "torus-128", "fat-tree-128"} {
		if info, ok := PresetInfoByName(bad); ok {
			t.Fatalf("PresetInfoByName(%q) unexpectedly resolved to %+v", bad, info)
		}
		if _, err := BuildPreset(bad); err == nil {
			t.Fatalf("BuildPreset(%q) expected error", bad)
		}
	}
	if _, err := BuildPreset("no-such-preset"); err == nil || !strings.Contains(err.Error(), "NVL72") {
		t.Fatalf("unknown preset error should list available presets, got %v", err)
	}
	// MustPreset panics on unknown and succeeds on aliases.
	func() {
		defer func() {
			if r := recover(); r == nil {
				t.Fatal("MustPreset(unknown) did not panic")
			}
		}()
		MustPreset("does-not-exist")
	}()
	if g := MustPreset("gb300"); g == nil || g.Name != "NVL72" {
		t.Fatalf("MustPreset(gb300) = %+v", g)
	}
	// Sorted names are lexicographic and do not mutate PresetNames order.
	sorted := SortedPresetNames()
	wantSorted := []string{"Dragonfly-64", "FatTree-64", "Ironwood-128", "Ironwood-64", "NVL72", "Torus-64"}
	if len(sorted) != len(wantSorted) {
		t.Fatalf("SortedPresetNames = %v", sorted)
	}
	for i := range wantSorted {
		if sorted[i] != wantSorted[i] {
			t.Fatalf("SortedPresetNames = %v, want %v", sorted, wantSorted)
		}
	}
	if PresetNames()[0] != "NVL72" {
		t.Fatal("SortedPresetNames mutated preset order")
	}
}

func TestPresetBuilders(t *testing.T) {
	cases := []struct {
		name     string
		alias    string
		devices  int
		switches int
		links    int
		kind     string
		profile  string
	}{
		{"NVL72", "nvl72", 72, 18, 1296, TopologyKindNVL72, ProfileGB300},
		{"Ironwood-64", "ironwood64", 64, 0, 192, TopologyKindIronwood3D, ProfileIronwood},
		{"Ironwood-128", "Ironwood_128", 128, 0, 384, TopologyKindIronwood3D, ProfileIronwood},
		{"Torus-64", "torus-2d-64", 64, 0, 128, TopologyKindTorus2D, ProfileTrillium},
		{"Dragonfly-64", "df-64", 64, 16, 112, TopologyKindDragonfly, ProfileB200},
		{"FatTree-64", "fat-tree-64", 64, 36, 192, TopologyKindFatTree, ProfileB200},
	}
	for _, tc := range cases {
		info, ok := PresetInfoByName(tc.name)
		if !ok {
			t.Fatalf("%s: missing preset info", tc.name)
		}
		g, err := BuildPreset(tc.alias)
		if err != nil {
			t.Fatalf("BuildPreset(%q): %v", tc.alias, err)
		}
		if g.Name != tc.name || g.Kind != tc.kind {
			t.Fatalf("%s: name/kind = %q/%q, want %q/%q", tc.name, g.Name, g.Kind, tc.name, tc.kind)
		}
		if info.Name != tc.name || info.Kind != tc.kind || info.Devices != tc.devices || info.Profile != tc.profile {
			t.Fatalf("%s: preset info = %+v", tc.name, info)
		}
		if len(g.Devices) != tc.devices || len(g.Switches) != tc.switches || len(g.Links) != tc.links {
			t.Fatalf("%s: devices/switches/links = %d/%d/%d, want %d/%d/%d", tc.name, len(g.Devices), len(g.Switches), len(g.Links), tc.devices, tc.switches, tc.links)
		}
		if err := ValidateTopology(g); err != nil {
			t.Fatalf("%s: ValidateTopology: %v", tc.name, err)
		}
		if !IsConnected(g) {
			t.Fatalf("%s: topology is not connected", tc.name)
		}
		// Profiles and link capacities/latencies.
		for _, d := range g.Devices {
			if d.Profile != tc.profile {
				t.Fatalf("%s: device %s profile = %q, want %q", tc.name, d.ID, d.Profile, tc.profile)
			}
			if d.Spec.Name != tc.profile {
				t.Fatalf("%s: device %s unresolved spec %+v", tc.name, d.ID, d.Spec)
			}
		}
		for _, l := range g.Links {
			if !(l.BandwidthGBs > 0) || l.LatencyNs <= 0 || l.Kind == "" {
				t.Fatalf("%s: link %s has invalid capacity/latency: %+v", tc.name, l.ID, l)
			}
		}
		// Layout exists and validates.
		layout := LayoutFor(g)
		if layout == nil || len(layout.Nodes) != len(g.Devices)+len(g.Switches) {
			t.Fatalf("%s: LayoutFor produced wrong node count", tc.name)
		}
		if err := ValidateLayout(g, layout); err != nil {
			t.Fatalf("%s: ValidateLayout: %v", tc.name, err)
		}
		// Deterministic build and export.
		again := MustPreset(tc.alias)
		j1, err := ExportTopologyJSON(g, false)
		if err != nil {
			t.Fatalf("%s: ExportTopologyJSON: %v", tc.name, err)
		}
		j2, err := ExportTopologyJSON(again, false)
		if err != nil {
			t.Fatalf("%s: ExportTopologyJSON(again): %v", tc.name, err)
		}
		if string(j1) != string(j2) {
			t.Fatalf("%s: preset build is not deterministic", tc.name)
		}
		jIndent, err := ExportTopologyJSON(again, true)
		if err != nil || string(jIndent) == string(j1) {
			t.Fatalf("%s: indented export failed or identical: err=%v", tc.name, err)
		}
		// Hop distances: connected, symmetric, and consistent with routing.
		pf := NewPathFinder(g, MetricHops)
		var sources []string
		step := len(g.Devices) / 8
		if step < 1 {
			step = 1
		}
		for i := 0; i < len(g.Devices); i += step {
			sources = append(sources, g.Devices[i].ID)
		}
		dists := make(map[string]map[string]int, len(sources))
		for _, s := range sources {
			dm := pf.HopDistanceMap(s)
			if dm[s] != 0 || len(dm) != len(g.Devices)+len(g.Switches) {
				t.Fatalf("%s: HopDistanceMap(%s) self=%d entries=%d, want 0/%d", tc.name, s, dm[s], len(dm), len(g.Devices)+len(g.Switches))
			}
			for _, d := range g.Devices {
				if _, ok := dm[d.ID]; !ok {
					t.Fatalf("%s: device %s unreachable from %s", tc.name, d.ID, s)
				}
			}
			for _, sw := range g.Switches {
				if _, ok := dm[sw.ID]; !ok {
					t.Fatalf("%s: switch %s unreachable from %s", tc.name, sw.ID, s)
				}
			}
			dists[s] = dm
		}
		for _, a := range sources {
			for _, b := range sources {
				if dists[a][b] != dists[b][a] {
					t.Fatalf("%s: hop distance not symmetric for %s<->%s: %d vs %d", tc.name, a, b, dists[a][b], dists[b][a])
				}
				if dists[a][b] <= 0 && a != b {
					t.Fatalf("%s: zero hop distance for distinct devices %s<->%s", tc.name, a, b)
				}
			}
		}
		// Spot-check shortest path hops and latency metric.
		p, err := pf.ShortestPathMetric(sources[0], sources[len(sources)-1], MetricHops)
		if err != nil {
			t.Fatalf("%s: ShortestPathMetric: %v", tc.name, err)
		}
		if p.Hops != dists[sources[0]][sources[len(sources)-1]] {
			t.Fatalf("%s: path hops %d != hop distance %d", tc.name, p.Hops, dists[sources[0]][sources[len(sources)-1]])
		}
		if p.LatencyNs <= 0 {
			t.Fatalf("%s: shortest path latency = %v", tc.name, p.LatencyNs)
		}
		// Metadata consistency for the preset profile.
		if got := g.MetadataString("profile"); got != "" {
			// Some presets store lower-case aliases; resolution must match.
			spec, ok := ProfileByName(got)
			if !ok || spec.Name != tc.profile {
				t.Fatalf("%s: metadata profile %q = %+v, want %q", tc.name, got, spec, tc.profile)
			}
		}
	}
}

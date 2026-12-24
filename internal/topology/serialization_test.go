package topology

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

const customTopologyYAML = `
name: MiniCustom
devices:
  - id: d0
    profile: b200
  - id: d1
    profile: H100
    coord: {x: 2, y: 0, z: 0}
switches:
  - id: s0
    kind: tor
links:
  - src: d0
    dst: s0
    bandwidth_gbs: 50
    latency_ns: 100
  - id: d1-s0
    src: d1
    dst: s0
  - src: s0
    dst: d0
    bandwidth_gbs: 25
`

func loadCustomYAML(t *testing.T) *TopologyGraph {
	t.Helper()
	g, err := LoadTopologyYAML([]byte(customTopologyYAML))
	if err != nil {
		t.Fatalf("LoadTopologyYAML: %v", err)
	}
	return g
}

func TestLoadTopologyYAMLAndDefaults(t *testing.T) {
	g := loadCustomYAML(t)
	if err := ValidateTopology(g); err != nil {
		t.Fatalf("ValidateTopology: %v", err)
	}
	if g.Name != "MiniCustom" || g.Kind != TopologyKindCustom {
		t.Fatalf("name/kind = %q/%q", g.Name, g.Kind)
	}
	if len(g.Devices) != 2 || len(g.Switches) != 1 || len(g.Links) != 3 {
		t.Fatalf("counts devices/switches/links = %d/%d/%d", len(g.Devices), len(g.Switches), len(g.Links))
	}
	d0, d1 := g.Device("d0"), g.Device("d1")
	if d0 == nil || d1 == nil {
		t.Fatal("missing devices")
	}
	// Profiles normalize from aliases and resolve into full specs.
	if d0.Profile != ProfileB200 || d1.Profile != ProfileH100 {
		t.Fatalf("profiles = %q/%q", d0.Profile, d1.Profile)
	}
	if d0.Spec.Name != ProfileB200 || d0.Spec.HBMGB != ProfileB200Spec().HBMGB || d0.Spec.LinkBandwidthGBs != ProfileB200Spec().LinkBandwidthGBs {
		t.Fatalf("d0 spec not resolved: %+v", d0.Spec)
	}
	if d1.Spec.Name != ProfileH100 || d1.Spec.HBMGB != ProfileH100Spec().HBMGB {
		t.Fatalf("d1 spec not resolved: %+v", d1.Spec)
	}
	if d0.Index != 0 || d1.Index != 1 {
		t.Fatalf("indices = %d/%d, want 0/1", d0.Index, d1.Index)
	}
	if d0.Name != "d0" || d1.Name != "d1" {
		t.Fatalf("default names = %q/%q", d0.Name, d1.Name)
	}
	sw := g.Switch("s0")
	if sw == nil {
		t.Fatal("missing switch s0")
	}
	if sw.Name != "s0" || sw.Kind != "tor" {
		t.Fatalf("switch name/kind = %q/%q", sw.Name, sw.Kind)
	}
	// Links: explicit values kept, omitted values defaulted, missing ID
	// generated deterministically.
	l0 := g.Link("link-d0--s0")
	if l0 == nil {
		t.Fatalf("expected generated link ID link-d0--s0, links=%v", g.Links)
	}
	if l0.Kind != LinkKindEthernet || l0.BandwidthGBs != 50 || l0.LatencyNs != 100 {
		t.Fatalf("l0 = %+v", l0)
	}
	l1 := g.Link("d1-s0")
	if l1 == nil {
		t.Fatal("missing explicit link d1-s0")
	}
	if l1.Kind != LinkKindEthernet || l1.BandwidthGBs != DefaultCustomLinkBandwidthGBs || l1.LatencyNs != DefaultCustomLinkLatencyNs {
		t.Fatalf("l1 defaults = %+v", l1)
	}
	// Explicit ID on one parallel link and generated ID for the other.
	l2 := g.Link("link-s0--d0")
	if l2 == nil {
		t.Fatal("missing generated link link-s0--d0")
	}
	if l2.BandwidthGBs != 25 || l2.LatencyNs != DefaultCustomLinkLatencyNs {
		t.Fatalf("l2 = %+v", l2)
	}
	if len(g.IncidentLinks("d0", true)) != 2 || g.Degree("s0") != 3 {
		t.Fatalf("degrees d0=%d s0=%d", g.Degree("d0"), g.Degree("s0"))
	}

	// Empty/whitespace documents are rejected.
	if _, err := LoadTopologyYAML(nil); err == nil {
		t.Fatal("expected error for empty YAML")
	}
	if _, err := LoadTopologyYAML([]byte("  \n\t\n")); err == nil {
		t.Fatal("expected error for whitespace YAML")
	}
	if _, err := LoadTopologyYAML([]byte(":\n  - : :")); err == nil {
		t.Fatal("expected error for malformed YAML")
	}
	// Missing name defaults to custom-topology; missing kind defaults to custom.
	gNoName, err := LoadTopologyYAML([]byte(`devices:
  - id: only
    profile: GB300
links: []
`))
	if err != nil {
		t.Fatalf("default name/kind load: %v", err)
	}
	if gNoName.Name != "custom-topology" || gNoName.Kind != TopologyKindCustom {
		t.Fatalf("default name/kind = %q/%q", gNoName.Name, gNoName.Kind)
	}
	// Unknown profile at load time.
	if _, err := LoadTopologyYAML([]byte("devices:\n  - id: x\n    profile: nope\n")); err == nil {
		t.Fatal("expected unknown profile error")
	}
	// Partial explicit indices are preserved while missing zeros get unique
	// deterministic indices.
	partial, err := LoadTopologyYAML([]byte(`devices:
  - id: a
    profile: B200
    index: 5
  - id: b
    profile: B200
  - id: c
    profile: B200
    index: 2
`))
	if err != nil {
		t.Fatalf("partial indices load: %v", err)
	}
	if partial.Devices[0].Index != 5 || partial.Devices[2].Index != 2 {
		t.Fatalf("explicit indices changed: %d/%d", partial.Devices[0].Index, partial.Devices[2].Index)
	}
	if partial.Devices[1].Index == 0 && partial.Device("a").Index == 0 {
		t.Fatalf("missing index not assigned: %+v", partial.Devices)
	}
	seen := map[int]bool{}
	for _, d := range partial.Devices {
		if seen[d.Index] {
			t.Fatalf("duplicate assigned index %d in %+v", d.Index, partial.Devices)
		}
		seen[d.Index] = true
	}
}

func TestValidateTopologyErrors(t *testing.T) {
	base := func() *TopologyGraph {
		return loadCustomYAML(t)
	}
	cases := []struct {
		name   string
		mutate func(g *TopologyGraph)
		want   string
	}{
		{"nil graph", nil, ""},
		{"empty name", func(g *TopologyGraph) { g.Name = "  " }, "name"},
		{"no devices", func(g *TopologyGraph) { g.Devices = nil }, "no devices"},
		{"nil device", func(g *TopologyGraph) { g.Devices[0] = nil }, "nil"},
		{"empty device ID", func(g *TopologyGraph) { g.Devices[0].ID = "" }, "empty ID"},
		{"duplicate device ID", func(g *TopologyGraph) { g.Devices[1].ID = "d0" }, "duplicate node"},
		{"device switch ID clash", func(g *TopologyGraph) { g.Switches[0].ID = "d0" }, "duplicate node"},
		{"missing profile", func(g *TopologyGraph) { g.Devices[0].Profile = "" }, "no hardware profile"},
		{"unknown profile", func(g *TopologyGraph) { g.Devices[0].Profile = "Voodoo" }, "unknown profile"},
		{"nan coord", func(g *TopologyGraph) { g.Devices[0].Coord.X = math.NaN() }, "non-finite coordinate"},
		{"inf coord", func(g *TopologyGraph) { g.Devices[1].Coord.Z = math.Inf(1) }, "non-finite coordinate"},
		{"nil switch", func(g *TopologyGraph) { g.Switches[0] = nil }, "nil"},
		{"empty switch ID", func(g *TopologyGraph) { g.Switches[0].ID = " " }, "empty ID"},
		{"duplicate switch ID", func(g *TopologyGraph) { g.Switches = append(g.Switches, g.Switches[0]) }, "duplicate node"},
		{"empty switch kind", func(g *TopologyGraph) { g.Switches[0].Kind = "" }, "empty kind"},
		{"negative switch bandwidth", func(g *TopologyGraph) { g.Switches[0].BandwidthGBs = -5 }, "invalid bandwidth"},
		{"nan switch latency", func(g *TopologyGraph) { g.Switches[0].LatencyNs = math.NaN() }, "invalid latency"},
		{"inf switch coord", func(g *TopologyGraph) { g.Switches[0].Coord.Y = math.Inf(-1) }, "non-finite coordinate"},
		{"nil link", func(g *TopologyGraph) { g.Links[0] = nil }, "nil"},
		{"empty link ID", func(g *TopologyGraph) { g.Links[0].ID = "" }, "empty ID"},
		{"duplicate link ID", func(g *TopologyGraph) { g.Links[1].ID = g.Links[0].ID }, "duplicate link"},
		{"empty link src", func(g *TopologyGraph) { g.Links[0].Src = "" }, "must name src and dst"},
		{"empty link dst", func(g *TopologyGraph) { g.Links[0].Dst = "" }, "must name src and dst"},
		{"self link", func(g *TopologyGraph) { g.Links[0].Dst = g.Links[0].Src }, "identical endpoints"},
		{"unknown link src", func(g *TopologyGraph) { g.Links[0].Src = "ghost" }, "not a topology node"},
		{"unknown link dst", func(g *TopologyGraph) { g.Links[0].Dst = "ghost" }, "not a topology node"},
		{"empty link kind", func(g *TopologyGraph) { g.Links[0].Kind = "" }, "empty kind"},
		{"zero link bandwidth", func(g *TopologyGraph) { g.Links[0].BandwidthGBs = 0 }, "invalid bandwidth"},
		{"negative link bandwidth", func(g *TopologyGraph) { g.Links[0].BandwidthGBs = -1 }, "invalid bandwidth"},
		{"nan link bandwidth", func(g *TopologyGraph) { g.Links[0].BandwidthGBs = math.NaN() }, "invalid bandwidth"},
		{"negative link latency", func(g *TopologyGraph) { g.Links[0].LatencyNs = -2 }, "invalid latency"},
		{"inf link latency", func(g *TopologyGraph) { g.Links[0].LatencyNs = math.Inf(1) }, "invalid latency"},
	}
	for _, tc := range cases {
		var g *TopologyGraph
		if tc.mutate != nil {
			g = base()
			tc.mutate(g)
		}
		err := ValidateTopology(g)
		if err == nil {
			t.Fatalf("%s: expected error", tc.name)
		}
		if tc.want != "" && !strings.Contains(err.Error(), tc.want) {
			t.Fatalf("%s: error %q does not mention %q", tc.name, err.Error(), tc.want)
		}
	}
	if err := ValidateTopology(base()); err != nil {
		t.Fatalf("unmutated base invalid: %v", err)
	}

	// FinalizeTopology rejects malformed custom input too.
	badFinalize := []struct {
		name   string
		mutate func(g *TopologyGraph)
	}{
		{"nil", nil},
		{"nil device", func(g *TopologyGraph) { g.Devices[0] = nil }},
		{"empty device ID", func(g *TopologyGraph) { g.Devices[0].ID = " " }},
		{"duplicate device", func(g *TopologyGraph) { g.Devices[1].ID = g.Devices[0].ID }},
		{"switch clashes with device", func(g *TopologyGraph) { g.Switches[0].ID = g.Devices[0].ID }},
		{"nil switch", func(g *TopologyGraph) { g.Switches[0] = nil }},
		{"empty switch ID", func(g *TopologyGraph) { g.Switches[0].ID = "" }},
		{"duplicate switch", func(g *TopologyGraph) { g.Switches = append(g.Switches, &SwitchNode{ID: g.Switches[0].ID}) }},
		{"bad switch profile", func(g *TopologyGraph) { g.Switches[0].Profile = "alien" }},
		{"nil link", func(g *TopologyGraph) { g.Links[0] = nil }},
		{"empty link endpoints", func(g *TopologyGraph) { g.Links[0].Src = "" }},
		{"self link", func(g *TopologyGraph) { g.Links[0].Dst = g.Links[0].Src }},
		{"unknown link src", func(g *TopologyGraph) { g.Links[0].Src = "ghost" }},
		{"unknown link dst", func(g *TopologyGraph) { g.Links[0].Dst = "ghost" }},
	}
	for _, tc := range badFinalize {
		var g *TopologyGraph
		if tc.name == "nil" {
			g = nil
		} else {
			g = base()
			g.Name = ""
			g.Kind = ""
			tc.mutate(g)
		}
		if err := FinalizeTopology(g); err == nil {
			t.Fatalf("FinalizeTopology %s: expected error", tc.name)
		}
	}
	if err := FinalizeTopology(nil); err == nil {
		t.Fatal("expected error for nil FinalizeTopology")
	}
	// Generated link IDs avoid colliding with an existing explicit ID.
	clash := loadCustomYAML(t)
	clash2 := &TopologyGraph{Name: "clash", Devices: clash.Devices, Switches: clash.Switches}
	clash2.Links = []*PhysicalLink{
		{Src: "d0", Dst: "s0", BandwidthGBs: 10, LatencyNs: 10},
		{ID: "link-d0--s0", Src: "d0", Dst: "s0", BandwidthGBs: 10, LatencyNs: 10},
	}
	if err := FinalizeTopology(clash2); err != nil {
		t.Fatalf("FinalizeTopology clash: %v", err)
	}
	if clash2.Links[0].ID != "link-d0--s0-2" {
		t.Fatalf("collision-generated ID = %q, want link-d0--s0-2", clash2.Links[0].ID)
	}
}

func TestYAMLAndJSONRoundTrip(t *testing.T) {
	iron := BuildIronwood64()
	yml, err := MarshalTopologyYAML(iron)
	if err != nil {
		t.Fatalf("MarshalTopologyYAML: %v", err)
	}
	if !strings.Contains(string(yml), "Ironwood-64") {
		t.Fatal("YAML does not contain topology name")
	}
	fromYAML, err := LoadTopologyYAML(yml)
	if err != nil {
		t.Fatalf("LoadTopologyYAML(roundtrip): %v", err)
	}
	wantJSON, err := ExportTopologyJSON(iron, false)
	if err != nil {
		t.Fatal(err)
	}
	gotJSON, err := ExportTopologyJSON(fromYAML, false)
	if err != nil {
		t.Fatal(err)
	}
	if string(gotJSON) != string(wantJSON) {
		t.Fatalf("YAML roundtrip JSON differs:\nwant %s\ngot  %s", wantJSON, gotJSON)
	}
	if len(fromYAML.Devices) != 64 || len(fromYAML.Links) != 192 || len(fromYAML.Switches) != 0 {
		t.Fatalf("roundtrip counts = %d/%d/%d", len(fromYAML.Devices), len(fromYAML.Links), len(fromYAML.Switches))
	}
	for i, d := range fromYAML.Devices {
		orig := iron.Devices[i]
		if d.ID != orig.ID || d.Index != orig.Index || d.Profile != orig.Profile || d.Grid != orig.Grid ||
			d.Coord != orig.Coord || d.Rack != orig.Rack || d.Tray != orig.Tray || d.Domain != orig.Domain ||
			d.Rail != orig.Rail || d.Spec.Name != orig.Spec.Name || d.Spec.HBMGB != orig.Spec.HBMGB {
			t.Fatalf("device %d mismatch after YAML roundtrip:\n got %+v\nwant %+v", i, d, orig)
		}
	}
	for i, l := range fromYAML.Links {
		orig := iron.Links[i]
		if l.ID != orig.ID || l.Src != orig.Src || l.Dst != orig.Dst || l.Kind != orig.Kind ||
			l.BandwidthGBs != orig.BandwidthGBs || l.LatencyNs != orig.LatencyNs || l.Rail != orig.Rail ||
			l.Directed != orig.Directed || l.Down != orig.Down || len(l.Labels) != len(orig.Labels) {
			t.Fatalf("link %d mismatch after YAML roundtrip:\n got %+v\nwant %+v", i, l, orig)
		}
		for k, v := range orig.Labels {
			if l.Labels[k] != v {
				t.Fatalf("link %s label %q = %q, want %q", l.ID, k, l.Labels[k], v)
			}
		}
	}
	if got := fromYAML.MetadataInt("chips"); got != 64 {
		t.Fatalf("roundtrip metadata chips = %d", got)
	}
	if got := fromYAML.MetadataInts("dims"); len(got) != 3 || got[0] != 4 || got[1] != 4 || got[2] != 4 {
		t.Fatalf("roundtrip dims = %v", got)
	}

	// YAML save/load through the filesystem.
	dir := t.TempDir()
	yamlPath := filepath.Join(dir, "sub", "ironwood.yaml")
	if err := os.MkdirAll(filepath.Dir(yamlPath), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := SaveTopologyYAML(yamlPath, iron); err != nil {
		t.Fatalf("SaveTopologyYAML: %v", err)
	}
	fromFile, err := LoadTopologyYAMLFile(yamlPath)
	if err != nil {
		t.Fatalf("LoadTopologyYAMLFile: %v", err)
	}
	fileJSON, _ := ExportTopologyJSON(fromFile, false)
	if string(fileJSON) != string(wantJSON) {
		t.Fatal("file YAML roundtrip JSON differs")
	}
	if _, err := LoadTopologyYAMLFile(filepath.Join(dir, "missing.yaml")); err == nil {
		t.Fatal("expected error for missing YAML file")
	}
	if err := SaveTopologyYAML(filepath.Join(dir, "no-such-dir", "x.yaml"), iron); err == nil {
		t.Fatal("expected error writing YAML to missing directory")
	}
	if _, err := MarshalTopologyYAML(nil); err == nil {
		t.Fatal("expected error marshaling nil topology")
	}
	bad := iron.Clone()
	bad.Links[0].BandwidthGBs = 0
	if _, err := MarshalTopologyYAML(bad); err == nil {
		t.Fatal("expected validation error marshaling invalid topology")
	}

	// JSON export: deterministic, indent options, reload equality.
	compact, err := ExportTopologyJSON(iron, false)
	if err != nil {
		t.Fatalf("ExportTopologyJSON compact: %v", err)
	}
	indented, err := ExportTopologyJSON(iron, true)
	if err != nil {
		t.Fatalf("ExportTopologyJSON indent: %v", err)
	}
	if len(compact) <= 2 || compact[len(compact)-1] != '\n' {
		t.Fatal("compact JSON missing trailing newline")
	}
	if !strings.Contains(string(indented), "\n  ") {
		t.Fatal("indented JSON lacks indentation")
	}
	if !json.Valid(compact) || !json.Valid(indented) {
		t.Fatal("exported topology JSON is invalid")
	}
	compactAgain, _ := ExportTopologyJSON(iron.Clone(), false)
	if string(compactAgain) != string(compact) {
		t.Fatal("ExportTopologyJSON not deterministic across clones")
	}
	loaded, err := LoadTopologyJSON(indented)
	if err != nil {
		t.Fatalf("LoadTopologyJSON: %v", err)
	}
	reloaded, err := ExportTopologyJSON(loaded, false)
	if err != nil {
		t.Fatal(err)
	}
	if string(reloaded) != string(compact) {
		t.Fatal("JSON roundtrip changed topology export")
	}
	if _, err := ExportTopologyJSON(nil, false); err == nil {
		t.Fatal("expected error exporting nil topology")
	}
	if _, err := LoadTopologyJSON(nil); err == nil {
		t.Fatal("expected error loading empty JSON")
	}
	if _, err := LoadTopologyJSON([]byte("{")); err == nil {
		t.Fatal("expected error loading malformed JSON")
	}
	if _, err := LoadTopologyJSON([]byte(`{"name":"x","devices":[{"id":"a","profile":"unknown"}]}`)); err == nil {
		t.Fatal("expected error loading JSON with unknown profile")
	}

	// Map key order (metadata and labels) is deterministic in exports.
	meta := &TopologyGraph{
		Name: "MetaOrder",
		Kind: TopologyKindCustom,
		Devices: []*ChipNode{
			{ID: "dev-a", Profile: ProfileB200, Spec: ProfileB200Spec(), Labels: map[string]string{"z": "1", "a": "2", "m": "3", "b": "4"}},
			{ID: "dev-b", Profile: ProfileB200, Spec: ProfileB200Spec(), Labels: map[string]string{"q": "x", "c": "y"}},
		},
		Links: []*PhysicalLink{
			{ID: "l-b", Src: "dev-a", Dst: "dev-b", Kind: LinkKindEthernet, BandwidthGBs: 10, LatencyNs: 10, Labels: map[string]string{"tier": "host", "alpha": "yes", "rail": "0"}},
		},
		Metadata: map[string]any{
			"zeta": 1.5, "alpha": "first", "middle": []string{"b", "a"}, "nested": map[string]any{"y": 2, "x": 1},
		},
	}
	if err := FinalizeTopology(meta); err != nil {
		t.Fatalf("FinalizeTopology meta: %v", err)
	}
	m1, err := ExportTopologyJSON(meta, true)
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 20; i++ {
		m2, err := ExportTopologyJSON(meta, true)
		if err != nil {
			t.Fatal(err)
		}
		if string(m1) != string(m2) {
			t.Fatalf("export %d changed byte output", i)
		}
	}
	metaLoaded, err := LoadTopologyJSON(m1)
	if err != nil {
		t.Fatalf("LoadTopologyJSON meta: %v", err)
	}
	m3, err := ExportTopologyJSON(metaLoaded, true)
	if err != nil {
		t.Fatal(err)
	}
	if string(m1) != string(m3) {
		t.Fatalf("map order changed across JSON roundtrip:\n%s\nvs\n%s", m1, m3)
	}
	if metaLoaded.MetadataString("alpha") != "first" || metaLoaded.MetadataFloat("zeta") != 1.5 {
		t.Fatalf("metadata lost in JSON roundtrip: %v", metaLoaded.Metadata)
	}
}

func TestSceneExport(t *testing.T) {
	for _, name := range []string{"Torus-64", "FatTree-64", "Dragonfly-64", "Ironwood-64"} {
		g := MustPreset(name)
		scene, err := NewSceneExport(g)
		if err != nil {
			t.Fatalf("NewSceneExport(%s): %v", name, err)
		}
		if scene.Name != g.Name || scene.Kind != g.Kind {
			t.Fatalf("%s scene name/kind = %q/%q", name, scene.Name, scene.Kind)
		}
		if scene.Topology != g {
			t.Fatalf("%s scene does not reference source topology", name)
		}
		if scene.Layout == nil || len(scene.Layout.Nodes) != len(g.Devices)+len(g.Switches) {
			t.Fatalf("%s layout nodes = %v, want %d", name, scene.Layout, len(g.Devices)+len(g.Switches))
		}
		ids := map[string]bool{}
		for _, ln := range scene.Layout.Nodes {
			if ln.ID == "" {
				t.Fatalf("%s layout node with empty ID", name)
			}
			if ids[ln.ID] {
				t.Fatalf("%s duplicate layout node %q", name, ln.ID)
			}
			ids[ln.ID] = true
		}
		for _, d := range g.Devices {
			if !ids[d.ID] {
				t.Fatalf("%s layout missing device %q", name, d.ID)
			}
		}
		for _, sw := range g.Switches {
			if !ids[sw.ID] {
				t.Fatalf("%s layout missing switch %q", name, sw.ID)
			}
		}
		m := scene.Metrics
		if m.Name != g.Name || m.Kind != g.Kind {
			t.Fatalf("%s metrics header = %q/%q", name, m.Name, m.Kind)
		}
		if m.TotalDevices != len(g.Devices) || m.TotalSwitches != len(g.Switches) || m.TotalLinks != len(g.Links) {
			t.Fatalf("%s metrics counts = %d/%d/%d", name, m.TotalDevices, m.TotalSwitches, m.TotalLinks)
		}
		if !m.Connected || m.ComponentCount != 1 || m.ActiveLinks != len(g.Links) {
			t.Fatalf("%s metrics connectivity = %+v", name, m)
		}
		if m.DiameterHops <= 0 || m.BisectionBandwidthGBs <= 0 {
			t.Fatalf("%s metrics diameter/bisection = %d/%v", name, m.DiameterHops, m.BisectionBandwidthGBs)
		}

		data, err := ExportSceneJSON(g, true)
		if err != nil {
			t.Fatalf("ExportSceneJSON(%s): %v", name, err)
		}
		if !json.Valid(data) || !strings.Contains(string(data), `"layout"`) || !strings.Contains(string(data), `"metrics"`) {
			t.Fatalf("%s scene JSON missing expected keys", name)
		}
		data2, err := ExportSceneJSON(g.Clone(), true)
		if err != nil {
			t.Fatal(err)
		}
		if string(data) != string(data2) {
			t.Fatalf("%s ExportSceneJSON not deterministic across equal graphs", name)
		}
		var decoded struct {
			Name    string          `json:"name"`
			Kind    string          `json:"kind"`
			Layout  TopologyLayout  `json:"layout"`
			Metrics TopologyMetrics `json:"metrics"`
		}
		if err := json.Unmarshal(data, &decoded); err != nil {
			t.Fatalf("%s scene JSON decode: %v", name, err)
		}
		if decoded.Name != g.Name || decoded.Kind != g.Kind || len(decoded.Layout.Nodes) != len(scene.Layout.Nodes) {
			t.Fatalf("%s decoded scene mismatch: %+v", name, decoded.Name)
		}
		if decoded.Metrics.TotalDevices != len(g.Devices) || decoded.Metrics.DiameterHops != m.DiameterHops {
			t.Fatalf("%s decoded metrics mismatch", name)
		}
	}

	g := BuildFatTree64()
	if _, err := NewSceneExport(nil); err == nil {
		t.Fatal("expected error for nil scene graph")
	}
	if _, err := ExportSceneJSON(nil, false); err == nil {
		t.Fatal("expected error for nil scene export")
	}
	bad := g.Clone()
	bad.Links[0].BandwidthGBs = -3
	if _, err := ExportSceneJSON(bad, false); err == nil {
		t.Fatal("expected validation error for invalid scene graph")
	}

	dir := t.TempDir()
	path := filepath.Join(dir, "scene.json")
	if err := WriteSceneJSON(path, g); err != nil {
		t.Fatalf("WriteSceneJSON: %v", err)
	}
	onDisk, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	direct, err := ExportSceneJSON(g, true)
	if err != nil {
		t.Fatal(err)
	}
	if string(onDisk) != string(direct) {
		t.Fatal("WriteSceneJSON contents differ from ExportSceneJSON")
	}
	if err := WriteSceneJSON(filepath.Join(dir, "missing", "scene.json"), g); err == nil {
		t.Fatal("expected error writing scene to missing directory")
	}
	if _, err := NewSceneExport(BuildNVL72()); err != nil {
		t.Fatalf("NewSceneExport(NVL72): %v", err)
	}
}

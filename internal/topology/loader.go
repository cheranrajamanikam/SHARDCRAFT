package topology

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"strings"

	"gopkg.in/yaml.v3"
)

// Defaults applied by the custom topology loader when optional fields are
// omitted.
const (
	DefaultCustomLinkBandwidthGBs = 100.0
	DefaultCustomLinkLatencyNs    = 500.0
)

// FinalizeTopology normalizes a manually authored topology in place: fills
// names/kinds, resolves device profiles into full ChipSpecs, assigns missing
// indices and link IDs, and applies default link kinds/bandwidth/latency.
func FinalizeTopology(g *TopologyGraph) error {
	if g == nil {
		return fmt.Errorf("nil topology graph")
	}
	if strings.TrimSpace(g.Name) == "" {
		g.Name = "custom-topology"
	}
	if strings.TrimSpace(g.Kind) == "" {
		g.Kind = TopologyKindCustom
	}
	allIndicesZero := true
	for _, d := range g.Devices {
		if d != nil && d.Index != 0 {
			allIndicesZero = false
			break
		}
	}
	seenDeviceIDs := map[string]bool{}
	for i, d := range g.Devices {
		if d == nil {
			return fmt.Errorf("device %d is nil", i)
		}
		if strings.TrimSpace(d.ID) == "" {
			return fmt.Errorf("device %d has empty ID", i)
		}
		if seenDeviceIDs[d.ID] {
			return fmt.Errorf("duplicate device ID %q", d.ID)
		}
		seenDeviceIDs[d.ID] = true
		if allIndicesZero {
			d.Index = i
		} else if i > 0 && d.Index == 0 {
			// Assign a deterministic unique index for omitted zero entries.
			used := map[int]bool{}
			for _, other := range g.Devices {
				if other != nil {
					used[other.Index] = true
				}
			}
			next := i
			for used[next] {
				next++
			}
			d.Index = next
		}
		profileKey := d.Profile
		if profileKey == "" {
			profileKey = d.Spec.Name
		}
		if profileKey == "" {
			return fmt.Errorf("device %q has no hardware profile", d.ID)
		}
		spec, ok := ProfileByName(profileKey)
		if !ok {
			return fmt.Errorf("device %q references unknown hardware profile %q", d.ID, profileKey)
		}
		d.Profile = spec.Name
		d.Spec = spec
		if d.Name == "" {
			d.Name = d.ID
		}
	}
	seenSwitchIDs := map[string]bool{}
	for i, sw := range g.Switches {
		if sw == nil {
			return fmt.Errorf("switch %d is nil", i)
		}
		if strings.TrimSpace(sw.ID) == "" {
			return fmt.Errorf("switch %d has empty ID", i)
		}
		if seenDeviceIDs[sw.ID] {
			return fmt.Errorf("node ID %q is used by both a device and a switch", sw.ID)
		}
		if seenSwitchIDs[sw.ID] {
			return fmt.Errorf("duplicate switch ID %q", sw.ID)
		}
		seenSwitchIDs[sw.ID] = true
		if sw.Name == "" {
			sw.Name = sw.ID
		}
		if sw.Kind == "" {
			sw.Kind = "switch"
		}
		if sw.Profile != "" {
			if spec, ok := ProfileByName(sw.Profile); ok {
				sw.Profile = spec.Name
			} else {
				return fmt.Errorf("switch %q references unknown hardware profile %q", sw.ID, sw.Profile)
			}
		}
	}
	// Reserve explicit link IDs first so generated IDs can never collide with
	// an explicit ID that appears later in the list.
	linkIDs := map[string]bool{}
	for i, l := range g.Links {
		if l == nil {
			return fmt.Errorf("link %d is nil", i)
		}
		if l.ID != "" {
			if linkIDs[l.ID] {
				return fmt.Errorf("duplicate link ID %q", l.ID)
			}
			linkIDs[l.ID] = true
		}
	}
	for i, l := range g.Links {
		if strings.TrimSpace(l.Src) == "" || strings.TrimSpace(l.Dst) == "" {
			return fmt.Errorf("link %d must name src and dst", i)
		}
		if l.Src == l.Dst {
			return fmt.Errorf("link %s has identical endpoints %q", l.ID, l.Src)
		}
		if !seenDeviceIDs[l.Src] && !seenSwitchIDs[l.Src] {
			return fmt.Errorf("link %s src %q is not a topology node", l.ID, l.Src)
		}
		if !seenDeviceIDs[l.Dst] && !seenSwitchIDs[l.Dst] {
			return fmt.Errorf("link %s dst %q is not a topology node", l.ID, l.Dst)
		}
		if l.Kind == "" {
			l.Kind = LinkKindEthernet
		}
		if l.BandwidthGBs == 0 {
			l.BandwidthGBs = DefaultCustomLinkBandwidthGBs
		}
		if l.LatencyNs == 0 {
			l.LatencyNs = DefaultCustomLinkLatencyNs
		}
		if l.ID == "" {
			base := fmt.Sprintf("link-%s--%s", l.Src, l.Dst)
			id := base
			for n := 2; linkIDs[id]; n++ {
				id = fmt.Sprintf("%s-%d", base, n)
			}
			l.ID = id
			linkIDs[id] = true
		}
	}
	return ValidateTopology(g)
}

// ValidateTopology checks structural invariants of a topology graph without
// mutating it: unique node/link IDs, resolved device profiles, valid link
// endpoints, positive finite link bandwidth, non-negative finite latency, and
// finite coordinates.
func ValidateTopology(g *TopologyGraph) error {
	if g == nil {
		return fmt.Errorf("nil topology graph")
	}
	if strings.TrimSpace(g.Name) == "" {
		return fmt.Errorf("topology name is empty")
	}
	if len(g.Devices) == 0 {
		return fmt.Errorf("topology %q has no devices", g.Name)
	}
	nodeIDs := map[string]bool{}
	for i, d := range g.Devices {
		if d == nil {
			return fmt.Errorf("topology %q device %d is nil", g.Name, i)
		}
		if strings.TrimSpace(d.ID) == "" {
			return fmt.Errorf("topology %q device %d has empty ID", g.Name, i)
		}
		if nodeIDs[d.ID] {
			return fmt.Errorf("duplicate node ID %q", d.ID)
		}
		nodeIDs[d.ID] = true
		if d.Profile == "" {
			return fmt.Errorf("device %q has no hardware profile", d.ID)
		}
		if _, ok := ProfileByName(d.Profile); !ok {
			return fmt.Errorf("device %q has unknown profile %q", d.ID, d.Profile)
		}
		if !finiteVec(d.Coord) {
			return fmt.Errorf("device %q has non-finite coordinate", d.ID)
		}
	}
	for i, sw := range g.Switches {
		if sw == nil {
			return fmt.Errorf("topology %q switch %d is nil", g.Name, i)
		}
		if strings.TrimSpace(sw.ID) == "" {
			return fmt.Errorf("topology %q switch %d has empty ID", g.Name, i)
		}
		if nodeIDs[sw.ID] {
			return fmt.Errorf("duplicate node ID %q", sw.ID)
		}
		nodeIDs[sw.ID] = true
		if sw.Kind == "" {
			return fmt.Errorf("switch %q has empty kind", sw.ID)
		}
		if sw.BandwidthGBs < 0 || math.IsNaN(sw.BandwidthGBs) || math.IsInf(sw.BandwidthGBs, 0) {
			return fmt.Errorf("switch %q has invalid bandwidth %v", sw.ID, sw.BandwidthGBs)
		}
		if sw.LatencyNs < 0 || math.IsNaN(sw.LatencyNs) || math.IsInf(sw.LatencyNs, 0) {
			return fmt.Errorf("switch %q has invalid latency %v", sw.ID, sw.LatencyNs)
		}
		if !finiteVec(sw.Coord) {
			return fmt.Errorf("switch %q has non-finite coordinate", sw.ID)
		}
	}
	linkIDs := map[string]bool{}
	for i, l := range g.Links {
		if l == nil {
			return fmt.Errorf("topology %q link %d is nil", g.Name, i)
		}
		if strings.TrimSpace(l.ID) == "" {
			return fmt.Errorf("topology %q link %d has empty ID", g.Name, i)
		}
		if linkIDs[l.ID] {
			return fmt.Errorf("duplicate link ID %q", l.ID)
		}
		linkIDs[l.ID] = true
		if l.Src == "" || l.Dst == "" {
			return fmt.Errorf("link %q must name src and dst", l.ID)
		}
		if l.Src == l.Dst {
			return fmt.Errorf("link %q has identical endpoints %q", l.ID, l.Src)
		}
		if !nodeIDs[l.Src] {
			return fmt.Errorf("link %q src %q is not a topology node", l.ID, l.Src)
		}
		if !nodeIDs[l.Dst] {
			return fmt.Errorf("link %q dst %q is not a topology node", l.ID, l.Dst)
		}
		if l.Kind == "" {
			return fmt.Errorf("link %q has empty kind", l.ID)
		}
		if !(l.BandwidthGBs > 0) || math.IsNaN(l.BandwidthGBs) || math.IsInf(l.BandwidthGBs, 0) {
			return fmt.Errorf("link %q has invalid bandwidth %v", l.ID, l.BandwidthGBs)
		}
		if l.LatencyNs < 0 || math.IsNaN(l.LatencyNs) || math.IsInf(l.LatencyNs, 0) {
			return fmt.Errorf("link %q has invalid latency %v", l.ID, l.LatencyNs)
		}
	}
	return nil
}

func finiteVec(v Vec3) bool {
	return !math.IsNaN(v.X) && !math.IsNaN(v.Y) && !math.IsNaN(v.Z) &&
		!math.IsInf(v.X, 0) && !math.IsInf(v.Y, 0) && !math.IsInf(v.Z, 0)
}

// LoadTopologyYAML parses a custom topology YAML document, finalizes defaults,
// and validates the graph.
func LoadTopologyYAML(data []byte) (*TopologyGraph, error) {
	if len(strings.TrimSpace(string(data))) == 0 {
		return nil, fmt.Errorf("empty topology YAML")
	}
	var g TopologyGraph
	if err := yaml.Unmarshal(data, &g); err != nil {
		return nil, fmt.Errorf("parse topology YAML: %w", err)
	}
	if err := FinalizeTopology(&g); err != nil {
		return nil, err
	}
	return &g, nil
}

// LoadTopologyYAMLFile reads and loads a custom topology YAML file.
func LoadTopologyYAMLFile(path string) (*TopologyGraph, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	return LoadTopologyYAML(data)
}

// MarshalTopologyYAML serializes a validated topology to YAML.
func MarshalTopologyYAML(g *TopologyGraph) ([]byte, error) {
	if err := ValidateTopology(g); err != nil {
		return nil, err
	}
	return yaml.Marshal(g)
}

// SaveTopologyYAML writes a topology YAML file.
func SaveTopologyYAML(path string, g *TopologyGraph) error {
	data, err := MarshalTopologyYAML(g)
	if err != nil {
		return err
	}
	return os.WriteFile(path, data, 0o644)
}

// LoadTopologyJSON parses a JSON topology document (for example one exported
// from the studio) and validates it.
func LoadTopologyJSON(data []byte) (*TopologyGraph, error) {
	if len(strings.TrimSpace(string(data))) == 0 {
		return nil, fmt.Errorf("empty topology JSON")
	}
	var g TopologyGraph
	if err := json.Unmarshal(data, &g); err != nil {
		return nil, fmt.Errorf("parse topology JSON: %w", err)
	}
	if err := FinalizeTopology(&g); err != nil {
		return nil, err
	}
	return &g, nil
}

// ExportTopologyJSON serializes a validated topology as deterministic JSON.
func ExportTopologyJSON(g *TopologyGraph, indent bool) ([]byte, error) {
	if err := ValidateTopology(g); err != nil {
		return nil, err
	}
	var (
		data []byte
		err  error
	)
	if indent {
		data, err = json.MarshalIndent(g, "", "  ")
	} else {
		data, err = json.Marshal(g)
	}
	if err != nil {
		return nil, err
	}
	return append(data, '\n'), nil
}

// SceneExport is the payload consumed by the frontend Three.js viewport:
// the physical topology, its generated 3D layout, and computed metrics.
type SceneExport struct {
	Name     string          `json:"name"`
	Kind     string          `json:"kind"`
	Topology *TopologyGraph  `json:"topology"`
	Layout   *TopologyLayout `json:"layout"`
	Metrics  TopologyMetrics `json:"metrics"`
}

// NewSceneExport builds a scene export with layout and metrics for g.
func NewSceneExport(g *TopologyGraph) (*SceneExport, error) {
	if err := ValidateTopology(g); err != nil {
		return nil, err
	}
	layout := LayoutFor(g)
	if err := ValidateLayout(g, layout); err != nil {
		return nil, err
	}
	return &SceneExport{
		Name:     g.Name,
		Kind:     g.Kind,
		Topology: g,
		Layout:   layout,
		Metrics:  AnalyzeTopology(g),
	}, nil
}

// ExportSceneJSON renders the topology, 3D layout, and metrics as JSON for the
// frontend studio. Output is deterministic for a given graph.
func ExportSceneJSON(g *TopologyGraph, indent bool) ([]byte, error) {
	scene, err := NewSceneExport(g)
	if err != nil {
		return nil, err
	}
	var data []byte
	if indent {
		data, err = json.MarshalIndent(scene, "", "  ")
	} else {
		data, err = json.Marshal(scene)
	}
	if err != nil {
		return nil, err
	}
	return append(data, '\n'), nil
}

// WriteSceneJSON writes an indented scene export to path.
func WriteSceneJSON(path string, g *TopologyGraph) error {
	data, err := ExportSceneJSON(g, true)
	if err != nil {
		return err
	}
	return os.WriteFile(path, data, 0o644)
}

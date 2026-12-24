// Package topology models the physical interconnect graphs used by SHARDCRAFT:
// chip hardware profiles, realistic 2026 topologies (NVL72, Ironwood 3D torus,
// 2D torus, Dragonfly, multi-rail Fat-Tree), routing, bisection/metrics,
// mesh-rank placement, fault injection, and deterministic serialization.
package topology

import (
	"fmt"
	"sort"
	"strings"
)

// NodeKind constants identify graph node categories.
const (
	NodeKindDevice = "device"
	NodeKindSwitch = "switch"
)

// LinkKind constants describe physical link technologies.
const (
	LinkKindNVLink        = "nvlink"
	LinkKindICI           = "ici"
	LinkKindInfiniBand    = "infiniband"
	LinkKindEthernet      = "ethernet"
	LinkKindOptical       = "optical"
	LinkKindDragonflyMesh = "dragonfly_local"
)

// Topology kind identifiers used by builders, presets, and layout code.
const (
	TopologyKindNVL72      = "nvl72"
	TopologyKindIronwood3D = "ironwood-3d-torus"
	TopologyKindTorus2D    = "torus-2d"
	TopologyKindDragonfly  = "dragonfly"
	TopologyKindFatTree    = "fat-tree"
	TopologyKindCustom     = "custom"
)

// ChipSpec describes one accelerator SKU: compute, HBM, and fabric endpoint
// characteristics. All bandwidths are aggregate bidirectional capacities unless
// a field name says otherwise.
type ChipSpec struct {
	Name             string   `json:"name" yaml:"name"`
	Vendor           string   `json:"vendor" yaml:"vendor"`
	Architecture     string   `json:"architecture" yaml:"architecture"`
	ReleaseYear      int      `json:"release_year" yaml:"release_year"`
	HBMGB            float64  `json:"hbm_gb" yaml:"hbm_gb"`
	HBMType          string   `json:"hbm_type,omitempty" yaml:"hbm_type,omitempty"`
	HBMBandwidthGBs  float64  `json:"hbm_bandwidth_gbs" yaml:"hbm_bandwidth_gbs"`
	BF16TFLOPS       float64  `json:"bf16_tflops" yaml:"bf16_tflops"`
	FP8TFLOPS        float64  `json:"fp8_tflops" yaml:"fp8_tflops"`
	FP4TFLOPS        float64  `json:"fp4_tflops,omitempty" yaml:"fp4_tflops,omitempty"`
	FP32TFLOPS       float64  `json:"fp32_tflops" yaml:"fp32_tflops"`
	TDPWatts         float64  `json:"tdp_watts" yaml:"tdp_watts"`
	LinkKind         string   `json:"link_kind" yaml:"link_kind"`
	LinkBandwidthGBs float64  `json:"link_bandwidth_gbs" yaml:"link_bandwidth_gbs"`
	LinkLatencyNs    float64  `json:"link_latency_ns" yaml:"link_latency_ns"`
	LinkCount        int      `json:"link_count" yaml:"link_count"`
	DomainSize       int      `json:"domain_size" yaml:"domain_size"`
	Notes            []string `json:"notes,omitempty" yaml:"notes,omitempty"`
}

// Vec3 is a Three.js-friendly 3D coordinate.
type Vec3 struct {
	X float64 `json:"x" yaml:"x"`
	Y float64 `json:"y" yaml:"y"`
	Z float64 `json:"z" yaml:"z"`
}

// ChipNode is a physical accelerator (GPU or TPU) in a topology graph.
type ChipNode struct {
	ID      string            `json:"id" yaml:"id"`
	Name    string            `json:"name,omitempty" yaml:"name,omitempty"`
	Profile string            `json:"profile" yaml:"profile"`
	Spec    ChipSpec          `json:"spec" yaml:"spec"`
	Index   int               `json:"index" yaml:"index"`
	Rack    int               `json:"rack,omitempty" yaml:"rack,omitempty"`
	Tray    int               `json:"tray,omitempty" yaml:"tray,omitempty"`
	Domain  int               `json:"domain,omitempty" yaml:"domain,omitempty"`
	Rail    int               `json:"rail,omitempty" yaml:"rail,omitempty"`
	Grid    [3]int            `json:"grid,omitempty" yaml:"grid,omitempty"`
	Coord   Vec3              `json:"coord" yaml:"coord"`
	Labels  map[string]string `json:"labels,omitempty" yaml:"labels,omitempty"`
}

// SwitchNode is a switch (NVSwitch, ICI/ToR, Dragonfly router, Fat-Tree
// spine/aggregation/ToR) in a topology graph.
type SwitchNode struct {
	ID           string            `json:"id" yaml:"id"`
	Name         string            `json:"name,omitempty" yaml:"name,omitempty"`
	Kind         string            `json:"kind" yaml:"kind"`
	Profile      string            `json:"profile,omitempty" yaml:"profile,omitempty"`
	Rack         int               `json:"rack,omitempty" yaml:"rack,omitempty"`
	Tray         int               `json:"tray,omitempty" yaml:"tray,omitempty"`
	Domain       int               `json:"domain,omitempty" yaml:"domain,omitempty"`
	Rail         int               `json:"rail,omitempty" yaml:"rail,omitempty"`
	Pod          int               `json:"pod,omitempty" yaml:"pod,omitempty"`
	BandwidthGBs float64           `json:"bandwidth_gbs,omitempty" yaml:"bandwidth_gbs,omitempty"`
	LatencyNs    float64           `json:"latency_ns,omitempty" yaml:"latency_ns,omitempty"`
	Ports        int               `json:"ports,omitempty" yaml:"ports,omitempty"`
	Coord        Vec3              `json:"coord" yaml:"coord"`
	Down         bool              `json:"down,omitempty" yaml:"down,omitempty"`
	Labels       map[string]string `json:"labels,omitempty" yaml:"labels,omitempty"`
}

// PhysicalLink is one undirected (default) or directed fabric link. Bandwidth
// is the aggregate bidirectional capacity of the link.
type PhysicalLink struct {
	ID           string            `json:"id" yaml:"id"`
	Src          string            `json:"src" yaml:"src"`
	Dst          string            `json:"dst" yaml:"dst"`
	Kind         string            `json:"kind" yaml:"kind"`
	BandwidthGBs float64           `json:"bandwidth_gbs" yaml:"bandwidth_gbs"`
	LatencyNs    float64           `json:"latency_ns" yaml:"latency_ns"`
	Rail         int               `json:"rail,omitempty" yaml:"rail,omitempty"`
	Directed     bool              `json:"directed,omitempty" yaml:"directed,omitempty"`
	Down         bool              `json:"down,omitempty" yaml:"down,omitempty"`
	Labels       map[string]string `json:"labels,omitempty" yaml:"labels,omitempty"`
}

// TopologyGraph is the complete physical interconnect graph.
type TopologyGraph struct {
	Name     string          `json:"name" yaml:"name"`
	Kind     string          `json:"kind" yaml:"kind"`
	Devices  []*ChipNode     `json:"devices" yaml:"devices"`
	Switches []*SwitchNode   `json:"switches,omitempty" yaml:"switches,omitempty"`
	Links    []*PhysicalLink `json:"links" yaml:"links"`
	Metadata map[string]any  `json:"metadata,omitempty" yaml:"metadata,omitempty"`
}

// Device returns the device with id, or nil.
func (g *TopologyGraph) Device(id string) *ChipNode {
	if g == nil {
		return nil
	}
	for _, d := range g.Devices {
		if d != nil && d.ID == id {
			return d
		}
	}
	return nil
}

// Switch returns the switch with id, or nil.
func (g *TopologyGraph) Switch(id string) *SwitchNode {
	if g == nil {
		return nil
	}
	for _, s := range g.Switches {
		if s != nil && s.ID == id {
			return s
		}
	}
	return nil
}

// DeviceIndex returns the position of a device ID in Devices, or -1.
func (g *TopologyGraph) DeviceIndex(id string) int {
	if g == nil {
		return -1
	}
	for i, d := range g.Devices {
		if d != nil && d.ID == id {
			return i
		}
	}
	return -1
}

// SwitchIndex returns the position of a switch ID in Switches, or -1.
func (g *TopologyGraph) SwitchIndex(id string) int {
	if g == nil {
		return -1
	}
	for i, s := range g.Switches {
		if s != nil && s.ID == id {
			return i
		}
	}
	return -1
}

// Link returns the link with id, or nil.
func (g *TopologyGraph) Link(id string) *PhysicalLink {
	if g == nil {
		return nil
	}
	for _, l := range g.Links {
		if l != nil && l.ID == id {
			return l
		}
	}
	return nil
}

// NodeExists reports whether id names a device or switch.
func (g *TopologyGraph) NodeExists(id string) bool {
	return g.Device(id) != nil || g.Switch(id) != nil
}

// NodeDown reports whether a node is a failed switch or unknown. Devices are
// not directly failed; switch failures render attached devices unreachable.
func (g *TopologyGraph) NodeDown(id string) bool {
	if s := g.Switch(id); s != nil {
		return s.Down
	}
	return false
}

// AllNodeIDs returns every device and switch ID sorted lexicographically.
func (g *TopologyGraph) AllNodeIDs() []string {
	if g == nil {
		return nil
	}
	ids := make([]string, 0, len(g.Devices)+len(g.Switches))
	for _, d := range g.Devices {
		if d != nil {
			ids = append(ids, d.ID)
		}
	}
	for _, s := range g.Switches {
		if s != nil {
			ids = append(ids, s.ID)
		}
	}
	sort.Strings(ids)
	return ids
}

// DeviceIDs returns every device ID in graph order.
func (g *TopologyGraph) DeviceIDs() []string {
	if g == nil {
		return nil
	}
	out := make([]string, 0, len(g.Devices))
	for _, d := range g.Devices {
		if d != nil {
			out = append(out, d.ID)
		}
	}
	return out
}

// SwitchIDs returns every switch ID in graph order.
func (g *TopologyGraph) SwitchIDs() []string {
	if g == nil {
		return nil
	}
	out := make([]string, 0, len(g.Switches))
	for _, s := range g.Switches {
		if s != nil {
			out = append(out, s.ID)
		}
	}
	return out
}

// AddDevice appends a device, rejecting duplicate IDs or nil nodes.
func (g *TopologyGraph) AddDevice(d *ChipNode) error {
	if g == nil {
		return fmt.Errorf("nil topology graph")
	}
	if d == nil || d.ID == "" {
		return fmt.Errorf("device must have a non-empty ID")
	}
	if g.NodeExists(d.ID) {
		return fmt.Errorf("duplicate topology node %q", d.ID)
	}
	g.Devices = append(g.Devices, d)
	return nil
}

// AddSwitch appends a switch, rejecting duplicate IDs or nil nodes.
func (g *TopologyGraph) AddSwitch(s *SwitchNode) error {
	if g == nil {
		return fmt.Errorf("nil topology graph")
	}
	if s == nil || s.ID == "" {
		return fmt.Errorf("switch must have a non-empty ID")
	}
	if g.NodeExists(s.ID) {
		return fmt.Errorf("duplicate topology node %q", s.ID)
	}
	g.Switches = append(g.Switches, s)
	return nil
}

// AddLink appends a link between two existing nodes. When l.ID is empty a
// deterministic ID is assigned. Self-links and duplicate endpoint pairs with
// the same ID are rejected; parallel links are allowed with distinct IDs.
func (g *TopologyGraph) AddLink(l *PhysicalLink) error {
	if g == nil {
		return fmt.Errorf("nil topology graph")
	}
	if l == nil {
		return fmt.Errorf("nil link")
	}
	if l.Src == "" || l.Dst == "" {
		return fmt.Errorf("link must name src and dst")
	}
	if l.Src == l.Dst {
		return fmt.Errorf("link %s has identical endpoints %q", l.ID, l.Src)
	}
	if !g.NodeExists(l.Src) {
		return fmt.Errorf("link %s src %q is not a topology node", l.ID, l.Src)
	}
	if !g.NodeExists(l.Dst) {
		return fmt.Errorf("link %s dst %q is not a topology node", l.ID, l.Dst)
	}
	if l.ID == "" {
		prefix := fmt.Sprintf("%s--%s", l.Src, l.Dst)
		id := fmt.Sprintf("link-%s", prefix)
		for i := 2; g.Link(id) != nil; i++ {
			id = fmt.Sprintf("link-%s-%d", prefix, i)
		}
		l.ID = id
	} else if g.Link(l.ID) != nil {
		return fmt.Errorf("duplicate link ID %q", l.ID)
	}
	g.Links = append(g.Links, l)
	return nil
}

// ActiveLinks returns links whose Down flag is false.
func (g *TopologyGraph) ActiveLinks() []*PhysicalLink {
	if g == nil {
		return nil
	}
	out := make([]*PhysicalLink, 0, len(g.Links))
	for _, l := range g.Links {
		if l != nil && !l.Down {
			out = append(out, l)
		}
	}
	return out
}

// IncidentLinks returns every link attached to nodeID in deterministic graph
// order. If activeOnly is set, Down links are skipped.
func (g *TopologyGraph) IncidentLinks(nodeID string, activeOnly bool) []*PhysicalLink {
	if g == nil {
		return nil
	}
	var out []*PhysicalLink
	for _, l := range g.Links {
		if l == nil || (activeOnly && l.Down) {
			continue
		}
		if l.Src == nodeID || l.Dst == nodeID {
			out = append(out, l)
		}
	}
	return out
}

// Degree returns the number of active incident links for a node.
func (g *TopologyGraph) Degree(nodeID string) int {
	return len(g.IncidentLinks(nodeID, true))
}

// OtherEndpoint returns the peer across link l when traversing from nodeID.
func (l *PhysicalLink) OtherEndpoint(nodeID string) (string, bool) {
	if l == nil {
		return "", false
	}
	if l.Src == nodeID && l.Dst != nodeID {
		return l.Dst, true
	}
	if !l.Directed && l.Dst == nodeID && l.Src != nodeID {
		return l.Src, true
	}
	return "", false
}

// Clone deep-copies the topology graph, including nodes, links, labels, and
// metadata (shallow map copy).
func (g *TopologyGraph) Clone() *TopologyGraph {
	if g == nil {
		return nil
	}
	out := &TopologyGraph{Name: g.Name, Kind: g.Kind}
	out.Devices = make([]*ChipNode, 0, len(g.Devices))
	for _, d := range g.Devices {
		if d == nil {
			continue
		}
		cp := *d
		cp.Spec.Notes = append([]string(nil), d.Spec.Notes...)
		cp.Labels = cloneStringMap(d.Labels)
		out.Devices = append(out.Devices, &cp)
	}
	out.Switches = make([]*SwitchNode, 0, len(g.Switches))
	for _, s := range g.Switches {
		if s == nil {
			continue
		}
		cp := *s
		cp.Labels = cloneStringMap(s.Labels)
		out.Switches = append(out.Switches, &cp)
	}
	out.Links = make([]*PhysicalLink, 0, len(g.Links))
	for _, l := range g.Links {
		if l == nil {
			continue
		}
		cp := *l
		cp.Labels = cloneStringMap(l.Labels)
		out.Links = append(out.Links, &cp)
	}
	if g.Metadata != nil {
		out.Metadata = make(map[string]any, len(g.Metadata))
		for k, v := range g.Metadata {
			out.Metadata[k] = v
		}
	}
	return out
}

func cloneStringMap(in map[string]string) map[string]string {
	if in == nil {
		return nil
	}
	out := make(map[string]string, len(in))
	for k, v := range in {
		out[k] = v
	}
	return out
}

// Summary renders a compact deterministic description of the topology.
func (g *TopologyGraph) Summary() string {
	if g == nil {
		return "nil topology"
	}
	active := 0
	var totalBW float64
	for _, l := range g.Links {
		if l != nil && !l.Down {
			active++
			totalBW += l.BandwidthGBs
		}
	}
	return fmt.Sprintf("%s (%s): %d devices, %d switches, %d/%d active links, %.1f GB/s aggregate",
		g.Name, g.Kind, len(g.Devices), len(g.Switches), active, len(g.Links), totalBW)
}

// MetadataString reads a string metadata value.
func (g *TopologyGraph) MetadataString(key string) string {
	if g == nil || g.Metadata == nil {
		return ""
	}
	if s, ok := g.Metadata[key].(string); ok {
		return s
	}
	return ""
}

// MetadataInt reads an int metadata value (accepting int/int64/float64).
func (g *TopologyGraph) MetadataInt(key string) int {
	if g == nil || g.Metadata == nil {
		return 0
	}
	switch v := g.Metadata[key].(type) {
	case int:
		return v
	case int64:
		return int(v)
	case float64:
		return int(v)
	default:
		return 0
	}
}

// MetadataFloat reads a float64 metadata value (accepting int/json.Number).
func (g *TopologyGraph) MetadataFloat(key string) float64 {
	if g == nil || g.Metadata == nil {
		return 0
	}
	switch v := g.Metadata[key].(type) {
	case float64:
		return v
	case float32:
		return float64(v)
	case int:
		return float64(v)
	case int64:
		return float64(v)
	default:
		return 0
	}
}

// MetadataInts reads an integer slice metadata value.
func (g *TopologyGraph) MetadataInts(key string) []int {
	if g == nil || g.Metadata == nil {
		return nil
	}
	switch v := g.Metadata[key].(type) {
	case []int:
		return append([]int(nil), v...)
	case [3]int:
		return []int{v[0], v[1], v[2]}
	case []any:
		out := make([]int, 0, len(v))
		for _, x := range v {
			switch n := x.(type) {
			case int:
				out = append(out, n)
			case int64:
				out = append(out, int(n))
			case float64:
				out = append(out, int(n))
			}
		}
		return out
	default:
		return nil
	}
}

// MetadataStrings reads a string slice metadata value.
func (g *TopologyGraph) MetadataStrings(key string) []string {
	if g == nil || g.Metadata == nil {
		return nil
	}
	switch v := g.Metadata[key].(type) {
	case []string:
		return append([]string(nil), v...)
	case []any:
		out := make([]string, 0, len(v))
		for _, x := range v {
			if s, ok := x.(string); ok {
				out = append(out, s)
			}
		}
		return out
	default:
		return nil
	}
}

// NormalizeKind canonicalizes a topology name for lookups.
func NormalizeKind(kind string) string {
	s := strings.ToLower(strings.TrimSpace(kind))
	s = strings.ReplaceAll(s, "_", "-")
	s = strings.ReplaceAll(s, " ", "-")
	return s
}

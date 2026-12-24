package topology

import (
	"fmt"
	"math"
	"sort"
)

// Dragonfly topology defaults and constants.
const (
	DragonflyRouterKind = "dragonfly-router"

	DragonflyDefaultGroups          = 4
	DragonflyDefaultRoutersPerGroup = 4
	DragonflyDefaultHostsPerRouter  = 4
	DragonflyLocalBandwidthGBs      = 400.0
	DragonflyGlobalBandwidthGBs     = 400.0
	DragonflyHostBandwidthGBs       = 200.0
	DragonflyLocalLatencyNs         = 500.0
	DragonflyGlobalLatencyNs        = 1800.0
	DragonflyHostLatencyNs          = 400.0
)

// DragonflyConfig describes a Dragonfly topology: groups of all-to-all
// connected local routers, each router attaching a set of hosts, and optical
// global links connecting every pair of groups router-for-router.
type DragonflyConfig struct {
	Name               string  `json:"name" yaml:"name"`
	Groups             int     `json:"groups" yaml:"groups"`
	RoutersPerGroup    int     `json:"routers_per_group" yaml:"routers_per_group"`
	HostsPerRouter     int     `json:"hosts_per_router" yaml:"hosts_per_router"`
	Profile            string  `json:"profile" yaml:"profile"`
	LocalBandwidthGBs  float64 `json:"local_bandwidth_gbs" yaml:"local_bandwidth_gbs"`
	GlobalBandwidthGBs float64 `json:"global_bandwidth_gbs" yaml:"global_bandwidth_gbs"`
	HostBandwidthGBs   float64 `json:"host_bandwidth_gbs" yaml:"host_bandwidth_gbs"`
	LocalLatencyNs     float64 `json:"local_latency_ns" yaml:"local_latency_ns"`
	GlobalLatencyNs    float64 `json:"global_latency_ns" yaml:"global_latency_ns"`
	HostLatencyNs      float64 `json:"host_latency_ns" yaml:"host_latency_ns"`
}

// DefaultDragonflyConfig returns the canonical 64-host Dragonfly configuration
// (4 groups x 4 routers x 4 hosts).
func DefaultDragonflyConfig() DragonflyConfig {
	return DragonflyConfig{
		Groups:             DragonflyDefaultGroups,
		RoutersPerGroup:    DragonflyDefaultRoutersPerGroup,
		HostsPerRouter:     DragonflyDefaultHostsPerRouter,
		Profile:            ProfileB200,
		LocalBandwidthGBs:  DragonflyLocalBandwidthGBs,
		GlobalBandwidthGBs: DragonflyGlobalBandwidthGBs,
		HostBandwidthGBs:   DragonflyHostBandwidthGBs,
		LocalLatencyNs:     DragonflyLocalLatencyNs,
		GlobalLatencyNs:    DragonflyGlobalLatencyNs,
		HostLatencyNs:      DragonflyHostLatencyNs,
	}
}

// NormalizeDragonflyConfig fills zero-valued fields with defaults.
func NormalizeDragonflyConfig(cfg DragonflyConfig) DragonflyConfig {
	def := DefaultDragonflyConfig()
	if cfg.Groups <= 0 {
		cfg.Groups = def.Groups
	}
	if cfg.RoutersPerGroup <= 0 {
		cfg.RoutersPerGroup = def.RoutersPerGroup
	}
	if cfg.HostsPerRouter <= 0 {
		cfg.HostsPerRouter = def.HostsPerRouter
	}
	if cfg.Profile == "" {
		cfg.Profile = def.Profile
	}
	if cfg.LocalBandwidthGBs <= 0 {
		cfg.LocalBandwidthGBs = def.LocalBandwidthGBs
	}
	if cfg.GlobalBandwidthGBs <= 0 {
		cfg.GlobalBandwidthGBs = def.GlobalBandwidthGBs
	}
	if cfg.HostBandwidthGBs <= 0 {
		cfg.HostBandwidthGBs = def.HostBandwidthGBs
	}
	if cfg.LocalLatencyNs <= 0 {
		cfg.LocalLatencyNs = def.LocalLatencyNs
	}
	if cfg.GlobalLatencyNs <= 0 {
		cfg.GlobalLatencyNs = def.GlobalLatencyNs
	}
	if cfg.HostLatencyNs <= 0 {
		cfg.HostLatencyNs = def.HostLatencyNs
	}
	return cfg
}

// DragonflyRouterID returns the canonical router switch ID.
func DragonflyRouterID(group, router int) string {
	return fmt.Sprintf("df-rtr-%d-%d", group, router)
}

// DragonflyDeviceID returns the canonical host device ID.
func DragonflyDeviceID(group, router, host int) string {
	return fmt.Sprintf("df-dev-%d-%d-%d", group, router, host)
}

// BuildDragonfly constructs a Dragonfly topology from cfg (zero fields filled
// with DefaultDragonflyConfig values). Negative counts or an unknown profile
// panic.
func BuildDragonfly(cfg DragonflyConfig) *TopologyGraph {
	if cfg.Groups < 0 || cfg.RoutersPerGroup < 0 || cfg.HostsPerRouter < 0 {
		panic("dragonfly config counts must be non-negative")
	}
	cfg = NormalizeDragonflyConfig(cfg)
	spec, ok := ProfileByName(cfg.Profile)
	if !ok {
		panic("unknown dragonfly profile: " + cfg.Profile)
	}
	G, R, H := cfg.Groups, cfg.RoutersPerGroup, cfg.HostsPerRouter
	nDevices := G * R * H
	nRouters := G * R
	if cfg.Name == "" {
		cfg.Name = fmt.Sprintf("Dragonfly-%d", nDevices)
	}
	localLinks := G * R * (R - 1) / 2
	globalLinks := (G * (G - 1) / 2) * R
	g := &TopologyGraph{
		Name: cfg.Name,
		Kind: TopologyKindDragonfly,
		Metadata: map[string]any{
			"groups":               G,
			"routers_per_group":    R,
			"hosts_per_router":     H,
			"hosts":                nDevices,
			"routers":              nRouters,
			"local_links":          localLinks,
			"global_links":         globalLinks,
			"local_bandwidth_gbs":  cfg.LocalBandwidthGBs,
			"global_bandwidth_gbs": cfg.GlobalBandwidthGBs,
			"host_bandwidth_gbs":   cfg.HostBandwidthGBs,
			"local_latency_ns":     cfg.LocalLatencyNs,
			"global_latency_ns":    cfg.GlobalLatencyNs,
			"profile":              spec.Name,
			"topology":             "dragonfly",
		},
	}
	routerCoords := make(map[string]Vec3, nRouters)
	routerPos := func(group, router int) Vec3 {
		groupAngle := 2 * math.Pi * float64(group) / float64(G)
		routerAngle := 2*math.Pi*float64(group)/float64(G) + 2*math.Pi*float64(router)/float64(R)
		return Vec3{
			X: math.Cos(groupAngle)*12.0 + math.Cos(routerAngle)*2.6,
			Y: float64(router) * 1.6,
			Z: math.Sin(groupAngle)*12.0 + math.Sin(routerAngle)*2.6,
		}
	}
	for grp := 0; grp < G; grp++ {
		for r := 0; r < R; r++ {
			id := DragonflyRouterID(grp, r)
			pos := routerPos(grp, r)
			routerCoords[id] = pos
			sw := &SwitchNode{
				ID:           id,
				Name:         id,
				Kind:         DragonflyRouterKind,
				Profile:      spec.Name,
				Rack:         r,
				Domain:       grp,
				BandwidthGBs: cfg.LocalBandwidthGBs,
				LatencyNs:    cfg.LocalLatencyNs,
				Ports:        R - 1 + G - 1 + H,
				Coord:        pos,
				Labels: map[string]string{
					"group":  fmt.Sprintf("%d", grp),
					"router": fmt.Sprintf("%d", r),
					"tier":   "router",
				},
			}
			if err := g.AddSwitch(sw); err != nil {
				panic("dragonfly construction failed: " + err.Error())
			}
		}
	}
	for grp := 0; grp < G; grp++ {
		for r := 0; r < R; r++ {
			rPos := routerCoords[DragonflyRouterID(grp, r)]
			for h := 0; h < H; h++ {
				idx := (grp*R+r)*H + h
				id := DragonflyDeviceID(grp, r, h)
				cp := spec
				cp.Notes = append([]string(nil), spec.Notes...)
				offset := (float64(h) - float64(H-1)/2.0) * 0.45
				d := &ChipNode{
					ID:      id,
					Name:    id,
					Profile: spec.Name,
					Spec:    cp,
					Index:   idx,
					Rack:    r,
					Tray:    h,
					Domain:  grp,
					Rail:    grp,
					Coord: Vec3{
						X: rPos.X + offset,
						Y: rPos.Y + 1.2,
						Z: rPos.Z + float64(h%2)*0.5,
					},
					Labels: map[string]string{
						"profile": spec.Name,
						"group":   fmt.Sprintf("%d", grp),
						"router":  fmt.Sprintf("%d", r),
						"host":    fmt.Sprintf("%d", h),
					},
				}
				if err := g.AddDevice(d); err != nil {
					panic("dragonfly construction failed: " + err.Error())
				}
			}
		}
	}
	// Host-to-router attachments.
	for grp := 0; grp < G; grp++ {
		for r := 0; r < R; r++ {
			for h := 0; h < H; h++ {
				link := &PhysicalLink{
					ID:           fmt.Sprintf("df-host-g%d-r%d-h%d", grp, r, h),
					Src:          DragonflyDeviceID(grp, r, h),
					Dst:          DragonflyRouterID(grp, r),
					Kind:         LinkKindDragonflyMesh,
					BandwidthGBs: cfg.HostBandwidthGBs,
					LatencyNs:    cfg.HostLatencyNs,
					Labels: map[string]string{
						"role":   "host",
						"group":  fmt.Sprintf("%d", grp),
						"router": fmt.Sprintf("%d", r),
					},
				}
				if err := g.AddLink(link); err != nil {
					panic("dragonfly construction failed: " + err.Error())
				}
			}
		}
	}
	// Intra-group all-to-all local router mesh.
	for grp := 0; grp < G; grp++ {
		for i := 0; i < R; i++ {
			for j := i + 1; j < R; j++ {
				link := &PhysicalLink{
					ID:           fmt.Sprintf("df-local-g%d-r%d-r%d", grp, i, j),
					Src:          DragonflyRouterID(grp, i),
					Dst:          DragonflyRouterID(grp, j),
					Kind:         LinkKindDragonflyMesh,
					BandwidthGBs: cfg.LocalBandwidthGBs,
					LatencyNs:    cfg.LocalLatencyNs,
					Labels: map[string]string{
						"role":  "local",
						"group": fmt.Sprintf("%d", grp),
					},
				}
				if err := g.AddLink(link); err != nil {
					panic("dragonfly construction failed: " + err.Error())
				}
			}
		}
	}
	// Optical global links: every pair of groups connects router r to router r.
	for g1 := 0; g1 < G; g1++ {
		for g2 := g1 + 1; g2 < G; g2++ {
			for r := 0; r < R; r++ {
				link := &PhysicalLink{
					ID:           fmt.Sprintf("df-global-g%d-g%d-r%d", g1, g2, r),
					Src:          DragonflyRouterID(g1, r),
					Dst:          DragonflyRouterID(g2, r),
					Kind:         LinkKindOptical,
					BandwidthGBs: cfg.GlobalBandwidthGBs,
					LatencyNs:    cfg.GlobalLatencyNs,
					Labels: map[string]string{
						"role":    "global",
						"group_a": fmt.Sprintf("%d", g1),
						"group_b": fmt.Sprintf("%d", g2),
						"router":  fmt.Sprintf("%d", r),
					},
				}
				if err := g.AddLink(link); err != nil {
					panic("dragonfly construction failed: " + err.Error())
				}
			}
		}
	}
	return g
}

// BuildDragonfly64 returns the canonical 64-host Dragonfly preset.
func BuildDragonfly64() *TopologyGraph {
	return BuildDragonfly(DefaultDragonflyConfig())
}

// DragonflyGroupOf returns the Dragonfly group index for a device or router ID,
// or -1 when unknown.
func DragonflyGroupOf(g *TopologyGraph, nodeID string) int {
	if g == nil {
		return -1
	}
	if d := g.Device(nodeID); d != nil {
		return d.Domain
	}
	if s := g.Switch(nodeID); s != nil {
		return s.Domain
	}
	return -1
}

// DragonflyGroupHosts lists host device IDs belonging to a group in sorted
// order.
func DragonflyGroupHosts(g *TopologyGraph, group int) []string {
	if g == nil {
		return nil
	}
	var out []string
	for _, d := range g.Devices {
		if d != nil && d.Domain == group {
			out = append(out, d.ID)
		}
	}
	sort.Strings(out)
	return out
}

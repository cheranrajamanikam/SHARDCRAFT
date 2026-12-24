package topology

import "fmt"

// Multi-rail Fat-Tree constants.
const (
	FatTreeSpineKind = "spine"
	FatTreeAggKind   = "aggregation"
	FatTreeToRKind   = "tor"

	FatTreeLinkBandwidthGBs = 100.0
	FatTreeLinkLatencyNs    = 1000.0
	FatTreeDefaultPorts     = 4
	FatTreeDefaultRails     = 1
)

// FatTreeConfig configures a rail-optimized 3-tier Fat-Tree (Spine /
// Aggregation / ToR-Leaf). Each rail is an independent 3-tier plane with
// Spines, Pods*(AggsPerPod) aggregation switches and Pods*(ToRsPerPod) ToR
// leaves; every host attaches to one ToR in every rail plane.
type FatTreeConfig struct {
	Name             string  `json:"name" yaml:"name"`
	Ports            int     `json:"ports" yaml:"ports"`
	Rails            int     `json:"rails" yaml:"rails"`
	Pods             int     `json:"pods" yaml:"pods"`
	ToRsPerPod       int     `json:"tors_per_pod" yaml:"tors_per_pod"`
	AggsPerPod       int     `json:"aggs_per_pod" yaml:"aggs_per_pod"`
	Spines           int     `json:"spines" yaml:"spines"`
	HostsPerToR      int     `json:"hosts_per_tor" yaml:"hosts_per_tor"`
	LinkBandwidthGBs float64 `json:"link_bandwidth_gbs" yaml:"link_bandwidth_gbs"`
	LatencyNs        float64 `json:"latency_ns" yaml:"latency_ns"`
}

// DefaultFatTreeConfig returns the classic 4-ary single-rail fat-tree
// (k=4: 4 pods, 2 ToRs and 2 aggregation switches per pod, 2 spines, 2 hosts
// per ToR = 16 hosts, 1:1 oversubscription).
func DefaultFatTreeConfig() FatTreeConfig {
	return FatTreeConfig{
		Name:             "",
		Ports:            FatTreeDefaultPorts,
		Rails:            FatTreeDefaultRails,
		Pods:             FatTreeDefaultPorts,
		ToRsPerPod:       FatTreeDefaultPorts / 2,
		AggsPerPod:       FatTreeDefaultPorts / 2,
		Spines:           FatTreeDefaultPorts / 2,
		HostsPerToR:      FatTreeDefaultPorts / 2,
		LinkBandwidthGBs: FatTreeLinkBandwidthGBs,
		LatencyNs:        FatTreeLinkLatencyNs,
	}
}

// NormalizeFatTreeConfig fills zero/negative fields from Ports (classic k-ary
// defaults) and defaults Ports=4, Rails=1, bandwidth/latency constants.
func NormalizeFatTreeConfig(cfg FatTreeConfig) FatTreeConfig {
	if cfg.Ports <= 0 {
		cfg.Ports = FatTreeDefaultPorts
	}
	if cfg.Rails <= 0 {
		cfg.Rails = FatTreeDefaultRails
	}
	if cfg.Pods <= 0 {
		cfg.Pods = cfg.Ports
	}
	if cfg.ToRsPerPod <= 0 {
		cfg.ToRsPerPod = cfg.Ports / 2
	}
	if cfg.AggsPerPod <= 0 {
		cfg.AggsPerPod = cfg.Ports / 2
	}
	if cfg.Spines <= 0 {
		cfg.Spines = cfg.Ports / 2
	}
	if cfg.HostsPerToR <= 0 {
		cfg.HostsPerToR = cfg.Ports / 2
	}
	if cfg.LinkBandwidthGBs <= 0 {
		cfg.LinkBandwidthGBs = FatTreeLinkBandwidthGBs
	}
	if cfg.LatencyNs <= 0 {
		cfg.LatencyNs = FatTreeLinkLatencyNs
	}
	return cfg
}

// ValidateFatTreeConfig checks a normalized configuration.
func ValidateFatTreeConfig(cfg FatTreeConfig) error {
	if cfg.Pods < 1 || cfg.ToRsPerPod < 1 || cfg.AggsPerPod < 1 || cfg.Spines < 1 || cfg.HostsPerToR < 1 || cfg.Rails < 1 {
		return fmt.Errorf("fat-tree counts must be positive (pods=%d tors=%d aggs=%d spines=%d hosts=%d rails=%d)",
			cfg.Pods, cfg.ToRsPerPod, cfg.AggsPerPod, cfg.Spines, cfg.HostsPerToR, cfg.Rails)
	}
	if cfg.LinkBandwidthGBs <= 0 || cfg.LatencyNs <= 0 {
		return fmt.Errorf("fat-tree link bandwidth and latency must be positive")
	}
	return nil
}

// HostCount returns the number of hosts (shared across all rail planes).
func (c FatTreeConfig) HostCount() int { return c.Pods * c.ToRsPerPod * c.HostsPerToR }

// LeavesPerRail returns the number of ToR switches in one rail plane.
func (c FatTreeConfig) LeavesPerRail() int { return c.Pods * c.ToRsPerPod }

// TheoryOversubscription returns the per-ToR downlink/uplink bandwidth ratio
// assuming equal link capacities: HostsPerToR / AggsPerPod.
func (c FatTreeConfig) TheoryOversubscription() float64 {
	if c.AggsPerPod <= 0 {
		return 0
	}
	return float64(c.HostsPerToR) / float64(c.AggsPerPod)
}

// FatTreeSpineID returns the spine switch ID within a rail plane.
func FatTreeSpineID(rail, spine int) string {
	return fmt.Sprintf("spine-r%d-%d", rail, spine)
}

// FatTreeAggID returns the aggregation switch ID in a pod and rail plane.
func FatTreeAggID(rail, pod, agg int) string {
	return fmt.Sprintf("agg-r%d-p%d-%d", rail, pod, agg)
}

// FatTreeToRID returns the ToR leaf switch ID in a pod, rail plane, and pod.
func FatTreeToRID(rail, pod, tor int) string {
	return fmt.Sprintf("tor-r%d-p%d-%d", rail, pod, tor)
}

// FatTreeHostID returns the host device ID for a host index.
func FatTreeHostID(index int) string {
	return fmt.Sprintf("host-%02d", index)
}

// BuildFatTreeWithConfig builds a multi-rail Fat-Tree topology.
func BuildFatTreeWithConfig(cfg FatTreeConfig) (*TopologyGraph, error) {
	cfg = NormalizeFatTreeConfig(cfg)
	if err := ValidateFatTreeConfig(cfg); err != nil {
		return nil, err
	}
	hosts := cfg.HostCount()
	leavesPerRail := cfg.LeavesPerRail()
	if cfg.Name == "" {
		cfg.Name = fmt.Sprintf("FatTree-%d", hosts)
	}
	profile := ProfileB200Spec()
	nSwitches := cfg.Rails * (cfg.Spines + cfg.Pods*cfg.AggsPerPod + leavesPerRail)
	hostLinks := hosts * cfg.Rails
	torAggLinks := cfg.Rails * leavesPerRail * cfg.AggsPerPod
	aggSpineLinks := cfg.Rails * cfg.Pods * cfg.AggsPerPod * cfg.Spines
	g := &TopologyGraph{
		Name: cfg.Name,
		Kind: TopologyKindFatTree,
		Metadata: map[string]any{
			"ports":              cfg.Ports,
			"rails":              cfg.Rails,
			"pods":               cfg.Pods,
			"tors_per_pod":       cfg.ToRsPerPod,
			"aggs_per_pod":       cfg.AggsPerPod,
			"spines":             cfg.Spines,
			"hosts_per_tor":      cfg.HostsPerToR,
			"hosts":              hosts,
			"switches":           nSwitches,
			"links":              hostLinks + torAggLinks + aggSpineLinks,
			"link_bandwidth_gbs": cfg.LinkBandwidthGBs,
			"latency_ns":         cfg.LatencyNs,
			"oversubscription":   cfg.TheoryOversubscription(),
			"layers":             []string{FatTreeSpineKind, FatTreeAggKind, FatTreeToRKind},
			"profile":            profile.Name,
			"topology":           "fat-tree",
		},
	}
	// Hosts.
	for h := 0; h < hosts; h++ {
		leaf := h / cfg.HostsPerToR
		pod := leaf / cfg.ToRsPerPod
		torInPod := leaf % cfg.ToRsPerPod
		cp := profile
		cp.Notes = append([]string(nil), profile.Notes...)
		col := h % 8
		row := h / 8
		d := &ChipNode{
			ID:      FatTreeHostID(h),
			Name:    FatTreeHostID(h),
			Profile: profile.Name,
			Spec:    cp,
			Index:   h,
			Rack:    pod,
			Tray:    torInPod,
			Domain:  pod,
			Rail:    h % cfg.Rails,
			Grid:    [3]int{col, row, 0},
			Coord: Vec3{
				X: float64(col)*1.6 - 6.0,
				Y: 0,
				Z: float64(row)*2.0 + float64(pod)*1.2,
			},
			Labels: map[string]string{
				"profile": profile.Name,
				"host":    fmt.Sprintf("%d", h),
				"pod":     fmt.Sprintf("%d", pod),
				"tor":     fmt.Sprintf("%d", torInPod),
			},
		}
		if err := g.AddDevice(d); err != nil {
			return nil, err
		}
	}
	// Fabric switches per rail plane.
	for rail := 0; rail < cfg.Rails; rail++ {
		for s := 0; s < cfg.Spines; s++ {
			id := FatTreeSpineID(rail, s)
			sw := &SwitchNode{
				ID:           id,
				Name:         id,
				Kind:         FatTreeSpineKind,
				Profile:      profile.Name,
				Domain:       rail,
				Rail:         rail,
				BandwidthGBs: cfg.LinkBandwidthGBs,
				LatencyNs:    cfg.LatencyNs,
				Ports:        cfg.Pods * cfg.AggsPerPod,
				Coord: Vec3{
					X: (float64(s) - float64(cfg.Spines-1)/2.0) * 3.0,
					Y: 8.0,
					Z: (float64(rail) - float64(cfg.Rails-1)/2.0) * 4.0,
				},
				Labels: map[string]string{
					"tier":    FatTreeSpineKind,
					"rail":    fmt.Sprintf("%d", rail),
					"layer":   "2-spine",
					"profile": profile.Name,
				},
			}
			if err := g.AddSwitch(sw); err != nil {
				return nil, err
			}
		}
		for pod := 0; pod < cfg.Pods; pod++ {
			for a := 0; a < cfg.AggsPerPod; a++ {
				id := FatTreeAggID(rail, pod, a)
				sw := &SwitchNode{
					ID:           id,
					Name:         id,
					Kind:         FatTreeAggKind,
					Profile:      profile.Name,
					Domain:       rail,
					Rack:         pod,
					Rail:         rail,
					BandwidthGBs: cfg.LinkBandwidthGBs,
					LatencyNs:    cfg.LatencyNs,
					Ports:        cfg.Spines + cfg.ToRsPerPod,
					Coord: Vec3{
						X: (float64(pod) - float64(cfg.Pods-1)/2.0) * 5.0,
						Y: 5.0,
						Z: (float64(a)-float64(cfg.AggsPerPod-1)/2.0)*2.0 + (float64(rail)-float64(cfg.Rails-1)/2.0)*4.0,
					},
					Labels: map[string]string{
						"tier":    FatTreeAggKind,
						"rail":    fmt.Sprintf("%d", rail),
						"pod":     fmt.Sprintf("%d", pod),
						"layer":   "1-aggregation",
						"profile": profile.Name,
					},
				}
				if err := g.AddSwitch(sw); err != nil {
					return nil, err
				}
			}
			for t := 0; t < cfg.ToRsPerPod; t++ {
				id := FatTreeToRID(rail, pod, t)
				sw := &SwitchNode{
					ID:           id,
					Name:         id,
					Kind:         FatTreeToRKind,
					Profile:      profile.Name,
					Domain:       rail,
					Rack:         pod,
					Rail:         rail,
					BandwidthGBs: cfg.LinkBandwidthGBs,
					LatencyNs:    cfg.LatencyNs,
					Ports:        cfg.HostsPerToR + cfg.AggsPerPod,
					Coord: Vec3{
						X: (float64(pod) - float64(cfg.Pods-1)/2.0) * 5.0,
						Y: 2.0,
						Z: (float64(t)-float64(cfg.ToRsPerPod-1)/2.0)*3.0 + (float64(rail)-float64(cfg.Rails-1)/2.0)*4.0,
					},
					Labels: map[string]string{
						"tier":    FatTreeToRKind,
						"rail":    fmt.Sprintf("%d", rail),
						"pod":     fmt.Sprintf("%d", pod),
						"tor":     fmt.Sprintf("%d", t),
						"layer":   "0-tor-leaf",
						"profile": profile.Name,
					},
				}
				if err := g.AddSwitch(sw); err != nil {
					return nil, err
				}
			}
		}
	}
	// Host-to-ToR links (one per rail).
	for h := 0; h < hosts; h++ {
		leaf := h / cfg.HostsPerToR
		pod := leaf / cfg.ToRsPerPod
		torInPod := leaf % cfg.ToRsPerPod
		for rail := 0; rail < cfg.Rails; rail++ {
			link := &PhysicalLink{
				ID:           fmt.Sprintf("%s-r%d-%s", FatTreeHostID(h), rail, FatTreeToRID(rail, pod, torInPod)),
				Src:          FatTreeHostID(h),
				Dst:          FatTreeToRID(rail, pod, torInPod),
				Kind:         LinkKindEthernet,
				BandwidthGBs: cfg.LinkBandwidthGBs,
				LatencyNs:    cfg.LatencyNs,
				Rail:         rail,
				Labels: map[string]string{
					"tier": "host",
					"rail": fmt.Sprintf("%d", rail),
					"pod":  fmt.Sprintf("%d", pod),
				},
			}
			if err := g.AddLink(link); err != nil {
				return nil, err
			}
		}
	}
	// ToR-to-Aggregation links within each pod and rail.
	for rail := 0; rail < cfg.Rails; rail++ {
		for pod := 0; pod < cfg.Pods; pod++ {
			for t := 0; t < cfg.ToRsPerPod; t++ {
				for a := 0; a < cfg.AggsPerPod; a++ {
					link := &PhysicalLink{
						ID:           fmt.Sprintf("%s-%s", FatTreeToRID(rail, pod, t), FatTreeAggID(rail, pod, a)),
						Src:          FatTreeToRID(rail, pod, t),
						Dst:          FatTreeAggID(rail, pod, a),
						Kind:         LinkKindEthernet,
						BandwidthGBs: cfg.LinkBandwidthGBs,
						LatencyNs:    cfg.LatencyNs,
						Rail:         rail,
						Labels: map[string]string{
							"tier": "tor-agg",
							"rail": fmt.Sprintf("%d", rail),
							"pod":  fmt.Sprintf("%d", pod),
						},
					}
					if err := g.AddLink(link); err != nil {
						return nil, err
					}
				}
			}
		}
	}
	// Aggregation-to-Spine links.
	for rail := 0; rail < cfg.Rails; rail++ {
		for pod := 0; pod < cfg.Pods; pod++ {
			for a := 0; a < cfg.AggsPerPod; a++ {
				for s := 0; s < cfg.Spines; s++ {
					link := &PhysicalLink{
						ID:           fmt.Sprintf("%s-%s", FatTreeAggID(rail, pod, a), FatTreeSpineID(rail, s)),
						Src:          FatTreeAggID(rail, pod, a),
						Dst:          FatTreeSpineID(rail, s),
						Kind:         LinkKindEthernet,
						BandwidthGBs: cfg.LinkBandwidthGBs,
						LatencyNs:    cfg.LatencyNs,
						Rail:         rail,
						Labels: map[string]string{
							"tier": "agg-spine",
							"rail": fmt.Sprintf("%d", rail),
							"pod":  fmt.Sprintf("%d", pod),
						},
					}
					if err := g.AddLink(link); err != nil {
						return nil, err
					}
				}
			}
		}
	}
	return g, nil
}

// BuildFatTree builds a Fat-Tree and panics on an invalid configuration.
func BuildFatTree(cfg FatTreeConfig) *TopologyGraph {
	g, err := BuildFatTreeWithConfig(cfg)
	if err != nil {
		panic("fat-tree construction failed: " + err.Error())
	}
	return g
}

// BuildFatTree64 returns the 64-host, 2-rail Fat-Tree preset with 4 pods of
// 2 ToRs and 2 aggregation switches, 2 spines per rail, and 8 hosts per ToR
// (4:1 per-ToR oversubscription).
func BuildFatTree64() *TopologyGraph {
	cfg := FatTreeConfig{
		Name:             "FatTree-64",
		Ports:            8,
		Rails:            2,
		Pods:             4,
		ToRsPerPod:       2,
		AggsPerPod:       2,
		Spines:           2,
		HostsPerToR:      8,
		LinkBandwidthGBs: FatTreeLinkBandwidthGBs,
		LatencyNs:        FatTreeLinkLatencyNs,
	}
	return BuildFatTree(cfg)
}

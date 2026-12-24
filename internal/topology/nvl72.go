package topology

import "fmt"

// NVIDIA GB300 NVL72 rack constants.
const (
	NVL72GPUCount           = 72
	NVL72TrayCount          = 18
	NVL72GPUsPerTray        = 4
	NVL72SwitchCount        = 18
	NVL72SwitchesPerTray    = 2
	NVL72RackCount          = 1
	NVL72AggregateNVLinkGBs = 130000.0
)

// NVL72LinkBandwidthGBs is the aggregate bidirectional bandwidth assigned to
// each of the 72 x 18 GPU-to-NVSwitch links so the rack carries 130 TB/s.
func NVL72LinkBandwidthGBs() float64 {
	return NVLink6AggregateGBs / float64(NVL72GPUCount*NVL72SwitchCount)
}

// appendNVL72Rack adds one complete 72-GPU GB300 NVL72 rack to g with the given
// ID prefix and physical placement. Every GPU connects to every NVSwitch (18)
// over NVLink 6, giving a non-blocking all-to-all switch domain.
func appendNVL72Rack(g *TopologyGraph, prefix string, rack int, indexBase int, offsetX float64) error {
	spec := ProfileGB300Spec()
	perLinkBW := NVL72LinkBandwidthGBs()
	linkLatency := spec.LinkLatencyNs
	gpuIDs := make([]string, NVL72GPUCount)
	switchIDs := make([]string, NVL72SwitchCount)
	for i := 0; i < NVL72GPUCount; i++ {
		tray := i / NVL72GPUsPerTray
		slot := i % NVL72GPUsPerTray
		base := RackTrayPosition(tray, slot, 3, 1.0)
		id := fmt.Sprintf("%sgpu-%02d", prefix, i)
		gpuIDs[i] = id
		cp := spec
		cp.Notes = append([]string(nil), spec.Notes...)
		d := &ChipNode{
			ID:      id,
			Name:    id,
			Profile: ProfileGB300,
			Spec:    cp,
			Index:   indexBase + i,
			Rack:    rack,
			Tray:    tray,
			Domain:  0,
			Rail:    0,
			Grid:    [3]int{tray, slot, 0},
			Coord: Vec3{
				X: base.X + offsetX,
				Y: base.Y,
				Z: base.Z,
			},
			Labels: map[string]string{
				"profile": "gb300",
				"tray":    fmt.Sprintf("%d", tray),
				"slot":    fmt.Sprintf("%d", slot),
				"rack":    fmt.Sprintf("%d", rack),
			},
		}
		if err := g.AddDevice(d); err != nil {
			return err
		}
	}
	for s := 0; s < NVL72SwitchCount; s++ {
		tray := s / NVL72SwitchesPerTray
		slot := s % NVL72SwitchesPerTray
		base := RackTrayPosition(tray, 0, 3, 1.0)
		id := fmt.Sprintf("%snvswitch-%02d", prefix, s)
		switchIDs[s] = id
		sw := &SwitchNode{
			ID:           id,
			Name:         id,
			Kind:         "nvswitch",
			Profile:      ProfileGB300,
			Rack:         rack,
			Tray:         tray,
			Domain:       0,
			BandwidthGBs: perLinkBW,
			LatencyNs:    linkLatency,
			Ports:        NVL72GPUCount,
			Coord: Vec3{
				X: base.X + offsetX,
				Y: base.Y + 5.0,
				Z: float64(slot)*1.2 - 0.6,
			},
			Labels: map[string]string{
				"profile": "gb300",
				"tray":    fmt.Sprintf("%d", tray),
				"slot":    fmt.Sprintf("%d", slot),
				"rack":    fmt.Sprintf("%d", rack),
			},
		}
		if err := g.AddSwitch(sw); err != nil {
			return err
		}
	}
	for gi, gid := range gpuIDs {
		for si, sid := range switchIDs {
			link := &PhysicalLink{
				ID:           fmt.Sprintf("%snvlink-%02d-sw%02d", prefix, gi, si),
				Src:          gid,
				Dst:          sid,
				Kind:         LinkKindNVLink,
				BandwidthGBs: perLinkBW,
				LatencyNs:    linkLatency,
				Labels: map[string]string{
					"generation": "6",
					"gpu":        fmt.Sprintf("%d", gi),
					"switch":     fmt.Sprintf("%d", si),
					"rack":       fmt.Sprintf("%d", rack),
				},
			}
			if err := g.AddLink(link); err != nil {
				return err
			}
		}
	}
	return nil
}

// BuildNVL72 constructs the NVIDIA GB300 NVL72 single-rack topology: 72 GB300
// GPUs in 18 trays of 4, all connected to 18 NVSwitch ASICs (9 switch trays of
// 2) over NVLink 6 with 130 TB/s aggregate bandwidth in one NVLink domain.
func BuildNVL72() *TopologyGraph {
	g := &TopologyGraph{
		Name: "NVL72",
		Kind: TopologyKindNVL72,
		Metadata: map[string]any{
			"aggregate_nvlink_gbs": NVLink6AggregateGBs,
			"nvlink_generation":    6,
			"gpus":                 NVL72GPUCount,
			"trays":                NVL72TrayCount,
			"gpus_per_tray":        NVL72GPUsPerTray,
			"nvswitches":           NVL72SwitchCount,
			"switches_per_tray":    NVL72SwitchesPerTray,
			"domain_size":          NVL72GPUCount,
			"racks":                NVL72RackCount,
			"profile":              ProfileGB300,
		},
	}
	if err := appendNVL72Rack(g, "", 0, 0, 0); err != nil {
		panic("nvl72 topology construction failed: " + err.Error())
	}
	return g
}

// NVL72LinkCount returns the number of GPU-to-NVSwitch NVLink links in one
// NVL72 rack.
func NVL72LinkCount() int { return NVL72GPUCount * NVL72SwitchCount }

// NVL72PerGPU bandwidth is the aggregate NVLink bandwidth available to each GPU
// in an NVL72 domain.
func NVL72PerGPUGBs() float64 { return NVLink6AggregateGBs / float64(NVL72GPUCount) }

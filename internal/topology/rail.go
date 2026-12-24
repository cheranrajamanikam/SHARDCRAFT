package topology

import "fmt"

// NVIDIA NVL72 scale-out constants. Each compute tray exposes InfiniBand XDR
// (800 Gb/s = 100 GB/s) rail ports; the 72 GPUs of a rack are spread evenly
// across 8 rail-aligned leaf switches, and each rail converges on a dedicated
// global spine switch across racks.
const (
	TopologyKindNVL72MultiRack = "nvl72-multi-rack"
	ScaleOutRails              = 8
	InfiniBandXDRBandwidthGBs  = 100.0
	InfiniBandXDRLatencyNs     = 900.0
	ScaleOutSpineBandwidthGBs  = 900.0
	NVL72GPUsPerRail           = NVL72GPUCount / ScaleOutRails
)

// RailForGPU maps a rack-local GPU index to its rail-aligned InfiniBand plane.
func RailForGPU(localGPUIndex int) int {
	r := localGPUIndex % ScaleOutRails
	if r < 0 {
		r = ((r % ScaleOutRails) + ScaleOutRails) % ScaleOutRails
	}
	return r
}

// RailLeafID returns the ID of the InfiniBand rail leaf switch for a rack.
func RailLeafID(rack, rail int) string {
	return fmt.Sprintf("rack%d-ib-leaf-%d", rack, rail)
}

// RailSpineID returns the ID of the global InfiniBand spine for a rail.
func RailSpineID(rail int) string {
	return fmt.Sprintf("ib-spine-%d", rail)
}

// RackDevicePrefix returns the ID prefix used for a rack's GPUs and switches.
func RackDevicePrefix(rack int) string {
	return fmt.Sprintf("rack%d-", rack)
}

// RackGPUDeviceID returns the device ID of a rack-local GPU index.
func RackGPUDeviceID(rack, localGPUIndex int) string {
	return fmt.Sprintf("%sgpu-%02d", RackDevicePrefix(rack), localGPUIndex)
}

// NVL72ScaleOutBridge links a set of NVL72 racks with InfiniBand XDR rails:
// each GPU gets one rail-tagged scale-out link (local index modulo 8) to its
// rack's rail leaf switch, every rail leaf connects to the rail's global spine,
// and all intra-rack GPU traffic stays on the 130 TB/s NVLink domain.
func BuildNVL72MultiRack(racks int) *TopologyGraph {
	if racks < 1 {
		racks = 1
	}
	g := &TopologyGraph{
		Name: fmt.Sprintf("NVL72x%d", racks),
		Kind: TopologyKindNVL72MultiRack,
		Metadata: map[string]any{
			"racks":                   racks,
			"rails":                   ScaleOutRails,
			"gpus_per_rack":           NVL72GPUCount,
			"gpus":                    racks * NVL72GPUCount,
			"scale_out_fabric":        "infiniBand-xdr",
			"scale_out_bandwidth_gbs": InfiniBandXDRBandwidthGBs,
			"per_rack_nvlink_gbs":     NVLink6AggregateGBs,
			"spines":                  ScaleOutRails,
			"domain_size":             NVL72GPUCount,
			"profile":                 ProfileGB300,
		},
	}
	for r := 0; r < racks; r++ {
		offsetX := float64(r) * 10.0
		if err := appendNVL72Rack(g, RackDevicePrefix(r), r, r*NVL72GPUCount, offsetX); err != nil {
			panic("nvl72 multirack construction failed: " + err.Error())
		}
	}
	// Per-rack rail leaf switches.
	for r := 0; r < racks; r++ {
		offsetX := float64(r) * 10.0
		for rail := 0; rail < ScaleOutRails; rail++ {
			sw := &SwitchNode{
				ID:           RailLeafID(r, rail),
				Name:         RailLeafID(r, rail),
				Kind:         "ib-rail-leaf",
				Rack:         r,
				Rail:         rail,
				Domain:       0,
				BandwidthGBs: InfiniBandXDRBandwidthGBs,
				LatencyNs:    InfiniBandXDRLatencyNs,
				Ports:        NVL72GPUsPerRail + 1,
				Coord: Vec3{
					X: offsetX + (float64(rail)-3.5)*0.8,
					Y: -3.2,
					Z: 1.4,
				},
				Labels: map[string]string{
					"rack": fmt.Sprintf("%d", r),
					"rail": fmt.Sprintf("%d", rail),
					"tier": "rail-leaf",
				},
			}
			if err := g.AddSwitch(sw); err != nil {
				panic("nvl72 multirack construction failed: " + err.Error())
			}
		}
	}
	// Global rail spines.
	for rail := 0; rail < ScaleOutRails; rail++ {
		sw := &SwitchNode{
			ID:           RailSpineID(rail),
			Name:         RailSpineID(rail),
			Kind:         "ib-rail-spine",
			Rail:         rail,
			BandwidthGBs: ScaleOutSpineBandwidthGBs,
			LatencyNs:    InfiniBandXDRLatencyNs,
			Ports:        racks,
			Coord: Vec3{
				X: float64(racks-1) * 5.0,
				Y: 9.5,
				Z: (float64(rail) - 3.5) * 1.6,
			},
			Labels: map[string]string{
				"rail": fmt.Sprintf("%d", rail),
				"tier": "global-spine",
			},
		}
		if err := g.AddSwitch(sw); err != nil {
			panic("nvl72 multirack construction failed: " + err.Error())
		}
	}
	// GPU-to-rail-leaf InfiniBand links.
	for r := 0; r < racks; r++ {
		for i := 0; i < NVL72GPUCount; i++ {
			rail := RailForGPU(i)
			gid := RackGPUDeviceID(r, i)
			lid := RailLeafID(r, rail)
			link := &PhysicalLink{
				ID:           fmt.Sprintf("rack%d-ib-gpu%02d-rail%d", r, i, rail),
				Src:          gid,
				Dst:          lid,
				Kind:         LinkKindInfiniBand,
				BandwidthGBs: InfiniBandXDRBandwidthGBs,
				LatencyNs:    InfiniBandXDRLatencyNs,
				Rail:         rail,
				Labels: map[string]string{
					"rack": fmt.Sprintf("%d", r),
					"rail": fmt.Sprintf("%d", rail),
					"tier": "gpu-to-rail",
				},
			}
			if err := g.AddLink(link); err != nil {
				panic("nvl72 multirack construction failed: " + err.Error())
			}
		}
	}
	// Rail leaf-to-spine links.
	for r := 0; r < racks; r++ {
		for rail := 0; rail < ScaleOutRails; rail++ {
			link := &PhysicalLink{
				ID:           fmt.Sprintf("rack%d-ib-leaf%d-spine", r, rail),
				Src:          RailLeafID(r, rail),
				Dst:          RailSpineID(rail),
				Kind:         LinkKindInfiniBand,
				BandwidthGBs: ScaleOutSpineBandwidthGBs,
				LatencyNs:    InfiniBandXDRLatencyNs,
				Rail:         rail,
				Labels: map[string]string{
					"rack": fmt.Sprintf("%d", r),
					"rail": fmt.Sprintf("%d", rail),
					"tier": "rail-to-spine",
				},
			}
			if err := g.AddLink(link); err != nil {
				panic("nvl72 multirack construction failed: " + err.Error())
			}
		}
	}
	return g
}

package topology

import "strings"

// Canonical 2026 accelerator profile names.
const (
	ProfileGB300    = "GB300"
	ProfileB200     = "B200"
	ProfileH100     = "H100"
	ProfileIronwood = "Ironwood"
	ProfileTrillium = "Trillium"
)

// NVLink6AggregateGBs is the 130 TB/s NVL72 fabric aggregate divided over 72
// GB300 GPUs.
const NVLink6AggregateGBs = 130000.0

// ProfileGB300Spec returns the NVIDIA GB300 (Blackwell Ultra) per-GPU spec:
// 288 GB HBM3E, 8 TB/s HBM, NVLink 6 domain of 72 GPUs sharing 130 TB/s.
func ProfileGB300Spec() ChipSpec {
	return ChipSpec{
		Name:             ProfileGB300,
		Vendor:           "NVIDIA",
		Architecture:     "Blackwell Ultra",
		ReleaseYear:      2026,
		HBMGB:            288,
		HBMType:          "HBM3E",
		HBMBandwidthGBs:  8000,
		BF16TFLOPS:       2250,
		FP8TFLOPS:        4500,
		FP4TFLOPS:        9000,
		FP32TFLOPS:       80,
		TDPWatts:         1400,
		LinkKind:         LinkKindNVLink,
		LinkBandwidthGBs: NVLink6AggregateGBs / 72.0,
		LinkLatencyNs:    450,
		LinkCount:        18,
		DomainSize:       72,
		Notes: []string{
			"GB300 NVL72 rack-scale NVLink 6 domain",
			"130 TB/s aggregate NVLink bandwidth per 72-GPU rack",
		},
	}
}

// ProfileB200Spec returns the NVIDIA B200 per-GPU spec (HGX 8-GPU NVLink 5
// domain).
func ProfileB200Spec() ChipSpec {
	return ChipSpec{
		Name:             ProfileB200,
		Vendor:           "NVIDIA",
		Architecture:     "Blackwell",
		ReleaseYear:      2025,
		HBMGB:            192,
		HBMType:          "HBM3E",
		HBMBandwidthGBs:  8000,
		BF16TFLOPS:       2250,
		FP8TFLOPS:        4500,
		FP4TFLOPS:        9000,
		FP32TFLOPS:       75,
		TDPWatts:         1000,
		LinkKind:         LinkKindNVLink,
		LinkBandwidthGBs: 1800,
		LinkLatencyNs:    550,
		LinkCount:        18,
		DomainSize:       8,
		Notes: []string{
			"HGX B200 8-GPU NVLink 5 domain",
			"1.8 TB/s bidirectional NVLink 5 per GPU",
		},
	}
}

// ProfileH100Spec returns the NVIDIA H100 SXM per-GPU spec.
func ProfileH100Spec() ChipSpec {
	return ChipSpec{
		Name:             ProfileH100,
		Vendor:           "NVIDIA",
		Architecture:     "Hopper",
		ReleaseYear:      2022,
		HBMGB:            80,
		HBMType:          "HBM3",
		HBMBandwidthGBs:  3350,
		BF16TFLOPS:       989,
		FP8TFLOPS:        1979,
		FP32TFLOPS:       67,
		TDPWatts:         700,
		LinkKind:         LinkKindNVLink,
		LinkBandwidthGBs: 900,
		LinkLatencyNs:    750,
		LinkCount:        18,
		DomainSize:       8,
		Notes: []string{
			"Reference Hopper GPU used for scale-out rail comparisons",
			"900 GB/s bidirectional NVLink 4 per GPU",
		},
	}
}

// ProfileIronwoodSpec returns the Google TPU v7 Ironwood spec: 192 GB HBM3E
// and 1.2 TB/s bidirectional ICI links forming 3D torus slices.
func ProfileIronwoodSpec() ChipSpec {
	return ChipSpec{
		Name:             ProfileIronwood,
		Vendor:           "Google",
		Architecture:     "Ironwood TPU v7",
		ReleaseYear:      2026,
		HBMGB:            192,
		HBMType:          "HBM3E",
		HBMBandwidthGBs:  7370,
		BF16TFLOPS:       2300,
		FP8TFLOPS:        4600,
		FP4TFLOPS:        9200,
		FP32TFLOPS:       40,
		TDPWatts:         850,
		LinkKind:         LinkKindICI,
		LinkBandwidthGBs: 1200,
		LinkLatencyNs:    1500,
		LinkCount:        6,
		DomainSize:       64,
		Notes: []string{
			"1.2 TB/s bidirectional Inter-Chip Interconnect (ICI)",
			"Native 3D torus topology with X/Y/Z wrap-around links",
		},
	}
}

// ProfileTrilliumSpec returns the Google TPU v6e Trillium spec.
func ProfileTrilliumSpec() ChipSpec {
	return ChipSpec{
		Name:             ProfileTrillium,
		Vendor:           "Google",
		Architecture:     "Trillium TPU v6e",
		ReleaseYear:      2024,
		HBMGB:            32,
		HBMType:          "HBM2E",
		HBMBandwidthGBs:  1600,
		BF16TFLOPS:       918,
		FP8TFLOPS:        1836,
		FP32TFLOPS:       30,
		TDPWatts:         450,
		LinkKind:         LinkKindICI,
		LinkBandwidthGBs: 800,
		LinkLatencyNs:    1800,
		LinkCount:        4,
		DomainSize:       64,
		Notes: []string{
			"2D/3D torus slice TRC topology",
			"800 GB/s bidirectional ICI per chip",
		},
	}
}

func canonicalProfileName(name string) string {
	switch strings.ToLower(strings.TrimSpace(name)) {
	case "gb300", "gb300-nvl72", "blackwell-ultra", "nvidia-gb300":
		return ProfileGB300
	case "b200", "blackwell", "nvidia-b200":
		return ProfileB200
	case "h100", "hopper", "nvidia-h100":
		return ProfileH100
	case "ironwood", "tpu7", "tpu-v7", "ironwood-tpu":
		return ProfileIronwood
	case "trillium", "tpu6e", "tpu-v6e", "trillium-tpu":
		return ProfileTrillium
	default:
		return ""
	}
}

// HardwareProfiles returns all profiles in canonical deterministic order.
func HardwareProfiles() []ChipSpec {
	return []ChipSpec{
		ProfileGB300Spec(),
		ProfileB200Spec(),
		ProfileH100Spec(),
		ProfileIronwoodSpec(),
		ProfileTrilliumSpec(),
	}
}

// ProfileByName resolves an accelerator profile case-insensitively, accepting
// common aliases.
func ProfileByName(name string) (ChipSpec, bool) {
	switch canonicalProfileName(name) {
	case ProfileGB300:
		return ProfileGB300Spec(), true
	case ProfileB200:
		return ProfileB200Spec(), true
	case ProfileH100:
		return ProfileH100Spec(), true
	case ProfileIronwood:
		return ProfileIronwoodSpec(), true
	case ProfileTrillium:
		return ProfileTrilliumSpec(), true
	default:
		return ChipSpec{}, false
	}
}

// MustProfile returns the named profile and panics when unknown.
func MustProfile(name string) ChipSpec {
	p, ok := ProfileByName(name)
	if !ok {
		panic("unknown hardware profile: " + name)
	}
	return p
}

// ProfileNames returns canonical profile names in deterministic order.
func ProfileNames() []string {
	return []string{ProfileGB300, ProfileB200, ProfileH100, ProfileIronwood, ProfileTrillium}
}

// newChipNode builds a device node for a profile.
func newChipNode(id, profile string, index int) *ChipNode {
	spec := MustProfile(profile)
	short := strings.ToLower(profile)
	return &ChipNode{
		ID:      id,
		Name:    id,
		Profile: spec.Name,
		Spec:    spec,
		Index:   index,
		Labels: map[string]string{
			"profile": short,
		},
	}
}

// newSwitchNode builds a switch node with kind and profile bandwidth defaults.
func newSwitchNode(id, kind, profile string) *SwitchNode {
	s := &SwitchNode{ID: id, Name: id, Kind: kind}
	if profile != "" {
		if spec, ok := ProfileByName(profile); ok {
			s.Profile = spec.Name
			s.BandwidthGBs = spec.LinkBandwidthGBs
			s.LatencyNs = spec.LinkLatencyNs
		}
	}
	return s
}

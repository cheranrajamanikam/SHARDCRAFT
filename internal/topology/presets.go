package topology

import (
	"fmt"
	"sort"
	"strings"
)

// PresetInfo describes one built-in topology preset.
type PresetInfo struct {
	Name        string `json:"name"`
	Kind        string `json:"kind"`
	Devices     int    `json:"devices"`
	Profile     string `json:"profile"`
	Description string `json:"description"`
}

var presetOrder = []string{
	"NVL72",
	"Ironwood-64",
	"Ironwood-128",
	"Torus-64",
	"Dragonfly-64",
	"FatTree-64",
}

var presetInfo = map[string]PresetInfo{
	"NVL72": {
		Name:        "NVL72",
		Kind:        TopologyKindNVL72,
		Devices:     NVL72GPUCount,
		Profile:     ProfileGB300,
		Description: "NVIDIA GB300 NVL72 single-rack 72-GPU NVLink 6 switch domain (130 TB/s aggregate)",
	},
	"Ironwood-64": {
		Name:        "Ironwood-64",
		Kind:        TopologyKindIronwood3D,
		Devices:     64,
		Profile:     ProfileIronwood,
		Description: "Google TPU Ironwood 64-chip 4x4x4 3D torus slice (1.2 TB/s bidirectional ICI per chip)",
	},
	"Ironwood-128": {
		Name:        "Ironwood-128",
		Kind:        TopologyKindIronwood3D,
		Devices:     128,
		Profile:     ProfileIronwood,
		Description: "Google TPU Ironwood 128-chip 4x4x8 3D torus",
	},
	"Torus-64": {
		Name:        "Torus-64",
		Kind:        TopologyKindTorus2D,
		Devices:     64,
		Profile:     ProfileTrillium,
		Description: "Configurable 8x8 2D torus mesh slice with wrap-around ICI links",
	},
	"Dragonfly-64": {
		Name:        "Dragonfly-64",
		Kind:        TopologyKindDragonfly,
		Devices:     64,
		Profile:     ProfileB200,
		Description: "64-host Dragonfly with 4 groups x 4 routers, all-to-all local groups and optical global links",
	},
	"FatTree-64": {
		Name:        "FatTree-64",
		Kind:        TopologyKindFatTree,
		Devices:     64,
		Profile:     ProfileB200,
		Description: "64-host 2-rail Fat-Tree (4 pods, 2 ToRs and 2 aggregation switches per pod, 2 spines per rail, 4:1 oversubscription)",
	},
}

func canonicalPresetName(name string) string {
	key := strings.ToLower(strings.TrimSpace(name))
	key = strings.ReplaceAll(key, "_", "-")
	key = strings.ReplaceAll(key, " ", "-")
	switch key {
	case "nvl72", "gb300-nvl72", "nvidia-nvl72", "gb300":
		return "NVL72"
	case "ironwood-64", "ironwood64", "ironwood-3d-64", "tpu-ironwood-64":
		return "Ironwood-64"
	case "ironwood-128", "ironwood128", "ironwood-3d-128", "tpu-ironwood-128":
		return "Ironwood-128"
	case "torus-64", "torus64", "torus2d-64", "torus-2d-64", "2d-torus-64":
		return "Torus-64"
	case "dragonfly-64", "dragonfly64", "df-64":
		return "Dragonfly-64"
	case "fattree-64", "fat-tree-64", "fattree64", "fat-tree":
		return "FatTree-64"
	default:
		return ""
	}
}

// PresetNames returns canonical preset names in deterministic order.
func PresetNames() []string {
	return append([]string(nil), presetOrder...)
}

// Presets returns metadata for all built-in presets in canonical order.
func Presets() []PresetInfo {
	out := make([]PresetInfo, 0, len(presetOrder))
	for _, name := range presetOrder {
		out = append(out, presetInfo[name])
	}
	return out
}

// PresetInfoByName resolves a preset name or alias.
func PresetInfoByName(name string) (PresetInfo, bool) {
	canon := canonicalPresetName(name)
	if canon == "" {
		return PresetInfo{}, false
	}
	info, ok := presetInfo[canon]
	return info, ok
}

// BuildPreset constructs a fresh topology graph for a preset name or alias.
func BuildPreset(name string) (*TopologyGraph, error) {
	canon := canonicalPresetName(name)
	switch canon {
	case "NVL72":
		return BuildNVL72(), nil
	case "Ironwood-64":
		return BuildIronwood64(), nil
	case "Ironwood-128":
		return BuildIronwood128(), nil
	case "Torus-64":
		return BuildTorus64(), nil
	case "Dragonfly-64":
		return BuildDragonfly64(), nil
	case "FatTree-64":
		return BuildFatTree64(), nil
	default:
		return nil, fmt.Errorf("unknown topology preset %q (available: %s)", name, strings.Join(presetOrder, ", "))
	}
}

// MustPreset builds a preset or panics.
func MustPreset(name string) *TopologyGraph {
	g, err := BuildPreset(name)
	if err != nil {
		panic(err.Error())
	}
	return g
}

// SortedPresetNames returns preset names sorted lexicographically.
func SortedPresetNames() []string {
	out := PresetNames()
	sort.Strings(out)
	return out
}

package sim

import (
	"fmt"
	"strings"

	"github.com/cheranrajamanikam/shardcraft/internal/topology"
)

// ChaosPresetInfo describes a built-in chaos scenario.
type ChaosPresetInfo struct {
	Name        string `json:"name"`
	Description string `json:"description"`
}

var chaosPresetRegistry = []ChaosPresetInfo{
	{"thermal-throttle", "one GPU thermally throttles and its local NVLink band is reduced"},
	{"moe-hot-expert", "a hot expert rank attracts skewed traffic and congests its links"},
	{"straggler", "a single slow rank injects deterministic jitter into every round"},
	{"link-failure", "one physical link is killed for the duration of the run"},
}

// ChaosPresetNames returns canonical preset names in deterministic order.
func ChaosPresetNames() []string {
	out := make([]string, len(chaosPresetRegistry))
	for i, p := range chaosPresetRegistry {
		out[i] = p.Name
	}
	return out
}

// ChaosPresets returns metadata for every built-in chaos preset.
func ChaosPresets() []ChaosPresetInfo {
	return append([]ChaosPresetInfo(nil), chaosPresetRegistry...)
}

func incidentLinks(topo *topology.TopologyGraph, deviceID string) []string {
	if topo == nil {
		return nil
	}
	out := make([]string, 0)
	for _, l := range topo.Links {
		if l != nil && (l.Src == deviceID || l.Dst == deviceID) {
			out = append(out, l.ID)
		}
	}
	return out
}

func canonicalChaosPreset(name string) string {
	key := strings.ToLower(strings.TrimSpace(name))
	key = strings.ReplaceAll(key, "_", "-")
	key = strings.ReplaceAll(key, " ", "-")
	switch key {
	case "thermal", "thermal-throttle", "thermal-throttling":
		return "thermal-throttle"
	case "moe", "moe-hot-expert", "hot-expert", "token-skew":
		return "moe-hot-expert"
	case "straggler", "slow-rank":
		return "straggler"
	case "link-failure", "link-down", "link-kill":
		return "link-failure"
	}
	return ""
}

// ApplyChaosPreset constructs a deterministic ChaosInjector for a named
// scenario against topo and ranks. Call ApplyTo(simulator) before RunPlan.
func ApplyChaosPreset(name string, topo *topology.TopologyGraph, ranks int, seed uint64) (*ChaosInjector, error) {
	if ranks <= 0 {
		return nil, fmt.Errorf("chaos preset requires positive rank count")
	}
	canon := canonicalChaosPreset(name)
	if canon == "" {
		return nil, fmt.Errorf("unknown chaos preset %q (available: %s)", name, strings.Join(ChaosPresetNames(), ", "))
	}
	rng := NewSeededRNG(seed)
	c := NewChaosInjector(seed)
	victim := rng.Intn(ranks)
	var deviceID string
	if topo != nil && victim < len(topo.Devices) {
		deviceID = topo.Devices[victim].ID
	}
	links := incidentLinks(topo, deviceID)
	switch canon {
	case "thermal-throttle":
		c.Add(FaultSpec{
			ID: "thermal-victim", Kind: FaultThermalThrottle,
			Rank: victim, Factor: 2.5, JitterNs: 500, Seed: seed + 1,
		})
		if len(links) > 0 {
			c.Add(FaultSpec{
				ID: "thermal-link", Kind: FaultLinkThrottle,
				Target: links[rng.Intn(len(links))], Factor: 0.5,
			})
		}
	case "moe-hot-expert":
		c.Add(FaultSpec{
			ID: "hot-expert", Kind: FaultHotExpert,
			Rank: victim, Factor: 3.0, DelayNs: 1000,
		})
		c.Add(FaultSpec{
			ID: "hot-rank-straggler", Kind: FaultSlowRank,
			Rank: victim, Factor: 1.4, JitterNs: 300, Seed: seed + 2,
		})
		for i, lid := range links {
			if i >= 2 {
				break
			}
			c.Add(FaultSpec{
				ID: fmt.Sprintf("hot-link-%d", i), Kind: FaultLinkThrottle,
				Target: lid, Factor: 0.5,
			})
		}
	case "straggler":
		c.Add(FaultSpec{
			ID: "rank-straggler", Kind: FaultSlowRank,
			Rank: victim, Factor: 3.0, JitterNs: 400, Seed: seed + 3,
		})
	case "link-failure":
		if topo == nil || len(topo.Links) == 0 {
			return nil, fmt.Errorf("link-failure preset requires a topology with links")
		}
		lid := topo.Links[rng.Intn(len(topo.Links))].ID
		c.Add(FaultSpec{ID: "link-down", Kind: FaultLinkDown, Target: lid})
	}
	return c, nil
}

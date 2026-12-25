// Package workloads contains SHARDCRAFT's embedded flagship workload presets.
//
// Each preset bundles human-readable catalog metadata with a self-contained
// YAML (or MLIR) graph that can be parsed, auto-partitioned, synthesized into
// collectives, simulated, and scheduled by the compiler stack.
package workloads

import (
	"fmt"
	"sort"
	"strings"

	"github.com/cheranrajamanikam/shardcraft/internal/parser"
	"github.com/cheranrajamanikam/shardcraft/pkg/ir"
)

// WorkloadPreset is the embedded registry entry for one flagship workload.
type WorkloadPreset struct {
	ID           string   `json:"id"`
	Name         string   `json:"name"`
	Category     string   `json:"category"`
	Summary      string   `json:"summary"`
	Description  string   `json:"description,omitempty"`
	Topology     string   `json:"topology"`
	Algorithm    string   `json:"algorithm"`
	Tags         []string `json:"tags,omitempty"`
	ExpectedMFU  float64  `json:"expected_mfu"`
	BaselineMFU  float64  `json:"baseline_mfu"`
	MFUGainPct   float64  `json:"mfu_gain_pct"`
	PipelineMode string   `json:"pipeline_mode,omitempty"`
	// Source is the embedded declarative YAML workload document (or MLIR for
	// the playground starter). It is intentionally excluded from JSON catalog
	// responses; use SourceText when the raw source is needed.
	Source string `json:"-"`
}

// WorkloadInfo is the compact catalog representation returned by the API and
// studio. It includes derived graph statistics computed during registration.
type WorkloadInfo struct {
	ID           string   `json:"id"`
	Name         string   `json:"name"`
	Category     string   `json:"category"`
	Summary      string   `json:"summary"`
	Description  string   `json:"description,omitempty"`
	Topology     string   `json:"topology"`
	Algorithm    string   `json:"algorithm"`
	Tags         []string `json:"tags,omitempty"`
	ExpectedMFU  float64  `json:"expected_mfu"`
	BaselineMFU  float64  `json:"baseline_mfu"`
	MFUGainPct   float64  `json:"mfu_gain_pct"`
	PipelineMode string   `json:"pipeline_mode,omitempty"`
	Mesh         string   `json:"mesh"`
	Axes         []string `json:"axes"`
	Ranks        int      `json:"ranks"`
	Devices      int      `json:"devices"`
	Tensors      int      `json:"tensors"`
	Ops          int      `json:"ops"`
	SourceFormat string   `json:"source_format"`
}

type registeredPreset struct {
	preset WorkloadPreset
	info   WorkloadInfo
}

var (
	registry = map[string]registeredPreset{}
	order    = []string{}
	aliasMap = map[string]string{}
)

// catalogOrder is the flagship presentation order used by the API, studio,
// and CLI. Presets are still registered from package init in file order.
var catalogOrder = []string{
	"llama-405b",
	"deepseek-moe",
	"long-context-ring",
	"fsdp-zero3",
	"megatron-tp8",
	"dualpipe",
	"multimodal-vlm",
	"fp8-disagg",
	"moe-hot-expert",
	"hpc-3d-fft",
	"ironwood-256",
	"shardy-playground",
}

func orderedIDs() []string {
	rank := make(map[string]int, len(catalogOrder))
	for i, id := range catalogOrder {
		rank[id] = i
	}
	out := append([]string(nil), order...)
	sort.SliceStable(out, func(i, j int) bool {
		ri, oki := rank[out[i]]
		rj, okj := rank[out[j]]
		if oki && okj {
			return ri < rj
		}
		if oki != okj {
			return oki
		}
		return out[i] < out[j]
	})
	return out
}

func canonicalKey(s string) string {
	key := strings.ToLower(strings.TrimSpace(s))
	key = strings.ReplaceAll(key, "_", "-")
	key = strings.ReplaceAll(key, " ", "-")
	for strings.Contains(key, "--") {
		key = strings.ReplaceAll(key, "--", "-")
	}
	return key
}

// ParseSource parses an embedded YAML workload document or an MLIR module.
func ParseSource(src string) (*ir.ComputationGraph, error) {
	trimmed := strings.TrimSpace(src)
	if trimmed == "" {
		return nil, fmt.Errorf("workload source is empty")
	}
	if strings.Contains(trimmed, "sdy.mesh") {
		return parser.ParseModule(src)
	}
	return parser.ParseWorkloadYAML([]byte(src))
}

func sourceFormat(src string) string {
	if strings.Contains(src, "sdy.mesh") {
		return "mlir"
	}
	return "yaml"
}

func meshString(m ir.DeviceMesh) string {
	parts := make([]string, 0, len(m.Axes))
	for _, a := range m.Axes {
		parts = append(parts, fmt.Sprintf("%s=%d", a.Name, a.Size))
	}
	return strings.Join(parts, "x")
}

// ValidatePreset checks required metadata fields and that the embedded source
// parses into a valid computation graph.
func ValidatePreset(p WorkloadPreset) (*ir.ComputationGraph, error) {
	if strings.TrimSpace(p.ID) == "" {
		return nil, fmt.Errorf("workload preset has empty id")
	}
	if strings.TrimSpace(p.Name) == "" {
		return nil, fmt.Errorf("workload preset %q has empty name", p.ID)
	}
	if strings.TrimSpace(p.Category) == "" {
		return nil, fmt.Errorf("workload preset %q has empty category", p.ID)
	}
	if strings.TrimSpace(p.Summary) == "" {
		return nil, fmt.Errorf("workload preset %q has empty summary", p.ID)
	}
	if strings.TrimSpace(p.Topology) == "" {
		return nil, fmt.Errorf("workload preset %q has empty topology", p.ID)
	}
	if strings.TrimSpace(p.Algorithm) == "" {
		return nil, fmt.Errorf("workload preset %q has empty algorithm", p.ID)
	}
	if strings.TrimSpace(p.Source) == "" {
		return nil, fmt.Errorf("workload preset %q has empty source", p.ID)
	}
	g, err := ParseSource(p.Source)
	if err != nil {
		return nil, fmt.Errorf("workload preset %q source: %w", p.ID, err)
	}
	if issues := ir.Verify(g); len(issues) != 0 {
		return nil, fmt.Errorf("workload preset %q verification: %s", p.ID, issues[0].String())
	}
	return g, nil
}

// Register adds a preset to the embedded registry, validating its metadata and
// graph source. IDs are normalized to lowercase-hyphen form.
func Register(p WorkloadPreset) error {
	id := canonicalKey(p.ID)
	if id == "" {
		return fmt.Errorf("workload preset has empty id")
	}
	p.ID = id
	if _, exists := registry[id]; exists {
		return fmt.Errorf("duplicate workload preset %q", id)
	}
	g, err := ValidatePreset(p)
	if err != nil {
		return err
	}
	info := WorkloadInfo{
		ID: p.ID, Name: p.Name, Category: p.Category, Summary: p.Summary,
		Description: p.Description, Topology: p.Topology, Algorithm: p.Algorithm,
		Tags: append([]string(nil), p.Tags...), ExpectedMFU: p.ExpectedMFU,
		BaselineMFU: p.BaselineMFU, MFUGainPct: p.MFUGainPct,
		PipelineMode: p.PipelineMode, Mesh: meshString(g.Mesh),
		Axes: g.Mesh.AxisNames(), Ranks: g.Mesh.NumDevices(),
		Devices: len(g.Tensors), Tensors: len(g.Tensors), Ops: len(g.Ops),
		SourceFormat: sourceFormat(p.Source),
	}
	registry[id] = registeredPreset{preset: p, info: info}
	order = append(order, id)
	return nil
}

// MustRegister registers a preset or panics. Intended for package init.
func MustRegister(p WorkloadPreset) {
	if err := Register(p); err != nil {
		panic("workloads: " + err.Error())
	}
}

// RegisterAlias registers an additional catalog alias for an existing preset.
func RegisterAlias(alias, id string) {
	a, target := canonicalKey(alias), canonicalKey(id)
	if a != "" && target != "" {
		aliasMap[a] = target
	}
}

// ResolveID maps an ID or alias to the canonical preset ID.
func ResolveID(id string) (string, bool) {
	key := canonicalKey(id)
	if _, ok := registry[key]; ok {
		return key, true
	}
	if target, ok := aliasMap[key]; ok {
		if _, exists := registry[target]; exists {
			return target, true
		}
	}
	return "", false
}

// Get returns the full preset (including source) for an ID or alias.
func Get(id string) (WorkloadPreset, bool) {
	key, ok := ResolveID(id)
	if !ok {
		return WorkloadPreset{}, false
	}
	p := registry[key].preset
	p.Tags = append([]string(nil), p.Tags...)
	return p, true
}

// MustGet returns the preset or panics.
func MustGet(id string) WorkloadPreset {
	p, ok := Get(id)
	if !ok {
		panic(fmt.Sprintf("workloads: unknown preset %q (available: %s)", id, strings.Join(IDs(), ", ")))
	}
	return p
}

// Graph parses and returns a fresh computation graph for a preset ID.
func Graph(id string) (*ir.ComputationGraph, error) {
	p, ok := Get(id)
	if !ok {
		return nil, fmt.Errorf("unknown workload preset %q (available: %s)", id, strings.Join(IDs(), ", "))
	}
	return ParseSource(p.Source)
}

// All returns all registered presets in registration order.
func All() []WorkloadPreset {
	ids := orderedIDs()
	out := make([]WorkloadPreset, 0, len(ids))
	for _, id := range ids {
		p := registry[id].preset
		p.Tags = append([]string(nil), p.Tags...)
		out = append(out, p)
	}
	return out
}

// Infos returns compact catalog metadata in registration order.
func Infos() []WorkloadInfo {
	ids := orderedIDs()
	out := make([]WorkloadInfo, 0, len(ids))
	for _, id := range ids {
		info := registry[id].info
		info.Tags = append([]string(nil), info.Tags...)
		info.Axes = append([]string(nil), info.Axes...)
		out = append(out, info)
	}
	return out
}

// Info returns catalog metadata for one preset.
func Info(id string) (WorkloadInfo, bool) {
	key, ok := ResolveID(id)
	if !ok {
		return WorkloadInfo{}, false
	}
	info := registry[key].info
	info.Tags = append([]string(nil), info.Tags...)
	info.Axes = append([]string(nil), info.Axes...)
	return info, true
}

// IDs returns canonical preset IDs in registration order.
func IDs() []string {
	return orderedIDs()
}

// Count returns the number of registered presets.
func Count() int { return len(order) }

// Categories returns the sorted unique categories in the registry.
func Categories() []string {
	seen := map[string]bool{}
	var out []string
	for _, id := range orderedIDs() {
		c := registry[id].info.Category
		if c != "" && !seen[c] {
			seen[c] = true
			out = append(out, c)
		}
	}
	sort.Strings(out)
	return out
}

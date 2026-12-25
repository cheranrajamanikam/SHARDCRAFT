package sim

import (
	"fmt"
	"strings"
)

// SummaryDelta is one before/after metric comparison in a SimulationDiff.
type SummaryDelta struct {
	Key           string  `json:"key"`
	Label         string  `json:"label"`
	Unit          string  `json:"unit,omitempty"`
	Before        float64 `json:"before"`
	After         float64 `json:"after"`
	Delta         float64 `json:"delta"`
	DeltaPct      float64 `json:"delta_pct"`
	LowerIsBetter bool    `json:"lower_is_better"`
	Improved      bool    `json:"improved"`
	Regressed     bool    `json:"regressed"`
}

// SimulationDiff is a compact, deterministic comparison between two pipeline
// runs (typically a naive baseline and an auto-sharded optimization).
type SimulationDiff struct {
	Before      SimulationSummary `json:"before"`
	After       SimulationSummary `json:"after"`
	Deltas      []SummaryDelta    `json:"deltas"`
	Improved    int               `json:"improved"`
	Regressed   int               `json:"regressed"`
	Unchanged   int               `json:"unchanged"`
	Headline    string            `json:"headline"`
	SummaryText string            `json:"summary"`
}

// DiffSimulations compares two full pipeline results.
func DiffSimulations(before, after *PipelineResult) SimulationDiff {
	if before == nil || after == nil {
		return DiffSummaries(SimulationSummary{}, SimulationSummary{})
	}
	return DiffSummaries(before.Summary, after.Summary)
}

// DiffSummaries compares two SimulationSummary payloads and classifies each
// metric as improved, regressed, or unchanged using metric direction.
func DiffSummaries(before, after SimulationSummary) SimulationDiff {
	specs := []struct {
		key, label, unit string
		get              func(SimulationSummary) float64
		lowerIsBetter    bool
	}{
		{"step_ms", "Step time", "ms", func(s SimulationSummary) float64 { return s.StepMs }, true},
		{"compute_ms", "Compute time", "ms", func(s SimulationSummary) float64 { return s.ComputeMs }, true},
		{"exposed_comm_ms", "Exposed comm", "ms", func(s SimulationSummary) float64 { return s.ExposedCommMs }, true},
		{"collective_total_ns", "Collective total", "ns", func(s SimulationSummary) float64 { return s.CollectiveTotalNs }, true},
		{"bubble_pct", "Pipeline bubble", "%", func(s SimulationSummary) float64 { return s.BubblePct }, true},
		{"mfu", "MFU", "%", func(s SimulationSummary) float64 { return s.MFU * 100 }, false},
		{"hfu", "HFU", "%", func(s SimulationSummary) float64 { return s.HFU * 100 }, false},
		{"barrier_bubble_ns", "Barrier bubbles", "ns", func(s SimulationSummary) float64 { return s.BarrierBubbleNs }, true},
		{"chaos_faults", "Chaos faults", "", func(s SimulationSummary) float64 { return float64(s.ChaosFaults) }, true},
	}
	out := SimulationDiff{Before: before, After: after, Deltas: make([]SummaryDelta, 0, len(specs))}
	for _, spec := range specs {
		b := spec.get(before)
		a := spec.get(after)
		delta := a - b
		pct := 0.0
		if b != 0 {
			pct = delta / b * 100
		}
		improved := false
		regressed := false
		const eps = 1e-12
		if delta < -eps || delta > eps {
			if spec.lowerIsBetter {
				improved = delta < 0
				regressed = delta > 0
			} else {
				improved = delta > 0
				regressed = delta < 0
			}
		}
		if improved {
			out.Improved++
		} else if regressed {
			out.Regressed++
		} else {
			out.Unchanged++
		}
		out.Deltas = append(out.Deltas, SummaryDelta{
			Key: spec.key, Label: spec.label, Unit: spec.unit,
			Before: b, After: a, Delta: delta, DeltaPct: pct,
			LowerIsBetter: spec.lowerIsBetter, Improved: improved, Regressed: regressed,
		})
	}
	out.Headline = fmt.Sprintf("MFU %.2f%% -> %.2f%% (%+.2f%%), step %.4fms -> %.4fms",
		before.MFU*100, after.MFU*100, (after.MFU-before.MFU)*100,
		before.StepMs, after.StepMs)
	out.SummaryText = FormatSimulationDiff(out)
	return out
}

// FormatSimulationDiff renders a compact one-line-per-metric human summary.
func FormatSimulationDiff(d SimulationDiff) string {
	var b strings.Builder
	b.WriteString("Simulation diff: ")
	b.WriteString(d.Headline)
	b.WriteString("\n")
	for _, m := range d.Deltas {
		marker := "="
		if m.Improved {
			marker = "+"
		} else if m.Regressed {
			marker = "-"
		}
		b.WriteString(fmt.Sprintf("  %s %-18s %10.4f -> %10.4f %s (%+.2f%%)",
			marker, m.Label, m.Before, m.After, m.Unit, m.DeltaPct))
		b.WriteString("\n")
	}
	b.WriteString(fmt.Sprintf("  improved=%d regressed=%d unchanged=%d",
		d.Improved, d.Regressed, d.Unchanged))
	return b.String()
}

// DiffMarkdown renders the diff as a compact Markdown table for scorecards.
func DiffMarkdown(d SimulationDiff) string {
	var b strings.Builder
	b.WriteString("## Simulation Diff\n\n")
	b.WriteString("| Metric | Before | After | Delta | Change | Status |\n")
	b.WriteString("|---|---:|---:|---:|---:|---|\n")
	for _, m := range d.Deltas {
		status := "unchanged"
		if m.Improved {
			status = "improved"
		} else if m.Regressed {
			status = "regressed"
		}
		unit := ""
		if m.Unit != "" {
			unit = " " + m.Unit
		}
		b.WriteString(fmt.Sprintf("| %s | %.4f%s | %.4f%s | %+.4f%s | %+.2f%% | %s |\n",
			m.Label, m.Before, unit, m.After, unit, m.Delta, unit, m.DeltaPct, status))
	}
	b.WriteString("\n")
	b.WriteString(d.Headline)
	b.WriteString("\n")
	return b.String()
}

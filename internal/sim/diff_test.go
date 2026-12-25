package sim

import (
	"strings"
	"testing"
)

func TestSimulationSummaryDiffEngine(t *testing.T) {
	before := SimulationSummary{
		StepMs: 10, ComputeMs: 4, ExposedCommMs: 6, CollectiveTotalNs: 6000,
		BubblePct: 25, MFU: 0.40, HFU: 0.55, BarrierBubbleNs: 500, ChaosFaults: 2,
	}
	after := SimulationSummary{
		StepMs: 8, ComputeMs: 4, ExposedCommMs: 4, CollectiveTotalNs: 4000,
		BubblePct: 12.5, MFU: 0.50, HFU: 0.60, BarrierBubbleNs: 250, ChaosFaults: 1,
	}
	diff := DiffSummaries(before, after)
	if len(diff.Deltas) != 9 {
		t.Fatalf("deltas = %d, want 9", len(diff.Deltas))
	}
	if diff.Improved != 8 || diff.Regressed != 0 || diff.Unchanged != 1 {
		t.Fatalf("classification improved=%d regressed=%d unchanged=%d", diff.Improved, diff.Regressed, diff.Unchanged)
	}
	byKey := map[string]SummaryDelta{}
	for _, d := range diff.Deltas {
		byKey[d.Key] = d
	}
	if d := byKey["mfu"]; !d.Improved || d.After != 50 || d.Delta < 9.9 || d.Delta > 10.1 {
		t.Fatalf("mfu delta wrong: %+v", d)
	}
	if d := byKey["step_ms"]; !d.Improved || d.DeltaPct != -20 {
		t.Fatalf("step delta wrong: %+v", d)
	}
	if d := byKey["compute_ms"]; d.Improved || d.Regressed || d.Delta != 0 {
		t.Fatalf("compute should be unchanged: %+v", d)
	}
	if !strings.Contains(diff.Headline, "MFU 40.00% -> 50.00%") {
		t.Fatalf("headline = %q", diff.Headline)
	}
	text := FormatSimulationDiff(diff)
	if !strings.Contains(text, "Step time") || !strings.Contains(text, "improved=8") {
		t.Fatalf("unexpected formatted diff:\n%s", text)
	}
	md := DiffMarkdown(diff)
	if !strings.Contains(md, "## Simulation Diff") || !strings.Contains(md, "| MFU |") {
		t.Fatalf("unexpected markdown diff:\n%s", md)
	}
	// Regressions are flagged when a lower-is-better metric increases.
	worse := DiffSummaries(after, before)
	if worse.Regressed != 8 || worse.Improved != 0 {
		t.Fatalf("reverse diff classification improved=%d regressed=%d", worse.Improved, worse.Regressed)
	}
	if got := DiffSimulations(nil, nil); len(got.Deltas) != 9 {
		t.Fatalf("nil diff deltas = %d", len(got.Deltas))
	}
}

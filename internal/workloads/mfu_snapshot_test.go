package workloads

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/cheranrajamanikam/shardcraft/internal/sim"
)

// mfuSnapshotTolerance is the relative band around the committed snapshot
// within which a workload pipeline result is considered unchanged.
const mfuSnapshotTolerance = 0.005

// mfuSnapshotEntry captures the deterministic seed-42 pipeline metrics for one
// flagship workload. The snapshot is intentionally stored as JSON so reviewers
// can read the MFU/HFU bounds and diff performance regressions directly.
type mfuSnapshotEntry struct {
	ID                string  `json:"id"`
	Topology          string  `json:"topology"`
	Ranks             int     `json:"ranks"`
	MFU               float64 `json:"mfu"`
	HFU               float64 `json:"hfu"`
	StepMs            float64 `json:"step_ms"`
	ComputeMs         float64 `json:"compute_ms"`
	ExposedCommMs     float64 `json:"exposed_comm_ms"`
	CollectiveTotalNs float64 `json:"collective_total_ns"`
	BarrierBubbleNs   float64 `json:"barrier_bubble_ns"`
}

func mfuSnapshotPath() string {
	return filepath.Join("testdata", "mfu_snapshot.json")
}

func runMFUSnapshotPipeline(t *testing.T, p WorkloadPreset) mfuSnapshotEntry {
	t.Helper()
	in := sim.PipelineInput{
		Source:       p.Source,
		TopologyName: p.Topology,
		AutoShard:    true,
		Seed:         42,
	}
	res, err := sim.RunPipeline(in)
	if err != nil {
		t.Fatalf("%s pipeline: %v", p.ID, err)
	}
	if res.Metrics.MFU != res.Summary.MFU || res.Metrics.HFU != res.Summary.HFU {
		t.Fatalf("%s summary MFU/HFU (%v/%v) diverged from metrics (%v/%v)",
			p.ID, res.Summary.MFU, res.Summary.HFU, res.Metrics.MFU, res.Metrics.HFU)
	}
	if res.Summary.StepMs != res.Metrics.TotalMs || res.Summary.CollectiveTotalNs <= 0 {
		t.Fatalf("%s summary step/collective mismatch: %+v", p.ID, res.Summary)
	}
	return mfuSnapshotEntry{
		ID:                p.ID,
		Topology:          res.Summary.Topology,
		Ranks:             res.Summary.Ranks,
		MFU:               res.Metrics.MFU,
		HFU:               res.Metrics.HFU,
		StepMs:            res.Metrics.TotalMs,
		ComputeMs:         res.Metrics.ComputeMs,
		ExposedCommMs:     res.Metrics.ExposedCommMs,
		CollectiveTotalNs: res.Summary.CollectiveTotalNs,
		BarrierBubbleNs:   res.Summary.BarrierBubbleNs,
	}
}

func withinMFUSnapshotBounds(got, want float64) bool {
	if got == want {
		return true
	}
	scale := math.Max(math.Abs(want), 1e-12)
	return math.Abs(got-want) <= mfuSnapshotTolerance*scale
}

// TestMFUSnapshotBoundsForAllFlagshipWorkloads verifies every flagship preset
// against its committed deterministic snapshot and asserts physical MFU bounds:
// 0 < MFU <= HFU <= 1, no rank exceeds its catalog ExpectedMFU upper bound, and
// step/compute/communication/critical-path metrics stay inside the snapshot
// regression band.
func TestMFUSnapshotBoundsForAllFlagshipWorkloads(t *testing.T) {
	update := os.Getenv("SHARDCRAFT_UPDATE_MFU_SNAPSHOT") == "1"
	var wantEntries []mfuSnapshotEntry
	if !update {
		raw, err := os.ReadFile(mfuSnapshotPath())
		if err != nil {
			t.Fatalf("read MFU snapshot: %v", err)
		}
		if err := json.Unmarshal(raw, &wantEntries); err != nil {
			t.Fatalf("decode MFU snapshot: %v", err)
		}
		if len(wantEntries) != 12 {
			t.Fatalf("MFU snapshot has %d entries, want 12", len(wantEntries))
		}
	}
	wantByID := make(map[string]mfuSnapshotEntry, len(wantEntries))
	for _, e := range wantEntries {
		if _, dup := wantByID[e.ID]; dup {
			t.Fatalf("duplicate snapshot entry %q", e.ID)
		}
		wantByID[e.ID] = e
	}

	presets := All()
	if len(presets) != 12 {
		t.Fatalf("registry has %d presets, want 12", len(presets))
	}
	gotEntries := make([]mfuSnapshotEntry, 0, len(presets))
	for _, p := range presets {
		p := p
		t.Run(p.ID, func(t *testing.T) {
			got := runMFUSnapshotPipeline(t, p)
			gotEntries = append(gotEntries, got)

			// Physical bounds that must hold for every workload regardless of
			// snapshot tolerances.
			if !(got.MFU > 0 && got.MFU <= 1) {
				t.Fatalf("%s MFU=%v outside (0,1]", p.ID, got.MFU)
			}
			if !(got.HFU > 0 && got.HFU <= 1) {
				t.Fatalf("%s HFU=%v outside (0,1]", p.ID, got.HFU)
			}
			if got.MFU > got.HFU+1e-12 {
				t.Fatalf("%s MFU=%v exceeds HFU=%v", p.ID, got.MFU, got.HFU)
			}
			if gotPct := got.MFU * 100; gotPct > p.ExpectedMFU+1e-9 {
				t.Fatalf("%s MFU=%.6f%% exceeds catalog ExpectedMFU=%.2f%%", p.ID, gotPct, p.ExpectedMFU)
			}
			if got.StepMs <= 0 || got.ComputeMs < 0 || got.ExposedCommMs < 0 || got.CollectiveTotalNs <= 0 || got.BarrierBubbleNs < 0 {
				t.Fatalf("%s metrics invalid: %+v", p.ID, got)
			}
			if got.ComputeMs > got.StepMs+1e-12 || got.ExposedCommMs > got.StepMs+1e-12 {
				t.Fatalf("%s component time exceeds step time: %+v", p.ID, got)
			}

			if update {
				t.Logf("%s: mfu=%.12g hfu=%.12g step_ms=%.12g collectives_ns=%.12g",
					p.ID, got.MFU, got.HFU, got.StepMs, got.CollectiveTotalNs)
				return
			}
			want, ok := wantByID[p.ID]
			if !ok {
				t.Fatalf("snapshot missing workload %q", p.ID)
			}
			if got.Topology != want.Topology || got.Ranks != want.Ranks {
				t.Fatalf("%s topology/ranks = %s/%d, snapshot = %s/%d",
					p.ID, got.Topology, got.Ranks, want.Topology, want.Ranks)
			}
			checks := []struct {
				name string
				got  float64
				want float64
			}{
				{"mfu", got.MFU, want.MFU},
				{"hfu", got.HFU, want.HFU},
				{"step_ms", got.StepMs, want.StepMs},
				{"compute_ms", got.ComputeMs, want.ComputeMs},
				{"exposed_comm_ms", got.ExposedCommMs, want.ExposedCommMs},
				{"collective_total_ns", got.CollectiveTotalNs, want.CollectiveTotalNs},
				{"barrier_bubble_ns", got.BarrierBubbleNs, want.BarrierBubbleNs},
			}
			for _, c := range checks {
				if !withinMFUSnapshotBounds(c.got, c.want) {
					low := c.want * (1 - mfuSnapshotTolerance)
					high := c.want * (1 + mfuSnapshotTolerance)
					t.Fatalf("%s %s=%.12g outside snapshot bounds [%.12g, %.12g] around %.12g",
						p.ID, c.name, c.got, low, high, c.want)
				}
			}
			t.Logf("%s: MFU=%.6f%% within [%.6f%%, %.6f%%] HFU=%.6f%% step=%.6fms",
				p.ID, got.MFU*100,
				want.MFU*100*(1-mfuSnapshotTolerance), want.MFU*100*(1+mfuSnapshotTolerance),
				got.HFU*100, got.StepMs)
		})
	}

	if update {
		if err := os.MkdirAll(filepath.Dir(mfuSnapshotPath()), 0o755); err != nil {
			t.Fatalf("mkdir snapshot dir: %v", err)
		}
		raw, err := json.MarshalIndent(gotEntries, "", "  ")
		if err != nil {
			t.Fatalf("encode snapshot: %v", err)
		}
		raw = append(raw, '\n')
		if err := os.WriteFile(mfuSnapshotPath(), raw, 0o644); err != nil {
			t.Fatalf("write snapshot: %v", err)
		}
		t.Logf("updated %s with %d workload snapshots", mfuSnapshotPath(), len(gotEntries))
		return
	}
	if len(wantByID) != len(presets) {
		t.Fatalf("snapshot covers %d workloads, registry has %d: %s",
			len(wantByID), len(presets), fmt.Sprint(len(gotEntries)))
	}
}

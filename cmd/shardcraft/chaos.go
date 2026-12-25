package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"

	"github.com/cheranrajamanikam/shardcraft/internal/sim"
)

func init() {
	registerCommand("chaos", "inject thermal, straggler, link, or MoE faults and compare MFU", runChaos)
}

func runChaos(args []string) int {
	fs := flag.NewFlagSet("chaos", flag.ContinueOnError)
	var rf runFlags
	addRunFlags(fs, &rf)
	asJSON := fs.Bool("json", false, "emit JSON output")
	if code, ok := parseFlags(fs, args); !ok {
		return code
	}
	if rf.chaos == "" {
		rf.chaos = "straggler"
	}
	chaosIn, presetID, err := rf.toInput()
	if err != nil {
		fail("%v", err)
		return 2
	}
	chaosRes, err := sim.RunPipeline(chaosIn)
	if err != nil {
		fail("chaos simulation failed: %v", err)
		return 1
	}
	baseIn := chaosIn
	baseIn.ChaosPreset = ""
	baseRes, err := sim.RunPipeline(baseIn)
	if err != nil {
		fail("baseline simulation failed: %v", err)
		return 1
	}
	diff := sim.DiffSimulations(baseRes, chaosRes)
	if *asJSON {
		faults := []sim.FaultSpec{}
		if chaosRes.Chaos != nil {
			faults = chaosRes.Chaos.Faults
		}
		payload := map[string]any{
			"preset": presetID, "chaos_preset": rf.chaos,
			"baseline": baseRes.Summary, "chaos": chaosRes.Summary,
			"diff": diff, "faults": faults, "barrier": chaosRes.Barrier,
		}
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		_ = enc.Encode(payload)
		return 0
	}
	printBanner("chaos")
	heading("Chaos Fault Injection")
	fmt.Printf("  %-18s %s · %s\n", gray("Workload"), bold(presetID), cyan(chaosIn.TopologyName))
	fmt.Printf("  %-18s %s\n", gray("Chaos preset"), crimson(rf.chaos))
	if chaosRes.Chaos != nil {
		for _, f := range chaosRes.Chaos.Faults {
			target := f.Target
			if target == "" {
				target = fmt.Sprintf("rank %d", f.Rank)
			}
			fmt.Printf("  %-18s %s · %s · factor %.2f · delay %.0f ns\n", gray("Fault"), bold(f.ID), amber(string(f.Kind)), f.Factor, f.DelayNs)
			_ = target
		}
	}
	heading("Before vs After")
	printTable([]string{"METRIC", "BASELINE", "CHAOS", "DELTA"}, [][]string{
		{"Step time", fmtMs(baseRes.Metrics.TotalMs), fmtMs(chaosRes.Metrics.TotalMs), fmt.Sprintf("%+.4f ms", chaosRes.Metrics.TotalMs-baseRes.Metrics.TotalMs)},
		{"MFU", fmtPct(baseRes.Metrics.MFU), fmtPct(chaosRes.Metrics.MFU), fmt.Sprintf("%+.2f%%", (chaosRes.Metrics.MFU-baseRes.Metrics.MFU)*100)},
		{"HFU", fmtPct(baseRes.Metrics.HFU), fmtPct(chaosRes.Metrics.HFU), fmt.Sprintf("%+.2f%%", (chaosRes.Metrics.HFU-baseRes.Metrics.HFU)*100)},
		{"Exposed comm", fmtMs(baseRes.Metrics.ExposedCommMs), fmtMs(chaosRes.Metrics.ExposedCommMs), fmt.Sprintf("%+.4f ms", chaosRes.Metrics.ExposedCommMs-baseRes.Metrics.ExposedCommMs)},
		{"Barrier bubble", fmt.Sprintf("%.0f ns", baseRes.Summary.BarrierBubbleNs), fmt.Sprintf("%.0f ns", chaosRes.Summary.BarrierBubbleNs), fmt.Sprintf("%+.0f ns", chaosRes.Summary.BarrierBubbleNs-baseRes.Summary.BarrierBubbleNs)},
		{"Chaos faults", "0", fmt.Sprintf("%d", chaosRes.Summary.ChaosFaults), fmt.Sprintf("%+d", chaosRes.Summary.ChaosFaults)},
	})
	fmt.Println()
	fmt.Println(sim.FormatSimulationDiff(diff))
	if chaosRes.Barrier != nil {
		heading("Cascading Barrier Bubbles")
		fmt.Printf("  %s\n", sim.FormatBarrierReport(chaosRes.Barrier))
		if len(chaosRes.Barrier.Bubbles) > 0 {
			fmt.Printf("  %s critical rank %d · %d bubbles\n", gray("Top stall"), chaosRes.Barrier.CriticalRank, len(chaosRes.Barrier.Bubbles))
		}
	}
	success("chaos analysis complete · MFU %s -> %s (%+.2f%%)",
		fmtPct(baseRes.Metrics.MFU), fmtPct(chaosRes.Metrics.MFU), (chaosRes.Metrics.MFU-baseRes.Metrics.MFU)*100)
	return 0
}

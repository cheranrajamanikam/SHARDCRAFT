package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"sort"
	"strings"

	"github.com/cheranrajamanikam/shardcraft/internal/sim"
)

func init() {
	registerCommand("simulate", "compile, route, simulate, and schedule a workload", runSimulate)
}

func mfuBar(mfu float64, width int) string {
	if width <= 0 {
		width = 24
	}
	filled := int(mfu * float64(width))
	if filled < 0 {
		filled = 0
	}
	if filled > width {
		filled = width
	}
	return lime(strings.Repeat("█", filled)) + gray(strings.Repeat("░", width-filled))
}

func runSimulate(args []string) int {
	fs := flag.NewFlagSet("simulate", flag.ContinueOnError)
	var rf runFlags
	addRunFlags(fs, &rf)
	asJSON := fs.Bool("json", false, "emit JSON output")
	if code, ok := parseFlags(fs, args); !ok {
		return code
	}
	in, presetID, err := rf.toInput()
	if err != nil {
		fail("%v", err)
		return 2
	}
	res, err := sim.RunPipeline(in)
	if err != nil {
		fail("simulation failed: %v", err)
		return 1
	}
	if *asJSON {
		type collectiveOut struct {
			ID         string  `json:"id"`
			Kind       string  `json:"kind"`
			Tensor     string  `json:"tensor"`
			Axis       string  `json:"axis,omitempty"`
			Algorithm  string  `json:"algorithm"`
			Bytes      float64 `json:"bytes"`
			DurationNs float64 `json:"duration_ns"`
		}
		var cols []collectiveOut
		for _, pc := range res.Collectives {
			algo := ""
			if pc.Plan != nil {
				algo = pc.Plan.Algorithm
			}
			dur := 0.0
			if pc.Sim != nil {
				dur = pc.Sim.DurationNs
			}
			cols = append(cols, collectiveOut{
				ID: pc.Op.ID, Kind: string(pc.Op.Kind), Tensor: pc.Synthetic.Tensor,
				Axis: pc.Synthetic.Axis, Algorithm: algo, Bytes: pc.Op.Bytes, DurationNs: dur,
			})
		}
		payload := map[string]any{
			"preset": presetID, "summary": res.Summary, "metrics": res.Metrics,
			"collectives": cols, "barrier": res.Barrier, "critical": res.Critical,
			"overlap": res.Overlap, "hbm": res.Partition.HBM,
		}
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		_ = enc.Encode(payload)
		return 0
	}
	printBanner("simulate")
	heading("Simulation Summary")
	algo := in.CollectiveAlgorithm
	if algo == "" {
		algo = "auto-heuristic"
	}
	fmt.Printf("  %-18s %s\n", gray("Workload"), bold(res.Graph.Name))
	fmt.Printf("  %-18s %s (%s)\n", gray("Topology"), bold(res.Topology.Name), res.Hardware.Name)
	fmt.Printf("  %-18s %s · %d ranks · %d ops · %d collectives\n", gray("Mesh"), cyan(res.Summary.Mesh), res.Summary.Ranks, res.Summary.Ops, res.Summary.Collectives)
	fmt.Printf("  %-18s %s\n", gray("Algorithm"), violet(algo))
	fmt.Printf("  %-18s %s  %s\n", gray("MFU"), mfuBar(res.Metrics.MFU, 28), lime(fmtPct(res.Metrics.MFU)))
	fmt.Printf("  %-18s %s  %s\n", gray("HFU"), mfuBar(res.Metrics.HFU, 28), cyan(fmtPct(res.Metrics.HFU)))
	fmt.Println()
	printTable([]string{"METRIC", "VALUE"}, [][]string{
		{"Step time", bold(fmtMs(res.Metrics.TotalMs))},
		{"Compute", fmtMs(res.Metrics.ComputeMs)},
		{"Collective total", fmtMs(res.Summary.CollectiveTotalNs / 1e6)},
		{"Exposed comm", fmtMs(res.Metrics.ExposedCommMs)},
		{"Overlap", fmtMs(res.Metrics.OverlapMs)},
		{"Pipeline bubble", fmt.Sprintf("%.2f%%", res.Metrics.PipelineBubblePct)},
		{"Effective TFLOPS", fmt.Sprintf("%.1f / %.1f", res.Metrics.EffectiveTFLOPS, res.Metrics.PeakTFLOPS)},
		{"Peak HBM", fmt.Sprintf("%.2f / %.1f GB", res.Partition.HBM.PeakDeviceGB, res.Hardware.HBMGB)},
		{"Barrier bubble", fmt.Sprintf("%.0f ns", res.Summary.BarrierBubbleNs)},
		{"Chaos faults", fmt.Sprintf("%d", res.Summary.ChaosFaults)},
	})

	heading("Collective Routing & Simulation")
	var rows [][]string
	for i, pc := range res.Collectives {
		algo := ""
		ranks := 0
		if pc.Plan != nil {
			algo = pc.Plan.Algorithm
			ranks = len(pc.Plan.Ranks)
		}
		dur, barrier := 0.0, 0.0
		if pc.Sim != nil {
			dur = pc.Sim.DurationNs
			barrier = pc.Sim.TotalBarrierNs
		}
		axis := pc.Synthetic.Axis
		if axis == "" && len(pc.Synthetic.Axes) > 0 {
			axis = strings.Join(pc.Synthetic.Axes, "+")
		}
		if axis == "" {
			axis = "all"
		}
		rows = append(rows, []string{
			fmt.Sprintf("%d", i+1), pc.Op.ID, string(pc.Op.Kind), axis, algo,
			fmt.Sprintf("%d", ranks), fmtBytes(pc.Op.Bytes),
			fmt.Sprintf("%.2f µs", dur/1000), fmt.Sprintf("%.0f ns", barrier),
		})
	}
	if len(rows) == 0 {
		warn("no collectives planned")
	} else {
		printTable([]string{"#", "COLLECTIVE", "KIND", "AXIS", "ALGORITHM", "RANKS", "BYTES", "DURATION", "BARRIER"}, rows)
	}

	if res.Critical != nil && len(res.Critical.Bottlenecks) > 0 {
		heading("Top Bottlenecks")
		var brows [][]string
		for _, bn := range res.Critical.Bottlenecks {
			crit := "no"
			if bn.Critical {
				crit = crimson("yes")
			}
			brows = append(brows, []string{bn.OpID, string(bn.Stream), fmtMs(bn.DurationMs), fmtMs(bn.SlackMs), crit, bn.Reason})
		}
		printTable([]string{"OP", "STREAM", "DURATION", "SLACK", "CRITICAL", "REASON"}, brows)
	}
	if res.Barrier != nil && len(res.Barrier.Bubbles) > 0 {
		heading("Barrier Bubble Highlights")
		bubbles := append([]sim.BarrierBubble(nil), res.Barrier.Bubbles...)
		sort.SliceStable(bubbles, func(i, j int) bool { return bubbles[i].StallNs > bubbles[j].StallNs })
		if len(bubbles) > 5 {
			bubbles = bubbles[:5]
		}
		var bbrows [][]string
		for _, b := range bubbles {
			bbrows = append(bbrows, []string{
				fmt.Sprintf("%d", b.Round), fmt.Sprintf("rank %d", b.Rank), fmt.Sprintf("%.0f ns", b.StallNs),
				fmt.Sprintf("rank %d", b.CauseRank), b.Cause, fmt.Sprintf("%v", b.Cascaded),
			})
		}
		printTable([]string{"ROUND", "STALLED", "STALL", "CAUSE", "CAUSE KIND", "CASCADED"}, bbrows)
	}
	success("simulation complete · MFU %s · step %s · %d collectives · %d ranks",
		lime(fmtPct(res.Metrics.MFU)), bold(fmtMs(res.Metrics.TotalMs)), len(res.Collectives), res.Summary.Ranks)
	return 0
}

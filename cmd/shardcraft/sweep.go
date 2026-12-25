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
	registerCommand("sweep", "compare collective algorithms across the workload", runSweep)
}

func runSweep(args []string) int {
	fs := flag.NewFlagSet("sweep", flag.ContinueOnError)
	var rf runFlags
	addRunFlags(fs, &rf)
	algorithms := fs.String("algorithms", "", "comma-separated collective algorithms (default ring,tree,nvls,pat)")
	asJSON := fs.Bool("json", false, "emit JSON output")
	if code, ok := parseFlags(fs, args); !ok {
		return code
	}
	baseIn, presetID, err := rf.toInput()
	if err != nil {
		fail("%v", err)
		return 2
	}
	list := []string{}
	for _, a := range strings.Split(*algorithms, ",") {
		if a = strings.TrimSpace(a); a != "" {
			list = append(list, a)
		}
	}
	if len(list) == 0 {
		list = []string{"ring-allreduce", "double-binary-tree", "nvls", "pat-allreduce"}
		if baseIn.CollectiveAlgorithm != "" {
			found := false
			for _, a := range list {
				if strings.EqualFold(a, baseIn.CollectiveAlgorithm) {
					found = true
					break
				}
			}
			if !found {
				list = append(list, baseIn.CollectiveAlgorithm)
			}
		}
	}
	type sweepRow struct {
		Algorithm     string  `json:"algorithm"`
		StepMs        float64 `json:"step_ms"`
		MFU           float64 `json:"mfu"`
		HFU           float64 `json:"hfu"`
		ExposedCommMs float64 `json:"exposed_comm_ms"`
		CollectiveNs  float64 `json:"collective_total_ns"`
		Collectives   int     `json:"collectives"`
	}
	rows := make([]sweepRow, 0, len(list))
	for _, algo := range list {
		in := baseIn
		in.CollectiveAlgorithm = algo
		res, err := sim.RunPipeline(in)
		if err != nil {
			fail("sweep %s failed: %v", algo, err)
			return 1
		}
		rows = append(rows, sweepRow{
			Algorithm: algo, StepMs: res.Metrics.TotalMs, MFU: res.Metrics.MFU,
			HFU: res.Metrics.HFU, ExposedCommMs: res.Metrics.ExposedCommMs,
			CollectiveNs: res.Summary.CollectiveTotalNs, Collectives: len(res.Collectives),
		})
	}
	sort.SliceStable(rows, func(i, j int) bool {
		if rows[i].StepMs != rows[j].StepMs {
			return rows[i].StepMs < rows[j].StepMs
		}
		return rows[i].MFU > rows[j].MFU
	})
	if *asJSON {
		payload := map[string]any{"preset": presetID, "topology": baseIn.TopologyName, "runs": rows, "best": rows[0]}
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		_ = enc.Encode(payload)
		return 0
	}
	printBanner("sweep")
	heading("Algorithm Pareto Sweep")
	fmt.Printf("  %-18s %s · %s\n\n", gray("Workload"), bold(presetID), cyan(baseIn.TopologyName))
	var table [][]string
	for i, r := range rows {
		label := r.Algorithm
		if i == 0 {
			label = lime("★ " + label)
		}
		table = append(table, []string{
			label, fmtMs(r.StepMs), fmtPct(r.MFU), fmtPct(r.HFU),
			fmtMs(r.ExposedCommMs), fmt.Sprintf("%.2f µs", r.CollectiveNs/1000),
			fmt.Sprintf("%d", r.Collectives),
		})
	}
	printTable([]string{"ALGORITHM", "STEP", "MFU", "HFU", "EXPOSED COMM", "COLLECTIVE", "COUNT"}, table)
	success("best algorithm: %s · MFU %s · step %s", lime(rows[0].Algorithm), lime(fmtPct(rows[0].MFU)), fmtMs(rows[0].StepMs))
	return 0
}

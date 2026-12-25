package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"sort"
	"strings"

	"github.com/cheranrajamanikam/shardcraft/internal/shardy"
	"github.com/cheranrajamanikam/shardcraft/internal/sim"
	"github.com/cheranrajamanikam/shardcraft/internal/workloads"
	"github.com/cheranrajamanikam/shardcraft/pkg/ir"
)

func init() {
	registerCommand("compile", "parse, auto-shard, synthesize collectives, and print IR diff", runCompile)
}

type runFlags struct {
	preset      string
	topology    string
	algo        string
	hardware    string
	chaos       string
	file        string
	source      string
	seed        uint64
	autoShard   bool
	noAutoShard bool
	frames      int
}

func addRunFlags(fs *flag.FlagSet, rf *runFlags) {
	fs.StringVar(&rf.preset, "preset", "llama-405b", "embedded workload preset id")
	fs.StringVar(&rf.topology, "topology", "", "topology preset (defaults to workload topology)")
	fs.StringVar(&rf.algo, "algo", "", "collective algorithm (defaults to workload algorithm)")
	fs.StringVar(&rf.hardware, "hardware", "", "hardware profile override (GB300, B200, Ironwood, ...)")
	fs.StringVar(&rf.chaos, "chaos", "", "chaos preset (thermal-throttle, moe-hot-expert, straggler, link-failure)")
	fs.StringVar(&rf.file, "file", "", "path to YAML, JSON, or MLIR workload source")
	fs.StringVar(&rf.source, "source", "", "inline YAML, JSON, or MLIR workload source")
	fs.Uint64Var(&rf.seed, "seed", 42, "deterministic simulation seed")
	fs.BoolVar(&rf.autoShard, "auto-shard", true, "enable Shardy auto-partitioning")
	fs.BoolVar(&rf.noAutoShard, "no-auto-shard", false, "disable auto-partitioning and use annotated shardings")
	fs.IntVar(&rf.frames, "frames", 24, "packet animation frames per collective")
}

func (rf *runFlags) toInput() (sim.PipelineInput, string, error) {
	source := rf.source
	if rf.file != "" {
		data, err := os.ReadFile(rf.file)
		if err != nil {
			return sim.PipelineInput{}, "", fmt.Errorf("read %s: %w", rf.file, err)
		}
		source = string(data)
	}
	topology := rf.topology
	algo := rf.algo
	presetID := ""
	if source == "" {
		p, ok := workloads.Get(rf.preset)
		if !ok {
			return sim.PipelineInput{}, "", fmt.Errorf("unknown workload preset %q (available: %s)", rf.preset, strings.Join(workloads.IDs(), ", "))
		}
		presetID = p.ID
		source = p.Source
		if topology == "" {
			topology = p.Topology
		}
		if algo == "" {
			algo = p.Algorithm
		}
	} else if rf.preset != "" {
		if p, ok := workloads.Get(rf.preset); ok {
			presetID = p.ID
			if topology == "" {
				topology = p.Topology
			}
			if algo == "" {
				algo = p.Algorithm
			}
		}
	}
	if topology == "" {
		topology = "NVL72"
	}
	return sim.PipelineInput{
		Source:              source,
		TopologyName:        topology,
		HardwareProfile:     rf.hardware,
		AutoShard:           rf.autoShard && !rf.noAutoShard,
		CollectiveAlgorithm: algo,
		ChaosPreset:         rf.chaos,
		Seed:                rf.seed,
	}, presetID, nil
}

func parseFlags(fs *flag.FlagSet, args []string) (int, bool) {
	fs.SetOutput(io.Discard)
	if err := fs.Parse(args); err != nil {
		if err == flag.ErrHelp {
			fs.SetOutput(os.Stdout)
			fs.Usage()
			return 0, false
		}
		fail("%v", err)
		return 2, false
	}
	return 0, true
}

func sortedTensorNames(sh map[string]ir.TensorSharding) []string {
	names := make([]string, 0, len(sh))
	for name := range sh {
		names = append(names, name)
	}
	sort.Strings(names)
	return names
}

func roundsOf(res *sim.PipelineResult) []shardy.RoundAudit {
	if res == nil || res.Partition == nil || res.Partition.Solver == nil {
		return nil
	}
	return res.Partition.Solver.Audit.Rounds
}

func runCompile(args []string) int {
	fs := flag.NewFlagSet("compile", flag.ContinueOnError)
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
		fail("compile failed: %v", err)
		return 1
	}
	if *asJSON {
		payload := map[string]any{
			"preset": presetID, "summary": res.Summary, "metrics": res.Metrics,
			"shardings": res.Partition.Shardings, "hbm": res.Partition.HBM,
			"collectives": res.Collectives, "synthesis": res.Synthesis,
			"rounds": roundsOf(res), "hardware": res.Hardware,
		}
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		_ = enc.Encode(payload)
		return 0
	}
	printBanner("compile")
	heading("Compile Summary")
	algo := in.CollectiveAlgorithm
	if algo == "" {
		algo = "auto-heuristic"
	}
	fmt.Printf("  %-14s %s\n", gray("Workload"), bold(res.Graph.Name))
	fmt.Printf("  %-14s %s (%s)\n", gray("Topology"), bold(res.Topology.Name), res.Hardware.Name)
	fmt.Printf("  %-14s %s · %d ranks · %d ops · %d tensors\n", gray("Mesh"), cyan(res.Summary.Mesh), res.Summary.Ranks, res.Summary.Ops, len(res.Graph.Tensors))
	fmt.Printf("  %-14s %s\n", gray("Algorithm"), violet(algo))
	converged := true
	iters := 0
	if res.Partition.Solver != nil {
		converged = res.Partition.Solver.Converged
		iters = res.Partition.Solver.Iterations
	}
	status := lime("converged")
	if !converged {
		status = crimson("not converged")
	}
	fmt.Printf("  %-14s %s · %d iterations · %d collectives synthesized\n", gray("Shardy solver"), status, iters, len(res.Collectives))

	heading("Performance")
	rows := [][]string{
		{"Step time", fmtMs(res.Metrics.TotalMs)},
		{"Compute", fmtMs(res.Metrics.ComputeMs)},
		{"Exposed comm", fmtMs(res.Metrics.ExposedCommMs)},
		{"MFU", lime(fmtPct(res.Metrics.MFU))},
		{"HFU", cyan(fmtPct(res.Metrics.HFU))},
		{"Peak HBM", fmt.Sprintf("%.2f / %.1f GB", res.Partition.HBM.PeakDeviceGB, res.Hardware.HBMGB)},
		{"OOM", fmt.Sprintf("%v", res.Partition.OOM)},
	}
	for _, r := range rows {
		fmt.Printf("  %-18s %s\n", gray(r[0]), bold(r[1]))
	}

	heading("Tensor Shardings")
	var srows [][]string
	for _, name := range sortedTensorNames(res.Partition.Shardings) {
		ts := res.Partition.Shardings[name]
		role := ""
		shape := ""
		if t, ok := res.Graph.Tensors[name]; ok && t != nil {
			role = string(t.Role)
			shape = t.Shape.String()
		}
		axes := []string{}
		for dim := range ts.Dims {
			names := ts.AxisNames(dim)
			if len(names) == 0 {
				axes = append(axes, fmt.Sprintf("d%d:·", dim))
			} else {
				axes = append(axes, fmt.Sprintf("d%d:%s", dim, strings.Join(names, "+")))
			}
		}
		unred := strings.Join(ts.UnreducedNames(), ",")
		if unred == "" {
			unred = "—"
		}
		srows = append(srows, []string{name, role, shape, strings.Join(axes, " "), unred})
	}
	printTable([]string{"TENSOR", "ROLE", "SHAPE", "DIM SHARDING", "UNREDUCED"}, srows)

	heading("Synthesized Collectives")
	var crows [][]string
	for i, pc := range res.Collectives {
		algo := ""
		if pc.Plan != nil {
			algo = pc.Plan.Algorithm
		}
		axis := pc.Synthetic.Axis
		if axis == "" && len(pc.Synthetic.Axes) > 0 {
			axis = strings.Join(pc.Synthetic.Axes, "+")
		}
		if axis == "" {
			axis = "all"
		}
		dur := "—"
		if pc.Sim != nil {
			dur = fmt.Sprintf("%.2f µs", pc.Sim.DurationNs/1000)
		}
		crows = append(crows, []string{
			fmt.Sprintf("%d", i+1), pc.Op.ID, string(pc.Op.Kind), pc.Synthetic.Tensor,
			axis, algo, fmtBytes(pc.Op.Bytes), dur,
		})
	}
	if len(crows) == 0 {
		warn("no collectives synthesized (replicated or fully local graph)")
	} else {
		printTable([]string{"#", "COLLECTIVE", "KIND", "TENSOR", "AXIS", "ALGO", "BYTES", "SIM"}, crows)
	}

	rounds := roundsOf(res)
	if len(rounds) > 0 {
		heading("Priority Rounds")
		var rrows [][]string
		for _, rd := range rounds {
			axes := strings.Join(rd.Axes, ",")
			if axes == "" {
				axes = "—"
			}
			rrows = append(rrows, []string{
				string(rd.Round), fmt.Sprintf("%d", rd.Priority), axes,
				fmt.Sprintf("%d", rd.Iterations), fmt.Sprintf("%d", rd.ForwardChanges+rd.BackwardChanges+rd.GroupChanges),
				fmt.Sprintf("%v", rd.Converged),
			})
		}
		printTable([]string{"ROUND", "PRIO", "AXES", "ITERS", "CHANGES", "CONVERGED"}, rrows)
	}
	success("compile complete · MFU %s · step %s", lime(fmtPct(res.Metrics.MFU)), fmtMs(res.Metrics.TotalMs))
	return 0
}

package main

import (
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"

	"github.com/cheranrajamanikam/shardcraft/internal/scheduler"
	"github.com/cheranrajamanikam/shardcraft/internal/sim"
)

func init() {
	registerCommand("trace", "export a Perfetto/Chrome Trace JSON file for a workload", runTrace)
}

func resolveTracePath(out string) string {
	if out == "" {
		return "trace.json"
	}
	if runtime.GOOS == "windows" && strings.HasPrefix(out, "/tmp/") {
		// Prefer the literal path (C:\tmp\...) when creatable; otherwise fall
		// back to the OS temp directory so the smoke test always succeeds.
		literal := filepath.Clean(out)
		if err := os.MkdirAll(filepath.Dir(literal), 0o755); err == nil {
			return literal
		}
		return filepath.Join(os.TempDir(), strings.TrimPrefix(out, "/tmp/"))
	}
	return out
}

func runTrace(args []string) int {
	fs := flag.NewFlagSet("trace", flag.ContinueOnError)
	var rf runFlags
	addRunFlags(fs, &rf)
	out := fs.String("out", "trace.json", "output path for Perfetto Chrome Trace JSON")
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
		fail("trace simulation failed: %v", err)
		return 1
	}
	path := resolveTracePath(*out)
	if dir := filepath.Dir(path); dir != "." && dir != "" {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			fail("create output directory %s: %v", dir, err)
			return 1
		}
	}
	if err := os.WriteFile(path, res.Perfetto, 0o644); err != nil {
		fail("write trace %s: %v", path, err)
		return 1
	}
	events := 0
	if trace, perr := scheduler.ParsePerfettoTrace(res.Perfetto); perr == nil && trace != nil {
		events = len(trace.TraceEvents)
	}
	abs, aerr := filepath.Abs(path)
	if aerr != nil {
		abs = path
	}
	printBanner("trace")
	heading("Perfetto Trace Export")
	fmt.Printf("  %-18s %s\n", gray("Workload"), bold(presetID))
	fmt.Printf("  %-18s %s · %s\n", gray("Topology"), bold(res.Topology.Name), res.Summary.Mesh)
	fmt.Printf("  %-18s %s\n", gray("Output"), cyan(abs))
	fmt.Printf("  %-18s %s (%d events)\n", gray("Trace"), fmtBytes(float64(len(res.Perfetto))), events)
	fmt.Printf("  %-18s %s\n", gray("MFU / step"), lime(fmtPct(res.Metrics.MFU))+" · "+fmtMs(res.Metrics.TotalMs))
	fmt.Println()
	fmt.Println(gray("  Inspect at https://ui.perfetto.dev — open the exported JSON file."))
	success("trace written to %s", cyan(abs))
	return 0
}

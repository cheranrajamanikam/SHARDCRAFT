package main

import (
	"fmt"
	"os"
	"sort"
	"strings"
	"text/tabwriter"
)

const cliVersion = "1.0.0"

const (
	ansiReset   = "\x1b[0m"
	ansiBold    = "\x1b[1m"
	ansiDim     = "\x1b[2m"
	ansiCrimson = "\x1b[38;5;204m"
	ansiLime    = "\x1b[38;5;154m"
	ansiCyan    = "\x1b[38;5;80m"
	ansiAmber   = "\x1b[38;5;214m"
	ansiViolet  = "\x1b[38;5;141m"
	ansiGray    = "\x1b[38;5;245m"
)

var colorOn = detectColor()

func detectColor() bool {
	if os.Getenv("NO_COLOR") != "" || os.Getenv("TERM") == "dumb" || os.Getenv("SHARDCRAFT_COLOR") == "0" {
		return false
	}
	fi, err := os.Stdout.Stat()
	if err != nil {
		return false
	}
	return fi.Mode()&os.ModeCharDevice != 0
}

func colorize(code, s string) string {
	if !colorOn {
		return s
	}
	return code + s + ansiReset
}

func bold(s string) string    { return colorize(ansiBold, s) }
func dim(s string) string     { return colorize(ansiDim, s) }
func crimson(s string) string { return colorize(ansiCrimson, s) }
func lime(s string) string    { return colorize(ansiLime, s) }
func cyan(s string) string    { return colorize(ansiCyan, s) }
func amber(s string) string   { return colorize(ansiAmber, s) }
func violet(s string) string  { return colorize(ansiViolet, s) }
func gray(s string) string    { return colorize(ansiGray, s) }

func heading(s string) {
	fmt.Printf("\n%s %s\n", crimson("◆"), bold(s))
	fmt.Println(gray(strings.Repeat("─", 64)))
}

func success(format string, args ...any) {
	fmt.Printf("%s %s\n", lime("✓"), fmt.Sprintf(format, args...))
}

func warn(format string, args ...any) {
	fmt.Printf("%s %s\n", amber("!"), fmt.Sprintf(format, args...))
}

func fail(format string, args ...any) {
	fmt.Fprintf(os.Stderr, "%s %s\n", crimson("✗"), fmt.Sprintf(format, args...))
}

func printBanner(subtitle string) {
	art := []string{
		"███████╗██╗  ██╗ █████╗ ██████╗ ██████╗  ██████╗██████╗  █████╗ ███████╗████████╗",
		"██╔════╝██║  ██║██╔══██╗██╔══██╗██╔══██╗██╔════╝██╔══██╗██╔══██╗██╔════╝╚══██╔══╝",
		"███████╗███████║███████║██████╔╝██████╔╝██║     ██████╔╝███████║█████╗     ██║   ",
		"╚════██║██╔══██║██╔══██║██╔══██╗██╔══██╗██║     ██╔══██╗██╔══██║██╔══╝     ██║   ",
		"███████║██║  ██║██║  ██║██║  ██║██║  ██║╚██████╗██║  ██║██║  ██║██║        ██║   ",
		"╚══════╝╚═╝  ╚═╝╚═╝  ╚═╝╚═╝  ╚═╝╚═╝  ╚═╝ ╚═════╝╚═╝  ╚═╝╚═╝  ╚═╝╚═╝        ╚═╝   ",
	}
	fmt.Println()
	for _, line := range art {
		fmt.Println(crimson(line))
	}
	if subtitle != "" {
		fmt.Printf("  %s  %s\n", lime("SPMD Tensor-Sharding Compiler · 3D Collective Simulator"), gray("v"+cliVersion+" · "+subtitle))
	}
	fmt.Println()
}

func printTable(headers []string, rows [][]string) {
	tw := tabwriter.NewWriter(os.Stdout, 0, 4, 2, ' ', 0)
	fmt.Fprintln(tw, bold(strings.Join(headers, "\t")))
	fmt.Fprintln(tw, gray(strings.Repeat("─", 6)))
	for _, r := range rows {
		fmt.Fprintln(tw, strings.Join(r, "\t"))
	}
	_ = tw.Flush()
}

func fmtPct(v float64) string {
	return fmt.Sprintf("%.2f%%", v*100)
}

func fmtMs(v float64) string {
	return fmt.Sprintf("%.4f ms", v)
}

func fmtBytes(v float64) string {
	switch {
	case v >= 1<<30:
		return fmt.Sprintf("%.2f GiB", v/float64(1<<30))
	case v >= 1<<20:
		return fmt.Sprintf("%.2f MiB", v/float64(1<<20))
	case v >= 1<<10:
		return fmt.Sprintf("%.2f KiB", v/float64(1<<10))
	default:
		return fmt.Sprintf("%.0f B", v)
	}
}

func usage() {
	fmt.Printf("%s %s — SPMD tensor-sharding compiler & 3D collective simulator\n\n", crimson("SHARDCRAFT"), gray("v"+cliVersion))
	fmt.Println(bold("USAGE"))
	fmt.Println("  shardcraft <command> [flags]")
	fmt.Println()
	fmt.Println(bold("COMMANDS"))
	names := make([]string, 0, len(commands))
	for name := range commands {
		names = append(names, name)
	}
	sort.Strings(names)
	tw := tabwriter.NewWriter(os.Stdout, 0, 4, 2, ' ', 0)
	for _, name := range names {
		cmd := commands[name]
		fmt.Fprintf(tw, "  %s\t%s\n", lime(name), cmd.summary)
	}
	fmt.Fprintf(tw, "  %s\t%s\n", lime("version"), "print version")
	fmt.Fprintf(tw, "  %s\t%s\n", lime("help"), "show this help")
	_ = tw.Flush()
	fmt.Println()
	fmt.Println(bold("EXAMPLES"))
	fmt.Println(gray("  shardcraft serve --addr :8080"))
	fmt.Println(gray("  shardcraft simulate --preset deepseek-moe --topology nvl72 --algo pat"))
	fmt.Println(gray("  shardcraft trace --preset llama-405b --out /tmp/trace.json"))
	fmt.Println()
}

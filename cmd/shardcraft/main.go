// Command shardcraft is the SHARDCRAFT CLI: compile, simulate, sweep, chaos
// test, trace export, benchmark, and serve the studio API.
package main

import (
	"fmt"
	"os"
)

type command struct {
	name    string
	summary string
	run     func(args []string) int
}

var commands = map[string]command{}

func registerCommand(name, summary string, run func(args []string) int) {
	commands[name] = command{name: name, summary: summary, run: run}
}

func main() {
	os.Exit(runCLI(os.Args[1:]))
}

func runCLI(args []string) int {
	if len(args) == 0 {
		printBanner("")
		usage()
		return 0
	}
	switch args[0] {
	case "help", "-h", "--help":
		usage()
		return 0
	case "version", "-v", "--version":
		fmt.Printf("shardcraft %s\n", cliVersion)
		return 0
	}
	cmd, ok := commands[args[0]]
	if !ok {
		fail("unknown command %q", args[0])
		fmt.Fprintln(os.Stderr, "Run `shardcraft help` to see available commands.")
		return 2
	}
	return cmd.run(args[1:])
}

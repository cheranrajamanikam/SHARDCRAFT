package main

import (
	"context"
	"flag"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/cheranrajamanikam/shardcraft/internal/api"
)

func init() {
	registerCommand("serve", "launch the REST/WebSocket API and studio server", runServe)
}

func runServe(args []string) int {
	fs := flag.NewFlagSet("serve", flag.ContinueOnError)
	addr := fs.String("addr", ":8080", "listen address")
	noCORS := fs.Bool("no-cors", false, "disable CORS headers")
	noGzip := fs.Bool("no-gzip", false, "disable gzip compression")
	if code, ok := parseFlags(fs, args); !ok {
		return code
	}
	cfg := api.DefaultConfig()
	cfg.Addr = *addr
	cfg.EnableCORS = !*noCORS
	cfg.EnableGzip = !*noGzip
	srv := api.NewServer(cfg)

	printBanner("serve")
	heading("SHARDCRAFT API Server")
	success("listening on %s", bold("http://localhost"+normalizeAddr(*addr)))
	printTable([]string{"ENDPOINT", "METHOD", "DESCRIPTION"}, [][]string{
		{"/", "GET", "landing page & 3D studio (when web/dist is embedded)"},
		{"/healthz", "GET", "health probe"},
		{"/api/v1/presets", "GET", "12 flagship workload presets"},
		{"/api/v1/topologies", "GET", "topology catalog and hardware profiles"},
		{"/api/v1/compile", "POST", "Shardy parse + solve + collective synthesis"},
		{"/api/v1/simulate", "POST", "full simulation with Gantt, links, and 3D packets"},
		{"/api/v1/sweep", "POST", "multi-algorithm and axis Pareto sweep"},
		{"/api/v1/chaos", "POST", "fault injection before/after comparison"},
		{"/api/v1/export/perfetto", "GET/POST", "Chrome Trace JSON export"},
		{"/api/v1/export/scorecard", "GET/POST", "Markdown architecture scorecard"},
		{"/ws/sim", "WS", "live packet telemetry and chaos updates"},
	})
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	go func() {
		<-ctx.Done()
		shutdownCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_ = srv.Shutdown(shutdownCtx)
	}()
	if err := srv.ListenAndServe(); err != nil {
		fail("server error: %v", err)
		return 1
	}
	success("server stopped cleanly")
	return 0
}

func normalizeAddr(addr string) string {
	if len(addr) > 0 && addr[0] == ':' {
		return "127.0.0.1" + addr
	}
	return addr
}

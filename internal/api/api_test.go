package api

import (
	"bytes"
	"compress/gzip"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/gorilla/websocket"

	"github.com/cheranrajamanikam/shardcraft/internal/scheduler"
)

func newTestServer(t *testing.T) (*httptest.Server, *Server) {
	t.Helper()
	cfg := DefaultConfig()
	cfg.Addr = "127.0.0.1:0"
	srv := NewServer(cfg)
	ts := httptest.NewServer(srv.Handler())
	t.Cleanup(func() {
		ts.Close()
		_ = srv.Shutdown(context.Background())
	})
	return ts, srv
}

func doRequest(t *testing.T, method, url string, body any) (*http.Response, []byte) {
	t.Helper()
	var rdr io.Reader
	if body != nil {
		switch v := body.(type) {
		case string:
			rdr = strings.NewReader(v)
		case []byte:
			rdr = bytes.NewReader(v)
		default:
			data, err := json.Marshal(v)
			if err != nil {
				t.Fatalf("marshal request: %v", err)
			}
			rdr = bytes.NewReader(data)
		}
	}
	req, err := http.NewRequest(method, url, rdr)
	if err != nil {
		t.Fatalf("new request: %v", err)
	}
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("%s %s: %v", method, url, err)
	}
	defer resp.Body.Close()
	data, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatalf("read body: %v", err)
	}
	return resp, data
}

func decodeMap(t *testing.T, data []byte) map[string]any {
	t.Helper()
	var out map[string]any
	if err := json.Unmarshal(data, &out); err != nil {
		t.Fatalf("invalid JSON response: %v\n%s", err, string(data))
	}
	return out
}

func TestHealthCORSGzipAndStructuredErrors(t *testing.T) {
	ts, _ := newTestServer(t)

	resp, data := doRequest(t, http.MethodGet, ts.URL+"/healthz", nil)
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("health status = %d", resp.StatusCode)
	}
	health := decodeMap(t, data)
	if health["status"] != "ok" || health["service"] != "shardcraft-api" {
		t.Fatalf("unexpected health: %v", health)
	}
	if resp.Header.Get("Access-Control-Allow-Origin") == "" {
		t.Fatal("missing CORS header")
	}

	// Preflight.
	req, _ := http.NewRequest(http.MethodOptions, ts.URL+"/api/v1/presets", nil)
	req.Header.Set("Origin", "http://localhost:5173")
	pre, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("preflight: %v", err)
	}
	pre.Body.Close()
	if pre.StatusCode != http.StatusNoContent || pre.Header.Get("Access-Control-Allow-Methods") == "" {
		t.Fatalf("bad preflight: status=%d headers=%v", pre.StatusCode, pre.Header)
	}

	// Unknown route returns structured JSON 404.
	resp, data = doRequest(t, http.MethodGet, ts.URL+"/api/v1/nope", nil)
	if resp.StatusCode != http.StatusNotFound {
		t.Fatalf("404 status = %d", resp.StatusCode)
	}
	nf := decodeMap(t, data)
	errObj, _ := nf["error"].(map[string]any)
	if errObj["code"] != "not_found" {
		t.Fatalf("unexpected 404 payload: %s", data)
	}

	// Invalid JSON returns structured 400.
	resp, data = doRequest(t, http.MethodPost, ts.URL+"/api/v1/compile", "{not-json")
	if resp.StatusCode != http.StatusBadRequest {
		t.Fatalf("bad JSON status = %d", resp.StatusCode)
	}
	bad := decodeMap(t, data)
	if e, _ := bad["error"].(map[string]any); e["code"] != "invalid_request" {
		t.Fatalf("unexpected 400 payload: %s", data)
	}

	// Unknown preset maps to 400 on compile.
	resp, data = doRequest(t, http.MethodPost, ts.URL+"/api/v1/compile", map[string]any{"preset": "missing"})
	if resp.StatusCode != http.StatusBadRequest {
		t.Fatalf("unknown preset status = %d body=%s", resp.StatusCode, data)
	}

	// Gzip negotiation with raw transport (disable automatic decompression).
	client := &http.Client{Transport: &http.Transport{DisableCompression: true}}
	req, _ = http.NewRequest(http.MethodGet, ts.URL+"/api/v1/presets", nil)
	req.Header.Set("Accept-Encoding", "gzip")
	gresp, err := client.Do(req)
	if err != nil {
		t.Fatalf("gzip request: %v", err)
	}
	defer gresp.Body.Close()
	if gresp.Header.Get("Content-Encoding") != "gzip" {
		t.Fatalf("expected gzip Content-Encoding, got %q", gresp.Header.Get("Content-Encoding"))
	}
	zr, err := gzip.NewReader(gresp.Body)
	if err != nil {
		t.Fatalf("gzip reader: %v", err)
	}
	raw, err := io.ReadAll(zr)
	zr.Close()
	if err != nil {
		t.Fatalf("read gzip: %v", err)
	}
	if got := decodeMap(t, raw)["count"]; got != float64(12) {
		t.Fatalf("gzip presets count = %v, want 12", got)
	}
}

func TestCatalogEndpoints(t *testing.T) {
	ts, _ := newTestServer(t)

	resp, data := doRequest(t, http.MethodGet, ts.URL+"/api/v1/presets", nil)
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("presets status = %d", resp.StatusCode)
	}
	presets := decodeMap(t, data)
	if presets["count"] != float64(12) {
		t.Fatalf("preset count = %v", presets["count"])
	}
	list, _ := presets["presets"].([]any)
	if len(list) != 12 {
		t.Fatalf("presets len = %d", len(list))
	}
	first := list[0].(map[string]any)
	if first["id"] != "llama-405b" {
		t.Fatalf("first preset = %v", first["id"])
	}

	resp, data = doRequest(t, http.MethodGet, ts.URL+"/api/v1/presets/deepseek-v3", nil)
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("preset detail status = %d body=%s", resp.StatusCode, data)
	}
	detail := decodeMap(t, data)["preset"].(map[string]any)
	if detail["id"] != "deepseek-moe" || !strings.Contains(detail["source"].(string), "moe_router") {
		t.Fatalf("unexpected preset detail: %v", detail["id"])
	}
	resp, data = doRequest(t, http.MethodGet, ts.URL+"/api/v1/presets/nope", nil)
	if resp.StatusCode != http.StatusNotFound {
		t.Fatalf("missing preset status = %d body=%s", resp.StatusCode, data)
	}

	resp, data = doRequest(t, http.MethodGet, ts.URL+"/api/v1/topologies", nil)
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("topologies status = %d", resp.StatusCode)
	}
	topos := decodeMap(t, data)
	if topos["count"] != float64(7) {
		t.Fatalf("topology count = %v, want 7 (6 presets + Ironwood-256)", topos["count"])
	}
	resp, data = doRequest(t, http.MethodGet, ts.URL+"/api/v1/topologies/nvl72?metrics=0", nil)
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("topology detail status = %d body=%s", resp.StatusCode, data)
	}
	topo := decodeMap(t, data)
	if topo["devices"] != float64(72) || topo["topology"] == nil {
		t.Fatalf("unexpected topology detail: devices=%v", topo["devices"])
	}
	resp, data = doRequest(t, http.MethodGet, ts.URL+"/api/v1/topologies/unknown", nil)
	if resp.StatusCode != http.StatusNotFound {
		t.Fatalf("unknown topology status = %d", resp.StatusCode)
	}
	resp, data = doRequest(t, http.MethodGet, ts.URL+"/api/v1/topologies/ironwood-256?metrics=0", nil)
	if resp.StatusCode != http.StatusOK || decodeMap(t, data)["devices"] != float64(256) {
		t.Fatalf("ironwood-256 topology failed: %s", data)
	}

	resp, data = doRequest(t, http.MethodGet, ts.URL+"/api/v1/algorithms", nil)
	if resp.StatusCode != http.StatusOK || decodeMap(t, data)["count"].(float64) < 10 {
		t.Fatalf("algorithms endpoint failed: %s", data)
	}
	resp, data = doRequest(t, http.MethodGet, ts.URL+"/api/v1/chaos/presets", nil)
	if resp.StatusCode != http.StatusOK || decodeMap(t, data)["count"] != float64(4) {
		t.Fatalf("chaos presets endpoint failed: %s", data)
	}
	resp, data = doRequest(t, http.MethodGet, ts.URL+"/api/v1/hardware", nil)
	if resp.StatusCode != http.StatusOK || decodeMap(t, data)["count"] != float64(5) {
		t.Fatalf("hardware endpoint failed: %s", data)
	}
}

func TestCompileSimulateSweepChaosAndExports(t *testing.T) {
	ts, _ := newTestServer(t)

	// Compile.
	resp, data := doRequest(t, http.MethodPost, ts.URL+"/api/v1/compile", map[string]any{
		"preset": "deepseek-moe", "topology": "nvl72", "algo": "pat", "seed": 7,
	})
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("compile status = %d body=%s", resp.StatusCode, data)
	}
	comp := decodeMap(t, data)
	if comp["graph"] == nil || comp["partition"] == nil || comp["synthesis"] == nil {
		t.Fatalf("compile missing artifacts: %v", comp)
	}
	mesh := comp["mesh"].(map[string]any)
	if mesh["name"] != "deepseek-ep" {
		t.Fatalf("compile mesh = %v", mesh)
	}
	diff := comp["ir_diff"].(map[string]any)
	if diff["total_tensors"].(float64) <= 0 {
		t.Fatalf("compile ir_diff empty: %v", diff)
	}
	if len(comp["rounds"].([]any)) == 0 {
		t.Fatal("compile rounds missing")
	}
	summary := comp["summary"].(map[string]any)
	if summary["ranks"] != float64(8) || summary["collectives"].(float64) <= 0 {
		t.Fatalf("compile summary unexpected: %v", summary)
	}

	// Simulate with packets, gantt, links.
	resp, data = doRequest(t, http.MethodPost, ts.URL+"/api/v1/simulate", map[string]any{
		"preset": "deepseek-moe", "topology": "nvl72", "algo": "pat", "frames": 3, "seed": 11,
	})
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("simulate status = %d body=%s", resp.StatusCode, data)
	}
	simResp := decodeMap(t, data)
	if simResp["summary"] == nil || simResp["metrics"] == nil || simResp["gantt"] == nil {
		t.Fatalf("simulate missing core sections: %v", simResp)
	}
	links, _ := simResp["links"].([]any)
	if len(links) == 0 {
		t.Fatal("simulate links empty")
	}
	packets, _ := simResp["packets"].([]any)
	if len(packets) == 0 {
		t.Fatal("simulate packets empty")
	}
	track := packets[0].(map[string]any)
	if frames, _ := track["frames"].([]any); len(frames) == 0 {
		t.Fatalf("simulate packet track has no frames: %v", track)
	}
	topo := simResp["topology"].(map[string]any)
	if len(topo["links"].([]any)) == 0 {
		t.Fatal("simulate topology links empty")
	}
	if simResp["telemetry_summary"] == nil || len(simResp["utilization_series"].([]any)) == 0 {
		t.Fatal("simulate telemetry missing")
	}
	summary = simResp["summary"].(map[string]any)
	if mfu := summary["mfu"].(float64); mfu < 0 || mfu > 1 {
		t.Fatalf("MFU out of range: %v", mfu)
	}

	// Sweep.
	resp, data = doRequest(t, http.MethodPost, ts.URL+"/api/v1/sweep", map[string]any{
		"preset": "deepseek-moe", "topology": "nvl72", "algorithms": []string{"pat", "ring"},
		"seed": 5,
	})
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("sweep status = %d body=%s", resp.StatusCode, data)
	}
	sweep := decodeMap(t, data)
	if runs, _ := sweep["runs"].([]any); len(runs) != 2 {
		t.Fatalf("sweep runs = %v", sweep["runs"])
	}
	if len(sweep["pareto"].([]any)) < 2 || sweep["best"] == nil || sweep["what_if"] == nil {
		t.Fatalf("sweep payload incomplete: %v", sweep)
	}

	// Chaos with custom link throttle + straggler faults.
	resp, data = doRequest(t, http.MethodPost, ts.URL+"/api/v1/chaos", map[string]any{
		"preset": "llama-405b", "topology": "nvl72", "seed": 9,
		"faults": []map[string]any{
			{"id": "slow-0", "kind": "slow_rank", "rank": 0, "factor": 2.0, "delay_ns": 500},
			{"id": "throttle-0", "kind": "link_throttle", "target": "missing-link", "factor": 0.5},
		},
	})
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("chaos status = %d body=%s", resp.StatusCode, data)
	}
	chaos := decodeMap(t, data)
	faults := chaos["faults"].([]any)
	if len(faults) != 2 {
		t.Fatalf("chaos faults = %v", faults)
	}
	if chaos["baseline"] == nil || chaos["chaos"] == nil || chaos["diff"] == nil || chaos["barrier"] == nil {
		t.Fatalf("chaos payload incomplete: %v", chaos)
	}
	if chaos["chaos"].(map[string]any)["chaos_faults"] != float64(2) {
		t.Fatalf("chaos faults not reflected in summary: %v", chaos["chaos"])
	}

	// Exports: Perfetto JSON + scorecard Markdown.
	resp, data = doRequest(t, http.MethodGet, ts.URL+"/api/v1/export/perfetto?preset=llama-405b&topology=nvl72&algo=pat&seed=3", nil)
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("perfetto export status = %d body=%s", resp.StatusCode, data)
	}
	if !strings.Contains(resp.Header.Get("Content-Disposition"), "attachment") {
		t.Fatalf("perfetto missing attachment header: %v", resp.Header)
	}
	trace, err := scheduler.ParsePerfettoTrace(data)
	if err != nil || len(trace.TraceEvents) == 0 {
		t.Fatalf("invalid Perfetto trace: %v", err)
	}
	resp, data = doRequest(t, http.MethodPost, ts.URL+"/api/v1/export/scorecard", map[string]any{
		"preset": "llama-405b", "topology": "nvl72", "algo": "pat", "seed": 3,
	})
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("scorecard export status = %d body=%s", resp.StatusCode, data)
	}
	if !strings.Contains(resp.Header.Get("Content-Type"), "text/markdown") ||
		!strings.Contains(string(data), "MFU") || !strings.Contains(string(data), "# ") {
		t.Fatalf("invalid scorecard export: %s", data)
	}
}

func wsReadJSON(t *testing.T, conn *websocket.Conn, timeout time.Duration) map[string]any {
	t.Helper()
	_ = conn.SetReadDeadline(time.Now().Add(timeout))
	_, data, err := conn.ReadMessage()
	if err != nil {
		t.Fatalf("ws read: %v", err)
	}
	var msg map[string]any
	if err := json.Unmarshal(data, &msg); err != nil {
		t.Fatalf("ws invalid JSON: %v\n%s", err, data)
	}
	return msg
}

func wsWriteJSON(t *testing.T, conn *websocket.Conn, v any) {
	t.Helper()
	if err := conn.WriteJSON(v); err != nil {
		t.Fatalf("ws write: %v", err)
	}
}

func TestWebSocketStreamingBroadcastAndRace(t *testing.T) {
	ts, _ := newTestServer(t)
	wsURL := "ws" + strings.TrimPrefix(ts.URL, "http") + "/ws/sim"

	c1, _, err := websocket.DefaultDialer.Dial(wsURL, nil)
	if err != nil {
		t.Fatalf("dial c1: %v", err)
	}
	defer c1.Close()
	c2, _, err := websocket.DefaultDialer.Dial(wsURL, nil)
	if err != nil {
		t.Fatalf("dial c2: %v", err)
	}
	defer c2.Close()

	if hello := wsReadJSON(t, c1, 5*time.Second); hello["type"] != "hello" {
		t.Fatalf("c1 hello = %v", hello)
	}
	if hello := wsReadJSON(t, c2, 5*time.Second); hello["type"] != "hello" {
		t.Fatalf("c2 hello = %v", hello)
	}

	wsWriteJSON(t, c1, map[string]any{"type": "ping", "message": "abc"})
	if pong := wsReadJSON(t, c1, 5*time.Second); pong["type"] != "pong" || pong["message"] != "abc" {
		t.Fatalf("pong = %v", pong)
	}
	wsWriteJSON(t, c2, map[string]any{"type": "ping"})
	if pong := wsReadJSON(t, c2, 5*time.Second); pong["type"] != "pong" {
		t.Fatalf("c2 pong = %v", pong)
	}

	// Streaming run on c1.
	wsWriteJSON(t, c1, map[string]any{
		"type": "run", "preset": "deepseek-moe", "topology": "nvl72", "algo": "pat", "frames": 2, "seed": 4,
	})
	sawStart, sawSummary, sawTelemetry, sawComplete := false, false, false, false
	packets := 0
	deadline := time.Now().Add(15 * time.Second)
	for time.Now().Before(deadline) {
		msg := wsReadJSON(t, c1, 10*time.Second)
		switch msg["type"] {
		case "start":
			sawStart = true
		case "summary":
			sawSummary = true
		case "packet":
			packets++
		case "telemetry":
			sawTelemetry = true
		case "complete":
			sawComplete = true
		case "error":
			t.Fatalf("ws run error: %v", msg)
		}
		if sawComplete {
			break
		}
	}
	if !sawStart || !sawSummary || !sawTelemetry || !sawComplete || packets == 0 {
		t.Fatalf("incomplete ws stream: start=%v summary=%v telemetry=%v complete=%v packets=%d",
			sawStart, sawSummary, sawTelemetry, sawComplete, packets)
	}

	// Chaos run on c1 should broadcast to c2.
	wsWriteJSON(t, c1, map[string]any{
		"type": "chaos", "preset": "deepseek-moe", "topology": "nvl72", "algo": "pat",
		"chaos_preset": "straggler", "frames": 1, "seed": 4,
	})
	sawChaosUpdate := false
	for time.Now().Before(deadline) {
		msg := wsReadJSON(t, c1, 10*time.Second)
		if msg["type"] == "chaos_update" {
			sawChaosUpdate = true
		}
		if msg["type"] == "complete" {
			break
		}
	}
	if !sawChaosUpdate {
		t.Fatal("c1 did not receive chaos_update")
	}
	sawBroadcast := false
	for time.Now().Before(deadline) {
		msg := wsReadJSON(t, c2, 10*time.Second)
		if msg["type"] == "chaos_broadcast" {
			sawBroadcast = true
			break
		}
	}
	if !sawBroadcast {
		t.Fatal("c2 did not receive chaos_broadcast")
	}

	// Error paths.
	wsWriteJSON(t, c1, map[string]any{"type": "run", "preset": "does-not-exist"})
	if msg := wsReadJSON(t, c1, 5*time.Second); msg["type"] != "error" {
		t.Fatalf("expected error for unknown preset, got %v", msg)
	}
	if err := c1.WriteMessage(websocket.TextMessage, []byte("{bad")); err != nil {
		t.Fatalf("write malformed: %v", err)
	}
	if msg := wsReadJSON(t, c1, 5*time.Second); msg["type"] != "error" {
		t.Fatalf("expected error for malformed message, got %v", msg)
	}
}

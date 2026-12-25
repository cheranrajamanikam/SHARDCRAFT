package api

import (
	"encoding/json"
	"net/http"
	"sync"
	"time"

	"github.com/gorilla/websocket"

	"github.com/cheranrajamanikam/shardcraft/internal/sim"
)

const (
	wsWriteWait  = 10 * time.Second
	wsPongWait   = 120 * time.Second
	wsPingPeriod = 30 * time.Second
	wsMaxMessage = 1 << 20
)

func init() {
	routeRegistrars = append(routeRegistrars, registerWSRoutes)
}

func registerWSRoutes(mux *http.ServeMux, s *Server) {
	mux.HandleFunc("GET /ws/sim", s.handleWS)
}

var wsUpgrader = websocket.Upgrader{
	ReadBufferSize:  4096,
	WriteBufferSize: 4096,
	CheckOrigin:     func(r *http.Request) bool { return true },
}

// Hub fans out WebSocket telemetry and chaos updates to connected clients.
type Hub struct {
	mu      sync.RWMutex
	clients map[*wsClient]struct{}
	done    chan struct{}
	once    sync.Once
}

func newHub() *Hub {
	return &Hub{clients: map[*wsClient]struct{}{}, done: make(chan struct{})}
}

type wsClient struct {
	hub  *Hub
	conn *websocket.Conn
	send chan []byte
}

func (h *Hub) register(c *wsClient) bool {
	h.mu.Lock()
	defer h.mu.Unlock()
	select {
	case <-h.done:
		return false
	default:
	}
	h.clients[c] = struct{}{}
	return true
}

func (h *Hub) unregister(c *wsClient) {
	h.mu.Lock()
	defer h.mu.Unlock()
	if _, ok := h.clients[c]; ok {
		delete(h.clients, c)
		close(c.send)
	}
}

func (h *Hub) BroadcastJSON(v any) {
	data, err := json.Marshal(v)
	if err != nil {
		return
	}
	h.mu.RLock()
	defer h.mu.RUnlock()
	select {
	case <-h.done:
		return
	default:
	}
	for c := range h.clients {
		select {
		case c.send <- data:
		default:
		}
	}
}

func (h *Hub) ClientCount() int {
	h.mu.RLock()
	defer h.mu.RUnlock()
	return len(h.clients)
}

func (h *Hub) Close() {
	h.once.Do(func() {
		close(h.done)
		h.mu.Lock()
		for c := range h.clients {
			delete(h.clients, c)
			close(c.send)
		}
		h.mu.Unlock()
	})
}

func (c *wsClient) enqueue(data []byte) bool {
	select {
	case c.send <- data:
		return true
	case <-c.hub.done:
		return false
	}
}

func (c *wsClient) sendJSON(v any) bool {
	data, err := json.Marshal(v)
	if err != nil {
		return false
	}
	return c.enqueue(data)
}

func (c *wsClient) writePump() {
	ticker := time.NewTicker(wsPingPeriod)
	defer func() {
		ticker.Stop()
		_ = c.conn.Close()
	}()
	for {
		select {
		case msg, ok := <-c.send:
			if !ok {
				_ = c.conn.SetWriteDeadline(time.Now().Add(wsWriteWait))
				_ = c.conn.WriteMessage(websocket.CloseMessage, []byte{})
				return
			}
			_ = c.conn.SetWriteDeadline(time.Now().Add(wsWriteWait))
			if err := c.conn.WriteMessage(websocket.TextMessage, msg); err != nil {
				return
			}
		case <-ticker.C:
			_ = c.conn.SetWriteDeadline(time.Now().Add(wsWriteWait))
			if err := c.conn.WriteMessage(websocket.PingMessage, nil); err != nil {
				return
			}
		case <-c.hub.done:
			_ = c.conn.SetWriteDeadline(time.Now().Add(wsWriteWait))
			_ = c.conn.WriteMessage(websocket.CloseMessage, []byte{})
			return
		}
	}
}

type wsIncoming struct {
	Type string `json:"type"`
	RunRequest
	Message string `json:"message,omitempty"`
}

func (s *Server) handleWS(w http.ResponseWriter, r *http.Request) {
	if s.hub == nil {
		writeError(w, r, http.StatusServiceUnavailable, "ws_unavailable", "websocket hub is not initialized", nil)
		return
	}
	conn, err := wsUpgrader.Upgrade(w, r, nil)
	if err != nil {
		return
	}
	client := &wsClient{hub: s.hub, conn: conn, send: make(chan []byte, 256)}
	if !s.hub.register(client) {
		_ = conn.Close()
		return
	}
	go client.writePump()
	defer s.hub.unregister(client)

	client.sendJSON(map[string]any{
		"type": "hello", "service": "shardcraft-ws", "protocol": 1,
		"presets": []string{"llama-405b", "deepseek-moe", "long-context-ring", "fsdp-zero3", "megatron-tp8", "dualpipe", "multimodal-vlm", "fp8-disagg", "moe-hot-expert", "hpc-3d-fft", "ironwood-256", "shardy-playground"},
	})
	conn.SetReadLimit(wsMaxMessage)
	_ = conn.SetReadDeadline(time.Now().Add(wsPongWait))
	conn.SetPongHandler(func(string) error {
		return conn.SetReadDeadline(time.Now().Add(wsPongWait))
	})
	for {
		_, data, err := conn.ReadMessage()
		if err != nil {
			return
		}
		_ = conn.SetReadDeadline(time.Now().Add(wsPongWait))
		var msg wsIncoming
		if err := json.Unmarshal(data, &msg); err != nil {
			client.sendJSON(map[string]any{"type": "error", "error": "invalid JSON message"})
			continue
		}
		switch msg.Type {
		case "ping":
			client.sendJSON(map[string]any{"type": "pong", "message": msg.Message, "time": time.Now().UTC().Format(time.RFC3339)})
		case "run", "simulate", "chaos":
			s.handleWSRun(client, msg)
		case "close":
			return
		default:
			client.sendJSON(map[string]any{"type": "error", "error": "unknown message type " + msg.Type})
		}
	}
}

func (s *Server) handleWSRun(client *wsClient, msg wsIncoming) {
	req := msg.RunRequest
	if msg.Type == "chaos" && req.ChaosPreset == "" && len(req.Faults) == 0 {
		req.ChaosPreset = "straggler"
	}
	in, presetID, err := resolveRunRequest(req, true)
	if err != nil {
		client.sendJSON(map[string]any{"type": "error", "error": err.Error()})
		return
	}
	frames := req.Frames
	if frames <= 0 {
		frames = 12
	}
	if frames > 48 {
		frames = 48
	}
	client.sendJSON(map[string]any{
		"type": "start", "preset": presetID, "topology": in.TopologyName,
		"algorithm": in.CollectiveAlgorithm, "chaos_preset": in.ChaosPreset,
	})
	res, err := sim.RunPipeline(in)
	if err != nil {
		client.sendJSON(map[string]any{"type": "error", "error": err.Error()})
		return
	}
	faults := []sim.FaultSpec{}
	if res.Chaos != nil {
		faults = append(faults, res.Chaos.Faults...)
	}
	client.sendJSON(map[string]any{
		"type": "summary", "summary": res.Summary, "metrics": res.Metrics,
		"collectives": len(res.Collectives), "faults": faults,
	})
	tracks := buildPacketTracks(res, frames)
	for _, track := range tracks {
		for i := range track.Frames {
			if !client.sendJSON(map[string]any{
				"type": "packet", "collective_id": track.CollectiveID,
				"op_kind": track.OpKind, "algorithm": track.Algorithm,
				"duration_ns": track.DurationNs, "frame": track.Frames[i],
			}) {
				return
			}
		}
	}
	client.sendJSON(map[string]any{
		"type": "telemetry", "telemetry": compactTelemetry(res.Telemetry),
		"links": buildLinks(res), "utilization_series": buildUtilizationSeries(res),
		"barrier": res.Barrier,
	})
	if res.Chaos != nil || msg.Type == "chaos" {
		update := map[string]any{
			"type": "chaos_update", "faults": faults, "summary": res.Summary,
			"barrier": res.Barrier,
		}
		client.sendJSON(update)
		client.hub.BroadcastJSON(map[string]any{
			"type": "chaos_broadcast", "faults": faults, "summary": res.Summary,
		})
	}
	client.sendJSON(map[string]any{
		"type": "complete", "summary": res.Summary, "metrics": res.Metrics,
		"scorecard": res.Scorecard, "perfetto_bytes": len(res.Perfetto),
		"frames": len(tracks),
	})
}

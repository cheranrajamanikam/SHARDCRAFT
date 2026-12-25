// Package api exposes SHARDCRAFT's compiler, simulator, sweep, chaos, export,
// and live telemetry services over HTTP and WebSockets.
package api

import (
	"compress/gzip"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"
	"runtime/debug"
	"strconv"
	"strings"
	"sync"
	"time"
)

// Config controls the REST/WebSocket server.
type Config struct {
	Addr           string
	AllowedOrigins []string
	EnableCORS     bool
	EnableGzip     bool
	MaxBodyBytes   int64
	Logger         *log.Logger
}

// DefaultConfig returns the default local studio server configuration.
func DefaultConfig() Config {
	return Config{
		Addr:           ":8080",
		AllowedOrigins: []string{"*"},
		EnableCORS:     true,
		EnableGzip:     true,
		MaxBodyBytes:   4 << 20,
	}
}

// APIError is the structured error payload returned for every failed request.
type APIError struct {
	Code    string `json:"code"`
	Message string `json:"message"`
	Details any    `json:"details,omitempty"`
}

// ErrorResponse wraps APIError as the top-level JSON error envelope.
type ErrorResponse struct {
	Error APIError `json:"error"`
	Path  string   `json:"path,omitempty"`
}

type routeRegistrar func(*http.ServeMux, *Server)

var routeRegistrars []routeRegistrar

// Server hosts the SHARDCRAFT HTTP API.
type Server struct {
	cfg       Config
	mux       *http.ServeMux
	startedAt time.Time

	mu         sync.RWMutex
	httpServer *http.Server
	hub        *Hub
}

// NewServer constructs a configured API server with all registered routes.
func NewServer(cfg Config) *Server {
	if cfg.Addr == "" {
		cfg.Addr = ":8080"
	}
	if cfg.MaxBodyBytes <= 0 {
		cfg.MaxBodyBytes = 4 << 20
	}
	if len(cfg.AllowedOrigins) == 0 {
		cfg.AllowedOrigins = []string{"*"}
	}
	s := &Server{
		cfg:       cfg,
		mux:       http.NewServeMux(),
		startedAt: time.Now(),
		hub:       newHub(),
	}
	s.registerBaseRoutes()
	for _, fn := range routeRegistrars {
		fn(s.mux, s)
	}
	return s
}

// Handler returns the full middleware-wrapped HTTP handler.
func (s *Server) Handler() http.Handler {
	var h http.Handler = s.mux
	h = s.gzipMiddleware(h)
	h = s.corsMiddleware(h)
	h = s.recoverMiddleware(h)
	return h
}

// ListenAndServe starts the HTTP server on the configured address.
func (s *Server) ListenAndServe() error {
	srv := &http.Server{
		Addr:              s.cfg.Addr,
		Handler:           s.Handler(),
		ReadHeaderTimeout: 10 * time.Second,
		IdleTimeout:       120 * time.Second,
	}
	s.mu.Lock()
	s.httpServer = srv
	s.mu.Unlock()
	err := srv.ListenAndServe()
	if errors.Is(err, http.ErrServerClosed) {
		return nil
	}
	return err
}

// Shutdown gracefully stops the server and active WebSocket clients.
func (s *Server) Shutdown(ctx context.Context) error {
	if s.hub != nil {
		s.hub.Close()
	}
	s.mu.RLock()
	srv := s.httpServer
	s.mu.RUnlock()
	if srv == nil {
		return nil
	}
	return srv.Shutdown(ctx)
}

func (s *Server) registerBaseRoutes() {
	s.mux.HandleFunc("GET /healthz", s.handleHealth)
	s.mux.HandleFunc("GET /api/v1/health", s.handleHealth)
	s.mux.HandleFunc("/", s.handleNotFound)
}

func (s *Server) handleHealth(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, r, http.StatusOK, map[string]any{
		"status":         "ok",
		"service":        "shardcraft-api",
		"version":        "1.0.0",
		"uptime_seconds": time.Since(s.startedAt).Seconds(),
		"time":           time.Now().UTC().Format(time.RFC3339),
	})
}

func (s *Server) handleNotFound(w http.ResponseWriter, r *http.Request) {
	writeError(w, r, http.StatusNotFound, "not_found",
		fmt.Sprintf("no route matches %s %s", r.Method, r.URL.Path), nil)
}

func (s *Server) logf(format string, args ...any) {
	if s.cfg.Logger != nil {
		s.cfg.Logger.Printf(format, args...)
	}
}

func (s *Server) corsMiddleware(next http.Handler) http.Handler {
	if !s.cfg.EnableCORS {
		return next
	}
	allowAll := false
	for _, o := range s.cfg.AllowedOrigins {
		if o == "*" {
			allowAll = true
			break
		}
	}
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		origin := r.Header.Get("Origin")
		allowed := ""
		if allowAll {
			if origin != "" {
				allowed = origin
			} else {
				allowed = "*"
			}
		} else if origin != "" {
			for _, o := range s.cfg.AllowedOrigins {
				if strings.EqualFold(strings.TrimSpace(o), origin) {
					allowed = origin
					break
				}
			}
		}
		if allowed != "" {
			w.Header().Set("Access-Control-Allow-Origin", allowed)
			w.Header().Add("Vary", "Origin")
		}
		w.Header().Set("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, OPTIONS")
		w.Header().Set("Access-Control-Allow-Headers", "Content-Type, Authorization, X-Request-ID, Accept")
		w.Header().Set("Access-Control-Expose-Headers", "Content-Disposition, X-Request-ID, Content-Encoding")
		if r.Method == http.MethodOptions {
			w.WriteHeader(http.StatusNoContent)
			return
		}
		next.ServeHTTP(w, r)
	})
}

type gzipResponseWriter struct {
	http.ResponseWriter
	gz          *gzip.Writer
	wroteHeader bool
	status      int
}

func (g *gzipResponseWriter) WriteHeader(code int) {
	if g.wroteHeader {
		return
	}
	g.status = code
	g.wroteHeader = true
	g.Header().Del("Content-Length")
	g.ResponseWriter.WriteHeader(code)
}

func (g *gzipResponseWriter) Write(p []byte) (int, error) {
	if !g.wroteHeader {
		g.WriteHeader(http.StatusOK)
	}
	return g.gz.Write(p)
}

func (g *gzipResponseWriter) Flush() {
	_ = g.gz.Flush()
	if f, ok := g.ResponseWriter.(http.Flusher); ok {
		f.Flush()
	}
}

func (s *Server) gzipMiddleware(next http.Handler) http.Handler {
	if !s.cfg.EnableGzip {
		return next
	}
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.EqualFold(r.Header.Get("Upgrade"), "websocket") ||
			strings.HasPrefix(r.URL.Path, "/ws/") ||
			!strings.Contains(r.Header.Get("Accept-Encoding"), "gzip") {
			next.ServeHTTP(w, r)
			return
		}
		w.Header().Set("Vary", "Accept-Encoding")
		gz := gzip.NewWriter(w)
		gw := &gzipResponseWriter{ResponseWriter: w, gz: gz}
		defer func() {
			_ = gz.Close()
		}()
		// Defer header mutation until the handler writes so streaming/error
		// responses keep correct status codes.
		w.Header().Set("Content-Encoding", "gzip")
		next.ServeHTTP(gw, r)
	})
}

func (s *Server) recoverMiddleware(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		defer func() {
			if rec := recover(); rec != nil {
				s.logf("panic serving %s %s: %v\n%s", r.Method, r.URL.Path, rec, debug.Stack())
				writeError(w, r, http.StatusInternalServerError, "internal_error",
					"unexpected server error", fmt.Sprint(rec))
			}
		}()
		next.ServeHTTP(w, r)
	})
}

// writeJSON encodes v as JSON with the given status code.
func writeJSON(w http.ResponseWriter, r *http.Request, status int, v any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.WriteHeader(status)
	if r != nil && r.Method == http.MethodHead {
		return
	}
	enc := json.NewEncoder(w)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		// Headers are already sent; log only via the response state.
		return
	}
}

// writeText writes a plain text or markdown response.
func writeText(w http.ResponseWriter, status int, contentType, body string) {
	if contentType == "" {
		contentType = "text/plain; charset=utf-8"
	}
	w.Header().Set("Content-Type", contentType)
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.WriteHeader(status)
	_, _ = io.WriteString(w, body)
}

// writeBytes writes raw bytes with explicit headers.
func writeBytes(w http.ResponseWriter, status int, contentType string, data []byte) {
	if contentType == "" {
		contentType = "application/octet-stream"
	}
	w.Header().Set("Content-Type", contentType)
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.Header().Set("Content-Length", strconv.Itoa(len(data)))
	w.WriteHeader(status)
	_, _ = w.Write(data)
}

// writeError writes a structured JSON error envelope.
func writeError(w http.ResponseWriter, r *http.Request, status int, code, message string, details any) {
	path := ""
	if r != nil {
		path = r.URL.Path
	}
	writeJSON(w, r, status, ErrorResponse{
		Error: APIError{Code: code, Message: message, Details: details},
		Path:  path,
	})
}

// readJSON decodes a JSON request body with a size limit and clear errors.
func (s *Server) readJSON(r *http.Request, dst any) error {
	if r.Body == nil {
		return fmt.Errorf("request body is empty")
	}
	limit := s.cfg.MaxBodyBytes
	if limit <= 0 {
		limit = 4 << 20
	}
	body := http.MaxBytesReader(nil, r.Body, limit)
	defer body.Close()
	dec := json.NewDecoder(body)
	if err := dec.Decode(dst); err != nil {
		var maxErr *http.MaxBytesError
		if errors.As(err, &maxErr) {
			return fmt.Errorf("request body exceeds %d bytes", limit)
		}
		if errors.Is(err, io.EOF) {
			return fmt.Errorf("request body is empty")
		}
		return fmt.Errorf("invalid JSON: %w", err)
	}
	var trailing any
	if err := dec.Decode(&trailing); err != io.EOF {
		return fmt.Errorf("request body must contain a single JSON object")
	}
	return nil
}

// decodeBody maps readJSON errors to a 400 response and reports success.
func (s *Server) decodeBody(w http.ResponseWriter, r *http.Request, dst any) bool {
	if err := s.readJSON(r, dst); err != nil {
		writeError(w, r, http.StatusBadRequest, "invalid_request", err.Error(), nil)
		return false
	}
	return true
}

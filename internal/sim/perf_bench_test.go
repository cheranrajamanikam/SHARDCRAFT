package sim

import (
	"fmt"
	"testing"
)

var (
	benchmarkFlowSink  []FlowTiming
	benchmarkClockSink int
)

func benchmarkClockEvents() []struct {
	atNs     float64
	priority int
} {
	const n = 2048
	events := make([]struct {
		atNs     float64
		priority int
	}, n)
	state := uint64(0x9e3779b97f4a7c15)
	for i := range events {
		state = state*6364136223846793005 + 1442695040888963407
		events[i].atNs = float64((state >> 33) % 8192)
		events[i].priority = int((state >> 17) % 7)
	}
	return events
}

func BenchmarkClockScheduleDrain(b *testing.B) {
	events := benchmarkClockEvents()
	handler := func(ev Event) error { return nil }
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		c := NewClock()
		c.On(EventFlowDone, handler)
		for _, ev := range events {
			if _, err := c.Schedule(ev.atNs, ev.priority, EventFlowDone, "", nil); err != nil {
				b.Fatalf("Schedule: %v", err)
			}
		}
		n, err := c.Run(0)
		if err != nil {
			b.Fatalf("Run: %v", err)
		}
		benchmarkClockSink = n
	}
}

func benchmarkSingleLinkRequests(n int) []FlowRequest {
	reqs := make([]FlowRequest, n)
	for i := range reqs {
		reqs[i] = FlowRequest{
			ID:      fmt.Sprintf("flow-%02d", i),
			Path:    []string{"A"},
			Bytes:   4096 + float64((i*617)%8192),
			StartNs: 0,
			SrcRank: i,
			DstRank: (i + 1) % n,
		}
	}
	return reqs
}

func benchmarkMultiHopRequests(n int) []FlowRequest {
	links := []string{"A", "B", "C", "D", "E", "F", "G", "H"}
	reqs := make([]FlowRequest, n)
	for i := range reqs {
		a := i % len(links)
		b := (i*3 + 1) % len(links)
		if a == b {
			b = (b + 1) % len(links)
		}
		reqs[i] = FlowRequest{
			ID:      fmt.Sprintf("flow-%02d", i),
			Path:    []string{links[a], links[b]},
			Bytes:   2048 + float64((i*313)%4096),
			StartNs: float64((i % 4) * 50),
			SrcRank: i,
			DstRank: (i + 5) % n,
		}
	}
	return reqs
}

func resetBenchmarkLinks(e *LinkEngine) {
	for _, l := range e.links {
		l.segments = l.segments[:0]
		l.totalBytes = 0
		l.flows = 0
		l.peakActive = 0
	}
}

func BenchmarkLinkEngineReserveRoundSingleLink(b *testing.B) {
	reqs := benchmarkSingleLinkRequests(32)
	e := NewLinkEngine(nil)
	e.RegisterLink("A", 100, 100)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		resetBenchmarkLinks(e)
		out, err := e.ReserveRound(reqs)
		if err != nil {
			b.Fatalf("ReserveRound: %v", err)
		}
		benchmarkFlowSink = out
	}
}

func BenchmarkLinkEngineReserveRoundMultiHop(b *testing.B) {
	reqs := benchmarkMultiHopRequests(64)
	e := NewLinkEngine(nil)
	for _, id := range []string{"A", "B", "C", "D", "E", "F", "G", "H"} {
		e.RegisterLink(id, 100, 100)
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		resetBenchmarkLinks(e)
		out, err := e.ReserveRound(reqs)
		if err != nil {
			b.Fatalf("ReserveRound: %v", err)
		}
		benchmarkFlowSink = out
	}
}

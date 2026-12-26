package sim

import (
	"math"
	"reflect"
	"sort"
	"testing"
)

type scheduledProbe struct {
	atNs     float64
	priority int
	label    string
	id       int64
}

// TestClockTypedHeapSchedulingOrder stresses the concrete event heap with many
// shuffled timestamp/priority ties and checks the pop order against a reference
// sort by (TimeNs, Priority, insertion ID).
func TestClockTypedHeapSchedulingOrder(t *testing.T) {
	c := NewClock()
	const n = 1024
	want := make([]scheduledProbe, 0, n)
	state := uint64(0x1234abcd9876ef01)
	for i := 0; i < n; i++ {
		state = state*6364136223846793005 + 1442695040888963407
		atNs := float64((state >> 35) % 64)
		priority := int((state >> 17) % 5)
		label := "ev-" + itoaSim(i)
		id, err := c.Schedule(atNs, priority, EventFlowDone, label, i)
		if err != nil {
			t.Fatalf("Schedule(%d): %v", i, err)
		}
		want = append(want, scheduledProbe{atNs: atNs, priority: priority, label: label, id: id})
	}
	if c.Pending() != n {
		t.Fatalf("Pending = %d, want %d", c.Pending(), n)
	}
	sort.Slice(want, func(i, j int) bool {
		if want[i].atNs != want[j].atNs {
			return want[i].atNs < want[j].atNs
		}
		if want[i].priority != want[j].priority {
			return want[i].priority < want[j].priority
		}
		return want[i].id < want[j].id
	})
	var got []scheduledProbe
	c.On(EventFlowDone, func(ev Event) error {
		got = append(got, scheduledProbe{
			atNs: ev.TimeNs, priority: ev.Priority, label: ev.Label, id: ev.ID,
		})
		return nil
	})
	processed, err := c.Run(0)
	if err != nil {
		t.Fatalf("Run: %v", err)
	}
	if processed != n || len(got) != n {
		t.Fatalf("processed=%d handled=%d, want %d", processed, len(got), n)
	}
	if !reflect.DeepEqual(got, want) {
		for i := range want {
			if got[i] != want[i] {
				t.Fatalf("pop[%d] = %+v, want %+v", i, got[i], want[i])
			}
		}
	}
	if c.Pending() != 0 || c.NowNs != 63 {
		t.Fatalf("after Run pending=%d now=%v", c.Pending(), c.NowNs)
	}
	c.Reset()
	if c.Pending() != 0 || c.NowNs != 0 || c.Processed != 0 {
		t.Fatalf("Reset left state: pending=%d now=%v processed=%d", c.Pending(), c.NowNs, c.Processed)
	}
}

// TestLinkEngineReserveRoundDeterministicOrderAndErrors locks the sorted flow
// output order and deterministic timings of the allocation-optimized planner.
func TestLinkEngineReserveRoundDeterministicOrderAndErrors(t *testing.T) {
	newEngine := func() *LinkEngine {
		e := NewLinkEngine(nil)
		e.RegisterLink("A", 100, 50)
		e.RegisterLink("B", 200, 25)
		e.RegisterLink("C", 100, 10)
		return e
	}
	reqs := []FlowRequest{
		{ID: "b", Path: []string{"A", "B"}, Bytes: 1000, StartNs: 0, DstDevice: "d2", SrcRank: 1, DstRank: 2},
		{ID: "c", Path: []string{"B", "C"}, Bytes: 500, StartNs: 100, DstDevice: "d3", SrcRank: 2, DstRank: 3},
		{ID: "a", Path: []string{"A"}, Bytes: 2000, StartNs: 0, DstDevice: "d1", SrcRank: 0, DstRank: 1},
	}
	first, err := newEngine().ReserveRound(reqs)
	if err != nil {
		t.Fatalf("ReserveRound: %v", err)
	}
	second, err := newEngine().ReserveRound(reqs)
	if err != nil {
		t.Fatalf("ReserveRound repeat: %v", err)
	}
	if !reflect.DeepEqual(first, second) {
		t.Fatalf("ReserveRound not deterministic:\n%#v\n%#v", first, second)
	}
	if len(first) != 3 || first[0].FlowID != "a" || first[1].FlowID != "b" || first[2].FlowID != "c" {
		t.Fatalf("unexpected sorted flow output: %+v", first)
	}
	for i, wantHops := range []int{1, 2, 2} {
		if len(first[i].Hops) != wantHops {
			t.Fatalf("flow %s hops=%d, want %d", first[i].FlowID, len(first[i].Hops), wantHops)
		}
		if first[i].EndNs <= first[i].StartNs {
			t.Fatalf("flow %s invalid timing %+v", first[i].FlowID, first[i])
		}
	}
	empty, err := newEngine().ReserveRound(nil)
	if err != nil || len(empty) != 0 {
		t.Fatalf("empty ReserveRound = %v, %v", empty, err)
	}
	badCases := []FlowRequest{
		{ID: "neg-bytes", Path: []string{"A"}, Bytes: -1},
		{ID: "nan-bytes", Path: []string{"A"}, Bytes: math.NaN()},
		{ID: "neg-start", Path: []string{"A"}, Bytes: 1, StartNs: -1},
		{ID: "unknown", Path: []string{"Z"}, Bytes: 1},
	}
	for _, req := range badCases {
		if _, err := newEngine().ReserveRound([]FlowRequest{req}); err == nil {
			t.Fatalf("%s: expected error", req.ID)
		}
	}
	down := newEngine()
	down.SetLinkDown("A", true)
	if _, err := down.ReserveRound([]FlowRequest{{ID: "down", Path: []string{"A"}, Bytes: 1}}); err == nil {
		t.Fatal("expected down-link error")
	}
}

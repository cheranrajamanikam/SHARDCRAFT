// Package sim implements a deterministic discrete-event simulator for
// collective networks, including finite-bandwidth fair-share links, ECMP
// switch contention, barrier synchronization, telemetry, and chaos injection.
package sim

import (
	"container/heap"
	"fmt"
	"math"
)

// EventKind identifies a discrete-event simulation milestone.
type EventKind string

const (
	EventRoundStart      EventKind = "round_start"
	EventFlowDone        EventKind = "flow_done"
	EventBarrier         EventKind = "barrier"
	EventFaultActivate   EventKind = "fault_activate"
	EventFaultDeactivate EventKind = "fault_deactivate"
	EventSimulationEnd   EventKind = "simulation_end"
)

// Event is one timestamped simulation event.
type Event struct {
	ID       int64     `json:"id"`
	TimeNs   float64   `json:"time_ns"`
	Priority int       `json:"priority"`
	Kind     EventKind `json:"kind"`
	Label    string    `json:"label,omitempty"`
	Data     any       `json:"-"`
}

// EventHandler reacts to an event and may schedule further events.
type EventHandler func(ev Event) error

type eventItem struct {
	ev Event
}

type eventHeap []eventItem

func (h eventHeap) Len() int { return len(h) }
func (h eventHeap) Less(i, j int) bool {
	a, b := h[i].ev, h[j].ev
	if a.TimeNs != b.TimeNs {
		return a.TimeNs < b.TimeNs
	}
	if a.Priority != b.Priority {
		return a.Priority < b.Priority
	}
	return a.ID < b.ID
}
func (h eventHeap) Swap(i, j int) { h[i], h[j] = h[j], h[i] }
func (h *eventHeap) Push(x any)   { *h = append(*h, x.(eventItem)) }
func (h *eventHeap) Pop() any {
	old := *h
	n := len(old)
	item := old[n-1]
	*h = old[:n-1]
	return item
}

// Clock is a deterministic priority-queue discrete-event loop. Ties are
// resolved by event priority (lower first) and then by insertion sequence.
type Clock struct {
	NowNs     float64
	seq       int64
	queue     eventHeap
	handlers  map[EventKind][]EventHandler
	Processed int
}

// NewClock creates an empty simulation clock at time zero.
func NewClock() *Clock {
	c := &Clock{handlers: map[EventKind][]EventHandler{}}
	heap.Init(&c.queue)
	return c
}

// On registers a handler for kind. Handlers run in registration order.
func (c *Clock) On(kind EventKind, h EventHandler) {
	if c.handlers == nil {
		c.handlers = map[EventKind][]EventHandler{}
	}
	c.handlers[kind] = append(c.handlers[kind], h)
}

// Schedule inserts a new event. Events cannot be scheduled in the past.
func (c *Clock) Schedule(atNs float64, priority int, kind EventKind, label string, data any) (int64, error) {
	if math.IsNaN(atNs) || math.IsInf(atNs, 0) || atNs < 0 {
		return 0, fmt.Errorf("invalid event time %v", atNs)
	}
	if atNs < c.NowNs-1e-6 {
		return 0, fmt.Errorf("event %s scheduled in the past: %v < now %v", kind, atNs, c.NowNs)
	}
	if atNs < c.NowNs {
		atNs = c.NowNs
	}
	c.seq++
	ev := Event{ID: c.seq, TimeNs: atNs, Priority: priority, Kind: kind, Label: label, Data: data}
	heap.Push(&c.queue, eventItem{ev: ev})
	return ev.ID, nil
}

// Pending returns the number of queued events.
func (c *Clock) Pending() int { return c.queue.Len() }

// Run drains the event queue in deterministic order, invoking registered
// handlers. maxEvents <= 0 runs until the queue empties (capped at 1e6).
func (c *Clock) Run(maxEvents int) (int, error) {
	if maxEvents <= 0 {
		maxEvents = 1_000_000
	}
	processed := 0
	for c.queue.Len() > 0 && processed < maxEvents {
		item := heap.Pop(&c.queue).(eventItem)
		ev := item.ev
		if ev.TimeNs+1e-6 < c.NowNs {
			return processed, fmt.Errorf("out-of-order event %d at %v (now %v)", ev.ID, ev.TimeNs, c.NowNs)
		}
		if ev.TimeNs > c.NowNs {
			c.NowNs = ev.TimeNs
		}
		processed++
		c.Processed++
		for _, h := range c.handlers[ev.Kind] {
			if err := h(ev); err != nil {
				return processed, fmt.Errorf("handle %s (%s) at %v: %w", ev.Kind, ev.Label, ev.TimeNs, err)
			}
		}
	}
	if c.queue.Len() > 0 {
		return processed, fmt.Errorf("event limit %d reached with %d events pending", maxEvents, c.queue.Len())
	}
	return processed, nil
}

// Reset clears the queue, handlers, and timestamp.
func (c *Clock) Reset() {
	c.NowNs = 0
	c.seq = 0
	c.queue = nil
	c.handlers = map[EventKind][]EventHandler{}
	c.Processed = 0
	heap.Init(&c.queue)
}

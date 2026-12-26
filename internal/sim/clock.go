// Package sim implements a deterministic discrete-event simulator for
// collective networks, including finite-bandwidth fair-share links, ECMP
// switch contention, barrier synchronization, telemetry, and chaos injection.
package sim

import (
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

// eventHeap is a typed binary min-heap ordered by timestamp, priority, and
// insertion ID. Keeping it concrete avoids interface boxing and container/heap
// dispatch on the simulator's hottest scheduling path.
type eventHeap []Event

func eventLess(a, b Event) bool {
	if a.TimeNs != b.TimeNs {
		return a.TimeNs < b.TimeNs
	}
	if a.Priority != b.Priority {
		return a.Priority < b.Priority
	}
	return a.ID < b.ID
}

func (h *eventHeap) push(ev Event) {
	s := append(*h, ev)
	*h = s
	i := len(s) - 1
	for i > 0 {
		parent := (i - 1) / 2
		if !eventLess(s[i], s[parent]) {
			break
		}
		s[i], s[parent] = s[parent], s[i]
		i = parent
	}
}

func (h *eventHeap) pop() Event {
	s := *h
	top := s[0]
	n := len(s) - 1
	if n == 0 {
		s[0] = Event{}
		*h = s[:0]
		return top
	}
	s[0] = s[n]
	s[n] = Event{}
	s = s[:n]
	*h = s
	i := 0
	for {
		left := 2*i + 1
		if left >= n {
			break
		}
		smallest := left
		if right := left + 1; right < n && eventLess(s[right], s[left]) {
			smallest = right
		}
		if !eventLess(s[smallest], s[i]) {
			break
		}
		s[i], s[smallest] = s[smallest], s[i]
		i = smallest
	}
	return top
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
	return &Clock{
		queue:    make(eventHeap, 0, 64),
		handlers: map[EventKind][]EventHandler{},
	}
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
	c.queue.push(ev)
	return ev.ID, nil
}

// Pending returns the number of queued events.
func (c *Clock) Pending() int { return len(c.queue) }

// Run drains the event queue in deterministic order, invoking registered
// handlers. maxEvents <= 0 runs until the queue empties (capped at 1e6).
func (c *Clock) Run(maxEvents int) (int, error) {
	if maxEvents <= 0 {
		maxEvents = 1_000_000
	}
	processed := 0
	for len(c.queue) > 0 && processed < maxEvents {
		ev := c.queue.pop()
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
	if len(c.queue) > 0 {
		return processed, fmt.Errorf("event limit %d reached with %d events pending", maxEvents, len(c.queue))
	}
	return processed, nil
}

// Reset clears the queue, handlers, and timestamp.
func (c *Clock) Reset() {
	c.NowNs = 0
	c.seq = 0
	clear(c.queue)
	c.queue = c.queue[:0]
	c.handlers = map[EventKind][]EventHandler{}
	c.Processed = 0
}

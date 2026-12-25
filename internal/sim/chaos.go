package sim

import (
	"fmt"
	"sort"
)

// FaultKind identifies a chaos-injection mechanism.
type FaultKind string

const (
	FaultLinkThrottle    FaultKind = "link_throttle"
	FaultLinkDown        FaultKind = "link_down"
	FaultSwitchKill      FaultKind = "switch_kill"
	FaultSlowRank        FaultKind = "slow_rank"
	FaultJitter          FaultKind = "jitter"
	FaultThermalThrottle FaultKind = "thermal_throttle"
	FaultHotExpert       FaultKind = "hot_expert"
)

// FaultSpec declares one time-bounded fault.
type FaultSpec struct {
	ID       string    `json:"id"`
	Kind     FaultKind `json:"kind"`
	Target   string    `json:"target,omitempty"`
	Rank     int       `json:"rank,omitempty"`
	Factor   float64   `json:"factor,omitempty"`
	DelayNs  float64   `json:"delay_ns,omitempty"`
	JitterNs float64   `json:"jitter_ns,omitempty"`
	StartNs  float64   `json:"start_ns,omitempty"`
	EndNs    float64   `json:"end_ns,omitempty"`
	Seed     uint64    `json:"seed,omitempty"`
}

// IsActive reports whether the fault applies at time t. Zero EndNs means open
// ended.
func (f FaultSpec) IsActive(t float64) bool {
	return t >= f.StartNs-1e-9 && (f.EndNs <= 0 || t <= f.EndNs+1e-9)
}

// ChaosInjector holds deterministic straggler and fabric faults.
type ChaosInjector struct {
	Faults []FaultSpec
	rng    *SeededRNG
}

// NewChaosInjector creates an injector with a deterministic RNG.
func NewChaosInjector(seed uint64) *ChaosInjector {
	return &ChaosInjector{rng: NewSeededRNG(seed)}
}

// Add registers a fault and returns its assigned ID if empty.
func (c *ChaosInjector) Add(f FaultSpec) string {
	if f.ID == "" {
		f.ID = fmt.Sprintf("fault-%02d", len(c.Faults)+1)
	}
	c.Faults = append(c.Faults, f)
	return f.ID
}

// Counts returns deterministic fault counts by kind.
func (c *ChaosInjector) Counts() map[FaultKind]int {
	out := map[FaultKind]int{}
	for _, f := range c.Faults {
		out[f.Kind]++
	}
	return out
}

func (c *ChaosInjector) applyFault(s *Simulator, f FaultSpec, active bool) {
	switch f.Kind {
	case FaultLinkThrottle, FaultThermalThrottle:
		factor := f.Factor
		if !active {
			factor = 1
		}
		if factor <= 0 {
			factor = 1
		}
		s.Links.SetThrottle(f.Target, factor)
	case FaultLinkDown:
		s.Links.SetLinkDown(f.Target, active)
	case FaultSwitchKill:
		if s.Topo != nil {
			if sw := s.Topo.Switch(f.Target); sw != nil {
				sw.Down = active
				for _, l := range s.Topo.Links {
					if l != nil && (l.Src == f.Target || l.Dst == f.Target) {
						s.Links.SetLinkDown(l.ID, active)
					}
				}
			}
		}
	}
}

func (c *ChaosInjector) flowDelay(f FaultSpec, req *FlowRequest) float64 {
	switch f.Kind {
	case FaultSlowRank, FaultThermalThrottle:
		if req.SrcRank != f.Rank || !f.IsActive(req.StartNs) {
			return 0
		}
		delay := f.DelayNs
		if delay <= 0 && f.Factor > 1 {
			delay = (f.Factor - 1) * sMicrosecond
		}
		if f.JitterNs > 0 {
			rng := c.rng.Fork(f.Seed + uint64(req.Round)*17 + uint64(req.SrcRank))
			delay += rng.JitterNs(0, f.JitterNs)
		}
		return delay
	case FaultJitter:
		if !f.IsActive(req.StartNs) {
			return 0
		}
		rng := c.rng.Fork(f.Seed + uint64(req.Round)*31 + uint64(req.SrcRank))
		return rng.JitterNs(0, f.JitterNs)
	case FaultHotExpert:
		if req.DstRank != f.Rank || !f.IsActive(req.StartNs) {
			return 0
		}
		return f.DelayNs * f.Factor
	}
	return 0
}

const sMicrosecond = 1000.0

// ApplyTo installs chaos faults into a simulator. Fault hooks are re-applied
// at the start of every RunPlan so repeated runs remain deterministic.
func (c *ChaosInjector) ApplyTo(s *Simulator) {
	if c == nil {
		return
	}
	faults := append([]FaultSpec(nil), c.Faults...)
	sort.SliceStable(faults, func(i, j int) bool { return faults[i].ID < faults[j].ID })
	s.RunHooks = append(s.RunHooks, func(sim *Simulator) {
		for _, f := range faults {
			if f.StartNs <= 0 {
				c.applyFault(sim, f, true)
			}
			if f.StartNs > 0 {
				_, _ = sim.Clock.Schedule(f.StartNs, -2, EventFaultActivate, f.ID, f)
			}
			if f.EndNs > 0 {
				_, _ = sim.Clock.Schedule(f.EndNs, -1, EventFaultDeactivate, f.ID, f)
			}
		}
		sim.Clock.On(EventFaultActivate, func(ev Event) error {
			if f, ok := ev.Data.(FaultSpec); ok {
				c.applyFault(sim, f, true)
			}
			return nil
		})
		sim.Clock.On(EventFaultDeactivate, func(ev Event) error {
			if f, ok := ev.Data.(FaultSpec); ok {
				c.applyFault(sim, f, false)
			}
			return nil
		})
		sim.Modifiers = append(sim.Modifiers, func(req *FlowRequest) {
			for _, f := range faults {
				if delay := c.flowDelay(f, req); delay > 0 {
					req.StartNs += delay
				}
			}
		})
	})
}

package sim

import (
	"encoding/binary"
	"fmt"
	"math"
	"sort"
	"strconv"

	"github.com/cheranrajamanikam/shardcraft/internal/topology"
)

// ECMPConfig configures switch port queueing and deterministic ECMP hashing.
type ECMPConfig struct {
	Rails            int
	HashSeed         uint64
	PortBandwidthGBs float64
	BufferBytes      float64
}

// PortState summarizes one logical switch egress port.
type PortState struct {
	ID             string  `json:"id"`
	SwitchID       string  `json:"switch_id"`
	Rail           int     `json:"rail"`
	BandwidthGBs   float64 `json:"bandwidth_gbs"`
	BufferBytes    float64 `json:"buffer_bytes"`
	BusyUntilNs    float64 `json:"busy_until_ns"`
	TotalBytes     float64 `json:"total_bytes"`
	PeakQueueBytes float64 `json:"peak_queue_bytes"`
	DroppedBytes   float64 `json:"dropped_bytes"`
	Flows          int     `json:"flows"`
}

// PortTiming records the queueing result of a single switch-hop enqueue.
type PortTiming struct {
	SwitchID         string  `json:"switch_id"`
	PortID           string  `json:"port_id"`
	Rail             int     `json:"rail"`
	StartNs          float64 `json:"start_ns"`
	EndNs            float64 `json:"end_ns"`
	QueueWaitNs      float64 `json:"queue_wait_ns"`
	BufferUsageBytes float64 `json:"buffer_usage_bytes"`
	Congested        bool    `json:"congested"`
	Dropped          bool    `json:"dropped"`
}

type portState struct {
	PortState
}

// SwitchEngine models per-port finite buffers, serialization queues, and
// deterministic ECMP hash selection across parallel rails.
type SwitchEngine struct {
	cfg   ECMPConfig
	ports map[string]*portState
}

// NewSwitchEngine builds one logical egress port per rail for every switch in
// topo (topo may be nil for standalone queueing tests).
func NewSwitchEngine(topo *topology.TopologyGraph, cfg ECMPConfig) *SwitchEngine {
	if cfg.Rails <= 0 {
		cfg.Rails = 1
	}
	if cfg.BufferBytes <= 0 {
		cfg.BufferBytes = 64 << 20
	}
	e := &SwitchEngine{cfg: cfg, ports: map[string]*portState{}}
	if topo == nil {
		return e
	}
	for _, sw := range topo.Switches {
		if sw == nil {
			continue
		}
		for rail := 0; rail < cfg.Rails; rail++ {
			bw := cfg.PortBandwidthGBs
			if bw <= 0 {
				bw = sw.BandwidthGBs / float64(cfg.Rails)
			}
			if bw <= 0 {
				bw = 100
			}
			id := switchPortID(sw.ID, rail)
			e.ports[id] = &portState{PortState: PortState{
				ID: id, SwitchID: sw.ID, Rail: rail,
				BandwidthGBs: bw, BufferBytes: cfg.BufferBytes,
			}}
		}
	}
	return e
}

func switchPortID(switchID string, rail int) string {
	return switchID + ":p" + strconv.Itoa(rail)
}

// hashPort computes a deterministic FNV-1a 64-bit ECMP rail index.
func (e *SwitchEngine) hashPort(switchID, flowKey string, rails int) int {
	if rails <= 1 {
		return 0
	}
	h := e.cfg.HashSeed ^ 14695981039346656037
	buf := make([]byte, 8)
	binary.LittleEndian.PutUint64(buf, e.cfg.HashSeed)
	for _, b := range buf {
		h ^= uint64(b)
		h *= 1099511628211
	}
	for _, ch := range switchID + "|" + flowKey {
		h ^= uint64(ch)
		h *= 1099511628211
	}
	return int(h % uint64(rails))
}

// SelectPort chooses the deterministic ECMP rail for a flow on switchID.
func (e *SwitchEngine) SelectPort(switchID, flowKey string) (string, int) {
	rails := e.cfg.Rails
	if _, ok := e.ports[switchPortID(switchID, 0)]; !ok {
		// Unknown switch still gets a deterministic hash selection.
		return switchPortID(switchID, e.hashPort(switchID, flowKey, rails)), e.hashPort(switchID, flowKey, rails)
	}
	rail := e.hashPort(switchID, flowKey, rails)
	return switchPortID(switchID, rail), rail
}

// CollisionRate returns the fraction of distinct flow keys that select an
// already-occupied port (ECMP hash collisions).
func (e *SwitchEngine) CollisionRate(switchID string, flowKeys []string) float64 {
	if len(flowKeys) == 0 {
		return 0
	}
	seen := map[int]bool{}
	collisions := 0
	for _, key := range flowKeys {
		_, rail := e.SelectPort(switchID, key)
		if seen[rail] {
			collisions++
		}
		seen[rail] = true
	}
	return float64(collisions) / float64(len(flowKeys))
}

// Enqueue reserves queue space and bandwidth on a switch egress port.
func (e *SwitchEngine) Enqueue(switchID, portID, flowKey string, bytes, arrivalNs float64) (PortTiming, error) {
	if bytes < 0 || math.IsNaN(bytes) || math.IsInf(bytes, 0) {
		return PortTiming{}, fmt.Errorf("invalid switch enqueue bytes %v", bytes)
	}
	if arrivalNs < 0 || math.IsNaN(arrivalNs) || math.IsInf(arrivalNs, 0) {
		return PortTiming{}, fmt.Errorf("invalid switch enqueue arrival %v", arrivalNs)
	}
	p, ok := e.ports[portID]
	if !ok {
		_, rail := e.SelectPort(switchID, flowKey)
		bw := e.cfg.PortBandwidthGBs
		if bw <= 0 {
			bw = 100
		}
		p = &portState{PortState: PortState{
			ID: portID, SwitchID: switchID, Rail: rail,
			BandwidthGBs: bw, BufferBytes: e.cfg.BufferBytes,
		}}
		e.ports[portID] = p
	}
	backlog := math.Max(0, p.BusyUntilNs-arrivalNs)
	usage := backlog + bytes
	timing := PortTiming{
		SwitchID: switchID, PortID: portID, Rail: p.Rail,
		StartNs:          math.Max(arrivalNs, p.BusyUntilNs),
		BufferUsageBytes: usage,
		Congested:        usage > p.BufferBytes,
	}
	if bytes > p.BufferBytes {
		timing.Dropped = true
		p.DroppedBytes += bytes
		p.Flows++
		if usage > p.PeakQueueBytes {
			p.PeakQueueBytes = usage
		}
		return timing, nil
	}
	if p.BandwidthGBs <= 0 {
		p.BandwidthGBs = 100
	}
	timing.QueueWaitNs = timing.StartNs - arrivalNs
	timing.EndNs = timing.StartNs + bytes/p.BandwidthGBs
	p.BusyUntilNs = timing.EndNs
	p.TotalBytes += bytes
	p.Flows++
	if usage > p.PeakQueueBytes {
		p.PeakQueueBytes = usage
	}
	return timing, nil
}

// PortStats returns deterministic summaries of all switch ports.
func (e *SwitchEngine) PortStats() []PortState {
	ids := make([]string, 0, len(e.ports))
	for id := range e.ports {
		ids = append(ids, id)
	}
	sort.Strings(ids)
	out := make([]PortState, 0, len(ids))
	for _, id := range ids {
		out = append(out, e.ports[id].PortState)
	}
	return out
}

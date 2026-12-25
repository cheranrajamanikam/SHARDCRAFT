package sim

import (
	"fmt"
	"sort"

	"github.com/cheranrajamanikam/shardcraft/internal/collectives"
	"github.com/cheranrajamanikam/shardcraft/internal/topology"
)

// SampledPacket is the animation state of one packet in a frame.
type SampledPacket struct {
	ID        string   `json:"id"`
	FlowID    string   `json:"flow_id"`
	Round     int      `json:"round"`
	Phase     string   `json:"phase,omitempty"`
	SrcRank   int      `json:"src_rank"`
	DstRank   int      `json:"dst_rank"`
	SrcDevice string   `json:"src_device,omitempty"`
	DstDevice string   `json:"dst_device,omitempty"`
	Bytes     float64  `json:"bytes"`
	Links     []string `json:"links,omitempty"`
	Nodes     []string `json:"nodes,omitempty"`
	Progress  float64  `json:"progress"`
	StartNs   float64  `json:"start_ns"`
	EndNs     float64  `json:"end_ns"`
}

// PacketFrame is one timestamped snapshot for the 3D viewport.
type PacketFrame struct {
	Index   int             `json:"index"`
	TimeNs  float64         `json:"time_ns"`
	Round   int             `json:"round"`
	Phase   string          `json:"phase,omitempty"`
	Packets []SampledPacket `json:"packets"`
}

// FrameSamplerConfig controls animation frame density.
type FrameSamplerConfig struct {
	Frames int
}

// SamplePacketFrames synchronizes playback packet paths with simulated flow
// timings and emits deterministic frames across the simulation duration.
func SamplePacketFrames(plan *collectives.AlgoPlan, topo *topology.TopologyGraph, result *SimulationResult, cfg FrameSamplerConfig) ([]PacketFrame, error) {
	if plan == nil || result == nil {
		return nil, fmt.Errorf("packet sampling requires a plan and simulation result")
	}
	doc, err := collectives.BuildPlaybackDocument(plan, topo)
	if err != nil {
		return nil, err
	}
	frames := cfg.Frames
	if frames <= 0 {
		frames = 32
	}
	byID := make(map[string]FlowTiming, len(result.Flows))
	for _, f := range result.Flows {
		byID[f.FlowID] = f
	}
	type packetTiming struct {
		pkt   collectives.PlaybackPacket
		start float64
		end   float64
	}
	packets := make([]packetTiming, 0, doc.TotalPackets)
	for _, r := range doc.Rounds {
		for _, p := range r.Packets {
			start, end := p.StartNs, p.EndNs
			if simTiming, ok := byID[p.ID]; ok {
				start, end = simTiming.StartNs, simTiming.EndNs
			}
			packets = append(packets, packetTiming{pkt: p, start: start, end: end})
		}
	}
	sort.Slice(packets, func(i, j int) bool { return packets[i].pkt.ID < packets[j].pkt.ID })
	out := make([]PacketFrame, 0, frames)
	for i := 0; i < frames; i++ {
		t := 0.0
		if frames > 1 && result.DurationNs > 0 {
			t = result.DurationNs * float64(i) / float64(frames-1)
		}
		frame := PacketFrame{Index: i, TimeNs: t, Round: -1, Packets: make([]SampledPacket, 0)}
		for _, r := range result.Rounds {
			if r.StartNs <= t+1e-6 {
				frame.Round = r.Index
				frame.Phase = r.Phase
			}
		}
		for _, pt := range packets {
			if t < pt.start-1e-6 || t > pt.end+1e-6 {
				continue
			}
			progress := 1.0
			if pt.end > pt.start {
				progress = (t - pt.start) / (pt.end - pt.start)
			}
			if progress < 0 {
				progress = 0
			}
			if progress > 1 {
				progress = 1
			}
			p := pt.pkt
			frame.Packets = append(frame.Packets, SampledPacket{
				ID: p.ID, FlowID: p.FlowID, Round: p.Round, Phase: p.Phase,
				SrcRank: p.SrcRank, DstRank: p.DstRank,
				SrcDevice: p.SrcDevice, DstDevice: p.DstDevice,
				Bytes: p.Bytes, Links: append([]string(nil), p.Links...),
				Nodes:    append([]string(nil), p.Nodes...),
				Progress: progress, StartNs: pt.start, EndNs: pt.end,
			})
		}
		out = append(out, frame)
	}
	return out, nil
}

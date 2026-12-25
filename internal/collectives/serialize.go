package collectives

import (
	"encoding/json"
	"fmt"
	"io"
	"os"

	"github.com/cheranrajamanikam/shardcraft/internal/topology"
)

// PlaybackVersion is the JSON playback document schema version.
const PlaybackVersion = "1.0"

// PlaybackPacket is one animated point-to-point or multicast-fanout packet.
// Multicast flows are expanded into one packet per destination so the 3D
// viewport can animate individual paths.
type PlaybackPacket struct {
	ID         string   `json:"id"`
	FlowID     string   `json:"flow_id"`
	Round      int      `json:"round"`
	Phase      string   `json:"phase,omitempty"`
	Kind       string   `json:"kind,omitempty"`
	SrcRank    int      `json:"src_rank"`
	DstRank    int      `json:"dst_rank"`
	SrcDevice  string   `json:"src_device,omitempty"`
	DstDevice  string   `json:"dst_device,omitempty"`
	Bytes      float64  `json:"bytes"`
	SliceStart int      `json:"slice_start,omitempty"`
	SliceCount int      `json:"slice_count,omitempty"`
	Links      []string `json:"links,omitempty"`
	Nodes      []string `json:"nodes,omitempty"`
	Hops       int      `json:"hops"`
	LatencyNs  float64  `json:"latency_ns"`
	StartNs    float64  `json:"start_ns"`
	EndNs      float64  `json:"end_ns"`
	Multicast  bool     `json:"multicast,omitempty"`
	Tag        string   `json:"tag,omitempty"`
	Channel    int      `json:"channel,omitempty"`
}

// PlaybackRound groups concurrently scheduled packets with a timeline window.
type PlaybackRound struct {
	Index   int              `json:"index"`
	Phase   string           `json:"phase,omitempty"`
	StartNs float64          `json:"start_ns"`
	EndNs   float64          `json:"end_ns"`
	Packets []PlaybackPacket `json:"packets"`
}

// PlaybackDocument is the deterministic JSON artifact consumed by the 3D
// packet animation studio.
type PlaybackDocument struct {
	Version      string            `json:"version"`
	Generator    string            `json:"generator"`
	PlanID       string            `json:"plan_id"`
	Algorithm    string            `json:"algorithm"`
	OpKind       OpKind            `json:"op_kind"`
	TopologyName string            `json:"topology_name,omitempty"`
	Ranks        []int             `json:"ranks"`
	Devices      []string          `json:"devices,omitempty"`
	TotalRounds  int               `json:"total_rounds"`
	TotalPackets int               `json:"total_packets"`
	TotalBytes   float64           `json:"total_bytes"`
	WireBytes    float64           `json:"wire_bytes"`
	Phases       []string          `json:"phases,omitempty"`
	Channels     int               `json:"channels,omitempty"`
	Slices       int               `json:"slices,omitempty"`
	Rounds       []PlaybackRound   `json:"rounds"`
	Metadata     map[string]string `json:"metadata,omitempty"`
}

func resolveFlowPath(topo *topology.TopologyGraph, router *DeviceRouter, t FlowTransfer, dstDevice string) ([]string, []string, int, float64) {
	links := append([]string(nil), t.Links...)
	hops := t.Hops
	latency := t.LatencyNs
	if topo != nil && router != nil && len(links) == 0 && t.SrcDevice != "" && dstDevice != "" {
		info := router.Route(t.SrcDevice, dstDevice)
		links = append([]string(nil), info.Links...)
		if hops == 0 {
			hops = info.Hops
		}
		if latency <= 0 {
			latency = info.LatencyNs
		}
	}
	if hops == 0 && len(links) > 0 {
		hops = len(links)
	}
	nodes := pathNodesFromLinks(topo, t.SrcDevice, dstDevice, links)
	return links, nodes, hops, latency
}

func pathNodesFromLinks(topo *topology.TopologyGraph, src, dst string, links []string) []string {
	if src == "" || dst == "" {
		return nil
	}
	if topo == nil || len(links) == 0 {
		if src == dst {
			return []string{src}
		}
		return []string{src, dst}
	}
	nodes := []string{src}
	cur := src
	for _, lid := range links {
		l := topo.Link(lid)
		if l == nil {
			break
		}
		next := ""
		switch cur {
		case l.Src:
			next = l.Dst
		case l.Dst:
			next = l.Src
		}
		if next == "" {
			break
		}
		nodes = append(nodes, next)
		cur = next
	}
	if cur != dst {
		return []string{src, dst}
	}
	return nodes
}

func packetDurationNs(latencyNs float64) float64 {
	if latencyNs > 0 {
		return latencyNs
	}
	return 1000 // 1 microsecond default per step
}

// BuildPlaybackDocument converts a validated collective plan into a
// deterministic, time-ordered 3D packet playback document.
func BuildPlaybackDocument(plan *AlgoPlan, topo *topology.TopologyGraph) (*PlaybackDocument, error) {
	if err := ValidatePlan(plan); err != nil {
		return nil, err
	}
	var router *DeviceRouter
	if topo != nil {
		router = NewDeviceRouter(topo, topology.MetricLatency)
	}
	doc := &PlaybackDocument{
		Version:     PlaybackVersion,
		Generator:   "shardcraft-collectives",
		PlanID:      plan.ID,
		Algorithm:   plan.Algorithm,
		OpKind:      plan.Op.Kind,
		Ranks:       append([]int(nil), plan.Ranks...),
		Devices:     append([]string(nil), plan.Devices...),
		TotalRounds: len(plan.Rounds),
		TotalBytes:  plan.TotalBytes,
		WireBytes:   plan.WireBytes,
		Phases:      append([]string(nil), plan.Phases...),
		Channels:    plan.Channels,
		Slices:      plan.Slices,
		Rounds:      make([]PlaybackRound, 0, len(plan.Rounds)),
		Metadata:    map[string]string{},
	}
	if topo != nil {
		doc.TopologyName = topo.Name
	}
	for k, v := range plan.Metadata {
		doc.Metadata[k] = v
	}
	cursor := 0.0
	for ri, r := range plan.Rounds {
		pr := PlaybackRound{Index: ri, Phase: r.Phase, StartNs: cursor, EndNs: cursor, Packets: make([]PlaybackPacket, 0, len(r.Transfers))}
		for _, t := range r.Transfers {
			appendPacket := func(id string, dstRank int, dstDev string, isMulticast bool) {
				links, nodes, hops, latency := resolveFlowPath(topo, router, t, dstDev)
				end := pr.StartNs + packetDurationNs(latency)
				pr.Packets = append(pr.Packets, PlaybackPacket{
					ID:         id,
					FlowID:     t.ID,
					Round:      ri,
					Phase:      t.Phase,
					Kind:       t.Kind,
					SrcRank:    t.SrcRank,
					DstRank:    dstRank,
					SrcDevice:  t.SrcDevice,
					DstDevice:  dstDev,
					Bytes:      t.Bytes,
					SliceStart: t.SliceStart,
					SliceCount: t.SliceCount,
					Links:      links,
					Nodes:      nodes,
					Hops:       hops,
					LatencyNs:  latency,
					StartNs:    pr.StartNs,
					EndNs:      end,
					Multicast:  isMulticast,
					Tag:        t.Tag,
					Channel:    t.Channel,
				})
				if end > pr.EndNs {
					pr.EndNs = end
				}
			}
			if t.Multicast && len(t.DstRanks) > 0 {
				for i, dstRank := range t.DstRanks {
					dstDev := ""
					if i < len(t.DstDevices) {
						dstDev = t.DstDevices[i]
					}
					appendPacket(fmt.Sprintf("%s-dst%d", t.ID, dstRank), dstRank, dstDev, true)
				}
				continue
			}
			appendPacket(t.ID, t.DstRank, t.DstDevice, false)
		}
		if pr.EndNs <= pr.StartNs {
			pr.EndNs = pr.StartNs + packetDurationNs(0)
		}
		doc.TotalPackets += len(pr.Packets)
		doc.Rounds = append(doc.Rounds, pr)
		cursor = pr.EndNs
	}
	return doc, nil
}

// MarshalPlaybackJSON serializes a plan into deterministic indented JSON.
func MarshalPlaybackJSON(plan *AlgoPlan, topo *topology.TopologyGraph) ([]byte, error) {
	doc, err := BuildPlaybackDocument(plan, topo)
	if err != nil {
		return nil, err
	}
	return json.MarshalIndent(doc, "", "  ")
}

// WritePlaybackJSON writes playback JSON to w.
func WritePlaybackJSON(w io.Writer, plan *AlgoPlan, topo *topology.TopologyGraph) error {
	data, err := MarshalPlaybackJSON(plan, topo)
	if err != nil {
		return err
	}
	_, err = w.Write(data)
	return err
}

// SavePlaybackJSON writes playback JSON to a file path.
func SavePlaybackJSON(path string, plan *AlgoPlan, topo *topology.TopologyGraph) error {
	data, err := MarshalPlaybackJSON(plan, topo)
	if err != nil {
		return err
	}
	return os.WriteFile(path, data, 0o644)
}

// ParsePlaybackJSON decodes a previously serialized playback document.
func ParsePlaybackJSON(data []byte) (*PlaybackDocument, error) {
	var doc PlaybackDocument
	if err := json.Unmarshal(data, &doc); err != nil {
		return nil, fmt.Errorf("decode playback JSON: %w", err)
	}
	if doc.Version != PlaybackVersion {
		return nil, fmt.Errorf("unsupported playback version %q", doc.Version)
	}
	return &doc, nil
}

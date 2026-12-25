package collectives

import (
	"bytes"
	"os"
	"path/filepath"
	"testing"
)

func TestPlaybackDocumentRing(t *testing.T) {
	topo := smallTestTopology(4)
	plan, err := PlanRingAllReduce(collectiveOp(OpAllReduce, 4, 4096), topo)
	if err != nil {
		t.Fatalf("PlanRingAllReduce: %v", err)
	}
	doc, err := BuildPlaybackDocument(plan, topo)
	if err != nil {
		t.Fatalf("BuildPlaybackDocument: %v", err)
	}
	if doc.Version != PlaybackVersion || doc.PlanID != plan.ID || doc.Algorithm != plan.Algorithm {
		t.Fatalf("unexpected playback header: %+v", doc)
	}
	if doc.TotalRounds != plan.TotalRounds() || doc.TotalPackets != plan.TransferCount() {
		t.Fatalf("rounds=%d packets=%d, want %d/%d", doc.TotalRounds, doc.TotalPackets, plan.TotalRounds(), plan.TransferCount())
	}
	if doc.TotalBytes != plan.TotalBytes || doc.WireBytes != plan.WireBytes {
		t.Fatalf("byte totals mismatch: %+v", doc)
	}
	prevEnd := 0.0
	for _, r := range doc.Rounds {
		if r.StartNs < prevEnd-1e-9 || r.EndNs <= r.StartNs {
			t.Fatalf("non-monotonic round %d: %+v", r.Index, r)
		}
		prevEnd = r.EndNs
		for _, p := range r.Packets {
			if p.EndNs < p.StartNs || p.EndNs > r.EndNs+1e-9 {
				t.Fatalf("packet timeline outside round %d: %+v", r.Index, p)
			}
			if len(p.Nodes) != 3 || len(p.Links) != 2 {
				t.Fatalf("expected GPU->NVSwitch->GPU path, got nodes=%v links=%v", p.Nodes, p.Links)
			}
			if p.Nodes[0] != p.SrcDevice || p.Nodes[len(p.Nodes)-1] != p.DstDevice {
				t.Fatalf("path endpoints mismatch: %+v", p)
			}
		}
	}
	data, err := MarshalPlaybackJSON(plan, topo)
	if err != nil {
		t.Fatalf("MarshalPlaybackJSON: %v", err)
	}
	again, err := MarshalPlaybackJSON(plan, topo)
	if err != nil || !bytes.Equal(data, again) {
		t.Fatalf("playback JSON is not deterministic: %v", err)
	}
	parsed, err := ParsePlaybackJSON(data)
	if err != nil {
		t.Fatalf("ParsePlaybackJSON: %v", err)
	}
	if parsed.PlanID != doc.PlanID || parsed.TotalPackets != doc.TotalPackets || len(parsed.Rounds) != len(doc.Rounds) {
		t.Fatalf("JSON roundtrip mismatch: %+v", parsed)
	}
	var buf bytes.Buffer
	if err := WritePlaybackJSON(&buf, plan, topo); err != nil || !bytes.Equal(buf.Bytes(), data) {
		t.Fatalf("WritePlaybackJSON mismatch: %v", err)
	}
	path := filepath.Join(t.TempDir(), "playback.json")
	if err := SavePlaybackJSON(path, plan, topo); err != nil {
		t.Fatalf("SavePlaybackJSON: %v", err)
	}
	readBack, err := os.ReadFile(path)
	if err != nil || !bytes.Equal(readBack, data) {
		t.Fatalf("saved playback file mismatch: %v", err)
	}
}

func TestPlaybackDocumentMulticastExpansion(t *testing.T) {
	topo := smallTestTopology(8)
	plan, err := PlanNVLSAllReduce(collectiveOp(OpAllReduce, 8, 2048), topo)
	if err != nil {
		t.Fatalf("PlanNVLSAllReduce: %v", err)
	}
	doc, err := BuildPlaybackDocument(plan, topo)
	if err != nil {
		t.Fatalf("BuildPlaybackDocument: %v", err)
	}
	if len(doc.Rounds) != 2 || doc.TotalPackets != 16 {
		t.Fatalf("expected 8 GPU->switch plus 8 multicast packets, got rounds=%d packets=%d", len(doc.Rounds), doc.TotalPackets)
	}
	bcast := doc.Rounds[1].Packets
	if len(bcast) != 8 {
		t.Fatalf("multicast expansion = %d, want 8", len(bcast))
	}
	seen := map[int]bool{}
	for _, p := range bcast {
		if !p.Multicast || len(p.Nodes) != 2 || p.Nodes[0] != plan.Metadata["nvls_switch"] {
			t.Fatalf("unexpected multicast packet: %+v", p)
		}
		seen[p.DstRank] = true
	}
	if len(seen) != 8 {
		t.Fatalf("multicast reached %d distinct ranks, want 8", len(seen))
	}
}

func TestPlaybackErrors(t *testing.T) {
	topo := smallTestTopology(4)
	if _, err := BuildPlaybackDocument(nil, topo); err == nil {
		t.Fatal("expected nil-plan error")
	}
	plan, err := PlanRingAllReduce(collectiveOp(OpAllReduce, 4, 1024), topo)
	if err != nil {
		t.Fatalf("plan: %v", err)
	}
	plan.Rounds[0].Transfers[0].Bytes = -5
	if _, err := MarshalPlaybackJSON(plan, topo); err == nil {
		t.Fatal("expected invalid-plan error")
	}
	if _, err := ParsePlaybackJSON([]byte(`{"version":"99"}`)); err == nil {
		t.Fatal("expected unsupported version error")
	}
}

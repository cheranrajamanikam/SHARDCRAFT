package collectives

import (
	"fmt"
	"testing"

	"github.com/cheranrajamanikam/shardcraft/internal/topology"
)

// smallTestTopology builds a fast deterministic NVLink-like test fabric with
// two NVSwitches so competing algorithms can choose link-disjoint routes.
func smallTestTopology(ranks int) *topology.TopologyGraph {
	g := &topology.TopologyGraph{
		Name:     fmt.Sprintf("test-nvswitch-%d", ranks),
		Kind:     topology.TopologyKindNVL72,
		Metadata: map[string]any{"test": true},
	}
	for i := 0; i < ranks; i++ {
		id := fmt.Sprintf("gpu-%02d", i)
		g.Devices = append(g.Devices, &topology.ChipNode{
			ID: id, Name: id, Index: i, Profile: topology.ProfileGB300,
			Rack: 0, Domain: 0,
		})
	}
	for s := 0; s < 2; s++ {
		id := fmt.Sprintf("nvswitch-%02d", s)
		g.Switches = append(g.Switches, &topology.SwitchNode{
			ID: id, Name: id, Kind: "nvswitch", Rack: 0,
			BandwidthGBs: 1000, LatencyNs: 100, Ports: ranks,
		})
	}
	for i := 0; i < ranks; i++ {
		gid := fmt.Sprintf("gpu-%02d", i)
		for s := 0; s < 2; s++ {
			sid := fmt.Sprintf("nvswitch-%02d", s)
			g.Links = append(g.Links, &topology.PhysicalLink{
				ID:           fmt.Sprintf("nvlink-%02d-sw%02d", i, s),
				Src:          gid,
				Dst:          sid,
				Kind:         topology.LinkKindNVLink,
				BandwidthGBs: 1000,
				LatencyNs:    100,
			})
		}
	}
	return g
}

// smallMultiRackTopology builds racks*perRack devices partitioned by
// ChipNode.Rack, with local NVSwitches and direct inter-rack InfiniBand links.
func smallMultiRackTopology(racks, perRack int) *topology.TopologyGraph {
	g := &topology.TopologyGraph{
		Name:     fmt.Sprintf("test-multirack-%dx%d", racks, perRack),
		Kind:     topology.TopologyKindNVL72MultiRack,
		Metadata: map[string]any{"test": true, "racks": racks},
	}
	ids := make([][]string, racks)
	for r := 0; r < racks; r++ {
		ids[r] = make([]string, perRack)
		for d := 0; d < perRack; d++ {
			id := fmt.Sprintf("r%d-gpu-%02d", r, d)
			ids[r][d] = id
			g.Devices = append(g.Devices, &topology.ChipNode{
				ID: id, Name: id, Index: r*perRack + d, Profile: topology.ProfileGB300,
				Rack: r, Domain: r,
			})
		}
		for s := 0; s < 2; s++ {
			sid := fmt.Sprintf("r%d-nvswitch-%02d", r, s)
			g.Switches = append(g.Switches, &topology.SwitchNode{
				ID: sid, Name: sid, Kind: "nvswitch", Rack: r,
				BandwidthGBs: 1000, LatencyNs: 100, Ports: perRack,
			})
		}
		for d := 0; d < perRack; d++ {
			gid := ids[r][d]
			for s := 0; s < 2; s++ {
				sid := fmt.Sprintf("r%d-nvswitch-%02d", r, s)
				g.Links = append(g.Links, &topology.PhysicalLink{
					ID:           fmt.Sprintf("r%d-nvlink-%02d-sw%02d", r, d, s),
					Src:          gid,
					Dst:          sid,
					Kind:         topology.LinkKindNVLink,
					BandwidthGBs: 1000,
					LatencyNs:    100,
					Labels:       map[string]string{"rack": fmt.Sprintf("%d", r)},
				})
			}
		}
	}
	for r1 := 0; r1 < racks; r1++ {
		for r2 := r1 + 1; r2 < racks; r2++ {
			for _, a := range ids[r1] {
				for _, b := range ids[r2] {
					g.Links = append(g.Links, &topology.PhysicalLink{
						ID:           fmt.Sprintf("ib-%s--%s", a, b),
						Src:          a,
						Dst:          b,
						Kind:         topology.LinkKindInfiniBand,
						BandwidthGBs: 100,
						LatencyNs:    900,
					})
				}
			}
		}
	}
	return g
}

func collectiveOp(kind OpKind, ranks int, bytes float64) CollectiveOp {
	op := CollectiveOp{Kind: kind, Bytes: bytes}
	for i := 0; i < ranks; i++ {
		op.Ranks = append(op.Ranks, i)
	}
	return op
}

func requireValidPlan(t *testing.T, plan *AlgoPlan) *ValidationReport {
	t.Helper()
	if plan == nil {
		t.Fatal("expected a non-nil plan")
	}
	rep := ValidatePlanDetailed(plan)
	if !rep.Valid {
		t.Fatalf("invalid plan %s/%s: %v", plan.Algorithm, plan.Op.Kind, rep.Err())
	}
	return rep
}

func requireNear(t *testing.T, name string, got, want float64, tol float64) {
	t.Helper()
	if tol <= 0 {
		tol = 1e-6
	}
	scale := 1.0
	if a := abs64(want); a > scale {
		scale = a
	}
	if abs64(got-want) > tol*scale {
		t.Fatalf("%s: got %v, want %v (tol %v)", name, got, want, tol*scale)
	}
}

func abs64(v float64) float64 {
	if v < 0 {
		return -v
	}
	return v
}

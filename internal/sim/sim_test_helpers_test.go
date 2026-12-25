package sim

import (
	"testing"

	"github.com/cheranrajamanikam/shardcraft/internal/collectives"
	"github.com/cheranrajamanikam/shardcraft/internal/topology"
)

func simTestTopology(ranks int) *topology.TopologyGraph {
	g := &topology.TopologyGraph{Name: "sim-test", Kind: topology.TopologyKindNVL72}
	for i := 0; i < ranks; i++ {
		id := "gpu-" + itoaSim(i)
		g.Devices = append(g.Devices, &topology.ChipNode{ID: id, Name: id, Index: i, Profile: topology.ProfileGB300})
	}
	for s := 0; s < 2; s++ {
		id := "nvswitch-" + itoaSim(s)
		g.Switches = append(g.Switches, &topology.SwitchNode{
			ID: id, Name: id, Kind: "nvswitch", BandwidthGBs: 1000, LatencyNs: 100, Ports: ranks,
		})
	}
	for i := 0; i < ranks; i++ {
		gid := "gpu-" + itoaSim(i)
		for s := 0; s < 2; s++ {
			sid := "nvswitch-" + itoaSim(s)
			g.Links = append(g.Links, &topology.PhysicalLink{
				ID:  "nvlink-" + itoaSim(i) + "-sw" + itoaSim(s),
				Src: gid, Dst: sid, Kind: topology.LinkKindNVLink,
				BandwidthGBs: 1000, LatencyNs: 100,
			})
		}
	}
	return g
}

func simLineTopology(ranks int) *topology.TopologyGraph {
	g := &topology.TopologyGraph{Name: "sim-line", Kind: topology.TopologyKindCustom}
	for i := 0; i < ranks; i++ {
		id := "gpu-" + itoaSim(i)
		g.Devices = append(g.Devices, &topology.ChipNode{ID: id, Name: id, Index: i})
		if i > 0 {
			prev := "gpu-" + itoaSim(i-1)
			g.Links = append(g.Links, &topology.PhysicalLink{
				ID: prev + "--" + id, Src: prev, Dst: id,
				Kind: topology.LinkKindICI, BandwidthGBs: 100, LatencyNs: 150,
			})
		}
	}
	return g
}

func simAllReduceOp(ranks int, bytes float64) collectives.CollectiveOp {
	op := collectives.CollectiveOp{Kind: collectives.OpAllReduce, Bytes: bytes}
	for i := 0; i < ranks; i++ {
		op.Ranks = append(op.Ranks, i)
	}
	return op
}

func collectivesRingPlan(op collectives.CollectiveOp, topo *topology.TopologyGraph) (*collectives.AlgoPlan, error) {
	return collectives.PlanRingAllReduce(op, topo)
}

func assertNearSim(t *testing.T, name string, got, want float64, tol float64) {
	t.Helper()
	if tol <= 0 {
		tol = 1e-9
	}
	scale := 1.0
	if want > scale {
		scale = want
	}
	if absSim(got-want) > tol*scale {
		t.Fatalf("%s: got %v, want %v", name, got, want)
	}
}

func absSim(v float64) float64 {
	if v < 0 {
		return -v
	}
	return v
}

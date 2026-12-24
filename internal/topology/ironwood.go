package topology

import "fmt"

// Google TPU Ironwood (v7) 3D torus constants.
const (
	IronwoodICIBidirectionalGBs = 1200.0
	IronwoodICILinksPerChip     = 6
	IronwoodICILatencyNs        = 1500.0
)

// IronwoodICILinkBandwidthGBs is the per-link ICI capacity that gives each chip
// 1.2 TB/s of bidirectional ICI across 6 links (2 per torus dimension).
func IronwoodICILinkBandwidthGBs() float64 {
	return IronwoodICIBidirectionalGBs / float64(IronwoodICILinksPerChip)
}

// IronwoodDeviceID returns the canonical TPU/chip ID for a linear index.
func IronwoodDeviceID(index int) string {
	return fmt.Sprintf("tpu-%03d", index)
}

// IronwoodLinearIndex maps 3D torus coordinates (x fastest) to a linear index
// for a grid of size xDim * yDim * zDim.
func IronwoodLinearIndex(x, y, z, xDim, yDim int) int {
	return x + y*xDim + z*xDim*yDim
}

// BuildIronwood3DTorus constructs a Google TPU Ironwood 3D torus of dimensions
// x * y * z (defaults 4x4x4 = 64 chips when a dimension is non-positive). Each
// chip has two wrap-around ICI links per active axis, 1.2 TB/s bidirectional
// aggregate ICI, and deterministic centered 3D coordinates.
func BuildIronwood3DTorus(x, y, z int) *TopologyGraph {
	if x <= 0 {
		x = 4
	}
	if y <= 0 {
		y = 4
	}
	if z <= 0 {
		z = 4
	}
	xDim, yDim, zDim := x, y, z
	n := xDim * yDim * zDim
	spec := ProfileIronwoodSpec()
	perLink := IronwoodICILinkBandwidthGBs()
	latency := spec.LinkLatencyNs
	if latency <= 0 {
		latency = IronwoodICILatencyNs
	}
	g := &TopologyGraph{
		Name: fmt.Sprintf("Ironwood-%d", n),
		Kind: TopologyKindIronwood3D,
		Metadata: map[string]any{
			"dims":            []int{xDim, yDim, zDim},
			"dims_x":          xDim,
			"dims_y":          yDim,
			"dims_z":          zDim,
			"chips":           n,
			"ici_bidir_gbs":   IronwoodICIBidirectionalGBs,
			"ici_link_gbs":    perLink,
			"links_per_chip":  IronwoodICILinksPerChip,
			"profile":         ProfileIronwood,
			"topology":        "3d-torus",
			"chips_per_slice": n,
		},
	}
	cx, cy, cz := float64(xDim-1)/2.0, float64(yDim-1)/2.0, float64(zDim-1)/2.0
	const spacing = 2.2
	for zi := 0; zi < zDim; zi++ {
		for yi := 0; yi < yDim; yi++ {
			for xi := 0; xi < xDim; xi++ {
				idx := IronwoodLinearIndex(xi, yi, zi, xDim, yDim)
				id := IronwoodDeviceID(idx)
				cp := spec
				cp.Notes = append([]string(nil), spec.Notes...)
				d := &ChipNode{
					ID:      id,
					Name:    id,
					Profile: ProfileIronwood,
					Spec:    cp,
					Index:   idx,
					Rack:    0,
					Tray:    zi,
					Domain:  0,
					Rail:    0,
					Grid:    [3]int{xi, yi, zi},
					Coord: Vec3{
						X: (float64(xi) - cx) * spacing,
						Y: (float64(yi) - cy) * spacing,
						Z: (float64(zi) - cz) * spacing,
					},
					Labels: map[string]string{
						"profile": "ironwood",
						"x":       fmt.Sprintf("%d", xi),
						"y":       fmt.Sprintf("%d", yi),
						"z":       fmt.Sprintf("%d", zi),
						"chip":    fmt.Sprintf("%d", idx),
					},
				}
				if err := g.AddDevice(d); err != nil {
					panic("ironwood construction failed: " + err.Error())
				}
			}
		}
	}
	type axisDef struct {
		name string
		dim  int
		next func(xi, yi, zi int) (int, int, int, bool)
	}
	axes := []axisDef{
		{name: "x", dim: xDim, next: func(xi, yi, zi int) (int, int, int, bool) {
			nx := (xi + 1) % xDim
			return nx, yi, zi, nx < xi
		}},
		{name: "y", dim: yDim, next: func(xi, yi, zi int) (int, int, int, bool) {
			ny := (yi + 1) % yDim
			return xi, ny, zi, ny < yi
		}},
		{name: "z", dim: zDim, next: func(xi, yi, zi int) (int, int, int, bool) {
			nz := (zi + 1) % zDim
			return xi, yi, nz, nz < zi
		}},
	}
	for zi := 0; zi < zDim; zi++ {
		for yi := 0; yi < yDim; yi++ {
			for xi := 0; xi < xDim; xi++ {
				srcIdx := IronwoodLinearIndex(xi, yi, zi, xDim, yDim)
				srcID := IronwoodDeviceID(srcIdx)
				for _, ax := range axes {
					if ax.dim <= 1 {
						continue
					}
					nx, ny, nz, wrapped := ax.next(xi, yi, zi)
					dstIdx := IronwoodLinearIndex(nx, ny, nz, xDim, yDim)
					if dstIdx == srcIdx {
						continue
					}
					wrapStr := "false"
					if wrapped {
						wrapStr = "true"
					}
					link := &PhysicalLink{
						ID:           fmt.Sprintf("ici-%s-%03d-%03d", ax.name, srcIdx, dstIdx),
						Src:          srcID,
						Dst:          IronwoodDeviceID(dstIdx),
						Kind:         LinkKindICI,
						BandwidthGBs: perLink,
						LatencyNs:    latency,
						Labels: map[string]string{
							"axis":     ax.name,
							"wrap":     wrapStr,
							"topology": "3d-torus",
						},
					}
					if err := g.AddLink(link); err != nil {
						panic("ironwood construction failed: " + err.Error())
					}
				}
			}
		}
	}
	return g
}

// BuildIronwood64 returns the 64-chip 4x4x4 Ironwood 3D torus slice.
func BuildIronwood64() *TopologyGraph { return BuildIronwood3DTorus(4, 4, 4) }

// BuildIronwood128 returns the 128-chip 4x4x8 Ironwood 3D torus.
func BuildIronwood128() *TopologyGraph { return BuildIronwood3DTorus(4, 4, 8) }

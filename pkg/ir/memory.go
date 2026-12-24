package ir

import "sort"

// DeviceMemory is the per-chip HBM breakdown in bytes.
type DeviceMemory struct {
	WeightsBytes     float64 `json:"weights_bytes"`
	ActivationsBytes float64 `json:"activations_bytes"`
	KVCacheBytes     float64 `json:"kv_cache_bytes"`
	TotalBytes       float64 `json:"total_bytes"`
}

// GB returns total device bytes expressed in decimal gigabytes.
func (d DeviceMemory) GB() float64 { return d.TotalBytes / 1e9 }

// TensorMemory records full and per-device footprint of one tensor.
type TensorMemory struct {
	Name          string     `json:"name"`
	Role          TensorRole `json:"role"`
	FullBytes     float64    `json:"full_bytes"`
	PerChipBytes  float64    `json:"per_chip_bytes"`
	LocalElements int64      `json:"local_elements"`
	ShardingKey   string     `json:"sharding_key"`
}

// HBMAnalysis summarizes memory pressure across the mesh.
type HBMAnalysis struct {
	PerChip        DeviceMemory   `json:"per_chip"`
	CapacityGB     float64        `json:"capacity_gb"`
	PeakDeviceGB   float64        `json:"peak_device_gb"`
	HeadroomGB     float64        `json:"headroom_gb"`
	OOM            bool           `json:"oom"`
	ActiveDevices  int            `json:"active_devices"`
	TotalShardedGB float64        `json:"total_sharded_gb"`
	Tensors        []TensorMemory `json:"tensors"`
	LargestTensor  string         `json:"largest_tensor"`
}

// AnalyzeHBM computes per-chip activation, weight, and KV-cache footprint. A
// sharding map overrides tensor-level shardings. capacityGB <= 0 selects 288 GB
// (GB300 Blackwell Ultra) as a sensible default.
func AnalyzeHBM(g *ComputationGraph, shardings map[string]TensorSharding, capacityGB float64) HBMAnalysis {
	res := HBMAnalysis{CapacityGB: capacityGB}
	if capacityGB <= 0 {
		res.CapacityGB = 288
	}
	if g == nil {
		return res
	}
	res.ActiveDevices = g.Mesh.NumDevices()
	if res.ActiveDevices <= 0 {
		res.ActiveDevices = 1
	}
	largest := 0.0
	names := make([]string, 0, len(g.Tensors))
	for name := range g.Tensors {
		names = append(names, name)
	}
	sort.Strings(names)
	for _, name := range names {
		t := g.Tensors[name]
		if t == nil {
			continue
		}
		ts := TensorSharding{Mesh: g.Mesh.Name}
		if shardings != nil {
			if s, ok := shardings[name]; ok {
				ts = s
			} else if t.Sharding != nil {
				ts = *t.Sharding
			}
		} else if t.Sharding != nil {
			ts = *t.Sharding
		}
		ts.EnsureDims(t.Shape.Rank())
		localElems := ts.LocalElements(g.Mesh, t.Shape)
		perChip := float64(localElems) * t.DType.Bytes()
		full := t.Bytes()
		role := t.Role
		if role == "" {
			role = RoleActivation
		}
		tm := TensorMemory{Name: name, Role: role, FullBytes: full, PerChipBytes: perChip, LocalElements: localElems, ShardingKey: ts.Key()}
		res.Tensors = append(res.Tensors, tm)
		switch role {
		case RoleWeight, RoleParameter:
			res.PerChip.WeightsBytes += perChip
		case RoleKVCache:
			res.PerChip.KVCacheBytes += perChip
		default:
			res.PerChip.ActivationsBytes += perChip
		}
		if perChip > largest {
			largest = perChip
			res.LargestTensor = name
		}
	}
	res.PerChip.TotalBytes = res.PerChip.WeightsBytes + res.PerChip.ActivationsBytes + res.PerChip.KVCacheBytes
	res.PeakDeviceGB = res.PerChip.GB()
	res.HeadroomGB = res.CapacityGB - res.PeakDeviceGB
	res.OOM = res.PeakDeviceGB > res.CapacityGB
	res.TotalShardedGB = res.PerChip.TotalBytes * float64(res.ActiveDevices) / 1e9
	return res
}

// Key returns a compact canonical sharding signature such as
// "d0:data|d1:tensor;u:expert". It is used in traces, diffs, and candidate keys.
func (ts TensorSharding) Key() string {
	key := ""
	for i, d := range ts.Dims {
		if len(d.Axes) == 0 {
			key += "d" + itoa(i) + ":|"
			continue
		}
		key += "d" + itoa(i) + ":"
		for j, a := range d.Axes {
			if j > 0 {
				key += "*"
			}
			key += a.String()
		}
		if d.Closed {
			key += "!"
		}
		key += "|"
	}
	if len(ts.Unreduced) > 0 {
		key += "u:"
		for j, a := range ts.Unreduced {
			if j > 0 {
				key += ","
			}
			key += a.Name
		}
	}
	return key
}

func itoa(n int) string {
	if n == 0 {
		return "0"
	}
	if n < 0 {
		return "-" + itoa(-n)
	}
	var buf [20]byte
	i := len(buf)
	for n > 0 {
		i--
		buf[i] = byte('0' + n%10)
		n /= 10
	}
	return string(buf[i:])
}

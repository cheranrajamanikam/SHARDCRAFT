package topology

import (
	"fmt"
	"sort"
)

// Multicast group kinds for NVLink switch-domain membership tables.
const (
	MulticastKindDomain = "domain"
	MulticastKindHalf   = "half"
	MulticastKindTray   = "tray"
)

// MulticastGroup is a set of GPUs reachable by a single NVSwitch multicast
// operation inside one switch domain.
type MulticastGroup struct {
	ID           string         `json:"id"`
	Name         string         `json:"name"`
	Kind         string         `json:"kind"`
	SwitchDomain int            `json:"switch_domain"`
	Members      []string       `json:"members"`
	BandwidthGBs float64        `json:"bandwidth_gbs,omitempty"`
	Metadata     map[string]any `json:"metadata,omitempty"`
}

// MulticastTable enumerates the multicast groups of a fixed switch domain.
type MulticastTable struct {
	Name         string            `json:"name"`
	DomainSize   int               `json:"domain_size"`
	SwitchDomain int               `json:"switch_domain"`
	Groups       []*MulticastGroup `json:"groups"`
	byID         map[string]*MulticastGroup
	byMember     map[string][]string
}

// NewMulticastTable creates an empty table for a switch domain.
func NewMulticastTable(name string, domainSize int) *MulticastTable {
	return &MulticastTable{
		Name:       name,
		DomainSize: domainSize,
		Groups:     []*MulticastGroup{},
		byID:       map[string]*MulticastGroup{},
		byMember:   map[string][]string{},
	}
}

// AddGroup registers a group. IDs must be unique and non-empty; members must
// be non-empty and unique inside the group.
func (t *MulticastTable) AddGroup(grp *MulticastGroup) error {
	if t == nil {
		return fmt.Errorf("nil multicast table")
	}
	if grp == nil || grp.ID == "" {
		return fmt.Errorf("multicast group must have a non-empty ID")
	}
	if _, exists := t.byID[grp.ID]; exists {
		return fmt.Errorf("duplicate multicast group %q", grp.ID)
	}
	if len(grp.Members) == 0 {
		return fmt.Errorf("multicast group %q has no members", grp.ID)
	}
	seen := map[string]bool{}
	members := make([]string, 0, len(grp.Members))
	for _, m := range grp.Members {
		if m == "" {
			return fmt.Errorf("multicast group %q has empty member", grp.ID)
		}
		if seen[m] {
			return fmt.Errorf("multicast group %q repeats member %q", grp.ID, m)
		}
		seen[m] = true
		members = append(members, m)
	}
	grp.Members = members
	if grp.Name == "" {
		grp.Name = grp.ID
	}
	if t.byID == nil {
		t.byID = map[string]*MulticastGroup{}
	}
	if t.byMember == nil {
		t.byMember = map[string][]string{}
	}
	t.byID[grp.ID] = grp
	t.Groups = append(t.Groups, grp)
	for _, m := range members {
		t.byMember[m] = append(t.byMember[m], grp.ID)
	}
	return nil
}

// Group returns the group with id.
func (t *MulticastTable) Group(id string) (*MulticastGroup, bool) {
	if t == nil {
		return nil, false
	}
	if g, ok := t.byID[id]; ok {
		return g, true
	}
	for _, g := range t.Groups {
		if g != nil && g.ID == id {
			return g, true
		}
	}
	return nil, false
}

// MustGroup returns the group or panic.
func (t *MulticastTable) MustGroup(id string) *MulticastGroup {
	g, ok := t.Group(id)
	if !ok {
		panic("unknown multicast group: " + id)
	}
	return g
}

// GroupIDs returns group IDs in table order.
func (t *MulticastTable) GroupIDs() []string {
	if t == nil {
		return nil
	}
	out := make([]string, 0, len(t.Groups))
	for _, g := range t.Groups {
		if g != nil {
			out = append(out, g.ID)
		}
	}
	return out
}

// GroupsForDevice returns all groups containing deviceID in deterministic ID
// order.
func (t *MulticastTable) GroupsForDevice(deviceID string) []*MulticastGroup {
	if t == nil {
		return nil
	}
	var out []*MulticastGroup
	if ids, ok := t.byMember[deviceID]; ok {
		for _, id := range ids {
			if g := t.byID[id]; g != nil {
				out = append(out, g)
			}
		}
	} else {
		for _, g := range t.Groups {
			if g == nil {
				continue
			}
			for _, m := range g.Members {
				if m == deviceID {
					out = append(out, g)
					break
				}
			}
		}
	}
	sort.SliceStable(out, func(i, j int) bool { return out[i].ID < out[j].ID })
	return out
}

// MembersExcept returns group members excluding the provided node IDs, sorted,
// which is the target set for a single multicast from source.
func (t *MulticastTable) MembersExcept(groupID string, exclude ...string) ([]string, error) {
	g, ok := t.Group(groupID)
	if !ok {
		return nil, fmt.Errorf("unknown multicast group %q", groupID)
	}
	skip := map[string]bool{}
	for _, e := range exclude {
		skip[e] = true
	}
	out := make([]string, 0, len(g.Members))
	for _, m := range g.Members {
		if !skip[m] {
			out = append(out, m)
		}
	}
	sort.Strings(out)
	return out, nil
}

// GroupsIntersecting returns groups that contain at least one of the given
// members, ordered by the number of matches (descending) then ID.
func (t *MulticastTable) GroupsIntersecting(members []string) []*MulticastGroup {
	if t == nil {
		return nil
	}
	want := map[string]bool{}
	for _, m := range members {
		want[m] = true
	}
	type scored struct {
		g     *MulticastGroup
		count int
	}
	var hits []scored
	for _, g := range t.Groups {
		if g == nil {
			continue
		}
		n := 0
		for _, m := range g.Members {
			if want[m] {
				n++
			}
		}
		if n > 0 {
			hits = append(hits, scored{g: g, count: n})
		}
	}
	sort.SliceStable(hits, func(i, j int) bool {
		if hits[i].count != hits[j].count {
			return hits[i].count > hits[j].count
		}
		return hits[i].g.ID < hits[j].g.ID
	})
	out := make([]*MulticastGroup, len(hits))
	for i, h := range hits {
		out[i] = h.g
	}
	return out
}

// Validate checks group membership against the topology and against the
// declared domain size.
func (t *MulticastTable) Validate(g *TopologyGraph) error {
	if t == nil {
		return fmt.Errorf("nil multicast table")
	}
	if len(t.Groups) == 0 {
		return fmt.Errorf("multicast table has no groups")
	}
	seenIDs := map[string]bool{}
	for _, grp := range t.Groups {
		if grp == nil || grp.ID == "" {
			return fmt.Errorf("multicast table contains nil or unnamed group")
		}
		if seenIDs[grp.ID] {
			return fmt.Errorf("duplicate multicast group %q", grp.ID)
		}
		seenIDs[grp.ID] = true
		if len(grp.Members) == 0 {
			return fmt.Errorf("multicast group %q is empty", grp.ID)
		}
		if t.DomainSize > 0 && len(grp.Members) > t.DomainSize {
			return fmt.Errorf("multicast group %q has %d members, domain size is %d", grp.ID, len(grp.Members), t.DomainSize)
		}
		inGroup := map[string]bool{}
		for _, m := range grp.Members {
			if inGroup[m] {
				return fmt.Errorf("multicast group %q repeats member %q", grp.ID, m)
			}
			inGroup[m] = true
			if g != nil && g.Device(m) == nil {
				return fmt.Errorf("multicast group %q references unknown device %q", grp.ID, m)
			}
		}
	}
	return nil
}

// BuildNVL72MulticastTable derives the NVLink switch-domain multicast table
// from a 72-GPU NVL72 topology: one 72-GPU all-multicast group, two 36-GPU
// half-domain groups, and 18 per-tray 4-GPU groups.
func BuildNVL72MulticastTable(g *TopologyGraph) (*MulticastTable, error) {
	if g == nil {
		return nil, fmt.Errorf("nil topology graph")
	}
	if len(g.Devices) != NVL72GPUCount {
		return nil, fmt.Errorf("NVL72 multicast table requires %d GPUs, graph has %d", NVL72GPUCount, len(g.Devices))
	}
	devices := make([]*ChipNode, 0, len(g.Devices))
	for _, d := range g.Devices {
		if d != nil {
			devices = append(devices, d)
		}
	}
	sort.SliceStable(devices, func(i, j int) bool {
		if devices[i].Index != devices[j].Index {
			return devices[i].Index < devices[j].Index
		}
		return devices[i].ID < devices[j].ID
	})
	trays := map[int][]string{}
	for _, d := range devices {
		tray := d.Tray
		if raw, ok := d.Labels["tray"]; ok {
			var parsed int
			if _, err := fmt.Sscanf(raw, "%d", &parsed); err == nil {
				tray = parsed
			}
		}
		trays[tray] = append(trays[tray], d.ID)
	}
	if len(trays) != NVL72TrayCount {
		return nil, fmt.Errorf("NVL72 multicast table requires %d trays, graph has %d", NVL72TrayCount, len(trays))
	}
	tbl := NewMulticastTable("NVL72", NVL72GPUCount)
	all := make([]string, 0, len(devices))
	for _, d := range devices {
		all = append(all, d.ID)
	}
	if err := tbl.AddGroup(&MulticastGroup{
		ID: "mcast-all", Name: "NVL72 full domain multicast", Kind: MulticastKindDomain,
		Members: all, BandwidthGBs: NVLink6AggregateGBs,
		Metadata: map[string]any{"domain_size": NVL72GPUCount},
	}); err != nil {
		return nil, err
	}
	half := len(all) / 2
	for h := 0; h < 2; h++ {
		members := append([]string(nil), all[h*half:(h+1)*half]...)
		if err := tbl.AddGroup(&MulticastGroup{
			ID: fmt.Sprintf("mcast-half-%d", h), Name: fmt.Sprintf("NVL72 half-domain %d", h),
			Kind: MulticastKindHalf, Members: members, BandwidthGBs: NVLink6AggregateGBs / 2,
			Metadata: map[string]any{"half": h},
		}); err != nil {
			return nil, err
		}
	}
	trayIDs := make([]int, 0, len(trays))
	for t := range trays {
		trayIDs = append(trayIDs, t)
	}
	sort.Ints(trayIDs)
	for _, t := range trayIDs {
		members := append([]string(nil), trays[t]...)
		sort.SliceStable(members, func(i, j int) bool {
			di, dj := g.Device(members[i]), g.Device(members[j])
			if di != nil && dj != nil && di.Index != dj.Index {
				return di.Index < dj.Index
			}
			return members[i] < members[j]
		})
		if len(members) != NVL72GPUsPerTray {
			return nil, fmt.Errorf("tray %d has %d GPUs, want %d", t, len(members), NVL72GPUsPerTray)
		}
		if err := tbl.AddGroup(&MulticastGroup{
			ID: fmt.Sprintf("mcast-tray-%02d", t), Name: fmt.Sprintf("Tray %02d multicast", t),
			Kind: MulticastKindTray, Members: members,
			Metadata: map[string]any{"tray": t, "gpus": len(members)},
		}); err != nil {
			return nil, err
		}
	}
	return tbl, nil
}

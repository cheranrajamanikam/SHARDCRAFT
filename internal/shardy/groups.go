package shardy

import (
	"fmt"
	"sort"

	"github.com/cheranrajamanikam/shardcraft/pkg/ir"
)

// UnionFind is a deterministic disjoint-set structure keyed by tensor names.
type UnionFind struct {
	parent map[string]string
	rank   map[string]int
	order  []string
}

// NewUnionFind creates a union-find containing names.
func NewUnionFind(names ...string) *UnionFind {
	u := &UnionFind{parent: map[string]string{}, rank: map[string]int{}}
	for _, n := range names {
		u.Add(n)
	}
	return u
}

// Add inserts name if it is not already present.
func (u *UnionFind) Add(name string) {
	if _, ok := u.parent[name]; ok {
		return
	}
	u.parent[name] = name
	u.rank[name] = 0
	u.order = append(u.order, name)
}

// Find returns the canonical representative with path compression.
func (u *UnionFind) Find(x string) string {
	p, ok := u.parent[x]
	if !ok {
		u.Add(x)
		return x
	}
	if p != x {
		u.parent[x] = u.Find(p)
	}
	return u.parent[x]
}

// Union merges the sets containing a and b. It reports whether a merge
// happened, and always keeps the lexicographically smaller root for stable
// output regardless of union order.
func (u *UnionFind) Union(a, b string) bool {
	ra, rb := u.Find(a), u.Find(b)
	if ra == rb {
		return false
	}
	if u.rank[ra] < u.rank[rb] || (u.rank[ra] == u.rank[rb] && rb < ra) {
		ra, rb = rb, ra
	}
	u.parent[rb] = ra
	if u.rank[ra] == u.rank[rb] {
		u.rank[ra]++
	}
	return true
}

// Connected reports whether a and b share a component.
func (u *UnionFind) Connected(a, b string) bool {
	if _, ok := u.parent[a]; !ok {
		return false
	}
	if _, ok := u.parent[b]; !ok {
		return false
	}
	return u.Find(a) == u.Find(b)
}

// Groups returns all components with at least two elements, sorted
// deterministically: components by first member, members lexicographically.
func (u *UnionFind) Groups() [][]string {
	byRoot := map[string][]string{}
	for name := range u.parent {
		r := u.Find(name)
		byRoot[r] = append(byRoot[r], name)
	}
	var groups [][]string
	for _, members := range byRoot {
		if len(members) < 2 {
			continue
		}
		sort.Strings(members)
		groups = append(groups, members)
	}
	sort.Slice(groups, func(i, j int) bool { return groups[i][0] < groups[j][0] })
	return groups
}

// Component returns all members sharing x's component, sorted.
func (u *UnionFind) Component(x string) []string {
	if _, ok := u.parent[x]; !ok {
		return nil
	}
	root := u.Find(x)
	var out []string
	for name := range u.parent {
		if u.Find(name) == root {
			out = append(out, name)
		}
	}
	sort.Strings(out)
	return out
}

// GroupEquivalenceClasses builds union-find components from sharding_group
// directives. Multiple directives with the same group name accumulate.
func GroupEquivalenceClasses(g *ir.ComputationGraph) *UnionFind {
	uf := NewUnionFind()
	if g == nil {
		return uf
	}
	for name := range g.Tensors {
		uf.Add(name)
	}
	groups := g.ShardingGroups()
	names := make([]string, 0, len(groups))
	for name := range groups {
		names = append(names, name)
	}
	sort.Strings(names)
	for _, name := range names {
		members := append([]string(nil), groups[name]...)
		sort.Strings(members)
		for i := 1; i < len(members); i++ {
			uf.Union(members[0], members[i])
		}
	}
	return uf
}

// GroupMembership maps each grouped tensor to the group names containing it.
func GroupMembership(g *ir.ComputationGraph) map[string][]string {
	out := map[string][]string{}
	if g == nil {
		return out
	}
	groups := g.ShardingGroups()
	names := make([]string, 0, len(groups))
	for name := range groups {
		names = append(names, name)
	}
	sort.Strings(names)
	for _, name := range names {
		for _, member := range groups[name] {
			seen := false
			for _, existing := range out[member] {
				if existing == name {
					seen = true
					break
				}
			}
			if !seen {
				out[member] = append(out[member], name)
			}
		}
	}
	return out
}

// SynchronizeGroups synchronizes shardings across every sharding_group
// equivalence class. It returns the number of tensors whose sharding changed.
// A closed dimension with conflicting sharding on two group members is an
// error. The input map is mutated in place for changed members.
func SynchronizeGroups(g *ir.ComputationGraph, shardings map[string]ir.TensorSharding, fixed map[string]bool) (int, error) {
	if g == nil || shardings == nil {
		return 0, nil
	}
	uf := GroupEquivalenceClasses(g)
	changed := 0
	for _, members := range uf.Groups() {
		n, err := synchronizeGroup(g, members, shardings, fixed)
		if err != nil {
			return changed, err
		}
		changed += n
	}
	return changed, nil
}

func synchronizeGroup(g *ir.ComputationGraph, members []string, shardings map[string]ir.TensorSharding, fixed map[string]bool) (int, error) {
	if len(members) < 2 {
		return 0, nil
	}
	ordered := append([]string(nil), members...)
	sort.SliceStable(ordered, func(i, j int) bool {
		fi, fj := fixed[ordered[i]], fixed[ordered[j]]
		if fi != fj {
			return fi
		}
		return ordered[i] < ordered[j]
	})
	maxRank := 0
	for _, m := range ordered {
		t, ok := g.Tensors[m]
		if !ok {
			return 0, fmt.Errorf("sharding_group references unknown tensor %q", m)
		}
		if t.Shape.Rank() > maxRank {
			maxRank = t.Shape.Rank()
		}
	}
	// Closed dimensions pin the equivalence class. All closed members of the
	// same dim index must agree, otherwise the group is unsatisfiable.
	type dimPin struct {
		set  bool
		axes []string
		by   string
	}
	pins := make([]dimPin, maxRank)
	for _, m := range ordered {
		ts := shardings[m]
		for d := 0; d < len(ts.Dims) && d < maxRank; d++ {
			if !ts.Dims[d].Closed {
				continue
			}
			axes := ts.AxisNames(d)
			if !pins[d].set {
				pins[d] = dimPin{set: true, axes: append([]string(nil), axes...), by: m}
			} else if !axisSetsEqualStrings(pins[d].axes, axes) {
				return 0, fmt.Errorf("sharding_group closed dimension %d conflict between %s (%v) and %s (%v)", d, pins[d].by, pins[d].axes, m, axes)
			}
		}
	}
	// Gather axis candidates per dim, fixed/constrained members first.
	desiredByDim := make([][]string, maxRank)
	for d := 0; d < maxRank; d++ {
		var candidates []string
		seen := map[string]bool{}
		var closedSet []string
		add := func(axes []string) {
			for _, ax := range axes {
				if ax != "" && !seen[ax] {
					seen[ax] = true
					candidates = append(candidates, ax)
				}
			}
		}
		if pins[d].set {
			closedSet = append([]string(nil), pins[d].axes...)
			add(pins[d].axes)
		}
		for _, m := range ordered {
			ts := shardings[m]
			if d < len(ts.Dims) {
				add(ts.AxisNames(d))
			}
		}
		// Fixed members' axes lead each dim candidate list.
		var orderedCandidates []string
		for _, m := range ordered {
			ts := shardings[m]
			if d < len(ts.Dims) {
				for _, ax := range ts.AxisNames(d) {
					if !containsString(orderedCandidates, ax) {
						orderedCandidates = append(orderedCandidates, ax)
					}
				}
			}
		}
		for _, ax := range candidates {
			if !containsString(orderedCandidates, ax) {
				orderedCandidates = append(orderedCandidates, ax)
			}
		}
		choice := append([]string(nil), closedSet...)
		if len(closedSet) > 0 {
			// Validate the closed axes still divide every member that has d.
			if !groupAxesDivide(g, ordered, d, choice) {
				return 0, fmt.Errorf("sharding_group closed dimension %d axes %v do not divide a member shape", d, choice)
			}
		}
		for _, ax := range orderedCandidates {
			if containsString(choice, ax) {
				continue
			}
			trial := append(append([]string(nil), choice...), ax)
			if !groupAxesDivide(g, ordered, d, trial) {
				continue
			}
			choice = trial
		}
		desiredByDim[d] = choice
	}
	// Unreduced axes are unioned across the group.
	unreducedSet := map[string]bool{}
	for _, m := range ordered {
		for _, ax := range shardings[m].UnreducedNames() {
			unreducedSet[ax] = true
		}
	}
	var unreduced []string
	for ax := range unreducedSet {
		unreduced = append(unreduced, ax)
	}
	sort.Strings(unreduced)

	changed := 0
	for _, m := range ordered {
		t := g.Tensors[m]
		old := shardings[m]
		before := old.Key()
		ts := ir.TensorSharding{Mesh: g.Mesh.Name}
		if old.Mesh != "" {
			ts.Mesh = old.Mesh
		}
		ts.EnsureDims(t.Shape.Rank())
		for d := 0; d < t.Shape.Rank() && d < maxRank; d++ {
			if m == "" {
				continue
			}
			axes := desiredByDim[d]
			if len(axes) == 0 {
				ts.Dims[d].Axes = nil
				continue
			}
			if old.Dims[d].Closed {
				ts.Dims[d].Closed = true
				ts.Dims[d].Priority = old.Dims[d].Priority
				axes = old.AxisNames(d)
			}
			// Only axes valid on this member's rank/shape.
			for _, ax := range axes {
				if t.Shape[d]%int64(meshAxisSize(g.Mesh, ax)) != 0 {
					continue
				}
				ts.Dims[d].Axes = append(ts.Dims[d].Axes, ir.AxisRef{Name: ax})
			}
		}
		if old.Mesh == "" {
			ts.Mesh = g.Mesh.Name
		}
		for _, ax := range unreduced {
			ts.AddUnreduced(ax)
		}
		if ts.Key() != before {
			shardings[m] = ts
			changed++
		}
	}
	return changed, nil
}

func groupAxesDivide(g *ir.ComputationGraph, members []string, dim int, axes []string) bool {
	prod := 1
	for _, ax := range axes {
		size := meshAxisSize(g.Mesh, ax)
		if size <= 0 {
			return false
		}
		prod *= size
	}
	for _, m := range members {
		t := g.Tensors[m]
		if t == nil || dim >= t.Shape.Rank() {
			continue
		}
		if t.Shape[dim]%int64(prod) != 0 {
			return false
		}
	}
	return true
}

func meshAxisSize(mesh ir.DeviceMesh, axis string) int {
	if ax, ok := mesh.Axis(axis); ok {
		return ax.Size
	}
	return 0
}

func containsString(list []string, s string) bool {
	for _, x := range list {
		if x == s {
			return true
		}
	}
	return false
}

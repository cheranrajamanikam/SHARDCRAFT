package ir

import (
	"fmt"
	"strings"
)

// TopoError reports a cycle or dangling dependency in a computation graph.
type TopoError struct {
	Code    string
	Op      string
	Cycle   []string
	Message string
}

func (e *TopoError) Error() string {
	if len(e.Cycle) > 0 {
		return fmt.Sprintf("%s: cycle detected: %s", e.Code, strings.Join(e.Cycle, " -> "))
	}
	if e.Op != "" {
		return fmt.Sprintf("%s (%s): %s", e.Code, e.Op, e.Message)
	}
	return fmt.Sprintf("%s: %s", e.Code, e.Message)
}

// TopologicalSort returns ops in dependency order using a deterministic
// original-order tie break. Unknown inputs, unknown outputs, and cycles fail.
func (g *ComputationGraph) TopologicalSort() ([]*GraphOp, error) {
	n := len(g.Ops)
	if n == 0 {
		return nil, nil
	}
	index := make(map[string]int, n)
	for i, op := range g.Ops {
		if _, dup := index[op.ID]; dup {
			return nil, &TopoError{Code: "E_DUP_OP", Op: op.ID, Message: "duplicate op id"}
		}
		index[op.ID] = i
	}
	producer := map[string]int{}
	for i, op := range g.Ops {
		for _, out := range op.Outputs {
			if _, ok := g.Tensors[out]; !ok {
				return nil, &TopoError{Code: "E_UNKNOWN_TENSOR", Op: op.ID, Message: fmt.Sprintf("output tensor %q is not declared", out)}
			}
			if prev, dup := producer[out]; dup && prev != i {
				return nil, &TopoError{Code: "E_MULTI_PRODUCER", Op: op.ID, Message: fmt.Sprintf("tensor %q already produced by %q", out, g.Ops[prev].ID)}
			}
			producer[out] = i
		}
	}
	adj := make([][]int, n)
	indeg := make([]int, n)
	for i, op := range g.Ops {
		seen := map[int]bool{}
		for _, in := range op.Inputs {
			if _, ok := g.Tensors[in]; !ok {
				return nil, &TopoError{Code: "E_UNKNOWN_TENSOR", Op: op.ID, Message: fmt.Sprintf("input tensor %q is not declared", in)}
			}
			p, ok := producer[in]
			if !ok {
				continue
			}
			if p == i {
				return nil, &TopoError{Code: "E_CYCLE", Cycle: []string{op.ID, op.ID}, Message: "self dependency"}
			}
			if seen[p] {
				continue
			}
			seen[p] = true
			adj[p] = append(adj[p], i)
			indeg[i]++
		}
	}
	// Deterministic ready queue kept sorted by original op index.
	ready := make([]int, 0, n)
	for i := 0; i < n; i++ {
		if indeg[i] == 0 {
			ready = append(ready, i)
		}
	}
	order := make([]*GraphOp, 0, n)
	for len(ready) > 0 {
		// pick smallest original index
		minPos := 0
		for j := 1; j < len(ready); j++ {
			if ready[j] < ready[minPos] {
				minPos = j
			}
		}
		cur := ready[minPos]
		ready = append(ready[:minPos], ready[minPos+1:]...)
		order = append(order, g.Ops[cur])
		for _, nxt := range adj[cur] {
			indeg[nxt]--
			if indeg[nxt] == 0 {
				ready = append(ready, nxt)
			}
		}
	}
	if len(order) != n {
		cycle := findCycle(g.Ops, adj, indeg)
		return nil, &TopoError{Code: "E_CYCLE", Cycle: cycle, Message: "graph contains a dependency cycle"}
	}
	return order, nil
}

// HasCycle reports whether the graph contains a cycle.
func (g *ComputationGraph) HasCycle() bool {
	_, err := g.TopologicalSort()
	if err == nil {
		return false
	}
	te, ok := err.(*TopoError)
	return ok && te.Code == "E_CYCLE"
}

func findCycle(ops []*GraphOp, adj [][]int, indeg []int) []string {
	n := len(ops)
	// Nodes left with indeg>0 or downstream of them belong to / depend on cycles.
	state := make([]int, n) // 0 unvisited, 1 visiting, 2 done
	var stack []int
	var cycle []int
	var dfs func(int) bool
	dfs = func(u int) bool {
		state[u] = 1
		stack = append(stack, u)
		for _, v := range adj[u] {
			if state[v] == 1 {
				for i, x := range stack {
					if x == v {
						cycle = append(append([]int(nil), stack[i:]...), v)
						return true
					}
				}
			}
			if state[v] == 0 && dfs(v) {
				return true
			}
		}
		stack = stack[:len(stack)-1]
		state[u] = 2
		return false
	}
	for i := 0; i < n; i++ {
		if state[i] == 0 && dfs(i) {
			break
		}
	}
	out := make([]string, len(cycle))
	for i, idx := range cycle {
		out[i] = ops[idx].ID
	}
	return out
}

// Dependencies returns the direct predecessor op IDs for each op in order.
func (g *ComputationGraph) Dependencies() map[string][]string {
	producer := map[string]string{}
	for _, op := range g.Ops {
		for _, out := range op.Outputs {
			producer[out] = op.ID
		}
	}
	deps := make(map[string][]string, len(g.Ops))
	for _, op := range g.Ops {
		seen := map[string]bool{}
		for _, in := range op.Inputs {
			p := producer[in]
			if p != "" && p != op.ID && !seen[p] {
				seen[p] = true
				deps[op.ID] = append(deps[op.ID], p)
			}
		}
	}
	return deps
}

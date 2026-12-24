package ir

import "fmt"

// TensorRole classifies a tensor for HBM accounting and scheduling.
type TensorRole string

const (
	RoleActivation TensorRole = "activation"
	RoleWeight     TensorRole = "weight"
	RoleKVCache    TensorRole = "kv_cache"
	RoleOutput     TensorRole = "output"
	RoleParameter  TensorRole = "parameter"
)

// TensorNode is a named SSA value in the computation graph.
type TensorNode struct {
	Name      string          `json:"name" yaml:"name"`
	Shape     TensorShape     `json:"shape" yaml:"shape"`
	DType     DType           `json:"dtype" yaml:"dtype"`
	Role      TensorRole      `json:"role,omitempty" yaml:"role,omitempty"`
	Producer  string          `json:"producer,omitempty" yaml:"producer,omitempty"`
	Consumers []string        `json:"consumers,omitempty" yaml:"consumers,omitempty"`
	Sharding  *TensorSharding `json:"sharding,omitempty" yaml:"sharding,omitempty"`
	Attrs     map[string]any  `json:"attrs,omitempty" yaml:"attrs,omitempty"`
}

// Elements returns the element count.
func (t *TensorNode) Elements() int64 { return t.Shape.NumElements() }

// Bytes returns the full unsharded footprint.
func (t *TensorNode) Bytes() float64 { return t.Shape.Bytes(t.DType) }

// GraphOp is a single StableHLO-subset operation.
type GraphOp struct {
	ID      string         `json:"id" yaml:"id"`
	Kind    OpKind         `json:"kind" yaml:"kind"`
	Name    string         `json:"name" yaml:"name"`
	Inputs  []string       `json:"inputs" yaml:"inputs"`
	Outputs []string       `json:"outputs" yaml:"outputs"`
	Attrs   map[string]any `json:"attrs,omitempty" yaml:"attrs,omitempty"`
}

// IDOrName returns the stable identifier used in traces and diagnostics.
func (op *GraphOp) IDOrName() string {
	if op.ID != "" {
		return op.ID
	}
	if op.Name != "" {
		return op.Name
	}
	return "op"
}

// ComputationGraph is a DAG of tensor operations on a logical DeviceMesh.
type ComputationGraph struct {
	Name                string                 `json:"name" yaml:"name"`
	Mesh                DeviceMesh             `json:"mesh" yaml:"mesh"`
	Tensors             map[string]*TensorNode `json:"tensors" yaml:"tensors"`
	Ops                 []*GraphOp             `json:"ops" yaml:"ops"`
	Directives          []Directive            `json:"directives,omitempty" yaml:"directives,omitempty"`
	ExplicitCollectives []ExplicitCollective   `json:"explicit_collectives,omitempty" yaml:"explicit_collectives,omitempty"`
	Metadata            map[string]any         `json:"metadata,omitempty" yaml:"metadata,omitempty"`
}

// NewComputationGraph initializes an empty graph with maps ready for writes.
func NewComputationGraph(name string, mesh DeviceMesh) *ComputationGraph {
	return &ComputationGraph{
		Name:    name,
		Mesh:    mesh,
		Tensors: map[string]*TensorNode{},
		Ops:     []*GraphOp{},
	}
}

// AddTensor inserts a tensor, returning an error on duplicate names.
func (g *ComputationGraph) AddTensor(t *TensorNode) error {
	if t == nil || t.Name == "" {
		return fmt.Errorf("tensor must have a name")
	}
	if g.Tensors == nil {
		g.Tensors = map[string]*TensorNode{}
	}
	if _, exists := g.Tensors[t.Name]; exists {
		return fmt.Errorf("tensor %q already exists", t.Name)
	}
	if t.Role == "" {
		t.Role = RoleActivation
	}
	g.Tensors[t.Name] = t
	return nil
}

// AddOp appends an op and wires producer/consumer edges on its tensors.
func (g *ComputationGraph) AddOp(op *GraphOp) error {
	if op == nil {
		return fmt.Errorf("nil op")
	}
	if op.Name == "" {
		op.Name = fmt.Sprintf("op_%d", len(g.Ops))
	}
	if op.ID == "" {
		op.ID = op.Name
	}
	if len(op.Inputs) == 0 || len(op.Outputs) == 0 {
		return fmt.Errorf("op %q must have inputs and outputs", op.Name)
	}
	for _, in := range op.Inputs {
		t, ok := g.Tensors[in]
		if !ok {
			return fmt.Errorf("op %q references unknown input tensor %q", op.Name, in)
		}
		t.Consumers = appendUnique(t.Consumers, op.ID)
	}
	for _, out := range op.Outputs {
		t, ok := g.Tensors[out]
		if !ok {
			return fmt.Errorf("op %q references unknown output tensor %q", op.Name, out)
		}
		if t.Producer != "" && t.Producer != op.ID {
			return fmt.Errorf("tensor %q already produced by %q", out, t.Producer)
		}
		t.Producer = op.ID
	}
	g.Ops = append(g.Ops, op)
	return nil
}

// Tensor returns a tensor by name.
func (g *ComputationGraph) Tensor(name string) (*TensorNode, bool) {
	t, ok := g.Tensors[name]
	return t, ok
}

// Op returns an op by ID or name.
func (g *ComputationGraph) Op(id string) (*GraphOp, bool) {
	for _, op := range g.Ops {
		if op.ID == id || op.Name == id {
			return op, true
		}
	}
	return nil, false
}

// InputTensors returns tensors without a producer in declaration-stable order.
func (g *ComputationGraph) InputTensors(order []string) []*TensorNode {
	var out []*TensorNode
	seen := map[string]bool{}
	add := func(name string) {
		if seen[name] {
			return
		}
		if t, ok := g.Tensors[name]; ok && t.Producer == "" {
			seen[name] = true
			out = append(out, t)
		}
	}
	for _, name := range order {
		add(name)
	}
	for _, op := range g.Ops {
		for _, in := range op.Inputs {
			add(in)
		}
	}
	return out
}

// OutputTensors returns tensors without consumers.
func (g *ComputationGraph) OutputTensors() []*TensorNode {
	var out []*TensorNode
	for _, op := range g.Ops {
		for _, name := range op.Outputs {
			if t, ok := g.Tensors[name]; ok && len(t.Consumers) == 0 {
				out = append(out, t)
			}
		}
	}
	return out
}

// Clone deep-copies the graph structure and attributes.
func (g *ComputationGraph) Clone() *ComputationGraph {
	if g == nil {
		return nil
	}
	out := &ComputationGraph{
		Name:                g.Name,
		Mesh:                DeviceMesh{Name: g.Mesh.Name, Axes: append([]MeshAxis(nil), g.Mesh.Axes...)},
		Tensors:             make(map[string]*TensorNode, len(g.Tensors)),
		Ops:                 make([]*GraphOp, 0, len(g.Ops)),
		Directives:          append([]Directive(nil), g.Directives...),
		ExplicitCollectives: append([]ExplicitCollective(nil), g.ExplicitCollectives...),
		Metadata:            cloneMap(g.Metadata),
	}
	for name, t := range g.Tensors {
		nt := *t
		nt.Shape = append(TensorShape(nil), t.Shape...)
		nt.Consumers = append([]string(nil), t.Consumers...)
		nt.Attrs = cloneMap(t.Attrs)
		if t.Sharding != nil {
			s := t.Sharding.Clone()
			nt.Sharding = &s
		}
		out.Tensors[name] = &nt
	}
	for _, op := range g.Ops {
		no := *op
		no.Inputs = append([]string(nil), op.Inputs...)
		no.Outputs = append([]string(nil), op.Outputs...)
		no.Attrs = cloneMap(op.Attrs)
		out.Ops = append(out.Ops, &no)
	}
	return out
}

func cloneMap(in map[string]any) map[string]any {
	if in == nil {
		return nil
	}
	out := make(map[string]any, len(in))
	for k, v := range in {
		out[k] = v
	}
	return out
}

func appendUnique(list []string, item string) []string {
	for _, x := range list {
		if x == item {
			return list
		}
	}
	return append(list, item)
}

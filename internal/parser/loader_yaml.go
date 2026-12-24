package parser

import (
	"encoding/json"
	"fmt"
	"strings"

	"gopkg.in/yaml.v3"

	"github.com/cheranrajamanikam/shardcraft/pkg/ir"
)

// ShardingSpec is the declarative YAML/JSON form of a tensor sharding:
//
//	sharding: {dims: [["data"], ["tensor"], []], unreduced: ["expert"], closed: [1]}
type ShardingSpec struct {
	Mesh      string     `json:"mesh,omitempty" yaml:"mesh,omitempty"`
	Dims      [][]string `json:"dims" yaml:"dims"`
	Unreduced []string   `json:"unreduced,omitempty" yaml:"unreduced,omitempty"`
	Closed    []int      `json:"closed,omitempty" yaml:"closed,omitempty"`
	Priority  []int      `json:"priority,omitempty" yaml:"priority,omitempty"`
}

// ToSharding converts the declarative spec into an IR sharding.
func (s ShardingSpec) ToSharding(defaultMesh string) ir.TensorSharding {
	mesh := s.Mesh
	if mesh == "" {
		mesh = defaultMesh
	}
	ts := ir.TensorSharding{Mesh: mesh}
	closed := map[int]bool{}
	for _, c := range s.Closed {
		closed[c] = true
	}
	for i, axes := range s.Dims {
		dim := ir.DimensionSharding{Closed: closed[i]}
		if i < len(s.Priority) {
			dim.Priority = s.Priority[i]
		}
		for _, a := range axes {
			if a != "" {
				dim.Axes = append(dim.Axes, ir.AxisRef{Name: a})
			}
		}
		ts.Dims = append(ts.Dims, dim)
	}
	for _, a := range s.Unreduced {
		if a != "" {
			ts.Unreduced = append(ts.Unreduced, ir.AxisRef{Name: a})
		}
	}
	return ts
}

// FromSharding converts an IR sharding to its declarative form.
func FromSharding(ts ir.TensorSharding) ShardingSpec {
	out := ShardingSpec{Mesh: ts.Mesh, Unreduced: ts.UnreducedNames()}
	for i, d := range ts.Dims {
		out.Dims = append(out.Dims, ts.AxisNames(i))
		if d.Closed {
			out.Closed = append(out.Closed, i)
		}
		if d.Priority != 0 {
			for len(out.Priority) <= i {
				out.Priority = append(out.Priority, 0)
			}
			out.Priority[i] = d.Priority
		}
	}
	return out
}

// TensorSpec declares a graph tensor.
type TensorSpec struct {
	Name     string         `json:"name" yaml:"name"`
	Shape    []int64        `json:"shape" yaml:"shape"`
	DType    string         `json:"dtype" yaml:"dtype"`
	Role     string         `json:"role,omitempty" yaml:"role,omitempty"`
	Sharding *ShardingSpec  `json:"sharding,omitempty" yaml:"sharding,omitempty"`
	Attrs    map[string]any `json:"attrs,omitempty" yaml:"attrs,omitempty"`
}

// OpSpec declares one operation. Outputs not listed under tensors can be
// materialized automatically from OutputShape + OutputDType.
type OpSpec struct {
	Name        string         `json:"name" yaml:"name"`
	Kind        string         `json:"kind" yaml:"kind"`
	Inputs      []string       `json:"inputs" yaml:"inputs"`
	Outputs     []string       `json:"outputs" yaml:"outputs"`
	OutputShape []int64        `json:"output_shape,omitempty" yaml:"output_shape,omitempty"`
	OutputDType string         `json:"output_dtype,omitempty" yaml:"output_dtype,omitempty"`
	Role        string         `json:"role,omitempty" yaml:"role,omitempty"`
	Attrs       map[string]any `json:"attrs,omitempty" yaml:"attrs,omitempty"`
}

// DirectiveSpec declares a compiler directive in YAML/JSON.
type DirectiveSpec struct {
	Kind      string         `json:"kind" yaml:"kind"`
	ID        string         `json:"id,omitempty" yaml:"id,omitempty"`
	Target    string         `json:"target,omitempty" yaml:"target,omitempty"`
	Targets   []string       `json:"targets,omitempty" yaml:"targets,omitempty"`
	Group     string         `json:"group,omitempty" yaml:"group,omitempty"`
	Sharding  *ShardingSpec  `json:"sharding,omitempty" yaml:"sharding,omitempty"`
	Shardings []ShardingSpec `json:"shardings,omitempty" yaml:"shardings,omitempty"`
	Direction string         `json:"direction,omitempty" yaml:"direction,omitempty"`
	Inputs    []string       `json:"inputs,omitempty" yaml:"inputs,omitempty"`
	Outputs   []string       `json:"outputs,omitempty" yaml:"outputs,omitempty"`
	Attrs     map[string]any `json:"attrs,omitempty" yaml:"attrs,omitempty"`
}

// WorkloadDoc is the declarative workload graph schema accepted by the loader.
type WorkloadDoc struct {
	ID         string          `json:"id,omitempty" yaml:"id,omitempty"`
	Name       string          `json:"name" yaml:"name"`
	Summary    string          `json:"summary,omitempty" yaml:"summary,omitempty"`
	Category   string          `json:"category,omitempty" yaml:"category,omitempty"`
	Topology   string          `json:"topology,omitempty" yaml:"topology,omitempty"`
	Algo       string          `json:"algo,omitempty" yaml:"algo,omitempty"`
	Mesh       ir.DeviceMesh   `json:"mesh" yaml:"mesh"`
	Tensors    []TensorSpec    `json:"tensors" yaml:"tensors"`
	Ops        []OpSpec        `json:"ops" yaml:"ops"`
	Directives []DirectiveSpec `json:"directives,omitempty" yaml:"directives,omitempty"`
	Metadata   map[string]any  `json:"metadata,omitempty" yaml:"metadata,omitempty"`
}

// ParseWorkloadYAML parses a declarative YAML workload graph.
func ParseWorkloadYAML(data []byte) (*ir.ComputationGraph, error) {
	var doc WorkloadDoc
	dec := yaml.NewDecoder(strings.NewReader(string(data)))
	dec.KnownFields(true)
	if err := dec.Decode(&doc); err != nil {
		return nil, Diagnostics{{Severity: "error", Line: 1, Column: 1, Message: "yaml: " + err.Error()}}
	}
	return docToGraph(doc)
}

// ParseWorkloadJSON parses the JSON encoding of WorkloadDoc.
func ParseWorkloadJSON(data []byte) (*ir.ComputationGraph, error) {
	var doc WorkloadDoc
	dec := json.NewDecoder(strings.NewReader(string(data)))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&doc); err != nil {
		return nil, Diagnostics{{Severity: "error", Line: 1, Column: 1, Message: "json: " + err.Error()}}
	}
	return docToGraph(doc)
}

// LoadWorkload selects JSON or YAML loading based on format (or content).
func LoadWorkload(data []byte, format string) (*ir.ComputationGraph, error) {
	switch strings.ToLower(strings.TrimSpace(format)) {
	case "json":
		return ParseWorkloadJSON(data)
	case "yaml", "yml":
		return ParseWorkloadYAML(data)
	case "mlir", "sdy":
		return ParseModule(string(data))
	case "", "auto":
		trimmed := strings.TrimSpace(string(data))
		if strings.HasPrefix(trimmed, "{") {
			if g, err := ParseWorkloadJSON(data); err == nil {
				return g, nil
			}
		}
		if strings.Contains(trimmed, "func.func") || strings.HasPrefix(trimmed, "sdy.mesh") {
			return ParseModule(string(data))
		}
		return ParseWorkloadYAML(data)
	default:
		return nil, fmt.Errorf("unsupported workload format %q", format)
	}
}

func docToGraph(doc WorkloadDoc) (*ir.ComputationGraph, error) {
	if err := doc.Mesh.Validate(); err != nil {
		return nil, fmt.Errorf("workload mesh: %w", err)
	}
	if len(doc.Ops) == 0 {
		return nil, fmt.Errorf("workload %q has no operations", doc.Name)
	}
	name := doc.Name
	if name == "" {
		name = doc.ID
	}
	g := ir.NewComputationGraph(name, doc.Mesh)
	if doc.ID != "" {
		g.Metadata = map[string]any{"preset_id": doc.ID}
	}
	if doc.Summary != "" {
		g.Metadata["summary"] = doc.Summary
	}
	if doc.Category != "" {
		g.Metadata["category"] = doc.Category
	}
	for k, v := range doc.Metadata {
		g.Metadata[k] = v
	}
	for _, ts := range doc.Tensors {
		dtype, err := ir.ParseDType(ts.DType)
		if err != nil {
			return nil, fmt.Errorf("tensor %q: %w", ts.Name, err)
		}
		t := &ir.TensorNode{
			Name:  ts.Name,
			Shape: ir.TensorShape(append([]int64(nil), ts.Shape...)),
			DType: dtype,
			Role:  ir.TensorRole(ts.Role),
			Attrs: ts.Attrs,
		}
		if t.Role == "" {
			t.Role = ir.RoleActivation
		}
		if ts.Sharding != nil {
			sh := ts.Sharding.ToSharding(doc.Mesh.Name)
			t.Sharding = &sh
		}
		if err := g.AddTensor(t); err != nil {
			return nil, err
		}
	}
	for _, os := range doc.Ops {
		kind, err := ir.ParseOpKind(os.Kind)
		if err != nil {
			return nil, fmt.Errorf("op %q: %w", os.Name, err)
		}
		if len(os.Outputs) == 0 {
			return nil, fmt.Errorf("op %q must list at least one output", os.Name)
		}
		for _, outName := range os.Outputs {
			if _, exists := g.Tensors[outName]; exists {
				continue
			}
			if len(os.OutputShape) == 0 && (kind == ir.OpDotGeneral || kind == ir.OpFlashAttention || kind == ir.OpMoERouter || kind == ir.OpConvolution || kind == ir.OpReduce || kind == ir.OpTranspose || kind == ir.OpReshape) {
				return nil, fmt.Errorf("op %q output %q is not declared and has no output_shape", os.Name, outName)
			}
			shape := ir.TensorShape(append([]int64(nil), os.OutputShape...))
			if len(shape) == 0 {
				// Elementwise-like ops inherit the first input shape when omitted.
				if len(os.Inputs) > 0 {
					if in := g.Tensors[os.Inputs[0]]; in != nil {
						shape = append(ir.TensorShape(nil), in.Shape...)
					}
				}
			}
			dt := os.OutputDType
			if dt == "" && len(os.Inputs) > 0 {
				if in := g.Tensors[os.Inputs[0]]; in != nil {
					dt = string(in.DType)
				}
			}
			dtype, err := ir.ParseDType(dt)
			if err != nil {
				return nil, fmt.Errorf("op %q output %q: %w", os.Name, outName, err)
			}
			role := os.Role
			if role == "" {
				role = string(ir.RoleActivation)
			}
			if err := g.AddTensor(&ir.TensorNode{Name: outName, Shape: shape, DType: dtype, Role: ir.TensorRole(role)}); err != nil {
				return nil, fmt.Errorf("op %q: %w", os.Name, err)
			}
		}
		opName := os.Name
		if opName == "" {
			opName = os.Outputs[0]
		}
		op := &ir.GraphOp{ID: opName, Kind: kind, Name: opName, Inputs: append([]string(nil), os.Inputs...), Outputs: append([]string(nil), os.Outputs...), Attrs: os.Attrs}
		if err := g.AddOp(op); err != nil {
			return nil, fmt.Errorf("op %q: %w", opName, err)
		}
	}
	for _, ds := range doc.Directives {
		d := ir.Directive{
			ID:      ds.ID,
			Kind:    ir.DirectiveKind(strings.TrimPrefix(ds.Kind, "sdy.")),
			Target:  ds.Target,
			Targets: append([]string(nil), ds.Targets...),
			Group:   ds.Group,
			Inputs:  append([]string(nil), ds.Inputs...),
			Outputs: append([]string(nil), ds.Outputs...),
			Attrs:   ds.Attrs,
		}
		if d.ID == "" {
			d.ID = fmt.Sprintf("%s_%d", d.Kind, len(g.Directives))
		}
		if ds.Direction != "" {
			dir, err := ir.ParseBarrierDirection(ds.Direction)
			if err != nil {
				return nil, err
			}
			d.Direction = dir
		}
		if ds.Sharding != nil {
			sh := ds.Sharding.ToSharding(doc.Mesh.Name)
			d.Sharding = &sh
		}
		for _, ss := range ds.Shardings {
			d.Shardings = append(d.Shardings, ss.ToSharding(doc.Mesh.Name))
		}
		if d.Kind == ir.DirectiveShardingConstraint && d.Sharding != nil {
			if t := g.Tensors[d.Target]; t != nil && t.Sharding == nil {
				cp := d.Sharding.Clone()
				t.Sharding = &cp
			}
		}
		g.Directives = append(g.Directives, d)
	}
	if doc.Metadata != nil {
		if ret, ok := doc.Metadata["return"]; ok {
			switch v := ret.(type) {
			case []any:
				names := make([]string, 0, len(v))
				for _, x := range v {
					names = append(names, fmt.Sprint(x))
				}
				g.Metadata["return"] = names
			case []string:
				g.Metadata["return"] = v
			}
		}
	}
	// Mark terminal tensors that have no consumers as outputs unless already typed.
	for _, t := range g.Tensors {
		if len(t.Consumers) == 0 && t.Producer != "" && t.Role == ir.RoleActivation {
			t.Role = ir.RoleOutput
		}
	}
	if err := ir.VerifyGraph(g); err != nil {
		return nil, err
	}
	return g, nil
}

package ir

import (
	"fmt"
	"sort"
	"strconv"
	"strings"
)

// FormatTensorType renders tensor<4x4096x8192xbf16> or tensor<bf16> for scalars.
func FormatTensorType(shape TensorShape, dtype DType) string {
	if len(shape) == 0 {
		return "tensor<" + dtype.MLIRName() + ">"
	}
	parts := make([]string, len(shape))
	for i, d := range shape {
		parts[i] = strconv.FormatInt(d, 10)
	}
	parts = append(parts, dtype.MLIRName())
	return "tensor<" + strings.Join(parts, "x") + ">"
}

// PrintCanonical renders the full module: mesh, sharding declarations, function
// signature, ops with attrs, compiler directives, and explicit collectives.
func PrintCanonical(g *ComputationGraph) string {
	if g == nil {
		return ""
	}
	var b strings.Builder
	b.WriteString(g.Mesh.FormatMeshDecl())
	b.WriteString("\n\n")

	// Materialize referenced sharding attrs as top-level aliases for readability.
	aliases := map[string]string{}
	aliasList := []string{}
	addAlias := func(ts *TensorSharding) string {
		if ts == nil {
			return ""
		}
		attr := ts.FormatAttr()
		if _, ok := aliases[attr]; !ok {
			name := fmt.Sprintf("#sdy.sharding_%d", len(aliasList))
			aliases[attr] = name
			aliasList = append(aliasList, attr)
		}
		return aliases[attr]
	}
	for _, t := range sortedTensors(g) {
		if t.Sharding != nil {
			addAlias(t.Sharding)
		}
	}
	for i := range g.Directives {
		d := &g.Directives[i]
		addAlias(d.Sharding)
		for j := range d.Shardings {
			addAlias(&d.Shardings[j])
		}
	}
	for i := range g.ExplicitCollectives {
		addAlias(g.ExplicitCollectives[i].OutSharding)
	}
	// Emit actual attributes (not aliases) to keep the module self-contained.
	for _, attr := range aliasList {
		b.WriteString("#sdy.sharding = " + attr + "\n")
	}
	if len(aliasList) > 0 {
		b.WriteString("\n")
	}

	inputs := inputOrder(g)
	outputs := outputOrder(g)
	b.WriteString("func.func @" + safeName(g.Name, "main") + "(")
	for i, t := range inputs {
		if i > 0 {
			b.WriteString(", ")
		}
		b.WriteString("%" + safeName(t.Name, "arg") + ": " + FormatTensorType(t.Shape, t.DType))
		if t.Sharding != nil {
			b.WriteString(" {sdy.sharding = " + t.Sharding.FormatAttr() + "}")
		}
	}
	b.WriteString(")")
	if len(outputs) == 1 {
		b.WriteString(" -> " + FormatTensorType(outputs[0].Shape, outputs[0].DType))
	} else if len(outputs) > 1 {
		b.WriteString(" -> (")
		for i, t := range outputs {
			if i > 0 {
				b.WriteString(", ")
			}
			b.WriteString(FormatTensorType(t.Shape, t.DType))
		}
		b.WriteString(")")
	}
	b.WriteString(" {\n")

	order := g.Ops
	if sorted, err := g.TopologicalSort(); err == nil {
		order = sorted
	}
	for _, op := range order {
		b.WriteString("  ")
		for i, out := range op.Outputs {
			if i > 0 {
				b.WriteString(", ")
			}
			b.WriteString("%" + safeName(out, "v"))
		}
		prefix := "stablehlo."
		if op.Kind == OpParameter {
			prefix = "stablehlo."
		}
		b.WriteString(" = " + prefix + string(op.Kind) + " ")
		for i, in := range op.Inputs {
			if i > 0 {
				b.WriteString(", ")
			}
			b.WriteString("%" + safeName(in, "v"))
		}
		if len(op.Attrs) > 0 {
			b.WriteString(" {")
			keys := make([]string, 0, len(op.Attrs))
			for k := range op.Attrs {
				if k == "name" {
					continue
				}
				keys = append(keys, k)
			}
			sort.Strings(keys)
			for i, k := range keys {
				if i > 0 {
					b.WriteString(", ")
				}
				b.WriteString(k + " = " + formatAttrValue(op.Attrs[k]))
			}
			b.WriteString("}")
		}
		b.WriteString(" : (")
		for i, in := range op.Inputs {
			if i > 0 {
				b.WriteString(", ")
			}
			if t, ok := g.Tensors[in]; ok {
				b.WriteString(FormatTensorType(t.Shape, t.DType))
			} else {
				b.WriteString("tensor<0xf32>")
			}
		}
		b.WriteString(") -> ")
		if len(op.Outputs) == 1 {
			if t, ok := g.Tensors[op.Outputs[0]]; ok {
				b.WriteString(FormatTensorType(t.Shape, t.DType))
			}
		} else {
			b.WriteString("(")
			for i, out := range op.Outputs {
				if i > 0 {
					b.WriteString(", ")
				}
				if t, ok := g.Tensors[out]; ok {
					b.WriteString(FormatTensorType(t.Shape, t.DType))
				}
			}
			b.WriteString(")")
		}
		b.WriteString("\n")
	}

	for _, c := range g.ExplicitCollectives {
		b.WriteString("  " + formatCollective(c, g) + "\n")
	}
	for _, d := range g.Directives {
		b.WriteString("  " + formatDirective(d) + "\n")
	}

	b.WriteString("  return ")
	for i, t := range outputs {
		if i > 0 {
			b.WriteString(", ")
		}
		b.WriteString("%" + safeName(t.Name, "out"))
	}
	if len(outputs) > 0 {
		b.WriteString(" : ")
		if len(outputs) == 1 {
			b.WriteString(FormatTensorType(outputs[0].Shape, outputs[0].DType))
		} else {
			b.WriteString("(")
			for i, t := range outputs {
				if i > 0 {
					b.WriteString(", ")
				}
				b.WriteString(FormatTensorType(t.Shape, t.DType))
			}
			b.WriteString(")")
		}
	}
	b.WriteString("\n}\n")
	return b.String()
}

// PrintSharding renders a one-line sharding summary for logs and diffs.
func PrintSharding(ts TensorSharding) string { return ts.FormatAttr() }

func formatDirective(d Directive) string {
	switch d.Kind {
	case DirectiveShardingConstraint:
		return fmt.Sprintf("sdy.sharding_constraint %%%s, sharding=%s", safeName(d.Target, "v"), shardingOrEmpty(d.Sharding))
	case DirectiveShardingGroup:
		parts := make([]string, len(d.Targets))
		for i, t := range d.Targets {
			parts[i] = "%" + safeName(t, "v")
		}
		return fmt.Sprintf("sdy.sharding_group @%s = [%s]", safeName(d.Group, "group"), strings.Join(parts, ", "))
	case DirectivePropagationBarrier:
		dir := d.Direction
		if dir == "" {
			dir = BarrierNone
		}
		if d.Target == "" {
			return fmt.Sprintf("sdy.propagation_barrier all, direction=%q", dir)
		}
		return fmt.Sprintf("sdy.propagation_barrier %%%s, direction=%q", safeName(d.Target, "op"), dir)
	case DirectiveReshard:
		return fmt.Sprintf("sdy.reshard %%%s, sharding=%s", safeName(d.Target, "v"), shardingOrEmpty(d.Sharding))
	case DirectiveManualComputation:
		ins := make([]string, len(d.Inputs))
		for i, t := range d.Inputs {
			ins[i] = "%" + safeName(t, "in")
		}
		outs := make([]string, len(d.Outputs))
		for i, t := range d.Outputs {
			outs[i] = "%" + safeName(t, "out")
		}
		attrs := []string{}
		if d.Group != "" {
			attrs = append(attrs, "name = \""+d.Group+"\"")
		}
		attrs = append(attrs, "in_shardings = "+formatShardingList(d.Shardings, len(d.Inputs)))
		attrs = append(attrs, "out_shardings = "+formatShardingList(d.Shardings, -len(d.Outputs)))
		return fmt.Sprintf("sdy.manual_computation(%s) -> (%s) {%s}", strings.Join(ins, ", "), strings.Join(outs, ", "), strings.Join(attrs, ", "))
	default:
		return fmt.Sprintf("// unknown directive %s", d.Kind)
	}
}

func shardingOrEmpty(ts *TensorSharding) string {
	if ts == nil {
		return "#sdy.sharding<@mesh, []>"
	}
	return ts.FormatAttr()
}

func formatShardingList(list []TensorSharding, split int) string {
	var items []TensorSharding
	if split >= 0 {
		if len(list) >= split {
			items = list[:split]
		} else {
			items = list
		}
	} else {
		n := -split
		if len(list) >= n {
			items = list[len(list)-n:]
		} else {
			items = list
		}
	}
	parts := make([]string, len(items))
	for i, s := range items {
		parts[i] = s.FormatAttr()
	}
	return "[" + strings.Join(parts, ", ") + "]"
}

func formatCollective(c ExplicitCollective, g *ComputationGraph) string {
	ins := make([]string, len(c.Inputs))
	for i, t := range c.Inputs {
		ins[i] = "%" + safeName(t, "v")
	}
	outs := make([]string, len(c.Outputs))
	for i, t := range c.Outputs {
		outs[i] = "%" + safeName(t, "v")
	}
	head := strings.Join(outs, ", ") + " = sdy." + string(c.Kind) + " "
	switch c.Kind {
	case CollectiveAllReduce, CollectiveReduceScatter, CollectiveAllToAll:
		head += fmt.Sprintf("%q", c.Axis) + " " + strings.Join(ins, ", ")
	case CollectiveAllGather, CollectiveAllSlice:
		axes := c.Axes
		if len(axes) == 0 && c.Axis != "" {
			axes = []string{c.Axis}
		}
		parts := make([]string, len(axes))
		for i, a := range axes {
			parts[i] = fmt.Sprintf("%q", a)
		}
		head += "[{" + strings.Join(parts, ", ") + "}] " + strings.Join(ins, ", ")
	case CollectiveCollectivePermute:
		head += strings.Join(ins, ", ")
	}
	var extras []string
	if len(c.SourceTargets) > 0 {
		pairs := make([]string, len(c.SourceTargets))
		for i, p := range c.SourceTargets {
			pairs[i] = fmt.Sprintf("[%d, %d]", p[0], p[1])
		}
		extras = append(extras, "source_target_pairs = ["+strings.Join(pairs, ", ")+"]")
	}
	if c.InSharding != nil {
		extras = append(extras, "in_sharding = "+c.InSharding.FormatAttr())
	}
	if c.OutSharding != nil {
		extras = append(extras, "out_sharding = "+c.OutSharding.FormatAttr())
	}
	if len(extras) > 0 {
		head += ", " + strings.Join(extras, ", ")
	}
	if t := c.Attrs["result_type"]; t != nil {
		head += " : " + fmt.Sprint(t)
	} else if g != nil && len(c.Outputs) > 0 {
		if out, ok := g.Tensors[c.Outputs[0]]; ok {
			head += " : " + FormatTensorType(out.Shape, out.DType)
		}
	}
	return head
}

func formatAttrValue(v any) string {
	switch x := v.(type) {
	case string:
		return strconv.Quote(x)
	case bool:
		return strconv.FormatBool(x)
	case int:
		return strconv.Itoa(x)
	case int64:
		return strconv.FormatInt(x, 10)
	case float64:
		return strconv.FormatFloat(x, 'g', -1, 64)
	case []string:
		parts := make([]string, len(x))
		for i, s := range x {
			parts[i] = strconv.Quote(s)
		}
		return "[" + strings.Join(parts, ", ") + "]"
	case []int:
		parts := make([]string, len(x))
		for i, n := range x {
			parts[i] = strconv.Itoa(n)
		}
		return "[" + strings.Join(parts, ", ") + "]"
	case []any:
		parts := make([]string, len(x))
		for i, e := range x {
			parts[i] = formatAttrValue(e)
		}
		return "[" + strings.Join(parts, ", ") + "]"
	default:
		return fmt.Sprint(x)
	}
}

func sortedTensors(g *ComputationGraph) []*TensorNode {
	names := make([]string, 0, len(g.Tensors))
	for n := range g.Tensors {
		names = append(names, n)
	}
	sort.Strings(names)
	out := make([]*TensorNode, 0, len(names))
	for _, n := range names {
		if t := g.Tensors[n]; t != nil {
			out = append(out, t)
		}
	}
	return out
}

func inputOrder(g *ComputationGraph) []*TensorNode {
	seen := map[string]bool{}
	var out []*TensorNode
	for _, op := range g.Ops {
		for _, in := range op.Inputs {
			if seen[in] {
				continue
			}
			if t, ok := g.Tensors[in]; ok && t.Producer == "" {
				seen[in] = true
				out = append(out, t)
			}
		}
	}
	// Include unused declared inputs deterministically.
	for _, t := range sortedTensors(g) {
		if t.Producer == "" && !seen[t.Name] && len(t.Consumers) == 0 {
			seen[t.Name] = true
			out = append(out, t)
		}
	}
	return out
}

func outputOrder(g *ComputationGraph) []*TensorNode {
	if g.Metadata != nil {
		if v, ok := g.Metadata["return"]; ok {
			var names []string
			switch x := v.(type) {
			case []string:
				names = x
			case []any:
				for _, e := range x {
					names = append(names, fmt.Sprint(e))
				}
			}
			if len(names) > 0 {
				out := make([]*TensorNode, 0, len(names))
				for _, n := range names {
					if t, ok := g.Tensors[n]; ok {
						out = append(out, t)
					}
				}
				if len(out) > 0 {
					return out
				}
			}
		}
	}
	return g.OutputTensors()
}

func safeName(s, fallback string) string {
	if s == "" {
		return fallback
	}
	var b strings.Builder
	for i, r := range s {
		ok := (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9' && i > 0) || r == '_' || r == '-'
		if ok {
			b.WriteRune(r)
		} else {
			b.WriteByte('_')
		}
	}
	if b.Len() == 0 {
		return fallback
	}
	return b.String()
}

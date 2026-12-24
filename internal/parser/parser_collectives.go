package parser

import (
	"strings"

	"github.com/cheranrajamanikam/shardcraft/pkg/ir"
)

// parseExplicitCollective parses the body of an sdy collective after its
// mnemonic has been consumed. assigned holds the SSA result names.
func (p *Parser) parseExplicitCollective(kind string, assigned []string) ir.ExplicitCollective {
	c := ir.ExplicitCollective{Kind: ir.ExplicitCollectiveKind(kind)}
	c.Name = kind + "_" + itoa(len(assigned))
	if len(assigned) > 0 {
		c.Name = assigned[0]
	}
	switch kind {
	case "all_reduce", "reduce_scatter", "all_to_all":
		c.Axis = p.parseCollectiveAxis()
		refs := p.parseCollectiveInputs()
		c.Inputs = refs
	case "all_gather", "all_slice":
		if p.atPunct("[") {
			p.next()
			p.expectPunct("{")
			for !p.atPunct("}") && p.cur().Kind != TokEOF && p.cur().Kind != TokNewline {
				name := p.parseAxisName()
				if name != "" {
					c.Axes = append(c.Axes, name)
				}
				if !p.matchPunct(",") {
					break
				}
			}
			p.expectPunct("}")
			p.expectPunct("]")
		} else {
			axis := p.parseCollectiveAxis()
			if axis != "" {
				c.Axes = []string{axis}
			}
		}
		c.Inputs = p.parseCollectiveInputs()
	case "collective_permute":
		c.Inputs = p.parseCollectiveInputs()
	default:
		p.errorf(p.cur(), "unknown collective kind %q", kind)
		p.recoverStatement()
		return c
	}
	if len(c.Axes) > 0 {
		c.Axis = c.Axes[0]
	}
	// Optional named arguments after inputs: out_sharding=, in_sharding=,
	// source_target_pairs=, reduction=, group=.
	for p.matchPunct(",") {
		if p.cur().Kind != TokIdent {
			break
		}
		key := p.next().Text
		if !p.expectPunct("=") {
			break
		}
		switch key {
		case "out_sharding":
			ts := p.parseShardingAttr()
			c.OutSharding = &ts
		case "in_sharding":
			ts := p.parseShardingAttr()
			c.InSharding = &ts
		case "source_target_pairs":
			if p.expectPunct("[") {
				for !p.atPunct("]") && p.cur().Kind != TokEOF {
					if p.expectPunct("[") {
						src := int(p.parseIntLit("source rank"))
						p.matchPunct(",")
						dst := int(p.parseIntLit("target rank"))
						p.expectPunct("]")
						c.SourceTargets = append(c.SourceTargets, [2]int{src, dst})
					}
					if !p.matchPunct(",") {
						if !p.atPunct("]") {
							p.errorf(p.cur(), "expected ',' or ']' in source_target_pairs")
						}
						break
					}
				}
				p.expectPunct("]")
			}
		case "reduction":
			if p.cur().Kind == TokString || p.cur().Kind == TokIdent {
				c.Reduction = strings.Trim(p.next().Text, `"`)
			}
		case "group":
			if p.expectPunct("[") {
				for !p.atPunct("]") && p.cur().Kind != TokEOF {
					if p.cur().Kind == TokLocalVar {
						ref, _ := p.parseLocalRef()
						c.Group = append(c.Group, p.resolveLocalOrTensor(nil, ref))
					} else if p.cur().Kind == TokNumber {
						c.Group = append(c.Group, p.next().Text)
					} else {
						p.next()
					}
					if !p.matchPunct(",") {
						break
					}
				}
				p.expectPunct("]")
			}
		default:
			// Preserve unknown attributes for forward compatibility.
			if c.Attrs == nil {
				c.Attrs = map[string]any{}
			}
			c.Attrs[key] = p.parseAttrValue()
		}
	}
	if len(c.Inputs) == 0 {
		p.errorf(p.cur(), "collective sdy.%s requires an input value", kind)
	}
	// Optional result type annotation.
	var outShapes []ir.TensorShape
	var outDTypes []ir.DType
	if p.matchPunct(":") {
		shapes, dtypes, ok := p.parseTypeList()
		if ok {
			outShapes, outDTypes = shapes, dtypes
		}
	}
	c.Outputs = assigned
	if c.Attrs == nil {
		c.Attrs = map[string]any{}
	}
	if len(outShapes) > 0 {
		c.Attrs["result_type"] = ir.FormatTensorType(outShapes[0], outDTypes[0])
	}
	// Outputs are materialized from result_type in registerCollective.
	return c
}

func (p *Parser) parseCollectiveAxis() string {
	tok := p.cur()
	switch tok.Kind {
	case TokString:
		p.next()
		return strings.Trim(tok.Text, `"`)
	case TokIdent:
		p.next()
		return tok.Text
	default:
		p.errorf(tok, "expected collective mesh axis, got %q", tok.Text)
		return ""
	}
}

func (p *Parser) parseCollectiveInputs() []string {
	var inputs []string
	for p.cur().Kind == TokLocalVar {
		ref, _ := p.parseLocalRef()
		inputs = append(inputs, p.resolveLocalOrTensor(p.graph, ref))
		if p.atPunct(",") {
			// Do not consume a comma that introduces the named-argument list.
			nxt := p.peek(1)
			if nxt.Kind == TokIdent && (nxt.Text == "out_sharding" || nxt.Text == "in_sharding" || nxt.Text == "source_target_pairs" || nxt.Text == "reduction" || nxt.Text == "group") {
				break
			}
			p.next()
			continue
		}
		break
	}
	return inputs
}

// registerCollective materializes output tensors for an explicit collective
// using its parsed result type and appends it to the graph.
func (p *Parser) registerCollective(g *ir.ComputationGraph, c ir.ExplicitCollective, assigned []string) {
	// We cannot take the address of the local c safely with a side map unless we
	// transfer entries by scanning; instead parse result_type from Attrs.
	if c.Attrs != nil {
		if rt, ok := c.Attrs["result_type"].(string); ok && rt != "" {
			raw := strings.TrimPrefix(rt, "tensor<")
			raw = strings.TrimSuffix(raw, ">")
			shape, dtype, err := parseTensorTypeText(raw)
			if err == nil {
				for _, name := range assigned {
					if existing, exists := g.Tensors[name]; exists {
						_ = existing
						continue
					}
					t := &ir.TensorNode{Name: name, Shape: shape, DType: dtype, Role: ir.RoleActivation}
					_ = g.AddTensor(t)
					p.locals[name] = name
				}
			} else {
				p.errorf(p.cur(), "invalid collective result type %q: %v", rt, err)
			}
		}
	}
	for _, in := range c.Inputs {
		if _, ok := g.Tensors[in]; !ok {
			p.errorf(p.cur(), "collective %s references unknown input %%%s", c.Name, in)
		}
	}
	for _, out := range c.Outputs {
		if _, ok := g.Tensors[out]; !ok {
			p.errorf(p.cur(), "collective %s has unknown output %%%s", c.Name, out)
		}
	}
	g.ExplicitCollectives = append(g.ExplicitCollectives, c)
}

// sdy.manual_computation(%a, %b) -> (%c) {name = "...", in_shardings=[...], out_shardings=[...]}
func (p *Parser) parseManualComputation(g *ir.ComputationGraph, opTok Token) {
	if !p.expectPunct("(") {
		p.recoverStatement()
		return
	}
	var inputs []string
	for !p.atPunct(")") && p.cur().Kind != TokEOF && p.cur().Kind != TokNewline {
		if p.cur().Kind != TokLocalVar {
			p.errorf(p.cur(), "expected SSA value in manual_computation inputs, got %q", p.cur().Text)
			break
		}
		ref, _ := p.parseLocalRef()
		inputs = append(inputs, p.resolveLocalOrTensor(g, ref))
		if !p.matchPunct(",") {
			break
		}
	}
	if !p.expectPunct(")") {
		p.recoverStatement()
		return
	}
	var outputs []string
	if p.matchPunct("->") {
		if p.expectPunct("(") {
			for !p.atPunct(")") && p.cur().Kind != TokEOF && p.cur().Kind != TokNewline {
				if p.cur().Kind == TokLocalVar {
					ref, _ := p.parseLocalRef()
					outputs = append(outputs, p.resolveLocalOrTensor(g, ref))
				} else {
					// Tolerate inline tensor types in manual result signatures.
					if p.cur().Kind == TokIdent && p.cur().Text == "tensor" {
						p.parseTensorType()
					} else {
						p.errorf(p.cur(), "expected SSA value or tensor type in manual_computation results, got %q", p.cur().Text)
						break
					}
				}
				if !p.matchPunct(",") {
					break
				}
			}
			if !p.expectPunct(")") {
				p.recoverStatement()
				return
			}
		}
	}
	// Optional attributes block with in/out shardings.
	attrs := map[string]any{}
	var inShardings, outShardings []ir.TensorSharding
	if p.atPunct("{") {
		p.next()
		for !p.atPunct("}") && p.cur().Kind != TokEOF && p.cur().Kind != TokNewline {
			if p.cur().Kind != TokIdent {
				p.next()
				continue
			}
			key := p.next().Text
			p.expectPunct("=")
			switch key {
			case "in_shardings", "out_shardings":
				list := p.parseShardingList()
				if key == "in_shardings" {
					inShardings = list
				} else {
					outShardings = list
				}
			case "mesh":
				if p.cur().Kind == TokAtName {
					p.next()
				}
			default:
				attrs[key] = p.parseAttrValue()
			}
			p.matchPunct(",")
		}
		if !p.expectPunct("}") {
			p.recoverStatement()
			return
		}
	}
	d := ir.Directive{
		Kind:      ir.DirectiveManualComputation,
		Inputs:    inputs,
		Outputs:   outputs,
		Shardings: append(inShardings, outShardings...),
		Attrs:     attrs,
	}
	if name, ok := attrs["name"].(string); ok {
		d.Group = name
		d.ID = name
	}
	if d.ID == "" {
		d.ID = "manual_" + itoa(len(g.Directives))
	}
	for _, t := range append(append([]string{}, inputs...), outputs...) {
		if _, ok := g.Tensors[t]; !ok {
			p.errorf(opTok, "manual_computation %s references unknown tensor %%%s", d.ID, t)
		}
	}
	if len(inputs) == 0 || len(outputs) == 0 {
		p.errorf(opTok, "manual_computation %s requires non-empty inputs and outputs", d.ID)
	}
	g.Directives = append(g.Directives, d)
}

// parseShardingList parses [#sdy.sharding<...>, ...].
func (p *Parser) parseShardingList() []ir.TensorSharding {
	var out []ir.TensorSharding
	if !p.expectPunct("[") {
		return out
	}
	for !p.atPunct("]") && p.cur().Kind != TokEOF && p.cur().Kind != TokNewline {
		if p.cur().Kind == TokAttrName {
			out = append(out, p.parseShardingAttr())
		} else {
			p.errorf(p.cur(), "expected #sdy.sharding in sharding list, got %q", p.cur().Text)
			p.next()
		}
		if !p.matchPunct(",") && !p.atPunct("]") {
			p.errorf(p.cur(), "expected ',' or ']' in sharding list")
			break
		}
	}
	p.expectPunct("]")
	return out
}

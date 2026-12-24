package parser

import (
	"strconv"
	"strings"

	"github.com/cheranrajamanikam/shardcraft/pkg/ir"
)

// ParseShardingAttr parses a standalone #sdy.sharding<...> attribute, e.g.
//
//	#sdy.sharding<@mesh, [{"data"}, {"tensor"}], unreduced={"expert"}>
func ParseShardingAttr(src string) (ir.TensorSharding, error) {
	p := NewParser(strings.TrimSpace(src))
	tokens, lexErrs := Lex(p.src)
	p.tokens = tokens
	for _, le := range lexErrs {
		p.diags = append(p.diags, newDiagnostic(p.src, le.Line, le.Col, le.Message))
	}
	if p.cur().Kind == TokEOF {
		return ir.TensorSharding{}, Diagnostics{newDiagnostic(p.src, 1, 1, "empty sharding attribute")}
	}
	ts := p.parseShardingAttr()
	if p.diags.HasErrors() {
		return ir.TensorSharding{}, p.diags
	}
	return ts, nil
}

// ParseMeshDecl parses a standalone sdy.mesh declaration.
func ParseMeshDecl(src string) (ir.DeviceMesh, error) {
	p := NewParser(strings.TrimSpace(src))
	tokens, lexErrs := Lex(p.src)
	p.tokens = tokens
	for _, le := range lexErrs {
		p.diags = append(p.diags, newDiagnostic(p.src, le.Line, le.Col, le.Message))
	}
	if !p.atIdent("sdy.mesh") {
		return ir.DeviceMesh{}, Diagnostics{newDiagnostic(p.src, p.cur().Line, p.cur().Col, "expected sdy.mesh declaration")}
	}
	p.parseMeshDecl()
	if p.diags.HasErrors() {
		return ir.DeviceMesh{}, p.diags
	}
	return p.mesh, nil
}

// parseShardingAttr parses at the current AttrName token. It supports open and
// closed dimensions, per-dimension priorities, and an unreduced axis set.
func (p *Parser) parseShardingAttr() ir.TensorSharding {
	start := p.cur()
	ts := ir.TensorSharding{}
	if start.Kind != TokAttrName || !strings.HasPrefix(start.Text, "#sdy.sharding") {
		p.errorf(start, "expected #sdy.sharding<...> attribute, got %q", start.Text)
		return ts
	}
	// Accept both "#sdy.sharding" and the spelled-out "#sdy.sharding<...>".
	if strings.HasPrefix(start.Text, "#sdy.sharding<") {
		// Lexer splits at '<', so this branch is defensive for hand-built tokens.
		p.next()
	} else {
		p.next()
	}
	if !p.expectPunct("<") {
		return ts
	}
	if p.cur().Kind == TokAtName {
		ts.Mesh = strings.TrimPrefix(p.next().Text, "@")
	} else {
		p.errorf(p.cur(), "expected @mesh symbol in sharding attribute")
	}
	if p.matchPunct(",") {
		if !p.expectPunct("[") {
			p.recoverSharding()
			return ts
		}
		for !p.atPunct("]") && p.cur().Kind != TokEOF {
			if p.atPunct("{") {
				dim := p.parseDimSharding()
				ts.Dims = append(ts.Dims, dim)
			} else if p.cur().Kind == TokIdent && p.cur().Text == "replicated" {
				p.next()
				ts.Dims = append(ts.Dims, ir.DimensionSharding{})
			} else if p.cur().Kind == TokString {
				// Shorthand [{"data"}] already handled; tolerate bare strings.
				axis := p.parseAxisName()
				ts.Dims = append(ts.Dims, ir.DimensionSharding{Axes: []ir.AxisRef{{Name: axis}}})
			} else {
				p.errorf(p.cur(), "expected dimension sharding '{...}', got %q", p.cur().Text)
				p.next()
			}
			if !p.matchPunct(",") && !p.atPunct("]") {
				// Missing commas between dims are tolerated when the next token
				// starts another dimension.
				if p.atPunct("{") {
					continue
				}
			}
		}
		if !p.expectPunct("]") {
			p.recoverSharding()
			return ts
		}
		// Optional closed dims list: closed={1, 2}
		for p.matchPunct(",") {
			if p.cur().Kind == TokIdent && p.cur().Text == "unreduced" {
				p.next()
				if !p.expectPunct("=") {
					break
				}
				if !p.expectPunct("{") {
					break
				}
				for !p.atPunct("}") && p.cur().Kind != TokEOF {
					name := p.parseAxisName()
					if name != "" {
						ts.Unreduced = append(ts.Unreduced, ir.AxisRef{Name: name})
					}
					if !p.matchPunct(",") && !p.atPunct("}") {
						p.errorf(p.cur(), "expected ',' or '}' in unreduced axis set")
						break
					}
				}
				p.expectPunct("}")
			} else if p.cur().Kind == TokIdent && p.cur().Text == "closed" {
				p.next()
				if !p.expectPunct("=") {
					break
				}
				if !p.expectPunct("{") {
					break
				}
				for !p.atPunct("}") && p.cur().Kind != TokEOF {
					idx := p.parseIntLit("closed dimension index")
					if idx >= 0 && int(idx) < len(ts.Dims) {
						ts.Dims[idx].Closed = true
					} else {
						p.errorf(p.prev(), "closed dimension index %d out of range", idx)
					}
					if !p.matchPunct(",") && !p.atPunct("}") {
						break
					}
				}
				p.expectPunct("}")
			} else {
				p.errorf(p.cur(), "unexpected token %q after dims list in sharding", p.cur().Text)
				p.recoverSharding()
				break
			}
		}
	} else {
		// #sdy.sharding<@mesh> is a replicated/empty sharding.
	}
	if !p.matchPunct(">") {
		p.errorf(p.cur(), "expected '>' closing sharding attribute")
	}
	return ts
}

func (p *Parser) parseDimSharding() ir.DimensionSharding {
	dim := ir.DimensionSharding{}
	p.expectPunct("{")
	for !p.atPunct("}") && p.cur().Kind != TokEOF {
		name := p.parseAxisName()
		if name == "" {
			p.next()
			continue
		}
		ref := ir.AxisRef{Name: name}
		// Optional sub-axis factorization: "data"("a","b") or "data"[2]
		if p.matchPunct("(") {
			for !p.atPunct(")") && p.cur().Kind != TokEOF {
				sub := p.parseAxisName()
				if sub != "" {
					ref.SubAxes = append(ref.SubAxes, sub)
				}
				p.matchPunct(",")
			}
			p.expectPunct(")")
		}
		dim.Axes = append(dim.Axes, ref)
		if !p.matchPunct(",") && !p.atPunct("}") {
			// tolerate whitespace-separated list entries only if next token is a
			// valid axis; otherwise emit a diagnostic.
			if p.cur().Kind == TokString {
				continue
			}
			p.errorf(p.cur(), "expected ',' or '}' in dimension sharding, got %q", p.cur().Text)
			break
		}
	}
	p.expectPunct("}")
	// Dimension-level annotations may follow the closing brace.
	for {
		if p.matchPunct("!") {
			dim.Closed = true
			continue
		}
		if p.cur().Kind == TokIdent && p.cur().Text == "closed" {
			p.next()
			dim.Closed = true
			continue
		}
		if p.cur().Kind == TokIdent && p.cur().Text == "open" {
			p.next()
			dim.Closed = false
			continue
		}
		if p.cur().Kind == TokIdent && p.cur().Text == "priority" {
			p.next()
			p.matchPunct("=")
			dim.Priority = int(p.parseIntLit("dimension sharding priority"))
			continue
		}
		break
	}
	return dim
}

func (p *Parser) parseAxisName() string {
	tok := p.cur()
	switch tok.Kind {
	case TokString:
		p.next()
		unq, err := strconv.Unquote(tok.Text)
		if err != nil {
			p.errorf(tok, "invalid axis string %s", tok.Text)
			return ""
		}
		return unq
	case TokIdent:
		p.next()
		return tok.Text
	case TokAttrName:
		p.next()
		return strings.TrimPrefix(tok.Text, "#")
	default:
		p.errorf(tok, "expected mesh axis name, got %q", tok.Text)
		return ""
	}
}

func (p *Parser) recoverSharding() {
	for p.cur().Kind != TokEOF {
		if p.atPunct(">") {
			p.next()
			return
		}
		if p.cur().Kind == TokNewline {
			return
		}
		p.pos++
	}
}

// ParseShardingString parses a sharding attribute against a mesh.
func ParseShardingString(expr string, mesh ir.DeviceMesh) (ir.TensorSharding, error) {
	ts, err := ParseShardingAttr(expr)
	if err != nil {
		return ts, err
	}
	if err := ts.Validate(mesh, len(ts.Dims)); err != nil {
		return ts, err
	}
	return ts, nil
}

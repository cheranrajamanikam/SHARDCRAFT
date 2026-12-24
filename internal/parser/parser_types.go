package parser

import (
	"strconv"
	"strings"

	"github.com/cheranrajamanikam/shardcraft/pkg/ir"
)

// parseTensorType parses tensor<4x4096x8192xbf16>. It consumes the entire type
// including the closing '>'.
func (p *Parser) parseTensorType() (ir.TensorShape, ir.DType, bool) {
	start := p.cur()
	if start.Kind != TokIdent || start.Text != "tensor" {
		p.errorf(start, "expected tensor<...> type, got %q", start.Text)
		return nil, "", false
	}
	p.next()
	if !p.atPunct("<") {
		p.errorf(p.cur(), "expected '<' after tensor, got %q", p.cur().Text)
		return nil, "", false
	}
	open := p.next()
	// Find the matching '>' at the token level. Tensor types never nest '<'.
	var closeTok Token
	found := false
	for i := p.pos; i < len(p.tokens); i++ {
		if p.tokens[i].Kind == TokPunct && p.tokens[i].Text == ">" {
			closeTok = p.tokens[i]
			found = true
			break
		}
		if p.tokens[i].Kind == TokNewline || p.tokens[i].Kind == TokEOF {
			break
		}
	}
	if !found {
		p.errorf(open, "unterminated tensor<...> type")
		return nil, "", false
	}
	raw := strings.TrimSpace(p.src[open.End:closeTok.Start])
	// Advance past the closing '>'.
	for p.pos < len(p.tokens) && !(p.tokens[p.pos].Kind == TokPunct && p.tokens[p.pos].Text == ">" && p.tokens[p.pos].Start == closeTok.Start) {
		p.pos++
	}
	p.next()
	shape, dtype, err := parseTensorTypeText(raw)
	if err != nil {
		p.errorf(start, "invalid tensor type tensor<%s>: %v", raw, err)
		return nil, "", false
	}
	return shape, dtype, true
}

func parseTensorTypeText(raw string) (ir.TensorShape, ir.DType, error) {
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return nil, "", Diagnostics{{Line: 1, Column: 1, Message: "empty tensor type"}}
	}
	parts := strings.Split(raw, "x")
	if len(parts) == 1 {
		dt, err := ir.ParseDType(parts[0])
		if err != nil {
			return nil, "", Diagnostics{{Line: 1, Column: 1, Message: err.Error()}}
		}
		return ir.TensorShape{}, dt, nil
	}
	dt, err := ir.ParseDType(parts[len(parts)-1])
	if err != nil {
		return nil, "", Diagnostics{{Line: 1, Column: 1, Message: "invalid element type in tensor<" + raw + ">"}}
	}
	shape := make(ir.TensorShape, 0, len(parts)-1)
	for _, ps := range parts[:len(parts)-1] {
		ps = strings.TrimSpace(ps)
		if ps == "?" {
			return nil, "", Diagnostics{{Line: 1, Column: 1, Message: "dynamic dimensions are not supported in tensor<" + raw + ">"}}
		}
		d, err := strconv.ParseInt(ps, 10, 64)
		if err != nil || d <= 0 {
			return nil, "", Diagnostics{{Line: 1, Column: 1, Message: "invalid dimension " + strconv.Quote(ps) + " in tensor<" + raw + ">"}}
		}
		shape = append(shape, d)
	}
	return shape, dt, nil
}

// parseTypeList parses either a single tensor type or a parenthesized list.
func (p *Parser) parseTypeList() ([]ir.TensorShape, []ir.DType, bool) {
	if p.matchPunct("(") {
		var shapes []ir.TensorShape
		var dtypes []ir.DType
		ok := true
		if p.atPunct(")") {
			p.next()
			return shapes, dtypes, true
		}
		for {
			sh, dt, good := p.parseTensorType()
			if !good {
				ok = false
			}
			shapes = append(shapes, sh)
			dtypes = append(dtypes, dt)
			if p.matchPunct(",") {
				continue
			}
			if !p.expectPunct(")") {
				ok = false
			}
			break
		}
		return shapes, dtypes, ok
	}
	sh, dt, ok := p.parseTensorType()
	if !ok {
		return nil, nil, false
	}
	return []ir.TensorShape{sh}, []ir.DType{dt}, true
}

// parseLocalRef parses %name and returns its bare name.
func (p *Parser) parseLocalRef() (string, bool) {
	tok := p.cur()
	if tok.Kind != TokLocalVar {
		p.errorf(tok, "expected SSA value %%name, got %q", tok.Text)
		return "", false
	}
	p.next()
	return strings.TrimPrefix(tok.Text, "%"), true
}

// parseValueRefs parses zero or more comma-separated %locals until a stop token.
func (p *Parser) parseValueRefs(stop ...string) []string {
	isStop := func(t Token) bool {
		if t.Kind == TokEOF || t.Kind == TokNewline {
			return true
		}
		for _, s := range stop {
			if t.Kind == TokPunct && t.Text == s {
				return true
			}
			if s == "ident" && t.Kind == TokIdent {
				return true
			}
		}
		return false
	}
	var refs []string
	for !isStop(p.cur()) {
		if p.cur().Kind == TokPunct && p.cur().Text == "," {
			p.next()
			continue
		}
		if p.cur().Kind != TokLocalVar {
			break
		}
		name, ok := p.parseLocalRef()
		if ok {
			refs = append(refs, name)
		}
		if p.atPunct(",") {
			p.next()
		} else {
			break
		}
	}
	return refs
}

// parseOptionalShardingSuffix parses {sdy.sharding = #sdy.sharding<...>} after a
// tensor type or function argument when present.
func (p *Parser) parseOptionalShardingSuffix() *ir.TensorSharding {
	if !p.atPunct("{") {
		return nil
	}
	// Only treat as sharding suffix if the brace contains sdy.sharding.
	if !(p.peek(1).Kind == TokIdent && strings.Contains(p.peek(1).Text, "sharding")) {
		return nil
	}
	p.next()
	p.next()
	p.matchPunct("=")
	var ts ir.TensorSharding
	if p.cur().Kind == TokAttrName {
		ts = p.parseShardingAttr()
	} else {
		p.errorf(p.cur(), "expected #sdy.sharding attribute after sdy.sharding =")
	}
	p.expectPunct("}")
	return &ts
}

// parseAttrs parses an op attribute dictionary: {key = value, ...}.
func (p *Parser) parseAttrs() map[string]any {
	attrs := map[string]any{}
	if !p.matchPunct("{") {
		return attrs
	}
	for !p.atPunct("}") && p.cur().Kind != TokEOF && p.cur().Kind != TokNewline {
		keyTok := p.cur()
		if keyTok.Kind != TokIdent && keyTok.Kind != TokString {
			p.errorf(keyTok, "expected attribute name, got %q", keyTok.Text)
			p.next()
			continue
		}
		key := keyTok.Text
		if keyTok.Kind == TokString {
			key = strings.Trim(key, `"`)
		}
		p.next()
		if !p.matchPunct("=") {
			// Flag-style attribute with no value.
			attrs[key] = true
			if p.matchPunct(",") {
				continue
			}
			continue
		}
		attrs[key] = p.parseAttrValue()
		if p.matchPunct(",") {
			continue
		}
		// Allow whitespace/newline separation? Stop only on '}' for safety;
		// if next token isn't an ident or string, break with diagnostic.
		if !p.atPunct("}") && p.cur().Kind != TokIdent && p.cur().Kind != TokString {
			p.errorf(p.cur(), "expected ',' or '}' in attribute dictionary, got %q", p.cur().Text)
			break
		}
	}
	if !p.expectPunct("}") {
		p.recoverBrace()
	}
	return attrs
}

func (p *Parser) recoverBrace() {
	depth := 1
	for p.cur().Kind != TokEOF && depth > 0 {
		if p.cur().Kind == TokPunct {
			switch p.cur().Text {
			case "{":
				depth++
			case "}":
				depth--
			}
		}
		p.next()
	}
}

func (p *Parser) parseAttrValue() any {
	tok := p.cur()
	switch tok.Kind {
	case TokString:
		p.next()
		if s, err := strconv.Unquote(tok.Text); err == nil {
			return s
		}
		return strings.Trim(tok.Text, `"`)
	case TokNumber:
		p.next()
		if strings.ContainsAny(tok.Text, ".eE") {
			if f, err := strconv.ParseFloat(tok.Text, 64); err == nil {
				return f
			}
		}
		if n, err := strconv.Atoi(tok.Text); err == nil {
			return n
		}
		return tok.Text
	case TokPunct:
		if tok.Text == "-" {
			p.next()
			n := p.parseIntLit("negative attribute value")
			return int(n)
		}
		if tok.Text == "[" {
			return p.parseAttrList()
		}
		p.next()
		return tok.Text
	case TokIdent:
		p.next()
		switch tok.Text {
		case "true":
			return true
		case "false":
			return false
		case "f32", "f16", "bf16", "f8", "fp32", "fp16", "fp8", "fp4":
			return tok.Text
		default:
			return tok.Text
		}
	default:
		p.next()
		return tok.Text
	}
}

func (p *Parser) parseAttrList() []any {
	p.expectPunct("[")
	var out []any
	for !p.atPunct("]") && p.cur().Kind != TokEOF && p.cur().Kind != TokNewline {
		out = append(out, p.parseAttrValue())
		if p.matchPunct(",") {
			continue
		}
		if p.atPunct("]") {
			break
		}
		// Permit whitespace-separated nested lists only when next token is '['.
		if p.atPunct("[") {
			continue
		}
		p.errorf(p.cur(), "expected ',' or ']' in attribute list, got %q", p.cur().Text)
		break
	}
	p.expectPunct("]")
	return out
}

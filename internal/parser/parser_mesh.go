package parser

import (
	"fmt"
	"strconv"
	"strings"

	"github.com/cheranrajamanikam/shardcraft/pkg/ir"
)

// Parser is a recursive-descent parser for the SHARDCRAFT MLIR subset.
type Parser struct {
	src     string
	tokens  []Token
	pos     int
	diags   Diagnostics
	mesh    ir.DeviceMesh
	hasMesh bool
	graph   *ir.ComputationGraph
	locals  map[string]string
	inFunc  bool
}

// NewParser creates a parser over source text; call Parse to execute.
func NewParser(src string) *Parser {
	return &Parser{src: strings.ReplaceAll(src, "\r\n", "\n"), locals: map[string]string{}}
}

// ParseModule parses a complete module and returns an error if any diagnostic
// was reported. The returned graph is nil on failure.
func ParseModule(src string) (*ir.ComputationGraph, error) {
	g, diags := ParseModuleRecover(src)
	if diags.HasErrors() {
		return nil, diags
	}
	return g, nil
}

// ParseModuleRecover parses a module with line-level error recovery, returning
// the best-effort graph alongside all diagnostics.
func ParseModuleRecover(src string) (*ir.ComputationGraph, Diagnostics) {
	p := NewParser(src)
	p.run()
	return p.graph, p.diags
}

func (p *Parser) run() {
	tokens, lexErrs := Lex(p.src)
	p.tokens = tokens
	for _, le := range lexErrs {
		p.diags = append(p.diags, newDiagnostic(p.src, le.Line, le.Col, le.Message))
	}
	for {
		p.skipNewlines()
		tok := p.cur()
		if tok.Kind == TokEOF {
			break
		}
		if tok.Kind == TokIdent && tok.Text == "sdy.mesh" {
			p.parseMeshDecl()
			continue
		}
		if tok.Kind == TokIdent && (tok.Text == "func.func" || tok.Text == "func") {
			p.parseFunction()
			continue
		}
		if tok.Kind == TokAttrName {
			// Top-level sharding alias/attribute bindings are informational.
			p.skipToNewline()
			continue
		}
		p.errorf(tok, "unexpected top-level token %q; expected sdy.mesh or func.func", tok.Text)
		p.recoverTopLevel()
	}
	if p.graph == nil {
		if !p.hasMesh {
			p.errorf(p.cur(), "module must declare sdy.mesh and func.func")
		} else {
			p.errorf(p.cur(), "module has no func.func body")
		}
	}
}

// parseMeshDecl parses: sdy.mesh @name = <["data"=4, "tensor"=8, ...]>
func (p *Parser) parseMeshDecl() {
	start := p.next() // sdy.mesh
	if p.cur().Kind != TokAtName {
		p.errorf(p.cur(), "expected @mesh-name after sdy.mesh, got %q", p.cur().Text)
		p.recoverTopLevel()
		return
	}
	nameTok := p.next()
	name := strings.TrimPrefix(nameTok.Text, "@")
	if !p.matchPunct("=") {
		p.errorf(p.cur(), "expected '=' after mesh name @%s", name)
		p.recoverTopLevel()
		return
	}
	if !p.matchPunct("<") {
		p.errorf(p.cur(), "expected '<' opening mesh axes for @%s", name)
		p.recoverTopLevel()
		return
	}
	if !p.matchPunct("[") {
		p.errorf(p.cur(), "expected '[' after '<' in mesh declaration")
		p.recoverTopLevel()
		return
	}
	var axes []ir.MeshAxis
	seen := map[string]bool{}
	for !p.atPunct("]") && p.cur().Kind != TokEOF && p.cur().Kind != TokNewline {
		axisTok := p.cur()
		var axisName string
		switch axisTok.Kind {
		case TokString:
			unq, err := strconv.Unquote(axisTok.Text)
			if err != nil {
				p.errorf(axisTok, "invalid mesh axis string %s", axisTok.Text)
			} else {
				axisName = unq
			}
			p.next()
		case TokIdent, TokNumber:
			axisName = axisTok.Text
			p.next()
		default:
			p.errorf(axisTok, "expected quoted mesh axis name, got %q", axisTok.Text)
			p.next()
			continue
		}
		if !p.matchPunct("=") {
			p.errorf(p.cur(), "expected '=' after mesh axis %q", axisName)
			break
		}
		size := p.parseIntLit("mesh axis size")
		if axisName == "" {
			continue
		}
		if seen[axisName] {
			p.errorf(axisTok, "duplicate mesh axis %q", axisName)
			continue
		}
		seen[axisName] = true
		if size <= 0 {
			p.errorf(axisTok, "mesh axis %q must have positive size", axisName)
			continue
		}
		axes = append(axes, ir.MeshAxis{Name: axisName, Size: int(size)})
		p.matchPunct(",")
	}
	if !p.matchPunct("]") {
		p.errorf(p.cur(), "expected ']' closing mesh axes")
	}
	if !p.matchPunct(">") {
		p.errorf(p.cur(), "expected '>' closing mesh declaration")
	}
	mesh := ir.DeviceMesh{Name: name, Axes: axes}
	if err := mesh.Validate(); err != nil {
		p.errorf(start, "invalid mesh @%s: %v", name, err)
	}
	p.mesh = mesh
	p.hasMesh = true
	p.skipToNewline()
}

func (p *Parser) cur() Token {
	if p.pos >= len(p.tokens) {
		return Token{Kind: TokEOF}
	}
	return p.tokens[p.pos]
}

func (p *Parser) peek(n int) Token {
	i := p.pos + n
	if i < 0 || i >= len(p.tokens) {
		return Token{Kind: TokEOF}
	}
	return p.tokens[i]
}

func (p *Parser) next() Token {
	t := p.cur()
	if p.pos < len(p.tokens) {
		p.pos++
	}
	return t
}

func (p *Parser) prev() Token {
	if p.pos == 0 {
		return Token{}
	}
	return p.tokens[p.pos-1]
}

func (p *Parser) atPunct(text string) bool {
	t := p.cur()
	return t.Kind == TokPunct && t.Text == text
}

func (p *Parser) matchPunct(text string) bool {
	if p.atPunct(text) {
		p.pos++
		return true
	}
	return false
}

func (p *Parser) expectPunct(text string) bool {
	if p.matchPunct(text) {
		return true
	}
	p.errorf(p.cur(), "expected %q, got %q", text, p.cur().Text)
	return false
}

func (p *Parser) atIdent(text string) bool {
	t := p.cur()
	return t.Kind == TokIdent && t.Text == text
}

func (p *Parser) skipNewlines() {
	for p.cur().Kind == TokNewline {
		p.pos++
	}
}

func (p *Parser) skipToNewline() {
	for p.cur().Kind != TokNewline && p.cur().Kind != TokEOF {
		p.pos++
	}
	p.skipNewlines()
}

func (p *Parser) errorf(tok Token, format string, args ...any) {
	if tok.Line == 0 {
		tok = p.prev()
	}
	p.diags = append(p.diags, newDiagnostic(p.src, tok.Line, tok.Col, fmt.Sprintf(format, args...)))
}

func (p *Parser) warnf(tok Token, format string, args ...any) {
	line, col := tok.Line, tok.Col
	if line == 0 {
		tok = p.prev()
		line, col = tok.Line, tok.Col
	}
	d := newDiagnostic(p.src, line, col, fmt.Sprintf(format, args...))
	d.Severity = "warning"
	p.diags = append(p.diags, d)
}

func (p *Parser) recoverTopLevel() {
	for p.cur().Kind != TokNewline && p.cur().Kind != TokEOF {
		if p.atIdent("func.func") || p.atIdent("sdy.mesh") {
			return
		}
		p.pos++
	}
	p.skipNewlines()
}

func (p *Parser) recoverStatement() {
	// If recovery begins on a line, jump to its end. If we are mid-line inside
	// braces, consume balanced delimiters so the next statement is clean.
	depth := 0
	for p.cur().Kind != TokEOF {
		t := p.cur()
		if t.Kind == TokPunct {
			switch t.Text {
			case "{", "(", "[":
				depth++
			case "}", ")", "]":
				if depth > 0 {
					depth--
				} else if t.Text == "}" && p.inFunc {
					return
				}
			}
		}
		if t.Kind == TokNewline && depth == 0 {
			p.pos++
			return
		}
		p.pos++
	}
}

func (p *Parser) parseIntLit(what string) int64 {
	neg := false
	tok := p.cur()
	if p.matchPunct("-") {
		neg = true
		tok = p.cur()
	}
	if tok.Kind != TokNumber {
		p.errorf(tok, "expected integer for %s, got %q", what, tok.Text)
		return 0
	}
	p.next()
	if strings.ContainsAny(tok.Text, ".eE") {
		p.errorf(tok, "expected integer for %s, got %q", what, tok.Text)
		return 0
	}
	v, err := strconv.ParseInt(tok.Text, 10, 64)
	if err != nil {
		p.errorf(tok, "invalid integer %q for %s", tok.Text, what)
		return 0
	}
	if neg {
		v = -v
	}
	return v
}

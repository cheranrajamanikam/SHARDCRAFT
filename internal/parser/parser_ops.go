package parser

import (
	"strings"

	"github.com/cheranrajamanikam/shardcraft/pkg/ir"
)

// parseFunction parses a func.func @name(args) -> results { body }.
func (p *Parser) parseFunction() {
	start := p.next() // func.func
	fnTok := p.cur()
	fnName := "main"
	if fnTok.Kind == TokAtName {
		fnName = strings.TrimPrefix(p.next().Text, "@")
	} else {
		p.errorf(fnTok, "expected @function-name after func.func, got %q", fnTok.Text)
	}
	if !p.hasMesh {
		p.errorf(start, "func.func @%s appears before sdy.mesh declaration", fnName)
	}
	g := ir.NewComputationGraph(fnName, p.mesh)
	p.graph = g
	p.locals = map[string]string{}
	p.inFunc = true
	defer func() { p.inFunc = false }()

	// Argument list.
	if !p.expectPunct("(") {
		p.recoverTopLevel()
		return
	}
	for !p.atPunct(")") && p.cur().Kind != TokEOF {
		p.skipNewlines()
		argName, ok := p.parseLocalRef()
		if !ok {
			p.recoverToCloseParen()
			break
		}
		if !p.expectPunct(":") {
			p.recoverToCloseParen()
			break
		}
		shape, dtype, good := p.parseTensorType()
		if !good {
			p.recoverToCloseParen()
			break
		}
		t := &ir.TensorNode{Name: argName, Shape: shape, DType: dtype, Role: ir.RoleActivation}
		t.Sharding = p.parseOptionalShardingSuffix()
		if err := g.AddTensor(t); err != nil {
			p.errorf(p.prev(), "%v", err)
		}
		p.locals[argName] = argName
		p.skipNewlines()
		if p.matchPunct(",") {
			p.skipNewlines()
			continue
		}
		break
	}
	p.skipNewlines()
	if !p.expectPunct(")") {
		p.recoverToCloseParen()
	}

	// Optional result signature.
	p.skipNewlines()
	if p.matchPunct("->") {
		p.skipNewlines()
		nBefore := len(p.diags)
		p.parseTypeList()
		// Consume any extra tokens until '{' on this line; diagnostics remain.
		_ = nBefore
	}

	p.skipNewlines()
	if !p.expectPunct("{") {
		p.recoverTopLevel()
		return
	}
	p.parseFunctionBody(g)
}

func (p *Parser) parseFunctionBody(g *ir.ComputationGraph) {
	for {
		p.skipNewlines()
		tok := p.cur()
		if tok.Kind == TokEOF {
			p.errorf(tok, "unterminated func.func @%s: missing '}'", g.Name)
			return
		}
		if tok.Kind == TokPunct && tok.Text == "}" {
			p.next()
			return
		}
		if tok.Kind == TokIdent && tok.Text == "return" {
			p.parseReturn(g)
			continue
		}
		// Assignment: %a (, %b)* = <op>
		if tok.Kind == TokLocalVar {
			assigned := p.parseLocalList()
			if !p.matchPunct("=") {
				p.errorf(p.cur(), "expected '=' after SSA result list, got %q", p.cur().Text)
				p.recoverStatement()
				continue
			}
			p.parseAssignedOp(g, assigned)
			p.skipToNewline()
			continue
		}
		// Directive or explicit collective statement without assignment.
		if tok.Kind == TokIdent && strings.HasPrefix(tok.Text, "sdy.") {
			p.parseStatement(g, nil)
			p.skipToNewline()
			continue
		}
		p.errorf(tok, "unexpected token %q inside function body", tok.Text)
		p.recoverStatement()
	}
}

func (p *Parser) parseLocalList() []string {
	var names []string
	for {
		if p.cur().Kind != TokLocalVar {
			p.errorf(p.cur(), "expected SSA value in result list, got %q", p.cur().Text)
			break
		}
		name, _ := p.parseLocalRef()
		names = append(names, name)
		if p.matchPunct(",") {
			continue
		}
		break
	}
	return names
}

func (p *Parser) parseAssignedOp(g *ir.ComputationGraph, assigned []string) {
	opTok := p.cur()
	if opTok.Kind != TokIdent {
		p.errorf(opTok, "expected operation name after '=', got %q", opTok.Text)
		p.recoverStatement()
		return
	}
	p.next()
	name := opTok.Text
	if strings.HasPrefix(name, "sdy.") {
		kind := strings.TrimPrefix(name, "sdy.")
		if ir.IsCollectiveKind(kind) {
			c := p.parseExplicitCollective(kind, assigned)
			p.registerCollective(g, c, assigned)
			return
		}
		if kind == "manual_computation" || kind == "sharding_constraint" || kind == "reshard" {
			p.parseStatementAt(g, kind, assigned, opTok)
			return
		}
		// Tensor op written with sdy. prefix (e.g. sdy.dot_general).
		p.parseTensorOp(g, kind, assigned, opTok)
		return
	}
	base := name
	if strings.HasPrefix(base, "stablehlo.") {
		base = strings.TrimPrefix(base, "stablehlo.")
	} else if strings.HasPrefix(base, "shardcraft.") {
		base = strings.TrimPrefix(base, "shardcraft.")
	} else {
		p.errorf(opTok, "unknown operation dialect %q", name)
		p.recoverStatement()
		return
	}
	if ir.IsCollectiveKind(base) {
		c := p.parseExplicitCollective(base, assigned)
		p.registerCollective(g, c, assigned)
		return
	}
	p.parseTensorOp(g, base, assigned, opTok)
}

func (p *Parser) parseTensorOp(g *ir.ComputationGraph, kindText string, assigned []string, opTok Token) {
	kind, err := ir.ParseOpKind(kindText)
	if err != nil {
		p.errorf(opTok, "%v", err)
		p.recoverStatement()
		return
	}
	inputs, ok := p.parseOpInputs()
	if !ok {
		p.recoverStatement()
		return
	}
	var attrs map[string]any
	if p.atPunct("{") {
		attrs = p.parseAttrs()
	}
	if !p.expectPunct(":") {
		p.recoverStatement()
		return
	}
	// Input types list.
	if p.atPunct("(") {
		p.next()
		if !p.atPunct(")") {
			for {
				p.parseTensorType()
				if p.matchPunct(",") {
					continue
				}
				break
			}
		}
		p.expectPunct(")")
	} else {
		p.parseTensorType()
	}
	if !p.expectPunct("->") {
		p.recoverStatement()
		return
	}
	outShapes, outDTypes, good := p.parseTypeList()
	if !good {
		p.recoverStatement()
		return
	}
	if len(assigned) == 0 {
		p.errorf(opTok, "tensor op %s must bind at least one SSA result", opTok.Text)
		return
	}
	if len(outShapes) != len(assigned) {
		if len(outShapes) == 1 && len(assigned) > 1 {
			// Broadcast scalar result type is almost always an authoring error.
			p.errorf(opTok, "op %s defines %d result types for %d bound SSA values", opTok.Text, len(outShapes), len(assigned))
			return
		}
		if len(outShapes) > len(assigned) {
			p.errorf(opTok, "op %s has %d result types but only %d SSA results", opTok.Text, len(outShapes), len(assigned))
			return
		}
	}
	opName := ""
	if attrs != nil {
		if v, ok := attrs["name"]; ok {
			opName = strings.TrimSpace(strings.Trim(fmtAny(v), `"`))
		}
	}
	if opName == "" {
		if len(assigned) > 0 && assigned[0] != "" {
			opName = assigned[0]
		} else {
			opName = kindText + "_op"
		}
	}
	// Outputs correspond to assigned locals. If fewer type entries than outputs,
	// reuse the last type (variadic ops), otherwise require a match.
	if len(outShapes) < len(assigned) {
		lastShape := outShapes[len(outShapes)-1]
		lastDType := outDTypes[len(outDTypes)-1]
		for len(outShapes) < len(assigned) {
			outShapes = append(outShapes, lastShape)
			outDTypes = append(outDTypes, lastDType)
		}
	}
	resolvedInputs := make([]string, 0, len(inputs))
	for _, in := range inputs {
		target, ok := p.locals[in]
		if !ok {
			// Tolerate referring to a declared tensor directly by name.
			if _, exists := g.Tensors[in]; exists {
				target = in
			} else {
				p.errorf(opTok, "op %s uses undefined SSA value %%%s", opName, in)
				target = in
			}
		}
		resolvedInputs = append(resolvedInputs, target)
	}
	outputNames := make([]string, len(assigned))
	for i, a := range assigned {
		outputNames[i] = a
		if _, exists := g.Tensors[a]; exists {
			p.errorf(opTok, "result %%%s is already defined", a)
			continue
		}
		t := &ir.TensorNode{Name: a, Shape: outShapes[i], DType: outDTypes[i], Role: ir.RoleActivation}
		if err := g.AddTensor(t); err != nil {
			p.errorf(opTok, "%v", err)
		}
		p.locals[a] = a
	}
	attrsCopy := map[string]any{}
	for k, v := range attrs {
		if k != "name" {
			attrsCopy[k] = v
		}
	}
	op := &ir.GraphOp{ID: opName, Kind: kind, Name: opName, Inputs: resolvedInputs, Outputs: outputNames, Attrs: attrsCopy}
	if _, exists := g.Op(op.ID); exists {
		op.ID = opName + "_" + itoa(len(g.Ops))
	}
	if err := g.AddOp(op); err != nil {
		p.errorf(opTok, "op %s: %v", opName, err)
	}
}

// parseOpInputs reads comma-separated SSA refs after an op mnemonic, stopping
// before an attribute block, type colon, or line end.
func (p *Parser) parseOpInputs() ([]string, bool) {
	var refs []string
	for {
		if p.cur().Kind != TokLocalVar {
			break
		}
		name, _ := p.parseLocalRef()
		refs = append(refs, name)
		if p.matchPunct(",") {
			continue
		}
		break
	}
	if len(refs) == 0 {
		p.errorf(p.cur(), "expected at least one operand, got %q", p.cur().Text)
		return nil, false
	}
	return refs, true
}

func (p *Parser) parseReturn(g *ir.ComputationGraph) {
	retTok := p.next() // return
	refs := p.parseValueRefs(":", "ident")
	if len(refs) == 0 {
		p.errorf(retTok, "return statement requires at least one value")
		p.skipToNewline()
		return
	}
	outputs := make([]string, 0, len(refs))
	for _, ref := range refs {
		target, ok := p.locals[ref]
		if !ok {
			p.errorf(retTok, "return references undefined SSA value %%%s", ref)
			continue
		}
		outputs = append(outputs, target)
		if t := g.Tensors[target]; t != nil {
			t.Role = ir.RoleOutput
		}
	}
	if g.Metadata == nil {
		g.Metadata = map[string]any{}
	}
	g.Metadata["return"] = outputs
	// Optional result type list after ':'.
	if p.matchPunct(":") {
		p.parseTypeList()
	}
	p.skipToNewline()
}

func (p *Parser) recoverToCloseParen() {
	depth := 1
	for p.cur().Kind != TokEOF && depth > 0 {
		if p.cur().Kind == TokPunct {
			switch p.cur().Text {
			case "(":
				depth++
			case ")":
				depth--
			}
		}
		if p.cur().Kind == TokNewline && depth == 1 {
			return
		}
		p.next()
	}
}

func fmtAny(v any) string {
	if s, ok := v.(string); ok {
		return s
	}
	return ""
}

func itoa(n int) string {
	if n == 0 {
		return "0"
	}
	neg := n < 0
	if neg {
		n = -n
	}
	var b [20]byte
	i := len(b)
	for n > 0 {
		i--
		b[i] = byte('0' + n%10)
		n /= 10
	}
	if neg {
		i--
		b[i] = '-'
	}
	return string(b[i:])
}

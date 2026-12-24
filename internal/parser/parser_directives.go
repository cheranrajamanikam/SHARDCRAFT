package parser

import (
	"strings"

	"github.com/cheranrajamanikam/shardcraft/pkg/ir"
)

// parseStatement parses a directive statement when the op mnemonic token is
// the current token.
func (p *Parser) parseStatement(g *ir.ComputationGraph, assigned []string) {
	tok := p.cur()
	if tok.Kind != TokIdent || !strings.HasPrefix(tok.Text, "sdy.") {
		p.errorf(tok, "expected sdy directive, got %q", tok.Text)
		p.recoverStatement()
		return
	}
	name := strings.TrimPrefix(p.next().Text, "sdy.")
	if ir.IsCollectiveKind(name) {
		c := p.parseExplicitCollective(name, assigned)
		p.registerCollective(g, c, assigned)
		return
	}
	p.parseStatementAt(g, name, assigned, tok)
}

// parseStatementAt parses a directive whose mnemonic has already been consumed.
func (p *Parser) parseStatementAt(g *ir.ComputationGraph, kind string, assigned []string, opTok Token) {
	switch kind {
	case "sharding_constraint":
		p.parseShardingConstraint(g, opTok)
	case "sharding_group":
		p.parseShardingGroup(g, opTok)
	case "propagation_barrier":
		p.parsePropagationBarrier(g, opTok)
	case "reshard":
		p.parseReshard(g, opTok)
	case "manual_computation":
		p.parseManualComputation(g, opTok)
	default:
		p.errorf(opTok, "unknown sdy directive sdy.%s", kind)
		p.recoverStatement()
	}
}

func (p *Parser) resolveLocalOrTensor(g *ir.ComputationGraph, ref string) string {
	if target, ok := p.locals[ref]; ok {
		return target
	}
	if _, ok := g.Tensors[ref]; ok {
		return ref
	}
	return ref
}

// sdy.sharding_constraint %x, sharding=#sdy.sharding<...>
func (p *Parser) parseShardingConstraint(g *ir.ComputationGraph, opTok Token) {
	target, ok := p.parseLocalRef()
	if !ok {
		p.recoverStatement()
		return
	}
	target = p.resolveLocalOrTensor(g, target)
	if !p.matchPunct(",") {
		p.errorf(p.cur(), "expected ',' after target in sharding_constraint")
	}
	if !(p.cur().Kind == TokIdent && p.cur().Text == "sharding") {
		p.errorf(p.cur(), "expected sharding=#sdy.sharding<...> in sharding_constraint")
		p.recoverStatement()
		return
	}
	p.next()
	if !p.expectPunct("=") {
		p.recoverStatement()
		return
	}
	ts := p.parseShardingAttr()
	t := g.Tensors[target]
	if t == nil {
		p.errorf(opTok, "sharding_constraint targets unknown tensor %%%s", target)
	} else if err := ts.Validate(g.Mesh, t.Shape.Rank()); err != nil {
		p.warnf(opTok, "sharding_constraint on %%%s: %v", target, err)
	}
	cp := ts
	g.Directives = append(g.Directives, ir.Directive{
		ID:       "constraint_" + target,
		Kind:     ir.DirectiveShardingConstraint,
		Target:   target,
		Sharding: &cp,
	})
	// Constraints also seed the tensor-level sharding for direct inspection.
	if t != nil {
		t.Sharding = &cp
	}
}

// sdy.sharding_group @name = [%a, %b] or sdy.sharding_group [%a, %b]
func (p *Parser) parseShardingGroup(g *ir.ComputationGraph, opTok Token) {
	group := ""
	if p.cur().Kind == TokAtName {
		group = strings.TrimPrefix(p.next().Text, "@")
	}
	p.matchPunct("=")
	if !p.expectPunct("[") {
		p.recoverStatement()
		return
	}
	var targets []string
	for !p.atPunct("]") && p.cur().Kind != TokEOF && p.cur().Kind != TokNewline {
		if p.cur().Kind != TokLocalVar {
			p.errorf(p.cur(), "expected SSA value in sharding_group, got %q", p.cur().Text)
			p.next()
			continue
		}
		ref, _ := p.parseLocalRef()
		targets = append(targets, p.resolveLocalOrTensor(g, ref))
		if !p.matchPunct(",") && !p.atPunct("]") {
			p.errorf(p.cur(), "expected ',' or ']' in sharding_group")
			break
		}
	}
	if !p.expectPunct("]") {
		p.recoverStatement()
		return
	}
	if group == "" {
		group = "group_" + itoa(len(g.Directives))
	}
	if len(targets) < 2 {
		p.errorf(opTok, "sharding_group @%s requires at least two tensor targets", group)
	}
	for _, t := range targets {
		if _, ok := g.Tensors[t]; !ok {
			p.errorf(opTok, "sharding_group @%s targets unknown tensor %%%s", group, t)
		}
	}
	g.Directives = append(g.Directives, ir.Directive{ID: group, Kind: ir.DirectiveShardingGroup, Group: group, Targets: targets})
	// Optional trailing tensor type (ignored).
	if p.matchPunct(":") {
		p.parseTypeList()
	}
}

// sdy.propagation_barrier %x, direction="forward"  (or `all` target)
func (p *Parser) parsePropagationBarrier(g *ir.ComputationGraph, opTok Token) {
	target := ""
	if p.cur().Kind == TokLocalVar {
		ref, _ := p.parseLocalRef()
		target = p.resolveLocalOrTensor(g, ref)
		if _, ok := g.Tensors[target]; !ok {
			if _, ok2 := g.Op(target); !ok2 {
				p.errorf(opTok, "propagation_barrier target %%%s is not declared", target)
			}
		}
	} else if p.cur().Kind == TokIdent && p.cur().Text == "all" {
		p.next()
	} else if p.cur().Kind == TokAtName {
		target = strings.TrimPrefix(p.next().Text, "@")
	} else {
		p.errorf(p.cur(), "expected SSA value, op symbol, or 'all' after propagation_barrier, got %q", p.cur().Text)
		p.recoverStatement()
		return
	}
	dir := ir.BarrierNone
	if p.matchPunct(",") {
		for {
			if p.cur().Kind == TokIdent && p.cur().Text == "direction" {
				p.next()
				if !p.expectPunct("=") {
					break
				}
				val := ""
				if p.cur().Kind == TokString || p.cur().Kind == TokIdent {
					val = strings.Trim(p.next().Text, `"`)
				} else {
					p.errorf(p.cur(), "expected barrier direction string, got %q", p.cur().Text)
					break
				}
				parsed, err := ir.ParseBarrierDirection(val)
				if err != nil {
					p.errorf(p.prev(), "%v", err)
				} else {
					dir = parsed
				}
			} else if p.cur().Kind == TokString || p.cur().Kind == TokIdent {
				val := strings.Trim(p.next().Text, `"`)
				if parsed, err := ir.ParseBarrierDirection(val); err == nil {
					dir = parsed
				} else {
					p.errorf(p.prev(), "%v", err)
				}
			} else {
				break
			}
			if !p.matchPunct(",") {
				break
			}
		}
	}
	if dir == ir.BarrierNone && !(p.prev().Kind == TokString || (p.prev().Kind == TokIdent && p.prev().Text == "none")) {
		// Direction may legitimately be omitted, which means block both
		// directions. "direction=\"none\"" also blocks both.
	}
	id := "barrier_" + target
	if target == "" {
		id = "barrier_all"
	}
	g.Directives = append(g.Directives, ir.Directive{ID: id, Kind: ir.DirectivePropagationBarrier, Target: target, Direction: dir})
}

// sdy.reshard %x, sharding=#sdy.sharding<...>
func (p *Parser) parseReshard(g *ir.ComputationGraph, opTok Token) {
	ref, ok := p.parseLocalRef()
	if !ok {
		p.recoverStatement()
		return
	}
	target := p.resolveLocalOrTensor(g, ref)
	if !p.matchPunct(",") {
		p.errorf(p.cur(), "expected ',' after reshard target")
	}
	if !(p.cur().Kind == TokIdent && p.cur().Text == "sharding") {
		p.errorf(p.cur(), "expected sharding=#sdy.sharding<...> in reshard")
		p.recoverStatement()
		return
	}
	p.next()
	if !p.expectPunct("=") {
		p.recoverStatement()
		return
	}
	ts := p.parseShardingAttr()
	if t := g.Tensors[target]; t == nil {
		p.errorf(opTok, "reshard targets unknown tensor %%%s", target)
	} else if err := ts.Validate(g.Mesh, t.Shape.Rank()); err != nil {
		p.warnf(opTok, "reshard on %%%s: %v", target, err)
	}
	cp := ts
	g.Directives = append(g.Directives, ir.Directive{ID: "reshard_" + target, Kind: ir.DirectiveReshard, Target: target, Sharding: &cp})
}

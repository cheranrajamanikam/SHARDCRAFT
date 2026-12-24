package parser

import (
	"strings"
	"testing"

	"github.com/cheranrajamanikam/shardcraft/pkg/ir"
)

const sampleModule = `sdy.mesh @mesh = <["data"=2, "tensor"=4, "expert"=2]>

#sdy.sharding = #sdy.sharding<@mesh, [{"data"}, {"tensor"}]>

func.func @mlp(%x: tensor<8x1024xbf16>, %w: tensor<1024x4096xbf16>) -> tensor<8x4096xbf16> {
  %h = stablehlo.dot_general %x, %w {name = "proj", async = true} : (tensor<8x1024xbf16>, tensor<1024x4096xbf16>) -> tensor<8x4096xbf16>
  %a = stablehlo.add %h, %h {activation = "gelu"} : (tensor<8x4096xbf16>, tensor<8x4096xbf16>) -> tensor<8x4096xbf16>
  sdy.sharding_constraint %a, sharding=#sdy.sharding<@mesh, [{"data"}, {"tensor"}]>
  sdy.sharding_group @tied = [%x, %w]
  sdy.propagation_barrier %h, direction="forward"
  return %a : tensor<8x4096xbf16>
}
`

func TestParseFullMLIRModule(t *testing.T) {
	g, err := ParseModule(sampleModule)
	if err != nil {
		t.Fatalf("ParseModule: %v", err)
	}
	if g.Name != "mlp" || g.Mesh.NumDevices() != 16 {
		t.Fatalf("unexpected graph header: name=%s devices=%d", g.Name, g.Mesh.NumDevices())
	}
	if len(g.Ops) != 2 {
		t.Fatalf("ops = %d, want 2", len(g.Ops))
	}
	dot := g.Ops[0]
	if dot.Kind != ir.OpDotGeneral || dot.Name != "proj" || len(dot.Inputs) != 2 {
		t.Fatalf("unexpected dot op: %+v", dot)
	}
	if !dot.AttrBool("async", false) {
		t.Fatal("async attr lost")
	}
	gelu := g.Ops[1]
	if gelu.Kind != ir.OpElementwise || gelu.AttrString("activation", "") != "gelu" {
		t.Fatalf("unexpected elementwise op: %+v", gelu)
	}
	if len(g.Directives) != 3 {
		t.Fatalf("directives = %d: %+v", len(g.Directives), g.Directives)
	}
	if g.Directives[0].Kind != ir.DirectiveShardingConstraint || g.Directives[0].Sharding == nil {
		t.Fatalf("constraint missing: %+v", g.Directives[0])
	}
	if g.Directives[1].Kind != ir.DirectiveShardingGroup || len(g.Directives[1].Targets) != 2 {
		t.Fatalf("group missing: %+v", g.Directives[1])
	}
	if g.Directives[2].Direction != ir.BarrierForward {
		t.Fatalf("barrier direction = %q", g.Directives[2].Direction)
	}
	if tn := g.Tensors["a"]; tn == nil || tn.Role != ir.RoleOutput || len(tn.Consumers) != 0 {
		t.Fatalf("output tensor not marked: %+v", tn)
	}
	if issues := ir.Verify(g); len(issues) != 0 {
		t.Fatalf("verify issues: %v", issues)
	}
}

func TestCanonicalPrinterRoundTrip(t *testing.T) {
	g, err := ParseModule(sampleModule)
	if err != nil {
		t.Fatal(err)
	}
	printed := ir.PrintCanonical(g)
	if !strings.Contains(printed, "sdy.mesh @mesh") || !strings.Contains(printed, "sdy.propagation_barrier") {
		t.Fatalf("printer output missing constructs:\n%s", printed)
	}
	re, err := ParseModule(printed)
	if err != nil {
		t.Fatalf("reparse printed module: %v\n---\n%s", err, printed)
	}
	if len(re.Ops) != len(g.Ops) || len(re.Directives) != len(g.Directives) {
		t.Fatalf("counts changed after roundtrip:\n%s", printed)
	}
	printed2 := ir.PrintCanonical(re)
	if printed != printed2 {
		t.Fatalf("canonical form is not stable:\n--- first ---\n%s\n--- second ---\n%s", printed, printed2)
	}
}

func TestParseExplicitCollectivesAndManual(t *testing.T) {
	src := `sdy.mesh @mesh = <["data"=2, "tensor"=4]>
func.func @collectives(%x: tensor<8x16xbf16>) -> tensor<8x16xbf16> {
  %r = sdy.all_reduce "tensor" %x, out_sharding=#sdy.sharding<@mesh, [{"data"}, {}]> : tensor<8x16xbf16>
  %g = sdy.all_gather [{"tensor"}] %r, out_sharding=#sdy.sharding<@mesh, [{"data"}, {}]> : tensor<8x16xbf16>
  %s = sdy.reduce_scatter "data" %g, out_sharding=#sdy.sharding<@mesh, [{"data"}, {}]> : tensor<8x16xbf16>
  %t = sdy.all_to_all "tensor" %s, out_sharding=#sdy.sharding<@mesh, [{"data"}, {}]> : tensor<8x16xbf16>
  %p = sdy.collective_permute %t, source_target_pairs=[[0, 1], [1, 2]], out_sharding=#sdy.sharding<@mesh, [{"data"}, {}]> : tensor<8x16xbf16>
  %m = stablehlo.add %p, %p : (tensor<8x16xbf16>, tensor<8x16xbf16>) -> tensor<8x16xbf16>
  sdy.manual_computation(%m) -> (%m) {name = "manual_block", in_shardings = [#sdy.sharding<@mesh, [{"data"}, {}]>], out_shardings = [#sdy.sharding<@mesh, [{"data"}, {}]>]}
  sdy.reshard %m, sharding=#sdy.sharding<@mesh, [{"data"}, {"tensor"}]>
  return %m : tensor<8x16xbf16>
}`
	g, err := ParseModule(src)
	if err != nil {
		t.Fatalf("ParseModule: %v", err)
	}
	if len(g.ExplicitCollectives) != 5 {
		t.Fatalf("explicit collectives = %d", len(g.ExplicitCollectives))
	}
	wantKinds := []ir.ExplicitCollectiveKind{ir.CollectiveAllReduce, ir.CollectiveAllGather, ir.CollectiveReduceScatter, ir.CollectiveAllToAll, ir.CollectiveCollectivePermute}
	for i, c := range g.ExplicitCollectives {
		if c.Kind != wantKinds[i] {
			t.Errorf("collective[%d] kind = %s, want %s", i, c.Kind, wantKinds[i])
		}
		if len(c.Outputs) != 1 || len(c.Inputs) != 1 {
			t.Errorf("collective[%d] missing links: %+v", i, c)
		}
		if c.OutSharding == nil {
			t.Errorf("collective[%d] out_sharding missing", i)
		}
	}
	perm := g.ExplicitCollectives[4]
	if len(perm.SourceTargets) != 2 || perm.SourceTargets[1] != [2]int{1, 2} {
		t.Fatalf("source_target_pairs = %+v", perm.SourceTargets)
	}
	var manual *ir.Directive
	for i := range g.Directives {
		if g.Directives[i].Kind == ir.DirectiveManualComputation {
			manual = &g.Directives[i]
		}
	}
	if manual == nil || manual.Group != "manual_block" || len(manual.Shardings) != 2 {
		t.Fatalf("manual directive = %+v", manual)
	}
	if len(g.Directives) != 2 {
		t.Fatalf("expected manual + reshard, got %+v", g.Directives)
	}
	printed := ir.PrintCanonical(g)
	if !strings.Contains(printed, "sdy.collective_permute") || !strings.Contains(printed, "sdy.manual_computation") {
		t.Fatalf("collective not printed:\n%s", printed)
	}
}

func TestParserErrorRecoveryAndDiagnostics(t *testing.T) {
	src := `sdy.mesh @mesh = <["data"=2, "tensor"=4]>
func.func @recover(%x: tensor<8x16xbf16>) -> tensor<8x16xbf16> {
  %bad = stablehlo.dot_general %x, %missing : (tensor<8x16xbf16>, tensor<16x16xbf16>) -> tensor<8x16xbf16>
  %ok = stablehlo.add %x, %x : (tensor<8x16xbf16>, tensor<8x16xbf16>) -> tensor<8x16xbf16>
  this is not valid mlir
  %last = stablehlo.add %ok, %ok : (tensor<8x16xbf16>, tensor<8x16xbf16>) -> tensor<8x16xbf16>
  return %last : tensor<8x16xbf16>
}`
	g, diags := ParseModuleRecover(src)
	if !diags.HasErrors() {
		t.Fatal("expected diagnostics for malformed statements")
	}
	if len(diags) < 2 {
		t.Fatalf("expected at least two diagnostics, got %v", diags)
	}
	for _, d := range diags {
		if d.Line <= 0 || d.Column <= 0 || d.SourceLine == "" {
			t.Fatalf("diagnostic lacks structured location: %+v", d)
		}
		if !strings.Contains(d.Error(), ":") {
			t.Fatalf("diagnostic error format: %s", d.Error())
		}
	}
	if len(g.Ops) != 2 {
		t.Fatalf("recovery should keep exactly the two valid ops, got %d: %+v", len(g.Ops), g.Ops)
	}
	if _, ok := g.Tensors["last"]; !ok {
		t.Fatal("valid op after malformed line was not recovered")
	}
	if _, err := ParseModule(src); err == nil {
		t.Fatal("strict ParseModule must return diagnostics as error")
	}
	// Unknown top-level junk.
	if _, d := ParseModuleRecover("junk here\n"); !d.HasErrors() {
		t.Fatal("top-level junk should report diagnostic")
	}
}

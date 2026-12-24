package parser

import (
	"strings"
	"testing"

	"github.com/cheranrajamanikam/shardcraft/pkg/ir"
)

func TestLexerTokenizesDialectSource(t *testing.T) {
	src := `sdy.mesh @mesh = <["data"=4, "tensor"=8]>
// comment
func.func @main(%x: tensor<4x8xbf16>) -> tensor<4x8xbf16> {
  %0 = stablehlo.add %x, %x {alpha = 1.5, fused = true} : (tensor<4x8xbf16>, tensor<4x8xbf16>) -> tensor<4x8xbf16>
  return %0 : tensor<4x8xbf16>
}`
	toks, errs := Lex(src)
	if len(errs) != 0 {
		t.Fatalf("lex errors: %v", errs)
	}
	want := map[TokenKind]bool{TokIdent: false, TokLocalVar: false, TokAtName: false, TokString: false, TokNumber: false, TokNewline: false}
	for _, tok := range toks {
		if _, ok := want[tok.Kind]; ok {
			want[tok.Kind] = true
		}
		if tok.Line <= 0 || tok.Col <= 0 {
			t.Fatalf("token missing position: %+v", tok)
		}
	}
	for k, seen := range want {
		if !seen {
			t.Errorf("token kind %s never produced", k)
		}
	}
	if toks[len(toks)-1].Kind != TokEOF {
		t.Fatal("missing EOF token")
	}
	if _, errs := Lex("%x: \"unterminated"); len(errs) == 0 {
		t.Fatal("unterminated string should produce a lex error")
	}
}

func TestParseMeshDeclaration(t *testing.T) {
	mesh, err := ParseMeshDecl(`sdy.mesh @mesh = <["data"=4, "tensor"=8, "expert"=2, "pipeline"=2]>`)
	if err != nil {
		t.Fatalf("ParseMeshDecl: %v", err)
	}
	if mesh.Name != "mesh" || mesh.NumDevices() != 128 || len(mesh.Axes) != 4 {
		t.Fatalf("unexpected mesh: %+v", mesh)
	}
	if _, err := ParseMeshDecl(`sdy.mesh @mesh = <["data"=4, "data"=2]>`); err == nil {
		t.Fatal("duplicate axis should fail")
	}
	if _, err := ParseMeshDecl(`sdy.mesh @mesh = <["data"=0]>`); err == nil {
		t.Fatal("zero axis should fail")
	}
	if _, err := ParseMeshDecl(`mesh @mesh = <["data"=4]>`); err == nil {
		t.Fatal("missing sdy.mesh keyword should fail")
	}
}

func TestParseShardingAttributeVariants(t *testing.T) {
	mesh := ir.DeviceMesh{Name: "mesh", Axes: []ir.MeshAxis{{Name: "data", Size: 4}, {Name: "tensor", Size: 8}, {Name: "expert", Size: 2}, {Name: "pipeline", Size: 2}}}
	expr := `#sdy.sharding<@mesh, [{"data"}, {"tensor"} closed priority=2, {}], unreduced={"expert"}>`
	ts, err := ParseShardingString(expr, mesh)
	if err != nil {
		t.Fatalf("parse sharding: %v", err)
	}
	if ts.Mesh != "mesh" || len(ts.Dims) != 3 {
		t.Fatalf("unexpected sharding: %+v", ts)
	}
	if ts.AxisNames(0)[0] != "data" || ts.AxisNames(1)[0] != "tensor" {
		t.Fatalf("axis parse mismatch: %+v", ts.Dims)
	}
	if !ts.Dims[1].Closed || ts.Dims[1].Priority != 2 {
		t.Fatalf("closed/priority annotation lost: %+v", ts.Dims[1])
	}
	if !ts.HasUnreduced("expert") {
		t.Fatalf("unreduced axis lost: %+v", ts.Unreduced)
	}
	// Attribute formatting round-trips through the parser.
	formatted := ts.FormatAttr()
	again, err := ParseShardingString(formatted, mesh)
	if err != nil {
		t.Fatalf("reparse %q: %v", formatted, err)
	}
	if !again.Equal(ts) {
		t.Fatalf("roundtrip mismatch:\n got %+v\nwant %+v", again, ts)
	}
	// Missing/unterminated attributes produce diagnostics.
	if _, err := ParseShardingAttr(`#sdy.sharding<@mesh, [{"data"}`); err == nil {
		t.Fatal("unterminated sharding should fail")
	}
	if _, err := ParseShardingAttr(`not_a_sharding`); err == nil {
		t.Fatal("non-sharding input should fail")
	}
	// Multiple axes in one dim.
	multi, err := ParseShardingAttr(`#sdy.sharding<@mesh, [{"data", "tensor"}, {}]>`)
	if err != nil {
		t.Fatalf("multi-axis dim: %v", err)
	}
	if len(multi.Dims[0].Axes) != 2 {
		t.Fatalf("expected two axes: %+v", multi.Dims[0])
	}
}

func TestTensorTypeParsing(t *testing.T) {
	shape, dtype, err := parseTensorTypeText("4x4096x8192xbf16")
	if err != nil {
		t.Fatalf("parse tensor text: %v", err)
	}
	if !shape.Equal(ir.NewShape(4, 4096, 8192)) || dtype != ir.BF16 {
		t.Fatalf("unexpected type %v %s", shape, dtype)
	}
	scalar, dt, err := parseTensorTypeText("f32")
	if err != nil || len(scalar) != 0 || dt != ir.FP32 {
		t.Fatalf("scalar parse = %v %s %v", scalar, dt, err)
	}
	for _, bad := range []string{"", "4x?xbf16", "0xbf16", "4xcomplex128", "4x"} {
		if _, _, err := parseTensorTypeText(bad); err == nil {
			t.Errorf("expected failure for tensor<%s>", bad)
		}
	}
	// Full parser-level type parsing stops at the right token.
	p := NewParser("tensor<2x4xfp8> %next")
	toks, _ := Lex(p.src)
	p.tokens = toks
	sh, dt, ok := p.parseTensorType()
	if !ok || !sh.Equal(ir.NewShape(2, 4)) || dt != ir.FP8 {
		t.Fatalf("parser type = %v %s ok=%v diags=%v", sh, dt, ok, p.diags)
	}
	if p.cur().Text != "%next" {
		t.Fatalf("parser did not stop after tensor type: %q", p.cur().Text)
	}
	if strings.Contains(p.parseStringForTest(), "error") {
		t.Fatal("unexpected diagnostic")
	}
}

func (p *Parser) parseStringForTest() string { return p.diags.Error() }

package parser

import (
	"errors"
	"strings"
	"testing"

	"github.com/cheranrajamanikam/shardcraft/pkg/ir"
)

var fuzzMalformedModules = []string{
	"",
	" ",
	"\x00\x01\x02\xff\xfe",
	"\ufeffsdy.mesh @mesh = <[\"data\"=2]>",
	"sdy.mesh",
	"sdy.mesh @",
	"sdy.mesh @mesh",
	"sdy.mesh @mesh =",
	"sdy.mesh @mesh = <",
	"sdy.mesh @mesh = <[",
	"sdy.mesh @mesh = <[\"data\"",
	"sdy.mesh @mesh = <[\"data\"=]>",
	"sdy.mesh @mesh = <[\"data\"=0]>",
	"sdy.mesh @mesh = <[\"data\"=-4]>",
	"sdy.mesh @mesh = <[\"data\"=999999999999999999999999999999]>",
	"sdy.mesh @mesh = <[\"data\"=2, \"data\"=4]>",
	"sdy.mesh @mesh = <[\"data\"=2, \"tensor\"=3",
	"func.func @f() {}",
	"sdy.mesh @mesh = <[\"data\"=2]>\nfunc.func",
	"sdy.mesh @mesh = <[\"data\"=2]>\nfunc.func @f(",
	"sdy.mesh @mesh = <[\"data\"=2]>\nfunc.func @f(%x",
	"sdy.mesh @mesh = <[\"data\"=2]>\nfunc.func @f(%x:",
	"sdy.mesh @mesh = <[\"data\"=2]>\nfunc.func @f(%x: tensor<",
	"sdy.mesh @mesh = <[\"data\"=2]>\nfunc.func @f(%x: tensor<0xbf16>) {",
	"sdy.mesh @mesh = <[\"data\"=2]>\nfunc.func @f(%x: tensor<4x?xbf16>) {",
	"sdy.mesh @mesh = <[\"data\"=2]>\nfunc.func @f(%x: tensor<4xbf16>) {",
	"sdy.mesh @mesh = <[\"data\"=2]>\nfunc.func @f(%x: tensor<4xbf16>) {\n  %a =",
	"sdy.mesh @mesh = <[\"data\"=2]>\nfunc.func @f(%x: tensor<4xbf16>) {\n  %a = stablehlo.add %x, %x",
	"sdy.mesh @mesh = <[\"data\"=2]>\nfunc.func @f(%x: tensor<4xbf16>) {\n  %a = stablehlo.add %x, %x : (tensor<4xbf16>, tensor<4xbf16>) -> tensor<4xbf16>",
	"sdy.mesh @mesh = <[\"data\"=2]>\nfunc.func @f(%x: tensor<4xbf16>) {\n  sdy.sharding_constraint %x, sharding=#sdy.sharding<",
	"sdy.mesh @mesh = <[\"data\"=2]>\nfunc.func @f(%x: tensor<4xbf16>) {\n  %r = stablehlo.dot_general %x, %missing : (tensor<4xbf16>, tensor<4xbf16>) -> tensor<4xbf16>\n  return %r : tensor<4xbf16>\n}",
	"}}}]]]))>><<",
	"return %x : tensor<8x16xbf16>",
	"#sdy.sharding<@mesh, [{\"data\"}]>",
	"// unterminated comment",
	"/* unterminated block comment",
	"\"unterminated string\n%x",
	"%\x00 = stablehlo.add",
	"stablehlo.add \x00 \xff",
	strings.Repeat("(", 256),
	strings.Repeat("{", 256),
}

var fuzzMalformedAttributes = []string{
	"",
	" ",
	"#",
	"#sdy",
	"#sdy.sharding",
	"#sdy.sharding<",
	"#sdy.sharding<>",
	"#sdy.sharding<@mesh>",
	"#sdy.sharding<@mesh,>",
	"#sdy.sharding<@mesh, [",
	"#sdy.sharding<@mesh, []",
	"#sdy.sharding<@mesh, [{}]>",
	"#sdy.sharding<@mesh, [{\"data\"}]>",
	"#sdy.sharding<@mesh, [{\"data\", \"tensor\"}]>",
	"#sdy.sharding<@mesh, [{\"data\" closed priority=2}]>",
	"#sdy.sharding<@mesh, [{\"data\" priority=-1}]>",
	"#sdy.sharding<@mesh, [{\"data\" priority=abc}]>",
	"#sdy.sharding<@mesh, [{\"unknown\"}]>",
	"#sdy.sharding<@mesh, [{\"data\"}], unreduced={}>",
	"#sdy.sharding<@mesh, [{\"data\"}], unreduced={\"expert\"}>",
	"#sdy.sharding<@mesh, [{\"data\"}], bogus=1>",
	"#sdy.sharding<@other, [{\"data\"}]>",
	"not_a_sharding",
	"sdy.mesh @mesh = <[\"data\"=2]>",
	"sdy.mesh @mesh = <[\"data\"=0]>",
	"sdy.mesh @mesh = <[\"data\"=2, \"tensor\"=3]>",
	"sdy.mesh @mesh = <[\"data\"=2, \"data\"=3]>",
	"sdy.mesh @mesh = <[\"data\"=999999999999999999999999]>",
	"sdy.mesh @mesh = <[\"data\"=2",
	"sdy.mesh @mesh = <[\"data\"=\"two\"]>",
	"sdy.mesh @mesh = <[\"\\u0000\"=2]>",
	"sdy.mesh @",
	"#sdy.sharding<@@@, [{\"data\"}]>",
	"#sdy.sharding<@mesh, [{\"\"}]>",
	"#sdy.sharding<@mesh, [{\"data\"}, {\"tensor\"}], unreduced={\"data\", \"data\"}>",
	strings.Repeat("<", 256),
	"\x00\xff\\\"#sdy",
}

func checkDiagnostics(t *testing.T, diags Diagnostics) {
	t.Helper()
	for i, d := range diags {
		if d.Line < 0 || d.Column < 0 {
			t.Fatalf("diagnostic[%d] has negative location: %+v", i, d)
		}
		if strings.TrimSpace(d.Message) == "" {
			t.Fatalf("diagnostic[%d] has empty message: %+v", i, d)
		}
		if d.Error() == "" {
			t.Fatalf("diagnostic[%d] renders empty error", i)
		}
		if d.Severity != "" && d.Severity != "error" && d.Severity != "warning" {
			t.Fatalf("diagnostic[%d] has unknown severity: %+v", i, d)
		}
	}
	if diags.HasErrors() && diags.Err() == nil {
		t.Fatal("diagnostics with errors must return a non-nil Err()")
	}
	if !diags.HasErrors() && diags.Err() != nil {
		t.Fatal("diagnostics without errors must return a nil Err()")
	}
}

// FuzzLexMalformedInputs ensures the StableHLO/Shardy lexer always terminates
// with a valid token stream and structured diagnostics, no matter how hostile
// the input is.
func FuzzLexMalformedInputs(f *testing.F) {
	for _, seed := range fuzzMalformedModules {
		f.Add(seed)
	}
	f.Add(sampleModule)
	f.Fuzz(func(t *testing.T, src string) {
		tokens, lexErrs := Lex(src)
		if len(tokens) == 0 {
			t.Fatal("lexer returned no tokens (EOF token missing)")
		}
		last := tokens[len(tokens)-1]
		if last.Kind != TokEOF {
			t.Fatalf("final token = %s, want eof", last.Kind)
		}
		prevEnd := 0
		for i, tok := range tokens {
			if tok.Start < 0 || tok.End < tok.Start || tok.End > len(src) {
				t.Fatalf("token[%d] has invalid offsets [%d,%d) for len=%d: %+v", i, tok.Start, tok.End, len(src), tok)
			}
			if tok.Start < prevEnd {
				t.Fatalf("token[%d] overlaps previous token: prevEnd=%d tok=%+v", i, prevEnd, tok)
			}
			if tok.Line < 1 || tok.Col < 1 {
				t.Fatalf("token[%d] has invalid position %d:%d: %+v", i, tok.Line, tok.Col, tok)
			}
			if tok.String() == "" {
				t.Fatalf("token[%d] renders empty: %+v", i, tok)
			}
			prevEnd = tok.End
			if i > 2_000_000 {
				t.Fatal("lexer produced an implausible number of tokens")
			}
		}
		for i, err := range lexErrs {
			if err.Line < 1 || err.Col < 1 {
				t.Fatalf("lex error[%d] has invalid location: %+v", i, err)
			}
			if strings.TrimSpace(err.Message) == "" || err.Error() == "" {
				t.Fatalf("lex error[%d] has empty message: %+v", i, err)
			}
		}
	})
}

// FuzzParseModuleMalformedInputs feeds arbitrary text through the strict and
// recovering module parsers, checking API contracts and downstream IR helpers
// never panic on malformed StableHLO/Shardy modules.
func FuzzParseModuleMalformedInputs(f *testing.F) {
	for _, seed := range fuzzMalformedModules {
		f.Add(seed)
	}
	f.Add(sampleModule)
	f.Add(`sdy.mesh @mesh = <["data"=2, "tensor"=4]>
func.func @collectives(%x: tensor<8x16xbf16>) -> tensor<8x16xbf16> {
  %r = sdy.all_reduce "tensor" %x, out_sharding=#sdy.sharding<@mesh, [{"data"}, {}]> : tensor<8x16xbf16>
  sdy.reshard %r, sharding=#sdy.sharding<@mesh, [{"data"}, {"tensor"}]>
  return %r : tensor<8x16xbf16>
}`)
	f.Fuzz(func(t *testing.T, src string) {
		graph, diags := ParseModuleRecover(src)
		checkDiagnostics(t, diags)
		if graph != nil {
			if graph.Name == "" && len(graph.Ops) > 0 {
				t.Fatal("recovered graph with ops must carry a function name")
			}
			for name, tn := range graph.Tensors {
				if name == "" {
					t.Fatal("recovered graph contains an unnamed tensor")
				}
				if tn == nil {
					t.Fatalf("recovered graph contains nil tensor %q", name)
				}
				if tn.Name != name {
					t.Fatalf("tensor key %q differs from node name %q", name, tn.Name)
				}
			}
			canonical := ir.PrintCanonical(graph)
			if !diags.HasErrors() && strings.TrimSpace(canonical) == "" {
				t.Fatal("cleanly recovered graph printed empty canonical module")
			}
			_ = ir.Verify(graph)
			_ = ir.VerifyGraph(graph)
		}

		strict, err := ParseModule(src)
		if err != nil {
			if strict != nil {
				t.Fatalf("ParseModule returned graph alongside error: %v", err)
			}
			if strings.TrimSpace(err.Error()) == "" {
				t.Fatal("ParseModule returned an empty error string")
			}
			if !diags.HasErrors() {
				t.Fatal("ParseModule failed but ParseModuleRecover reported no errors")
			}
			return
		}
		if strict == nil {
			t.Fatal("ParseModule returned nil graph and nil error")
		}
		if diags.HasErrors() {
			t.Fatalf("ParseModule succeeded but recovery reported errors: %v", diags)
		}
		if strict.Name == "" {
			t.Fatal("parsed function has an empty name")
		}
		if strict.Mesh.NumDevices() <= 0 {
			t.Fatalf("parsed module has non-positive mesh device count: %+v", strict.Mesh)
		}
		if strings.TrimSpace(ir.PrintCanonical(strict)) == "" {
			t.Fatal("parsed module printed an empty canonical representation")
		}
	})
}

// FuzzParseAttributesMalformedInputs fuzzes the standalone sharding, mesh and
// tensor-type parsers with truncated attributes and hostile numeric literals.
func FuzzParseAttributesMalformedInputs(f *testing.F) {
	for _, seed := range fuzzMalformedAttributes {
		f.Add(seed)
	}
	f.Add(`#sdy.sharding<@mesh, [{"data"}, {"tensor"} closed priority=2, {}], unreduced={"expert"}>`)
	f.Add(`sdy.mesh @mesh = <["data"=4, "tensor"=8, "expert"=2]>`)
	f.Add(`4x4096x8192xbf16`)

	mesh := ir.DeviceMesh{
		Name: "mesh",
		Axes: []ir.MeshAxis{
			{Name: "data", Size: 4},
			{Name: "tensor", Size: 8},
			{Name: "expert", Size: 2},
		},
	}

	f.Fuzz(func(t *testing.T, src string) {
		if ts, err := ParseShardingAttr(src); err == nil {
			formatted := ts.FormatAttr()
			again, reErr := ParseShardingAttr(formatted)
			if reErr != nil {
				t.Fatalf("canonical sharding failed to reparse: %q: %v", formatted, reErr)
			}
			if !again.Equal(ts) {
				t.Fatalf("sharding roundtrip mismatch:\n got %+v\nwant %+v", again, ts)
			}
		} else if strings.TrimSpace(err.Error()) == "" {
			t.Fatal("ParseShardingAttr returned an empty error")
		}

		if ts, err := ParseShardingString(src, mesh); err == nil {
			if valErr := ts.Validate(mesh, len(ts.Dims)); valErr != nil {
				t.Fatalf("ParseShardingString accepted invalid sharding: %v", valErr)
			}
			if ts.Mesh != mesh.Name {
				t.Fatalf("sharding mesh = %q, want %q", ts.Mesh, mesh.Name)
			}
			formatted := ts.FormatAttr()
			again, reErr := ParseShardingString(formatted, mesh)
			if reErr != nil {
				t.Fatalf("canonical mesh-bound sharding failed to reparse: %q: %v", formatted, reErr)
			}
			if !again.Equal(ts) {
				t.Fatalf("mesh-bound sharding roundtrip mismatch:\n got %+v\nwant %+v", again, ts)
			}
		}

		if m, err := ParseMeshDecl(src); err == nil {
			if valErr := m.Validate(); valErr != nil {
				t.Fatalf("ParseMeshDecl accepted invalid mesh: %v", valErr)
			}
			if m.Name == "" || len(m.Axes) == 0 || m.NumDevices() <= 0 {
				t.Fatalf("ParseMeshDecl returned degenerate mesh: %+v", m)
			}
			formatted := m.FormatMeshDecl()
			again, reErr := ParseMeshDecl(formatted)
			if reErr != nil {
				t.Fatalf("canonical mesh declaration failed to reparse: %q: %v", formatted, reErr)
			}
			if again.Name != m.Name || again.NumDevices() != m.NumDevices() || len(again.Axes) != len(m.Axes) {
				t.Fatalf("mesh roundtrip mismatch:\n got %+v\nwant %+v", again, m)
			}
		}

		if _, _, err := parseTensorTypeText(src); err != nil {
			var diags Diagnostics
			if errors.As(err, &diags) {
				checkDiagnostics(t, diags)
			} else if strings.TrimSpace(err.Error()) == "" {
				t.Fatal("parseTensorTypeText returned an empty error")
			}
		}
	})
}

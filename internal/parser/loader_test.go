package parser

import (
	"strings"
	"testing"

	"github.com/cheranrajamanikam/shardcraft/pkg/ir"
)

const sampleYAML = `
id: tiny-mlp
name: Tiny MLP
summary: A compact two-layer probe used by loader tests.
category: testing
topology: nvl72
mesh:
  name: mesh
  axes:
    - {name: data, size: 2}
    - {name: tensor, size: 4}
    - {name: expert, size: 2}
tensors:
  - name: x
    shape: [8, 1024]
    dtype: bf16
    role: activation
    sharding:
      dims: [["data"], []]
  - name: w1
    shape: [1024, 4096]
    dtype: bf16
    role: weight
    sharding:
      dims: [["tensor"], []]
      closed: [0]
  - name: w2
    shape: [4096, 1024]
    dtype: bf16
    role: weight
ops:
  - name: up_proj
    kind: dot_general
    inputs: [x, w1]
    outputs: [h]
    output_shape: [8, 4096]
    output_dtype: bf16
    attrs: {async: true}
  - name: gelu
    kind: elementwise
    inputs: [h]
    outputs: [ha]
    attrs: {activation: gelu}
  - name: down_proj
    kind: dot_general
    inputs: [ha, w2]
    outputs: [out]
    output_shape: [8, 1024]
    output_dtype: bf16
directives:
  - kind: sharding_constraint
    target: h
    sharding:
      dims: [["data"], ["tensor"]]
  - kind: propagation_barrier
    target: ha
    direction: backward
  - kind: sharding_group
    group: tied
    targets: [h, ha]
metadata:
  return: [out]
`

func TestParseWorkloadYAML(t *testing.T) {
	g, err := ParseWorkloadYAML([]byte(sampleYAML))
	if err != nil {
		t.Fatalf("ParseWorkloadYAML: %v", err)
	}
	if g.Name != "Tiny MLP" || g.Mesh.NumDevices() != 16 {
		t.Fatalf("unexpected graph: %s devices=%d", g.Name, g.Mesh.NumDevices())
	}
	if len(g.Ops) != 3 {
		t.Fatalf("ops = %d", len(g.Ops))
	}
	if g.Tensors["h"] == nil || g.Tensors["h"].Shape.Rank() != 2 || g.Tensors["h"].DType != ir.BF16 {
		t.Fatalf("auto-materialized output tensor missing: %+v", g.Tensors["h"])
	}
	if !g.Ops[0].AttrBool("async", false) {
		t.Fatal("attrs not decoded")
	}
	if w := g.Tensors["w1"]; w.Sharding == nil || !w.Sharding.Dims[0].Closed || w.Sharding.AxisNames(0)[0] != "tensor" {
		t.Fatalf("tensor sharding/closed lost: %+v", w.Sharding)
	}
	if g.Metadata["preset_id"] != "tiny-mlp" || g.Metadata["category"] != "testing" {
		t.Fatalf("metadata lost: %+v", g.Metadata)
	}
	dirs := g.Directives
	if len(dirs) != 3 || dirs[0].Kind != ir.DirectiveShardingConstraint || dirs[1].Direction != ir.BarrierBackward || dirs[2].Group != "tied" {
		t.Fatalf("directives lost: %+v", dirs)
	}
	if tn := g.Tensors["out"]; tn == nil || tn.Role != ir.RoleOutput {
		t.Fatalf("returned tensor role = %+v", tn)
	}
	if issues := ir.Verify(g); len(issues) != 0 {
		t.Fatalf("verify issues: %v", issues)
	}
}

func TestParseWorkloadJSONAndAutoDetection(t *testing.T) {
	jsonDoc := `{
	  "id": "json-probe",
	  "name": "JSON Probe",
	  "mesh": {"name": "m", "axes": [{"name": "data", "size": 2}, {"name": "tensor", "size": 2}]},
	  "tensors": [
	    {"name": "a", "shape": [4, 8], "dtype": "FP32"},
	    {"name": "w", "shape": [8, 8], "dtype": "FP32", "role": "weight"}
	  ],
	  "ops": [
	    {"name": "mm", "kind": "dot_general", "inputs": ["a", "w"], "outputs": ["y"], "output_shape": [4, 8], "output_dtype": "FP32"},
	    {"name": "bias", "kind": "add", "inputs": ["y"], "outputs": ["z"], "output_shape": [4, 8]}
	  ]
	}`
	g, err := LoadWorkload([]byte(jsonDoc), "auto")
	if err != nil {
		t.Fatalf("auto JSON load: %v", err)
	}
	if g.Name != "JSON Probe" || len(g.Ops) != 2 || g.Ops[1].Kind != ir.OpElementwise {
		t.Fatalf("unexpected JSON graph: %+v", g)
	}
	if _, err := ParseWorkloadJSON([]byte(`{"name":"x","mesh":{"name":"m","axes":[{"name":"d","size":1}]},"bogus":true}`)); err == nil {
		t.Fatal("unknown JSON field should fail")
	}
	if _, err := ParseWorkloadYAML([]byte("name: broken\nbogus_field: 1\n")); err == nil {
		t.Fatal("unknown YAML field should fail")
	}
	if _, err := LoadWorkload([]byte("x"), "toml"); err == nil {
		t.Fatal("unsupported format should fail")
	}
	gm, err := LoadWorkload([]byte(sampleModule), "auto")
	if err != nil || gm == nil || len(gm.Ops) != 2 {
		t.Fatalf("auto MLIR load failed: %v", err)
	}
}

func TestLoaderValidationFailuresAndCanonicalPrint(t *testing.T) {
	g, err := ParseWorkloadYAML([]byte(sampleYAML))
	if err != nil {
		t.Fatal(err)
	}
	printed := ir.PrintCanonical(g)
	for _, needle := range []string{"sdy.mesh @mesh", "stablehlo.dot_general", "sdy.propagation_barrier", "sdy.sharding_group"} {
		if !strings.Contains(printed, needle) {
			t.Errorf("canonical output missing %q:\n%s", needle, printed)
		}
	}
	bad := []string{
		"name: no-mesh\nops: []\n",
		"name: bad-dtype\nmesh: {name: m, axes: [{name: d, size: 1}]}\ntensors: [{name: x, shape: [2], dtype: f99}]\nops: [{name: o, kind: add, inputs: [x], outputs: [y]}]\n",
		"name: bad-kind\nmesh: {name: m, axes: [{name: d, size: 1}]}\ntensors: [{name: x, shape: [2], dtype: fp32}]\nops: [{name: o, kind: teleport, inputs: [x], outputs: [y]}]\n",
		"name: missing-in\nmesh: {name: m, axes: [{name: d, size: 1}]}\ntensors: [{name: x, shape: [2], dtype: fp32}]\nops: [{name: o, kind: add, inputs: [nope], outputs: [y]}]\n",
	}
	for i, doc := range bad {
		if _, err := ParseWorkloadYAML([]byte(doc)); err == nil {
			t.Errorf("case %d: expected loader error", i)
		}
	}
}

package ir

import (
	"testing"
)

func TestDTypeBytesAndParsing(t *testing.T) {
	cases := []struct {
		in    string
		want  DType
		bytes float64
	}{
		{"fp32", FP32, 4}, {"float32", FP32, 4}, {"bf16", BF16, 2}, {"f16", FP16, 2},
		{"f8e4m3fn", FP8, 1}, {"fp4", FP4, 0.5}, {"i32", INT32, 4}, {"i64", INT64, 8}, {"i1", BOOL, 1},
	}
	for _, tc := range cases {
		got, err := ParseDType(tc.in)
		if err != nil {
			t.Fatalf("ParseDType(%q): %v", tc.in, err)
		}
		if got != tc.want {
			t.Errorf("ParseDType(%q) = %s, want %s", tc.in, got, tc.want)
		}
		if got.Bytes() != tc.bytes {
			t.Errorf("%s bytes = %v, want %v", got, got.Bytes(), tc.bytes)
		}
	}
	if _, err := ParseDType("complex256"); err == nil {
		t.Fatal("expected error for unknown dtype")
	}
	if !FP8.IsFloat() || BOOL.IsFloat() {
		t.Fatal("float classification mismatch")
	}
}

func TestTensorShapeArithmetic(t *testing.T) {
	s := NewShape(4, 4096, 8192)
	if s.Rank() != 3 || s.NumElements() != 4*4096*8192 {
		t.Fatalf("unexpected shape arithmetic: rank=%d elems=%d", s.Rank(), s.NumElements())
	}
	if got := s.Bytes(BF16); got != float64(s.NumElements())*2 {
		t.Fatalf("bytes = %v", got)
	}
	if s.Dim(1) != 4096 || s.Dim(99) != 0 {
		t.Fatal("Dim out of range behavior")
	}
	if got := s.Without(1); !got.Equal(NewShape(4, 8192)) {
		t.Fatalf("Without = %v", got)
	}
	if got := s.Product(1, 2); got != 4096*8192 {
		t.Fatalf("Product = %d", got)
	}
	var scalar TensorShape
	if scalar.NumElements() != 1 {
		t.Fatal("scalar must have one element")
	}
	if err := (TensorShape{4, 0}).Validate(); err == nil {
		t.Fatal("zero extent must fail validation")
	}
	if _, ok := LocalExtent(10, 4); ok {
		t.Fatal("10/4 should not be exact")
	}
	if v, ok := LocalExtent(12, 4); !ok || v != 3 {
		t.Fatalf("12/4 = %d,%v", v, ok)
	}
}

func TestDeviceMeshValidationAndAxisProduct(t *testing.T) {
	mesh := DeviceMesh{Name: "mesh", Axes: []MeshAxis{{"data", 3}, {"tensor", 8}, {"expert", 2}, {"pipeline", 3}}}
	if err := mesh.Validate(); err != nil {
		t.Fatal(err)
	}
	if mesh.NumDevices() != 144 {
		t.Fatalf("devices = %d", mesh.NumDevices())
	}
	if prod, err := mesh.AxisProduct([]string{"data", "tensor"}); err != nil || prod != 24 {
		t.Fatalf("product = %d, %v", prod, err)
	}
	if _, err := mesh.AxisProduct([]string{"tensor", "tensor"}); err == nil {
		t.Fatal("duplicate axis must fail")
	}
	if _, err := mesh.AxisProduct([]string{"nope"}); err == nil {
		t.Fatal("unknown axis must fail")
	}
	if got := mesh.FormatMeshDecl(); got != `sdy.mesh @mesh = <["data"=3, "tensor"=8, "expert"=2, "pipeline"=3]>` {
		t.Fatalf("decl = %s", got)
	}
	bad := DeviceMesh{Name: "bad", Axes: []MeshAxis{{"data", 0}}}
	if bad.Validate() == nil {
		t.Fatal("zero axis size must fail")
	}
}

func TestShardingUnreducedAndClosedDimensions(t *testing.T) {
	mesh := DeviceMesh{Name: "mesh", Axes: []MeshAxis{{"data", 2}, {"tensor", 4}, {"expert", 2}}}
	shape := NewShape(8, 16, 32)
	ts := TensorSharding{
		Mesh: "mesh",
		Dims: []DimensionSharding{
			{Axes: []AxisRef{A("data")}},
			{Axes: []AxisRef{A("tensor")}, Closed: true, Priority: 1},
			{},
		},
		Unreduced: []AxisRef{A("expert")},
	}
	if err := ts.ValidateShape(mesh, shape); err != nil {
		t.Fatalf("valid sharding rejected: %v", err)
	}
	if ts.IsReplicated() {
		t.Fatal("sharded tensor reported replicated")
	}
	local, exact := ts.LocalShape(mesh, shape)
	if !exact || !local.Equal(NewShape(4, 4, 32)) {
		t.Fatalf("local shape = %v exact=%v", local, exact)
	}
	if ts.AxisNames(1)[0] != "tensor" || !ts.HasUnreduced("expert") {
		t.Fatal("axis lookup failed")
	}
	if ts.FormatAttr() == "" {
		t.Fatal("expected canonical attribute")
	}
	// Closed dim cannot be re-sharded.
	next := ts.Clone()
	next.Dims[1].Axes = []AxisRef{A("data")}
	if err := ts.CheckClosedCompatible(next); err == nil {
		t.Fatal("changing closed dimension must fail")
	}
	// Open dim can change and preserve closed pins through MergeClosed.
	next = ts.Clone()
	next.Dims[0].Axes = nil
	merged, err := next.MergeClosed(ts)
	if err != nil {
		t.Fatalf("MergeClosed: %v", err)
	}
	if !merged.Dims[1].Closed || merged.Dims[1].Priority != 1 {
		t.Fatal("closed pin was not preserved")
	}
	// Indivisible sharding must fail.
	bad := ts.Clone()
	bad.Dims[0].Axes = []AxisRef{A("data"), A("tensor")}
	if err := bad.ValidateShape(mesh, NewShape(8, 16, 32)); err == nil {
		t.Fatal("non-divisible sharding must fail")
	}
	// Duplicate axis must fail.
	dup := TensorSharding{Mesh: "mesh", Dims: []DimensionSharding{{Axes: []AxisRef{A("data")}}, {Axes: []AxisRef{A("data")}}}}
	if err := dup.Validate(mesh, 2); err == nil {
		t.Fatal("duplicate axis must fail")
	}
}

func TestAxisHelpersSplitAndUnreduced(t *testing.T) {
	mesh := DeviceMesh{Name: "mesh", Axes: []MeshAxis{{"data", 2}, {"tensor", 4}}}
	ts := TensorSharding{Mesh: "mesh", Dims: []DimensionSharding{{}, {}}}
	if !SplitAxis(&ts, mesh, NewShape(8, 16), 1, "tensor") {
		t.Fatal("split should succeed")
	}
	if ts.Dims[1].Axes[0].Name != "tensor" {
		t.Fatal("axis not added")
	}
	if SplitAxis(&ts, mesh, NewShape(8, 16), 1, "tensor") {
		t.Fatal("re-adding same axis must be a no-op")
	}
	ts.Dims[0].Closed = true
	if SplitAxis(&ts, mesh, NewShape(8, 16), 0, "data") {
		t.Fatal("closed dimension must not be modified")
	}
	if !ts.AddUnreduced("tensor") || ts.AddUnreduced("tensor") {
		t.Fatal("unreduced add semantics")
	}
	if !ts.HasUnreduced("tensor") || len(ts.UnreducedKey()) == 0 {
		t.Fatal("unreduced tracking failed")
	}
	if !ts.RemoveUnreduced("tensor") || ts.HasUnreduced("tensor") {
		t.Fatal("unreduced remove failed")
	}
	// Attribute formatting/parsing helper roundtrip style.
	attr := TensorSharding{Mesh: "mesh", Dims: []DimensionSharding{{Axes: []AxisRef{A("data")}}, {Axes: []AxisRef{A("tensor")}, Closed: true}}, Unreduced: []AxisRef{A("data2")}}
	if got := attr.FormatAttr(); got == "" {
		t.Fatal("empty attr")
	}
}

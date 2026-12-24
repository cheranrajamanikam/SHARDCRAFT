# SHARDCRAFT Tensor IR & OpenXLA Shardy Dialect Subset

`pkg/ir` is the typed interchange between the MLIR parser, the Shardy-style
propagation solver, the cost-model auto-partitioner, and the collective-network
simulator. It has no dependencies outside the Go standard library.

## Type System

| DType | Bytes / element | StableHLO spelling |
| --- | ---: | --- |
| `FP32` | 4 | `f32` |
| `BF16` | 2 | `bf16` |
| `FP16` | 2 | `f16` |
| `FP8` | 1 | `f8e4m3fn` |
| `FP4` | 0.5 (packed) | `f4e2m1` |
| `INT32` / `INT64` / `BOOL` | 4 / 8 / 1 | `i32` / `i64` / `i1` |

`TensorShape` stores extents and provides `NumElements`, `Bytes(dtype)`,
`Product`, `Without`, and `LocalExtent` (exact divisibility). A scalar has rank
zero and one element. Shapes and dtypes are validated by `Verify`.

## Device Mesh

```mlir
sdy.mesh @mesh = <["data"=4, "tensor"=8, "expert"=2, "pipeline"=2]>
```

`DeviceMesh` is an ordered list of named axes. `AxisProduct` rejects duplicate
and unknown axes. A mesh has `product(axis sizes)` logical devices, corresponding
to a 3D placement generated later by `internal/topology`.

## Shardings

```mlir
#sdy.sharding<@mesh, [{"data"}, {"tensor"} closed priority=2, {}], unreduced={"expert"}>
```

- `DimensionSharding.Axes` may contain multiple axes for a dimension (e.g.
  tensor + sequence parallel on a hidden dimension). The product of those axes
  must divide the dimension extent.
- **Open dimensions** are mutable: propagation and candidate generation may add,
  remove, or replace axes. **Closed dimensions** (`closed`) are pinned; any
  transition that changes their axes fails `CheckClosedCompatible`.
- `Unreduced` tracks partial sums produced when contracting/reduction dimensions
  are sharded. An unreduced axis must be reduced before a consumer treats the
  tensor as fully summed. This is how SHARDCRAFT delays `AllReduce` and promotes
  it to `ReduceScatter` when the consumer wants a sharded result.
- `Key()` yields a canonical signature (`d0:data|d1:tensor;u:expert`) used by the
  solver, diffs, and candidate deduplication.
- `LocalShape` / `LocalElements` / `LocalBytes` compute per-chip footprint.

`ShardingPerValue` holds one sharding per operand/result for explicit manual
computations and multi-result ops.

## Operations

Tensor ops: `dot_general`, `convolution`, `elementwise`, `reduce`, `transpose`,
`reshape`, `broadcast_in_dim`, `gather`, `scatter`, `moe_router`,
`flash_attention`, `layer_norm`, `softmax`, plus `parameter`.

Compiler directives: `sdy.sharding_constraint`, `sdy.sharding_group`,
`sdy.propagation_barrier` (forward/backward/none), `sdy.manual_computation`, and
`sdy.reshard`.

Explicit collectives: `sdy.all_reduce`, `sdy.all_gather`, `sdy.reduce_scatter`,
`sdy.all_slice`, `sdy.all_to_all`, `sdy.collective_permute`.

Each `GraphOp` carries free-form attributes (`contracting_dims`, `async`,
`activation`, `num_experts`, `num_kv_heads`, etc.). `OpKind.Metadata()` exposes
propagation priority and traits used by the solver.

## Graph Analysis

- `TopologicalSort` is deterministic (original-order tie break), rejects unknown
  tensors, multi-producer tensors, and cycles. `TopoError` includes the cycle
  path.
- `EstimateOpFLOPs` / `EstimateGraphFLOPs`: dot = `2 * output_elems * K`;
  attention = `B*H*(4*S*S*D + 5*S*S)`; router = `2*T*E*H`; norms and softmax use
  their standard operation counts.
- `EstimateRooflineMs`: returns compute-limited and memory-limited milliseconds.
- `AnalyzeHBM`: sums per-chip Weights, Activations, KV cache; reports headroom
  and OOM against device capacity.
- `Verify`: checks mesh validity, extents, dtypes, divisibility, directive
  targets, collective endpoints, dot contracting extents, attention shape
  agreement, and topology.

## Parser Grammar (subset)

```
module      := meshDecl funcDecl*
meshDecl    := 'sdy.mesh' @name '=' '<' '[' (string '=' int (',' ...)?)? ']' '>'
funcDecl    := 'func.func' @name '(' argList? ')' ('->' typeList)? '{' stmt* '}'
arg         := %local ':' tensorType ('{' 'sdy.sharding' '=' shardingAttr '}')?
stmt        := assignment? (tensorOp | collective | directive) | return
tensorType  := 'tensor' '<' (dim 'x')* dtype '>'
```

`ParseModule` is strict and returns `Diagnostics` on any error.
`ParseModuleRecover` returns the best-effort graph plus structured diagnostics
with line, column, source line, and caret formatting. Unknown statements are
skipped to the next line without dropping later valid operations.

## Declarative Workloads

`ParseWorkloadYAML` / `ParseWorkloadJSON` load the compact workload schema used
by the 12 embedded presets. Outputs can be materialized from `output_shape` and
`output_dtype`; tensor `sharding` blocks convert to Shardy attributes; directives
and `metadata.return` are preserved. `LoadWorkload(..., "auto")` detects JSON,
MLIR, or YAML.

`PrintCanonical` emits a self-contained MLIR-style module and round-trips through
`ParseModule`.

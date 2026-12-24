# SHARDCRAFT Shardy Propagation & Auto-Partitioning

`internal/shardy` implements an OpenXLA Shardy-style axis propagation solver, a
priority-round fixed-point driver, a communication/HBM cost model, a beam
auto-partitioner, and collective synthesis. It operates on the IR from `pkg/ir`
and the graph readers from `internal/parser`.

## 1. Axis-based sharding

Every tensor carries a `TensorSharding` with one `DimensionSharding` per rank
dimension:

- `Axes` — mesh axes partitioning that dimension. Multiple axes multiply; each
  mesh axis may appear on at most one dimension of a tensor.
- `Closed` — the dimension's axis set is fixed by the user and propagation may
  not rewrite it.
- `Unreduced` — mesh axes over which the tensor holds a **partial sum** that
  must eventually be reduced before a mathematically complete value is
  consumed.

An invariant enforced by `VerifyShardingConsistency` and by the solver is that
the product of axis sizes on a dimension divides its extent, the tensor uses no
unknown or duplicate mesh axis, and every closed dimension has at least one
axis.

## 2. Factor rules (`OpShardingRule`)

Each op is factorized into `Factor` groups (`rules.go`). A factor is a set of
`TensorDimRef`s (operand or result index plus dimension) that must receive the
**same mesh axis set**. Rules are built on demand and cached per op by
`PropagationSolver.RuleFor`.

| Op family | Rule file | Key factors |
| --- | --- | --- |
| `dot_general`, `convolution` | `rules_dot.go` | batch, contracting (K, marks results unreduced), M/N non-contracting |
| `flash_attention` | `rules_attention.go` | shared batch, KV/head, query and key/value sequence axes |
| `moe_router` | `rules_moe.go` | token, hidden, expert/routing axes |
| `elementwise`, `layer_norm` | `rules_elementwise.go` | trailing-aligned elementwise factors; broadcasted extent-1 dims skipped; `layer_norm` hidden dim is a reduction factor |
| `reduce`, `softmax`, `transpose`, `reshape` | `rules_reduce.go` | reduction axes; permutation/layout factors |
| `broadcast_in_dim`, `gather`, `scatter` | `rules_gather.go` | mapped layout dims; batch/offset dims |
| fallback | `rules.go` | single elementwise factor on dim 0 |

`Validate` ensures every factor is named, unique, non-empty, and refers to
non-negative operand/result indices and dimensions.

## 3. Compatibility and conflict resolution

`compat.go` provides `CheckCompatibility` and `AddAxisCompat`: an axis set is
compatible with a dimension when the product of its mesh sizes divides the
extent. `SplitAxisRef` expands composite axis references (`SubAxes`).

When a dimension has competing axes, `ResolveAxisConflict` (`conflict.go`)
scores candidates with the `ConflictPolicy`:

1. `PreferBatch` gives batch-classified candidates (and `PreferBatchAxes`) a
   dominant bonus so batch dimensions win scarce axes.
2. `PreferLargestExtent` ranks axes by mesh extent, larger first.
3. `AxisRank` optionally pins an explicit global ordering.
4. Remaining ties preserve candidate order, with existing axes before incoming
   axes so repeated propagation is monotone and idempotent.

Selected axes are combined greedily while `shape[dim] % (product * axis.Size)`
remains zero; incompatible candidates are reported in `Decision.Dropped`.

## 4. Forward and backward propagation

`NewPropagationSolver` seeds state from, in order: tensor sharding annotations,
explicit `Seeds` (or `sharding_constraint` inferred seeds), and directives.
Every seed is written to the deterministic `TraceRecorder` in sorted tensor
order.

`PropagateForward` (`forward.go`) and `PropagateBackward` (`backward.go`) apply
the factors of one op in a direction:

- **Forward** (operand → result): collects axes from factor operands and
  writes the resolved axis set to the result dims and peer operand dims.
- **Backward** (result → operand): mirrors the same factor rules starting from
  result axes.
- **Contracting factors** do not appear in results. Both operands must agree on
  the contracting axis; in the forward pass that axis marks every result with
  an **unreduced** partial-sum axis (`markUnreduced`, `unreduced.go`).

`applyAxesToRef` refuses to touch fixed tensors or closed dimensions and, while
a priority round is active, freezes a dimension already carrying an axis outside
the active round.

### Unreduced axes and deferred reductions

`UnreducedTracker` (`unreduced.go`) holds the set of partial-sum axes per
tensor. During forward propagation:

- `carry` — elementwise/layout/attention/gather ops propagate unreduced axes to
  their outputs unchanged.
- `defer` — contractions, reductions, normalization, softmax, and MoE routers
  require complete operands; the tracker records a `DeferredReduction` (tensor,
  axis, consuming op, reason) instead of letting a partial sum flow through
  unchanged.

`Solve` syncs the tracker back into the final shardings so results expose both
`Deferred` reductions and the `Unreduced` axis map.

## 5. Propagation barriers and sharding groups

`barriers.go` interprets `propagation_barrier` directives:

- `forward` blocks operand→result propagation, backward still flows.
- `backward` blocks result→operand propagation, forward still flows.
- `none` blocks both directions.

A blocked op increments `BarrierBlocked` and records a `barrier_block` trace
step. `BarrierStatus` reports the per-direction blocking state.

`groups.go` builds a union-find over `sharding_group` directives. Within each
equivalence class, `SynchronizeGroups` unifies dimension axes and unreduced axes
across member tensors. Closed dimensions with conflicting axes are reported as
errors; otherwise the merged axes are chosen compatibly with each tensor's
shape.

## 6. Priority rounds

Shardy runs propagation in user-defined priority order (`rounds.go`):

1. **DP** — `data`, `dp`, `batch`
2. **TP** — `tensor`, `tp`, `model`
3. **ZeRO** — `zero`, `fsdp`, `zero1/2/3`
4. **EP** — `expert`, `ep`
5. **PP** — `pipeline`, `pp`, `stage` (included when the mesh has a pipeline-like
   axis, or appended if the schedule already includes later rounds)

`DefaultRoundSpecs` classifies the mesh axes. `ResolveRoundSpecs` fills empty
schedules with canonical defaults and adds only uncovered mesh axes to schedules
that already exist, so a DP-only schedule stays DP-only. `NormalizeRoundSpecs`
sorts by round and merges duplicates.

The driver (`driver.go`) loops over rounds. Within each round `ActiveAxes`
limits newly propagated axes to that round's axes, and `PropagateRound` runs a
single named round. Each round iterates forward → backward → group sync until a
fixed point or `MaxIterations`. `ConvergenceAudit` records per-round iterations,
forward/backward/group changes, barrier counts, stop reason, and reached-fixed-
point status.

## 7. Op priority queue

`queue.go` orders ops inside a sweep:

- elementwise and parameter ops first,
- then layout/normalization,
- then gather/reduce,
- then contractions (`dot_general`, `convolution`),
- finally attention and MoE routers.

Ties preserve graph order, and `SortOpsByPriority` never mutates the graph.
`ProcessReadyOps` walks ops in this order and stops early when the callback
returns false.

## 8. Trace recorder

`trace.go` captures every decision as an immutable, timestamp-free `TraceStep`
with contiguous sequence numbers: seeds, constraints, forward/backward axis
changes, barrier blocks, group syncs, unreduced marks, deferred reductions, and
round/iteration boundaries.

`TraceRecorder.Snapshot()` returns steps indexed by tensor and action plus a
SHA-256 `Digest` over a canonical encoding. Repeated solves of the same graph,
including with reversed tensor insertion order and concurrent workers, produce
identical shardings and digests. `RootOrigin` follows the trace back to the
first introduction of an axis.

## 9. Cost model and auto-partitioning

`cost.go` defines `MeshCostModel`: per-axis bandwidth/latency classes (tensor /
NVLink-class links are faster than data-class links), `TransitBytes` for
ring/tree transit volume, and estimates for all-reduce, all-gather,
reduce-scatter, all-to-all, and arbitrary reshard transitions. `EstimateReshard`
flags unknown axes as infeasible; `EstimateAllReduce`/`EstimateAllGather` return
per-term byte volumes, bandwidth time, and total milliseconds.

`reshard.go` classifies the minimal collective transition between two shardings
(`TransitionAllReduce`, `TransitionAllGather`, `TransitionReduceScatter`,
`TransitionAllToAll`). It detects unreduced→reduced reductions, replicated→sharded
local copies, sharded→replicated all-gathers, and axis movement dimensions.

`candidates.go` generates valid sharding candidates for open dimensions of a
tensor: the base/replicated layout plus single-axis and bounded multi-axis
shardings, skipping closed dims, unknown axes, and invalid divisibility.

`partitioner.go` runs beam search over the highest-footprint activations and
weights (bounded by `BeamWidth`, `MaxSearchTensors`, `MaxCandidates`,
`MaxIterations`). Each candidate state is solved end-to-end and scored as:

```
score = CommunicationMs * CommWeight
      + max(0, PeakGB - CapacityGB) * HBMPenaltyPerGB
      + invalid_seed_penalty
```

where `CommunicationMs` accounts for unreduced-axis all-reduces plus ZeRO/FSDP
weight all-gathers per consumer. Ties break deterministically by seed signature.
Solver verification failures are penalized so incompatible cross-tensor seeds
can never win.

`oomguard.go` (`ApplyOOMGuard`) is the safety net when the best beam state still
exceeds HBM capacity: it repeatedly promotes FSDP/ZeRO weight sharding onto
available preferred axes until the assignment fits, returning before/after HBM
and saved GB.

## 10. Collective synthesis and fusion

`Synthesize` (`synth_allreduce.go`, `synth_zero.go`, `synth_alltoall.go`,
`synth_permute.go`) turns final shardings into an ordered `SynthesisPlan` of
`SyntheticCollective`s, each with input/output sharding annotations and explicit
IR lowering via `ToExplicitCollectives`:

- **all_reduce** — clears unreduced contracting axes before a consumer needs a
  complete tensor.
- **reduce_scatter** — optional promotion of an unreduced axis when a consumer
  keeps that axis sharded.
- **all_gather** — ZeRO/FSDP weight shards gathered before consumers.
- **all_to_all** — MoE dispatch (token-parallel → expert-parallel) and combine
  (expert output → token-parallel) around routers and expert FFN ops, inferred
  from explicit attrs or graph traversal.
- **collective_permute** — pipeline stage transfers for pipeline-classified
  axes and axis swaps where a mesh axis moves between tensor dimensions.

`FuseCollectives` (`fuse.go`) merges adjacent identical reduction collectives
(same kind/tensor, or chained output→input with overlapping axes), accumulating
axes, bytes, and `FusedFrom` IDs. Non-adjacent reductions are never fused.

`verify.go` runs post-partition checks: shape validity/divisibility, closed
dimension consistency, explicit `sharding_constraint` matching, factor
consistency across ops, unreduced-axis validity, and local shape/byte
accounting (`LocalShapingSummary`, `MaxLocalBytes`).

## 11. Determinism guarantees

- Tensor names, op ties, and candidate axes are sorted before evaluation.
- Candidate scoring and conflict resolution use deterministic tie-breaks.
- Trace steps carry no wall-clock data; snapshots hash a canonical rendering.
- Independent solves over a shared graph do not mutate it and are race-safe
  (`go test -race ./internal/shardy/...`).

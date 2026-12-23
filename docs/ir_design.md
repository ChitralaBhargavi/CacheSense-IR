# CacheSense-IR Compiler IR and Operator Lowering Proposal

## 1. Scope and current architecture

This proposal describes a lightweight, static tensor-operator graph and a
lowering path that starts with matrix multiplication. It does not implement the
IR or change current GEMM behavior.

The current C++ API in `include/gemm.h` represents matrices as
`std::vector<std::vector<double>>`. It exposes `gemm_naive`, `gemm_blocked`,
`gemm_simd`, and the `gemm` convenience entry point. The current kernel
implementation validates rectangular matrix storage and inner-dimension
compatibility. The SIMD entry point performs its own AVX2 runtime detection
and falls back to blocked GEMM.

The C ABI in `include/gemm_c_api.h` accepts contiguous row-major `double`
pointers, dimensions, an algorithm selector, and a block size. Its adapter
copies the flat inputs into the existing nested-vector representation before
dispatch and copies the result back. `python/cachesense.py` enforces NumPy
FP64 inputs and contiguous layout before calling that ABI. The benchmark and
the `cachesense` executable use the existing GEMM library.

These are useful constraints for an initial IR:

- The first executable IR type should be two-dimensional FP64 GEMM.
- The initial runtime boundary can reuse existing C++ functions rather than
  copying their algorithms into the IR.
- Strides and layouts should be represented in the IR, even though the
  current C ABI accepts only compact row-major matrices.
- Kernel selection should initially choose among implementations that exist
  today and account for the fact that `gemm_simd` already performs runtime
  feature dispatch.

## 2. IR data model

### TensorDescriptor

Represent tensor metadata independently of storage and kernel implementation.
An initial C++17 definition could conceptually contain:

| Field | Suggested representation | Meaning |
|---|---|---|
| `id` | `TensorId` | Stable identity within one graph |
| `shape` | `std::vector<std::size_t>` | Extent of each dimension |
| `dataType` | `DataType` enum | Initially `Float64`; reserve `Float32` and `Int8` for later |
| `layout` | `MemoryLayout` enum | Semantic layout such as `RowMajor`, `NCHW`, or `NHWC` |
| `strides` | `std::vector<std::size_t>` | Element strides, with rank equal to shape rank |
| `storage` | optional value/handle | Optional external buffer or graph-owned allocation reference |

Use element strides rather than byte strides and document that convention.
For compact row-major rank-2 `[rows, columns]`, strides are `[columns, 1]`.
Shape and stride rank must match; dimensions must be positive for the initial
GEMM implementation. Checked products should be used when computing storage
sizes to reject integer overflow.

Keep metadata separate from storage ownership: a descriptor must not imply
that a graph owns or can free a caller's input buffer. For the first milestone,
graph values may refer to external inputs and runtime-owned outputs. The
current C ABI can be the execution adapter for compact FP64 values; until it
supports arbitrary strides, lowering must reject non-compact inputs or
materialize an explicit contiguous copy.

### OperatorNode

Each node should contain:

| Field | Suggested representation | Meaning |
|---|---|---|
| `id` | `NodeId` | Stable node identity |
| `type` | `OperatorType` enum | Initially `MatMul`; reserve `Conv2D` |
| `inputs` | ordered `std::vector<TensorId>` | Input values in operator-defined order |
| `outputs` | ordered `std::vector<TensorId>` | Values produced by the node; one initially |
| `attributes` | typed attribute structure or `std::variant` map | Operator-specific options |

Use typed attribute structs (`MatMulAttributes`, `Conv2DAttributes`) behind
`std::variant` rather than an unvalidated string-to-value map. This keeps
invalid combinations out of operator validation and avoids string parsing in
the lowering hot path.

Initial `MatMulAttributes` should specify whether transpose flags are
supported. Recommendation for the first implementation: do not support
transpose flags; require rank-2 operands and encode any needed transpose as an
explicit future view/materialization operation. Then A is `[M, K]`, B is
`[K, N]`, and output is `[M, N]`.

Reserve a future `Conv2DAttributes` with stride, padding, dilation, groups, and
padding mode. Define semantics before adding the operator: the recommended
initial convention is NCHW activations, OIHW weights, and explicit left/right/
top/bottom padding, with output shape inferred from those attributes. Do not
silently assume a layout based only on rank.

## 3. Graph representation and dependency tracking

Use a small owning `Graph` containing:

- A tensor table keyed by `TensorId`.
- An operator table keyed by `NodeId`.
- An ordered list of graph input tensor IDs.
- An ordered list of graph output tensor IDs.
- Producer metadata mapping each produced tensor to its unique producer node.
- Consumer lists or an adjacency list for each node's dependents.

Inputs to a node refer to tensor IDs, not copied descriptors. A tensor may
have at most one producer; graph inputs have no producer. Adding a node should
validate referenced tensor IDs and register producer/consumer edges. Graph
finalization should detect duplicate producers, missing values, invalid
references, cycles, and graph outputs without a producer or graph-input
declaration.

Lower and execute nodes in a deterministic topological order. Preserve graph
construction order among independent nodes when possible so reports and
tests remain stable. This graph supports chains and branches (multiple
consumers), not just a single linear list. The initial evaluator can execute
one node at a time and retain intermediate outputs until their last consumer;
liveness-based buffer reuse is a later optimization.

For the first release, graph semantics can be immutable after validation and
shape inference. Separate graph description from runtime tensor storage and
execution results.

## 4. Lowering pipeline

Keep each stage explicit, with diagnostics that identify the node and tensor
involved.

1. **Graph/input validation**
   - Verify graph IDs and dependency edges, no cycles, correct input counts,
     supported operator and attribute alternatives, positive dimensions,
     shape/stride rank equality, valid data types/layouts, and checked size
     arithmetic.
   - Validate that runtime-bound graph inputs match their descriptors.
   - Reject unsupported stride/layout combinations clearly instead of
     interpreting them as compact row-major.
2. **Shape inference**
   - For MatMul, require two rank-2 inputs and equal inner extents. Infer
     output shape `[A.shape[0], B.shape[1]]`, dtype, layout, and compact output
     strides.
   - For a future Conv2D node, validate rank/layout/filter/attribute
     relationships and infer output dimensions with documented padding,
     stride, dilation, and grouping rules.
   - Compare an explicitly declared output descriptor with the inferred
     descriptor; report a mismatch rather than silently changing user
     metadata.
3. **Operator analysis**
   - Produce a normalized per-node record with dimensions, bytes, estimated
     floating-point operations, layout/stride facts, and hardware capabilities
     needed.
   - For MatMul record M, N, K, input/output type, contiguity, and whether
     conversion/materialization would be needed.
4. **Kernel selection**
   - Filter candidates by semantic support first (type, layout, strides,
     dimensions, and CPU features).
   - For the initial FP64 MatMul candidate set, include naive and blocked.
     Include SIMD only when the runtime supports the relevant ISA. If this
     capability cannot be queried at the compiler layer, selecting the existing
     `gemm_simd` dispatcher is safe because it checks AVX2 and falls back.
   - Record the selected implementation and reason in a `LoweredNode` or
     compilation report. A forced-kernel/debug option can aid testing, but
     default selection should be deterministic.
5. **Cache tile selection**
   - Only applies to blocked/SIMD kernels. Estimate tile working-set bytes for
     active A, B, and C tiles using the selected dtype. Constrain the working
     set to a configurable fraction of a documented cache level rather than
     assuming the entire cache is available.
   - Respect SIMD lane width and tile tails; do not require dimensions to be
     multiples of the selected tile.
   - Start with a conservative set of supported block sizes already exercised
     by the benchmark (16, 32, 64, 128). Make cache geometry injectable as a
     `HardwareProfile` for deterministic tests; do not make platform cache
     probing a prerequisite for correct execution.
6. **C++ execution dispatch**
   - Lowered MatMul dispatch invokes the existing `gemm_naive`,
     `gemm_blocked`, or `gemm_simd` functions.
   - Keep the current C++ and C ABI APIs intact. The graph evaluator should
     call the C++ GEMM API directly in-process; the C ABI remains the stable
     Python integration boundary.
   - Because current kernels accept nested `Matrix` values, begin with a
     conversion adapter at the IR boundary. Avoid duplicating algorithms.
     Later, a flat-strided kernel API may remove copies, but that is a separate
     compatibility/performance change.
   - Return structured status/diagnostics and tensor outputs. Do not turn
     invalid graphs into empty or success-shaped results.

## 5. Optimization and dispatch policy

Kernel selection should be a correctness-constrained policy rather than an
unmeasured promise of speedup.

- **Dimensions:** Small M/N/K may favor naive GEMM because dispatch and
  conversion costs can exceed kernel savings. Larger dimensions may favor
  blocked GEMM. Highly rectangular shapes may need separate tuning because
  square tile assumptions can waste work or cache capacity.
- **Data type:** The current kernels and C ABI support FP64 only. Select only
  FP64 implementations now. Future FP32/INT8 kernels must be separately
  registered with explicit accumulation and numerical semantics; never
  silently reinterpret a tensor's type.
- **Layout and strides:** The existing API is logically row-major and its C
  ABI receives compact row-major buffers. Unsupported layouts/strides must
  either be rejected or handled by an explicit materialization node. Such
  copies must be included in end-to-end performance measurements.
- **Cache geometry:** Tile selection can use cache size and line size from a
  supplied hardware profile, plus per-element bytes and tile working-set
  estimates. If geometry is unknown, use a conservative existing tile or the
  safe `gemm_simd` dispatcher; correctness must not depend on cache discovery.
- **SIMD capability:** The current `gemm_simd` checks AVX2 at runtime and
  falls back to blocked GEMM. A higher-level selector may choose this
  dispatcher for FP64 contiguous matrices, but reports should distinguish
  â€œSIMD dispatcher selectedâ€ from â€œAVX2 kernel actually usedâ€ unless the
  runtime exposes the selected path.
- **Evidence:** Keep selection thresholds configurable and benchmark them
  against the existing naive/blocked/SIMD benchmark using identical data,
  warmups, and repetitions. Avoid hard-coded claims of speedup.

## 6. Implementation plan

Implement incrementally after this proposal is reviewed. Suggested new files:

| File | Responsibility |
|---|---|
| `include/ir/tensor_descriptor.h` | Tensor IDs, shape, dtype, layout, strides, storage metadata |
| `include/ir/operator.h` | Operator types and typed attributes |
| `include/ir/graph.h` | Graph building, values, dependencies, graph inputs/outputs |
| `include/ir/diagnostic.h` | Structured validation/inference/lowering errors |
| `include/ir/shape_inference.h` | Operator output shape inference |
| `include/ir/lowering.h` | Analysis records, kernel choices, tile choices, lowered graph |
| `include/ir/executor.h` | Runtime bindings and graph execution interface |
| `src/ir/graph.cpp` | Graph mutation, dependency validation, topological order |
| `src/ir/shape_inference.cpp` | MatMul inference and later Conv2D inference |
| `src/ir/lowering.cpp` | Analysis and deterministic kernel/tile selection |
| `src/ir/executor.cpp` | Dispatch to existing GEMM functions |
| `tests/ir_graph_tests.cpp` | Graph construction and dependency validation |
| `tests/ir_shape_tests.cpp` | Shape inference and metadata tests |
| `tests/ir_lowering_tests.cpp` | Kernel/tile selection and reasons |
| `tests/ir_execution_tests.cpp` | End-to-end numerical and error-path tests |

Suggested modifications, limited to integration points:

- `CMakeLists.txt`: add an IR library (or add IR sources to an existing
  library), link it to `gemm`, and add focused IR tests. Keep current
  `cachesense`, `gemm_benchmark`, and `cachesense_gemm` targets unchanged.
- `python/cachesense.py` and the C ABI: no changes are needed for a C++ graph
  evaluator. Add a graph C API only if Python graph construction becomes an
  explicit requirement; do not force graph concepts into the existing
  low-level matrix API.
- `benchmarks/gemm_benchmark.cpp`: optionally add a graph-dispatch benchmark
  only after direct GEMM measurements remain available as the baseline.
- `docs/`: add user-facing graph construction/execution documentation when
  the IR API is implemented.

This plan does not require modifying `src/gemm.cpp`, `include/gemm.h`, or
existing GEMM behavior.

## 7. Testing strategy

### IR construction and dependency tests

- Construct a graph input A, graph input B, MatMul node, and graph output C.
- Build a two-MatMul chain and a branch where one value feeds multiple nodes;
  verify topological order and producer/consumer relationships.
- Reject duplicate tensor IDs, duplicate producers, missing input IDs, invalid
  node input counts, and graph outputs that are neither graph inputs nor
  produced values.
- Reject dependency cycles; preserve stable ordering among independent nodes.

### Shape inference tests

- Infer `[M, K] x [K, N] -> [M, N]`, including rectangular and dimension-one
  cases.
- Reject rank mismatch, inner-dimension mismatch, zero extents, stride-rank
  mismatch, and overflowing element-count calculations.
- Verify dtype/layout/stride propagation and explicit output-descriptor
  mismatch behavior.
- When Conv2D is introduced, test each padding/stride/dilation/group formula
  against hand-derived shape cases and reject invalid group/channel
  relationships.

### Kernel selection tests

- Use injected hardware profiles so tests do not depend on the CI host's
  actual CPU/cache.
- Verify unsupported dtype/layout/strides are rejected or explicitly
  materialized, not misrouted.
- Check deterministic selection for small and large shapes and each available
  candidate.
- Test no-AVX2 and AVX2 profiles. For the current fallback semantics, also
  verify that requesting the SIMD dispatcher remains safe without AVX2.
- Check selected tile bounds, nonzero sizes, configured maximums, and edge
  behavior where M/N/K are not multiples of a tile.

### Numerical and integration tests

- Compare lowered graph MatMul outputs with `gemm_naive` and the existing
  PyTorch FP64 validator using explicit absolute/relative tolerances.
- Cover small square, rectangular, tile-edge, and multi-node graphs.
- Test runtime binding shape/type errors, null/missing buffers, and that
  errors propagate as diagnostics rather than partial outputs.
- Keep current C ABI tests and GEMM benchmark intact; verify existing targets
  still build and run after IR sources are added.
- Keep performance evaluation separate from correctness gates. Record
  medians and configurations, but do not assert speedup in correctness tests.

## 8. Decisions to confirm before implementation

1. **Initial MatMul contract:** The proposal assumes rank-2 operands without
   transpose flags or batch broadcasting. Confirm whether either belongs in
   the first IR milestone.
2. **Convolution convention:** The proposal recommends NCHW activations, OIHW
   filters, and explicit four-sided padding. Confirm this before adding
   Conv2D shape inference.
3. **Stride handling:** Choose between rejecting non-compact inputs initially
   or adding an explicit contiguous-materialization step. The latter is more
   flexible but adds allocation/copy behavior to the first executor.
4. **Kernel-selection policy:** Decide whether automatic selection should be
   simple deterministic thresholds or initially require an explicit
   implementation preference. Either way, retain a way to force a candidate
   for tests and comparisons.
5. **Cache profile source:** Decide whether the first version uses a fixed
   conservative profile, user-provided profile, or platform discovery with a
   fallback. Correctness should not depend on discovery.
6. **Graph API shape:** Decide whether graph construction is a C++-only
   interface for this milestone. The existing Python C ABI can remain
   unchanged unless Python graph construction is specifically required.
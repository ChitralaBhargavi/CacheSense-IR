# Cache-Aware Tile Configuration

Milestone 3A adds an explicit cache geometry input and a deterministic tile
cost model for the existing blocked GEMM path. It does not modify GEMM
algorithms, detect hardware, or collect hardware counters.

## Cache geometry

`CacheGeometry` contains L1 data-cache capacity, L2 capacity, cache-line size,
optional associativity, and a required source label. Values must be positive;
L1 capacity cannot exceed L2 capacity; optional associativity must be
positive. The source records where the supplied values came from (for
example, a user configuration or test fixture). The optimizer does not invent
or discover these values.

## Candidate policy and estimate

The default tile choices are 16, 32, 64, and 128. Candidate generation removes
zero and duplicate choices and sorts the remaining positive sizes. The
configurable policy also has L1 and L2 budget fractions, both defaulting to
0.8 and required to be in `(0, 1]`.

For FP64 values, each candidate uses clipped edge tile dimensions:

- `tm = min(M, tile)`, `tn = min(N, tile)`, `tk = min(K, tile)`.
- L2 working set estimate: `8 * (tm*tk + tk*tn + tm*tn)` bytes for active A,
  B, and C tiles.
- L1 working set estimate: `8 * (1 + 2*tn)` bytes for one A scalar and one B
  and C row segment.
- Both estimates are rounded up to the configured cache-line size.

The L1 estimate is a simple row-segment model; it does not model exact cache
reuse, alignment, prefetching, associativity conflicts, replacement policy,
other active data, or interaction with other threads. Associativity is
validated and retained as descriptive geometry but is not used to predict
conflict misses. Fractions reserve cache capacity for data not represented in
the estimate. This is a feasibility heuristic, not a cache simulator or a
performance predictor.

The selector rejects malformed cache geometry and candidate policy, records
per-candidate estimated footprints and rejection reasons, and chooses the
largest configured candidate that fits both cache budgets. If none fit, it
returns a validation error. “Largest feasible candidate” is deterministic; it
does not imply optimality.

## Lowering integration

The existing `lowerMatMul` overload remains available and retains its current
configured `SelectionPolicy::blockSize` behavior. A second overload accepts
`CacheGeometry` and `TileCandidatePolicy`. For a blocked or SIMD-dispatcher
backend, it selects a tile and writes it into `KernelSelection::blockSize`.
The resulting `LoweredMatMul::execute()` passes that value to the unchanged
`gemm_blocked` or `gemm_simd` function. Naive selection does not require a
tile. `TileSelection` is retained on the lowered operation so callers can
inspect estimates and the reason.

## Benchmark

`tile_optimizer_benchmark` compares blocked GEMM using fixed tiles 16, 32, 64,
and 128 with the cache-model-selected tile. It performs three warm-up runs and
ten timed runs and reports measured median latency. It requires the user to
provide L1 capacity, L2 capacity, and cache-line size:

```sh
./build/tile_optimizer_benchmark.exe <L1-data-bytes> <L2-bytes> <line-bytes> [source-label]
```

The benchmark labels the supplied source and reports only actual wall-clock
latency. It does not report cache misses, infer hardware specifications, or
claim that a selected tile is faster.

## Build, tests, and limits

Build and run all registered tests with:

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

The tile optimizer tests use explicit synthetic cache geometries strictly as
deterministic test fixtures. Production selection and benchmark invocations
must provide geometry appropriate to their target and label its source.
Cache-aware selection is currently applied to blocked and SIMD-dispatcher
MatMul only, with compact row-major FP64 descriptors.

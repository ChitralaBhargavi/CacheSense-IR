# Measurement-Driven GEMM Autotuning

Milestone 4 adds opt-in autotuning over the existing GEMM implementations.
Existing `lowerMatMul()` calls continue to use heuristic kernel selection;
autotuning runs only through `autotuneGemm()` or `autotuneMatMul()`.

## Candidate generation and support

The default tuning set is naive GEMM, blocked GEMM with tiles 16, 32, 64, and
128, and SIMD-dispatcher GEMM with those same tile sizes. Candidate lists and
kernel families are configurable through `AutotuneOptions`.

SIMD candidates are only measured when both `SelectionPolicy::allowSimd` and
the caller-supplied `HardwareCapabilities::avx2Available` are true. Unsupported
SIMD requests and zero-sized tiles are retained as rejected candidate
evaluations rather than sent to a kernel. When cache geometry is supplied,
blocked and SIMD candidates whose tile working-set estimates exceed the
existing tile policy budgets are also rejected. Cache geometry remains
caller-provided; the tuner does not probe or invent machine capabilities.

The tuner dispatches to `gemm_naive`, `gemm_blocked`, and `gemm_simd`. It does
not implement or copy any GEMM algorithm. `autotuneMatMul()` converts the
existing flat FP64 MatMul inputs, tunes the resulting GEMM, and returns a
`LoweredMatMul` whose explicit selection and tile execute using the existing
lowering path. The explicit `lowerMatMul(..., KernelSelection, ...)` overload
validates selected backend, tile, descriptor, policy, and hardware
requirements. Existing heuristic and cache-aware lowering overloads are
unchanged.

## Correctness and measurement

All candidates receive the same input matrices. Before timing, each candidate
is run against a separate FP64 reference accumulated in `long double`. Outputs
must have the expected dimensions and finite values and must be within the
configurable relative tolerance (with a unit lower bound for near-zero
reference values). Incorrect or throwing candidates are retained as failed
evaluations and are never timed or selected.

The default measurement performs configured warm-ups followed by the
configured number of calls measured with `std::chrono::steady_clock`. It
reuses the profiling module's latency-statistics calculation and records
median, minimum, mean, and population standard deviation in milliseconds. A
measurement callback can be injected by tests or callers to supply stable
sample values; tests therefore do not depend on host timing order.

The tuner selects the lowest measured median among correctness-passing
candidates. Candidate order is stable (naive, then ascending blocked tile,
then ascending SIMD tile) and strict-less-than comparison preserves the first
candidate on ties. If there are no supported candidates or all candidate
executions fail correctness, tuning throws `ValidationError` with a clear
diagnostic.

`AutotuneResult` retains the selected `KernelSelection`, optional tile size,
latency statistics, correctness status, all candidate evaluations, and the
selection explanation. `autotune_benchmark` prints per-candidate results and
exports measured candidate records through the existing profiler CSV and JSON
serializers. Unsupported and incorrect candidates appear in the benchmark
table but are omitted from CSV/JSON because they have no measured latency;
the reports do not substitute placeholder timing values.

## Build, tests, and benchmark

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

Run a short square-matrix comparison:

```sh
./build/autotuner_benchmark --sizes 64,128 --warmups 1 --repetitions 3 \
  --blocks 16,32,64,128 --simd-blocks 16,32,64,128 \
  --csv reports/autotuner.csv --json reports/autotuner.json
```

`--avx2` explicitly asserts that the supplied environment has AVX2 and enables
the SIMD candidates. Without it, SIMD requests are shown as unsupported; this
avoids making an unverified host capability claim. `--no-simd` disables SIMD
candidate generation. Output directories must already exist. Defaults are
sizes `64,128`, three warm-ups, ten repetitions, and tile sizes 16, 32, 64,
128.

Latency is wall-clock measurement and remains sensitive to scheduling,
frequency scaling, thermal conditions, and background work. The results are
machine- and run-specific; they are not a performance guarantee.

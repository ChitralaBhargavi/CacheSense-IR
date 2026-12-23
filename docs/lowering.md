# MatMul Kernel Selection and Lowering

Milestone 2B connects validated compiler IR MatMul nodes to the existing C++
GEMM implementations. It does not modify the kernel algorithms or C ABI.

## Architecture

`KernelSelection` and `SelectionPolicy` live in
`include/ir/kernel_selection.h`. Selection consumes the two input descriptors,
the inferred output descriptor, a policy, and an injected hardware-capability
record. This keeps hardware detection outside the IR model and makes dispatch
rules deterministic in tests.

`lowerMatMul()` validates the graph and selected operator, resolves the A, B,
and output descriptors, checks MatMul shape inference and output metadata, and
selects a backend. The resulting `LoweredMatMul` contains a stable snapshot of
the descriptors and selection decision. Its `execute()` accepts flat row-major
FP64 buffers and returns a flat row-major output.

The executor adapts those buffers to the current nested-vector `Matrix` API
and dispatches to `gemm_naive`, `gemm_blocked`, or `gemm_simd`. The existing
`gemm_simd` function still performs its own runtime AVX2 check and uses
blocked GEMM as its fallback. The compiler IR and selection header do not
include GEMM implementation details.

## Selection policy

The default policy has:

- `naiveMaxOperations = 32768`
- `simdMinOperations = 262144`
- `blockSize = 64`
- `allowSimd = true`

The operation estimate is M × N × K multiply-adds, represented as `long
double` so comparisons do not overflow `size_t`.

1. If work is at or below `naiveMaxOperations`, select naive GEMM.
2. Otherwise, when SIMD is enabled, the injected hardware profile reports
   AVX2, and work reaches `simdMinOperations`, select the existing SIMD
   dispatcher.
3. Otherwise, select blocked GEMM using `blockSize`.

Policies with a zero tile size are rejected. When SIMD is enabled, the SIMD
threshold must be strictly greater than the naive threshold to avoid an
overlapping policy. These thresholds are configurable dispatch defaults, not
performance-optimal claims. No performance measurements or speedup claims are
made by this selection module.

`HardwareCapabilities::avx2Available` is supplied by the caller. This
milestone does not add CPU probing to the IR. If a caller does not have a
capability profile, the default is conservative (`false`), causing blocked
selection above the naive threshold. If a caller reports AVX2 but the actual
runtime CPU differs, `gemm_simd` remains safe because it checks AVX2 and falls
back internally; the current API does not expose whether that internal
fallback occurred.

## Supported descriptor contract and limitations

This lowering accepts rank-2 FP64 tensors with compact row-major input
strides. MatMul infers output `[M, N]`; the output descriptor must be compact
row-major FP64. Column-major or arbitrary-stride inputs are rejected rather
than copied or reinterpreted. Runtime buffer lengths must exactly match the
descriptor element counts. Kernels may process partial tiles through their
existing edge handling.

`OperatorType` currently contains only MatMul, and the typed attributes are
`MatMulAttributes`. Batched MatMul, transposition, convolution, automatic
hardware discovery, and multi-node graph execution are outside this milestone.
Opt-in measurement autotuning is documented in
[autotuning.md](./autotuning.md); existing `lowerMatMul()` calls continue to
use heuristic selection unless the caller explicitly requests autotuning.

## Build and tests

The CMake `cachesense_ir` library links the existing `gemm` library. The
`ir_lowering_tests` target exercises naive, blocked, and SIMD-dispatcher
selection, no-AVX2 fallback selection, invalid policies/descriptors, lowered
execution, edge dimensions, numerical results versus naive GEMM, and runtime
buffer-size errors. Use the existing Release/Ninja build and run CTest:

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

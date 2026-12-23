# Typed GEMM and IR Dispatch

Milestone 5 adds FP32 and signed INT8 GEMM while preserving the existing FP64
GEMM, C ABI symbols, and FP64-only autotuner.

## C++ kernels

`gemm_fp32_naive` is the reference-style FP32 implementation and
`gemm_fp32_blocked` is its blocked counterpart. Both accept rectangular
row-major matrix containers, reject empty/ragged/incompatible inputs, and
return FP32 values. FP32 results are expected to agree within a tolerance
chosen by the caller; tests use `1e-6 + 1e-5 * abs(reference)`.
No FP32 SIMD implementation exists, and the typed IR dispatcher never routes
FP32 work to the FP64 SIMD dispatcher.

INT8 inputs are signed values in `[-128, 127]`. For each output element, the
accumulator is computed exactly as:

```text
sum_k((a_q - zero_point_a) * (b_q - zero_point_b))
```

The corresponding input scales are required to be finite and positive and
zero points must be in `[-128, 127]`. Accumulation is performed with a wider
temporary, with an INT32 range check after every product is added. If any
running partial sum leaves INT32 range, the operation fails with
`std::overflow_error`; it does not wrap or saturate. Scales do not alter the
integer accumulator; they are used when converting the accumulator to an
INT8 output.

Optional requantization computes:

```text
round_away_from_zero(accumulator * scale_a * scale_b / output_scale)
    + output_zero_point
```

The final value saturates to `[-128, 127]`. Output scale must be finite and
positive; output zero point must be in the signed INT8 range. INT32
accumulation and INT8 requantization are separate operations so the
accumulator remains observable and testable.

## Typed IR and lowering

`DataType` supports `Float64`, `Float32`, `Int8`, and `Int32`. MatMul accepts
FP64-to-FP64 and FP32-to-FP32, plus INT8 inputs producing either INT32
accumulators or INT8 requantized output. INT32 inputs are not supported.
Quantization attributes are rejected for floating-point inputs, and INT8
output scale and zero point must be specified together.

Lowering validates descriptors and runtime element counts, retains the
existing FP64 execution path, and dispatches FP32/INT8 only to implemented
naive or blocked kernels. Tile footprint estimation receives input and output
element sizes (8/8 bytes for FP64, 4/4 for FP32, and 1/4 or 1/1 for INT8).
The existing autotuner explicitly rejects non-FP64 graphs rather than
silently converting typed inputs.

## C ABI

`include/gemm_c_api.h` declares the new typed functions. Inputs and outputs
are caller-owned, contiguous row-major buffers; the library does not retain
their pointers. For dimensions `M`, `N`, and `K`, A is `M x K`, B is `K x N`,
and output is `M x N`. The dimension argument order is `M, N, K`. Status
values 0-2 preserve existing meanings; status 3 reports INT32 accumulator
overflow. Invalid pointers, zero dimensions, invalid tile sizes, invalid
scales, or out-of-range zero points return an error status and update the
thread-local message returned by `cachesense_gemm_last_error()`.

The current C ABI adapters copy flat buffers into nested C++ matrix
containers, execute the shared kernels, and copy results back. This keeps
implementation reuse straightforward but adds allocation and copy overhead;
the C ABI is not currently a zero-copy performance interface.

## Python and validation

`python/cachesense.py` exposes strict NumPy `float32` and `int8` entry points
alongside the original FP64 API. Typed inputs are not silently cast. INT8
accumulation returns NumPy `int32`; requantization accepts an `int32` matrix
and returns `int8`.

Install the pinned validation dependencies and run the CPU-only differential
validator from the repository root:

```powershell
python -m pip install -r python\requirements.txt
python python\validate_typed_gemm.py
```

The validator uses deterministic inputs, compares FP32 outputs against both
NumPy and CPU PyTorch with `rtol=2e-5, atol=2e-5`, checks INT8 accumulators
exactly against NumPy INT64 and PyTorch integer references, and exercises
signed input boundaries, rounding, and output saturation. It does not require
or use GPU support.

Build and run C++ tests:

```powershell
cmake --build build
ctest --test-dir build --output-on-failure
```

## Limitations

- Typed SIMD and typed autotuning are not implemented.
- C ABI typed operations currently use intermediate nested-vector allocations.
- INT8 overflow is detected, not handled by modular arithmetic or saturation.
- Python validation uses CPU tensors only; it is not a PyTorch custom operator
  or zero-copy tensor binding.

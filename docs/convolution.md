# 2D Convolution

Milestone 6 adds a rank-4 `Conv2D` operator to the existing C++17 tensor IR.
It preserves the existing GEMM APIs and uses their FP32 and INT8 kernels for
the tiled implementation.

## Tensor contract and output shape

Input uses contiguous row-major **NCHW** layout:

```text
[N, Cin, Hin, Win]
```

Weights use contiguous row-major **OIHW** layout:

```text
[Cout, Cin, Kh, Kw]
```

Optional bias is a one-dimensional vector of length `Cout`. FP32 convolution
uses FP32 bias and returns FP32. INT8 convolution uses INT32 bias in accumulator
units and returns either INT32 accumulators or requantized INT8.

Stride is a positive `(stride_height, stride_width)` pair. Padding is symmetric
per spatial dimension: `padding_height` is added to both the top and bottom,
and `padding_width` to both the left and right. Dilation and groups are not
implemented.

The output is NCHW with shape `[N, Cout, Hout, Wout]`:

```text
Hout = floor((Hin + 2 * padding_height - Kh) / stride_height) + 1
Wout = floor((Win + 2 * padding_width  - Kw) / stride_width)  + 1
```

All dimensions and strides must be positive. Padded input dimensions must be
at least the kernel dimensions, input channels must equal the weight input
channel count, and checked shape products must fit `size_t`.

## Kernel implementation

`conv2d_fp32_naive` and `conv2d_int8_accumulate_naive` are direct reference
kernels that traverse batch, output channel, output coordinates, input
channels, and filter coordinates. Out-of-bounds padded positions contribute
real zero.

The blocked implementations use bounded spatial im2col chunks. Each chunk
contains at most `tile_size` output positions across batch, is multiplied by
the flattened OIHW weight matrix through the existing blocked GEMM kernel, and
is written back into NCHW. This reuses the established GEMM implementation,
limits temporary im2col storage to one spatial chunk, and benefits from GEMM's
output-channel and reduction tiling. It does not materialize a full-image
im2col matrix. This is a different algorithm from the direct reference path;
no speedup is claimed without measurements.

## Numerical semantics

FP32 accumulation and output use FP32 arithmetic. Bias is added to each output
channel after the convolution sum. C++ tests use a relative/absolute combined
tolerance; the CPU PyTorch validator uses `rtol=2e-5, atol=2e-5`.

INT8 inputs and weights are signed values in `[-128, 127]`. For each output:

```text
sum over Cin, Kh, Kw:
    (input_q - input_zero_point) * (weight_q - weight_zero_point)
then add optional INT32 bias
```

Input and weight scales are explicitly validated as finite and positive.
They do not change the integer accumulator; they describe the represented
real values and are used for requantization:

```text
round_away_from_zero(accumulator * input_scale * weight_scale / output_scale)
    + output_zero_point
```

The requantized value saturates to `[-128, 127]`. Padding uses the input
zero-point value in quantized space, so its centered contribution is zero.
Accumulation checks each product sum against INT32 range, and bias addition is
also checked. Overflow is reported; values do not wrap or silently saturate.
Output scale and output zero point must be supplied together.

## IR representation and lowering

`OperatorType::Conv2D` uses `Conv2DAttributes` for stride, symmetric padding,
input/weight quantization, and optional output quantization. Its inputs are
`[input, weights]` or `[input, weights, bias]`. Shape inference validates
layouts, ranks, channels, bias type/length, and output type/shape:

- FP32 input and weights -> FP32 output.
- INT8 input and weights -> INT32 output by default.
- INT8 with output quantization -> INT8 output.

`lowerConv2D` selects naive execution below the configured operation threshold
and blocked im2col/GEMM execution otherwise. Conv2D never selects the FP64 SIMD
dispatcher. The optional cache-aware lowering overload reuses the existing
cache geometry and tile-cost model, mapping output channels, flattened
batch/spatial positions, and flattened reduction extent to the tile estimator.
The estimated output tile uses INT32 bytes for INT8 convolution because the
GEMM chunk accumulates to INT32 even when the final output is requantized INT8.
This is a deterministic footprint heuristic, not a measured performance
predictor. Explicit `KernelSelection` can request a supported naive or blocked
tile; SIMD requests are rejected.

## C ABI and Python validation

The library exports blocked FP32 and INT8 accumulation entry points for
validation and interop. Buffers are caller-owned, contiguous NCHW/OIHW arrays;
the C ABI permits a null bias pointer to mean no bias. INT8 bias is INT32 in
accumulator units. The C ABI currently copies inputs to intermediate vectors
and is not a zero-copy interface.

Python wrappers in `python/cachesense.py` require exact NumPy dtypes and do not
silently convert floating-point data to INT8. To compare the implementations
with CPU PyTorch:

```powershell
python -m pip install -r python\requirements.txt
python python\validate_convolution.py
```

The validator uses deterministic inputs and checks FP32 output against
`torch.nn.functional.conv2d`; INT8 accumulators are compared exactly against a
CPU PyTorch convolution of centered values. No GPU is required.

## Tests and measurement

Build and run all registered tests:

```powershell
cmake --build build
ctest --test-dir build --output-on-failure
```

Dedicated C++ tests cover 1x1 and 3x3 filters, non-square input, batches,
multiple channels, stride, padding, bias, asymmetric INT8 zero points, padding
semantics, overflow, invalid dimensions, reference-vs-blocked results, IR
shape inference, and tile propagation. The `convolution_benchmark` executable compares the reference and blocked
FP32 kernels on deterministic shared inputs. Its default workloads cover
16x16, 32x32, and 64x64 spatial sizes, multiple channel counts, 1x1/3x3/5x5
filters, valid and padded cases, and stride-one and stride-two cases.

```powershell
cmake --build build
.\build\convolution_benchmark.exe --help
.\build\convolution_benchmark.exe --workloads list
.\build\convolution_benchmark.exe --warmups 2 --iterations 5 --tile-size 16 `
  --output-dir reports\conv2d
.\build\convolution_benchmark.exe --workloads s16_c3x8_k1x1_valid_s1 `
  --warmups 1 --iterations 3 --output-dir reports\conv2d-smoke
```

Warm-ups are excluded from samples. Each implementation is timed with
`std::chrono::steady_clock`; the report includes mean, median, minimum,
maximum, and population standard deviation in milliseconds. Correctness is
checked before timing by validating output element counts and finite values,
then comparing every reference/blocked output using
`abs(actual-reference) <= absolute_tolerance + relative_tolerance *
abs(reference)`. The default absolute and relative tolerances are both
`2e-4`. Incorrect outputs are reported as failed with no timing or speedup.
Speedup is computed from measured median latencies only when both medians are
positive and finite.

The executable writes `convolution_benchmark.csv` and
`convolution_benchmark.json` under the selected output directory. Both
reports include workload dimensions, implementation, warm-up and iteration
counts, latency statistics, error metrics, correctness, and measured speedup.
The CSV uses a flat column schema; JSON groups input, kernel, stride, output,
and latency fields. Use `--counters` to request the optional hardware counter
provider; when unavailable, the reports include explicit unavailable event
statuses and no fabricated counts. See
[hardware_counters.md](./hardware_counters.md) for platform support,
permissions, event semantics, and measurement overhead.
Results are specific to the machine, compiler, build configuration, and
workload, and should not be treated as portable performance guarantees.

Dedicated benchmark tests validate workload coverage, reference-versus-blocked
correctness, timing metadata, report fields, and invalid configurations.

## Limitations

- Dilation, groups/depthwise convolution, transposed convolution, and
  non-contiguous tensor views are unsupported.
- The blocked path has bounded but additional im2col allocation/copy overhead.
- SIMD convolution and automatic measurement-based convolution tuning are not
  implemented.
- C ABI interop currently exposes blocked convolution only.
- Default benchmark timing can take noticeably longer for the 64x64 5x5
  reference workload; use `--workloads` to select a smaller subset.

# Benchmark Profiler and Performance Report Engine

## Architecture

Milestone 3C adds a profiling layer without changing the existing GEMM
algorithms or standalone benchmark executables.

- `include/profiling/benchmark_profiler.h` defines matrix-shape, benchmark
  option, latency-statistics, result-record, and counter-availability types.
- `src/profiling/benchmark_profiler.cpp` creates deterministic FP64 inputs,
  validates each result against an independent long-double reference, measures
  the existing GEMM functions, calculates statistics and speedups, and
  serializes reports.
- `benchmarks/profiling_benchmark.cpp` provides a command-line runner and
  writes CSV and JSON reports.
- `tests/profiling_tests.cpp` covers statistics, speedups, invalid inputs,
  benchmark results, and serialization behavior.

The runner invokes `gemm_naive`, `gemm_blocked`, and `gemm_simd` directly from
the existing GEMM library. Block sizes are reported for blocked GEMM; SIMD
uses the existing default block size and runtime AVX2 dispatch/fallback.
Neither GEMM kernels nor compiler IR lowering are duplicated or modified.
The opt-in measurement-driven IR tuner reuses this profiler's latency
statistics and CSV/JSON serialization; see [autotuning.md](./autotuning.md).

## Measurement methodology

For each configured square matrix size, the runner creates deterministic
matrices from a fixed arithmetic pattern. Every kernel configuration receives
the same inputs. Correctness is checked against an independently accumulated
long-double result using a relative tolerance of `1e-9` (with a unit lower
bound for near-zero reference values).

The runner performs the configured warm-up calls and then measures each
individual GEMM call using `std::chrono::steady_clock`, a monotonic clock.
Timing includes the current API's output allocation and construction; it does
not isolate a preallocated kernel-only loop. Results are reported only after
the measured calls complete. A correctness failure is recorded as `FAIL`, all
requested configurations are still reported, and the executable exits
unsuccessfully.

Latency statistics use milliseconds:

- **Median:** middle sample, or the average of the two middle samples.
- **Minimum:** smallest measured sample.
- **Mean:** arithmetic average of measured samples.
- **Standard deviation:** population standard deviation (divisor `R`, the
  measured repetition count).

With dimensions `M x K` and `K x N`:

- **Estimated FLOPs:** `2 * M * N * K` (one multiply and one addition per
  output accumulation; conventional GEMM estimate).
- **Estimated GFLOP/s:** `estimated_FLOPs / (median_seconds * 1e9)`.
- **Speedup vs naive:** `naive_median_ms / configuration_median_ms`. A value
  above one means lower measured latency than naive for that run; it does not
  establish a general performance improvement.

The naïve configuration has speedup `1.0`. The calculation is repeated for
each matrix shape, so configurations are compared to the naïve measurement for
the same inputs and dimensions.

## Optional hardware counters

Hardware events are opt-in with `--counters`; they do not replace or alter the
existing `steady_clock` timing path. The Linux provider uses
`perf_event_open` when built and permitted, and reports per-event availability,
raw and scaled counts, errors, IPC, and cache miss rate. Windows currently
reports requested PMU events as unavailable because ETW per-workload event
collection has not been validated in this environment. No counter values are
inferred from timing or OS frequency/utilization data.

See [hardware_counters.md](./hardware_counters.md) for platform support,
permissions, event semantics, and report details. The feasibility findings
remain in [profiling_feasibility.md](./profiling_feasibility.md).

## Outputs

The default reports are:

- `reports/profiling_report.csv`
- `reports/profiling_report.json`

Both formats contain dimensions, kernel, optional block size, warm-up and
repetition counts, median/minimum/mean/standard deviation, estimated FLOPs,
estimated GFLOP/s, speedup, correctness status, and hardware-counter
availability/reason.

Counter-enabled records additionally include provider, event name,
availability, raw/scaled count, enabled/running time, measurement status, IPC,
cache miss rate, and event errors. CSV emits one row per event when events are
enumerated; with collection disabled it retains one row per kernel
configuration. JSON contains a top-level availability summary and per-record
event measurements.

Input generation, configuration order, and report schemas are deterministic
for the same command-line arguments. Latency values, and therefore derived
rates and speedups, are measurements and are expected to vary between runs.
Reports intentionally do not claim bit-for-bit reproducible timings.

## Build and run

From the MSYS2 UCRT64 terminal in the project root:

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

Run the default benchmark:

```sh
./build/profiling_benchmark
```

Run a short smoke benchmark and choose explicit report paths:

```sh
./build/profiling_benchmark \
  --sizes 16,32 \
  --warmups 1 \
  --repetitions 3 \
  --blocks 16,32 \
  --csv reports/smoke.csv \
  --json reports/smoke.json
```

On Windows, the executable is `build/profiling_benchmark.exe`; use the same
options in PowerShell or the VS Code terminal. Options are:

- `--sizes N[,N...]`: positive square matrix sizes (default `64,128`).
- `--warmups N`: warm-up count (default `3`; zero is allowed).
- `--repetitions N`: measured samples (default `10`; must be positive).
- `--blocks N[,N...]`: positive blocked-kernel tile sizes (default
  `16,32,64,128`).
- `--counters`: request optional hardware events from the platform provider.
- `--csv PATH`, `--json PATH`: output destinations.
- `--help`: show command usage.

The output directory must already exist. Invalid dimensions, zero repetitions,
invalid tile sizes, output errors, and execution errors are reported as
failures rather than silently replaced with default values.

## Measurement limitations

`steady_clock` provides monotonic wall-clock timing, not CPU-cycle counts.
Measurements remain affected by CPU frequency scaling and turbo/power policy,
thermal limits, Windows scheduling, background processes, core migration, and
the processor's hybrid core types. This runner does not pin threads, control
frequency, sample temperature, or classify which core executes a measurement.
The inspected machine's reported cache and counter capabilities are documented
separately in the feasibility audit; no hardware facts are assumed by this
runner.

Median and spread statistics help describe observed variation but cannot
remove these effects. Use repeated benchmark invocations, consistent Release
builds, controlled background load, and the same machine/power conditions when
comparing kernels. GFLOP/s is derived from the conventional operation estimate
and elapsed time, not measured instruction retirement or proof of a compute or
memory bottleneck.

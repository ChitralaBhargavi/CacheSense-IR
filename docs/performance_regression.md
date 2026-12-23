# Automated Performance Regression Detection

## What is compared

`performance_regression` consumes the existing GEMM and Conv2D benchmark JSON
reports; it does not rerun or synthesize kernel measurements. New benchmark
JSON includes benchmark name, OS, architecture, CPU, compiler, and CMake build
type metadata. Reports without that metadata are rejected so a baseline is
not silently assigned to the machine that happens to import it.

Configuration identity includes:

- GEMM dimensions, kernel name, and optional block size.
- Conv2D workload identifier, all input/kernel/stride/padding/output
  dimensions, implementation, and selected tile size.

Only exact identities are compared. Same workload and implementation with
different configuration is reported as `CONFIGURATION_MISMATCH`; additions
and removals are `NEW_CONFIGURATION` and `MISSING_CURRENT`. OS, architecture,
CPU, compiler, and build-type differences produce
`INCOMPATIBLE_ENVIRONMENT`, with no percentage comparison.
Different counter providers or availability modes produce
`INCOMPATIBLE_COUNTER_MODE`; unavailable events are never treated as zero.
Baselines containing failed correctness results are rejected.

## Commands

Build the project and run a benchmark with repeat measurements:

```powershell
cmake --build build
.\build\profiling_benchmark.exe --sizes 64,128 --warmups 3 --repetitions 10 `
  --blocks 16,32,64,128 --json reports\gemm.json --csv reports\gemm.csv
.\build\convolution_benchmark.exe --warmups 2 --iterations 5 `
  --output-dir reports\conv2d
```

Save a named immutable baseline (saving an existing name is rejected):

```powershell
.\build\performance_regression.exe baseline save `
  --input reports\gemm.json --name release-gemm `
  --store reports\performance_baselines.json
```

Compare a subsequent run:

```powershell
.\build\performance_regression.exe baseline compare `
  --input reports\gemm-current.json --baseline release-gemm `
  --store reports\performance_baselines.json `
  --warning-percent 5 --failure-percent 10 `
  --min-samples 3 --max-cv-percent 10 `
  --json reports\regression.json --csv reports\regression.csv
```

List stored baselines:

```powershell
.\build\performance_regression.exe baseline list `
  --store reports\performance_baselines.json
```

Options default to `reports/performance_baselines.json`, 5% warning, 10%
failure, at least three measured samples, and a 10% maximum coefficient of
variation. `--max-cv-percent` is expressed as a percentage. Failure must be
strictly greater than warning. JSON and CSV comparison reports contain
workload, implementation, baseline/current medians, absolute and percentage
difference, applicable threshold, sample counts, status, machine metadata,
counter provider/status, and explanation.

## Comparison policy and noise

Percentage change is:

```text
((current_median - baseline_median) / baseline_median) * 100
```

Positive means slower; negative means faster. A value at or above the warning
threshold is `WARNING`; a value at or above the failure threshold is
`REGRESSION`, and the CLI returns exit code 2. CLI input or file errors return
1; a completed comparison with no threshold regression returns 0.
Incompatible environment/counter mode, configuration mismatch, or a missing
current baseline workload returns 3 so CI cannot silently accept an incomplete
comparison.

Threshold decisions require matching metadata/configuration, passing
correctness, the configured minimum sample count, and both baseline/current
population standard deviations divided by their means to be at or below the
configured CV limit. Violations are `INCONCLUSIVE`, not a confirmed
regression. The system compares medians and uses variance/sample-count gates;
it does not run a hypothesis test and does not claim statistical significance.
The benchmark reports do not currently retain individual latency samples, so
the system cannot perform a non-parametric sample-level statistical test.

A nonzero report status does not manufacture evidence about a cause. Repeat
the run under consistent load, power, thermal, compiler, and machine
conditions before acting on a threshold result. Very short kernels, CPU
frequency scaling, scheduling, hybrid CPU cores, and background tasks can
increase variance.

## Counters and CI

Counter provider and availability are recorded as metadata only. Unavailable
events remain unavailable and do not become zero. Counter differences do not
affect the latency percentage calculation. For counter semantics and platform
limits, see [hardware_counters.md](./hardware_counters.md).

CI integration is optional: run the benchmark, save the baseline as a CI
artifact, produce a new report on the same compatible runner, then call
`baseline compare`. Treat exit code 2 as a performance gate failure and exit
code 1 as an infrastructure/input error. Baselines should be maintained
separately for each compiler/build/CPU environment; this tool rejects
cross-environment comparisons rather than normalizing them.

## Store format and validation

The store is versioned JSON (`schema_version: 1`) and contains baseline
creation time, benchmark type, system metadata, and exact configurations with
median/mean/minimum/maximum when available, population standard deviation,
sample count, correctness, and counter status. Invalid JSON, unsupported
schema versions, duplicate baseline names/identities, non-finite or
non-positive medians, inconsistent latency summaries, and missing metadata
are rejected.

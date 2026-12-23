# CI Performance Gates

## What CI runs

The GitHub Actions workflow `.github/workflows/ci-performance.yml` runs on
pushes to `main`, pull requests, and manual dispatch, on `ubuntu-24.04` and
`windows-2022` (MSYS2 UCRT64 GCC). Each job configures and builds every CMake
target in Release mode, runs the full CTest suite, runs the deterministic
CPU PyTorch/NumPy validators, and produces measured GEMM and Conv2D JSON/CSV
reports. The workflow reuses `performance_regression`; it does not implement a
second regression formula or synthesize timing or counter data.

The GEMM and Conv2D regression CLI outputs are retained with the benchmark
reports and build/test logs. Counter collection is not requested by these
benchmarks, so unavailable or unrequested events remain unavailable and are
never presented as zero.

## Baseline policy and setup

There is deliberately no checked-in baseline generated on a developer's
machine. A baseline is valid only for a matching operating system,
architecture, CPU, compiler, build type, workload, and implementation. Local
reports must not be used to claim GitHub-hosted-runner performance.

Successful main-branch workflow runs upload two
`performance-baseline-candidate-<runner>-<run-id>` artifacts. The artifact
contains the real GEMM and Conv2D benchmark JSON produced by that run. It is a
candidate, not an automatically trusted baseline:

1. Review the workflow run, correctness results, benchmark report metadata,
   sample counts, and measurement stability.
2. Select a successful main run with the intended runner/compiler
   environment. Do not select an artifact from a failed or noisy run.
3. Set the repository Actions variable `PERFORMANCE_BASELINE_RUN_ID` to that
   run's numeric ID. This is the explicit promotion step; the workflow never
   overwrites or updates this variable automatically.
4. The next eligible job downloads the artifact named for that exact run ID
   and platform. For a one-time/manual override, use `workflow_dispatch` and
   provide `baseline_run_id`.

Artifact retention is 90 days. If the selected run or platform artifact is
missing, download fails explicitly; do not silently substitute a different
run. If no baseline run ID is configured, the job still runs tests and
benchmarks, emits a warning that performance comparison was skipped, and
uploads results. Forked pull requests skip cross-run artifact download because
their token may not have access to repository workflow artifacts; their
correctness checks and benchmark reports still run.

## Thresholds and result handling

The CI wrapper invokes the existing regression CLI with a 5% warning
threshold, a 10% failure threshold, at least five measured samples, and a
maximum coefficient of variation of 10%. These values are explicit in
`ci/run_performance_gate.sh`; adjust them there only through a reviewed
change. The comparison remains the existing median-based calculation and
stability/sample policy.

- `WARNING`: visible in the CLI output and retained report; does not fail CI.
- `REGRESSION`: confirmed threshold outcome; CLI exit 2 and job failure.
- `INCONCLUSIVE`: insufficient or unstable measurement; reported as
  inconclusive, never as a confirmed regression.
- Missing baseline configuration: explicit warning and skipped comparison.
- Configured baseline artifact missing: job fails as a configuration error.
- Incompatible system/counter metadata, missing current configurations, or
  changed configuration: CLI exit 3 and job fails without comparing
  incompatible timings.
- CLI input or file error: CLI exit 1 and job fails.

The CLI does not claim statistical significance. The workflow cannot remove
hosted-runner scheduling, thermal, power, or virtualization noise. Review
reports and repeat questionable runs before promoting a new candidate. An
inconclusive result is not evidence that performance is unchanged.

## Artifacts

The `cachesense-ci-<runner>-<run-id>` artifact contains:

- GEMM benchmark JSON and CSV.
- Conv2D benchmark JSON and CSV.
- GEMM and Conv2D regression JSON and CSV when comparison ran.
- CMake build and CTest logs.

Regression reports contain the baseline/current environment metadata and
comparison status. They do not claim hardware-counter availability unless
the benchmark actually collected counters.

## Validation and limitations

`performance_regression_cli_tests` exercises the benchmark invocation shape,
baseline save/compare CLI, missing baseline, incompatible environment,
warning, confirmed regression, and inconclusive handling. The workflow also
runs the complete CTest suite and deterministic CPU validation scripts.

Performance gates are opt-in until a reviewed run ID is configured. GitHub
hosted images and CPU models can change; exact environment mismatches are
intentionally rejected and require review/promotion of a compatible
candidate. Windows PMU counters are not collected by this workflow.

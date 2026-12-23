# Hardware Performance Counters

## Provider architecture

The optional counter API is in
`include/profiling/hardware_counters.h`. It separates provider discovery,
per-event availability, start/stop, raw values, measurement status, errors,
and derived metrics from GEMM and Conv2D kernels.

Benchmarks remain timing-only by default. Pass `--counters` to
`profiling_benchmark` or `convolution_benchmark` to request event collection.
If a provider is unavailable or access is denied, the benchmark still runs;
reports preserve the provider and per-event failure status and leave raw
counts and derived ratios unavailable. Missing events are never represented
as zero.

## Linux

On Linux, the provider uses the kernel `perf_event_open` interface to open
per-thread hardware events for:

- `cpu_cycles` (`PERF_COUNT_HW_CPU_CYCLES`)
- `instructions_retired` (`PERF_COUNT_HW_INSTRUCTIONS`)
- `cache_references` (`PERF_COUNT_HW_CACHE_REFERENCES`)
- `cache_misses` (`PERF_COUNT_HW_CACHE_MISSES`)
- `branch_instructions` (`PERF_COUNT_HW_BRANCH_INSTRUCTIONS`)
- `branch_mispredictions` (`PERF_COUNT_HW_BRANCH_MISSES`)

Events count user-mode execution for the current thread; kernel and
hypervisor execution are excluded. Event names represent the generic Linux
hardware-event mapping, not a promise of a particular cache level. In
particular, generic cache misses must not be interpreted as LLC misses
without CPU-specific verification.

Availability is probed by opening each event. Kernel policy, virtualization,
CPU support, and permissions can reject events independently. Access failures
such as `EACCES` or `EPERM` are reported as `permission_denied`; unsupported
events and other errors retain separate statuses and error text. Administrators
may configure `perf_event_paranoid` or grant narrowly scoped
`CAP_PERFMON`/equivalent access according to their system policy. The project
does not change system permissions.

Each event is opened independently, so the kernel may multiplex events. The
report retains the raw count and the kernel's enabled/running times; the
scaled count is `raw * time_enabled / time_running`. Derived metrics use scaled
values when present. A zero running time or invalid scale leaves that event
unavailable. The readings span the measured iteration batch and include
benchmark harness work around each kernel invocation, not only instructions
inside the kernel.

## Windows

This project does **not** currently collect Windows PMU events. The inspected
Windows environment has WPR/xperf and ETW CPU profiles, but the availability
of per-workload cycle, instruction, cache, or branch events was not verified.
ETW CPU sampling and Windows frequency/utilization counters do not establish
retired hardware-event counts. Therefore the Windows provider reports
`windows_etw_unverified`, marks requested events unsupported, and emits no
raw count. A future adapter must configure a validated ETW PMC profile,
demonstrate per-workload attribution, and handle privilege/profile errors
before reporting any measurements.

## Derived metrics

- **IPC** is `instructions_retired / cpu_cycles`; it is omitted unless both
  event values are available and the cycle denominator is positive.
- **Cache miss rate** is `cache_misses / cache_references`; it is omitted
  unless both values are available and the reference denominator is positive.

These are ratios of reported generic event counts. They can be affected by
event multiplexing, hybrid-core behavior, virtualization, CPU migration,
kernel support, and event semantics. They are not substitutes for a
CPU-specific performance analysis.

## Reporting and reproducibility

GEMM and Conv2D JSON records include a per-record provider, status, errors,
event names, units, availability, raw values, scaled values, enabled/running
times, IPC, and cache miss rate. CSV adds event-oriented columns and emits one
row per event when events are enumerated. Existing timing columns remain
present; with collection disabled, counter fields are explicitly
`not_requested`.

Counter start/stop and system calls add overhead and perturb short workloads.
They are optional and can affect timing distributions, so compare timings
collected with the same counter setting. For repeatability, record OS, CPU,
kernel, compiler/build mode, permissions, power policy, workload, and
iteration counts. No counter-dependent test is required to pass on ordinary
CTest runs; tests use injected sessions for permission, missing-event, and
derived-metric cases, while provider detection only validates explicit
metadata.

## Validation

```powershell
cmake --build build
ctest --test-dir build --output-on-failure
.\build\profiling_benchmark.exe --sizes 32 --warmups 1 --repetitions 3 --counters
.\build\convolution_benchmark.exe --workloads s16_c3x8_k1x1_valid_s1 `
  --warmups 1 --iterations 3 --counters --output-dir reports\conv2d-counters
```

An unavailable provider is a successful timing benchmark with unavailable
counter fields, not a counter-collection success. Check the report's provider,
event statuses, and error details before interpreting any values.

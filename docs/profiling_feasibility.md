# Hardware Profiling Feasibility Audit

## Scope and method

This audit checked the current Windows/MSYS2 UCRT64 environment, available Windows performance-counter sets and tracing tools, the configured WSL distribution, and the existing GEMM benchmark methodology. CPU identification and feature/cache enumeration used a temporary CPUID probe built with the UCRT64 GCC compiler; the probe source and executable were removed afterward. No project source, build configuration, benchmark, or API was changed for this audit.

The presence of a tool or trace profile is not treated as proof that a particular hardware event is available. Event access can depend on CPU model, firmware, Windows version, permissions, and virtualization.

## Verified environment findings

| Item | Finding | Source and qualification |
|---|---|---|
| Operating system | Windows 11 Home Single Language, 64-bit, version `10.0.26300` | Windows system information |
| CPU | Intel Core i5-12450H, 12th Gen; vendor string `GenuineIntel`; CPUID signature `0x000906A3` | WMI brand string and direct CPUID |
| Processor count | 8 cores and 12 logical processors | `Win32_Processor`; this does not describe the hybrid core topology |
| SIMD | SSE through SSE4.2, AVX, AVX2, and FMA reported; AVX OS state enabled; AVX-512F not reported | CPUID plus `XGETBV` OS-state check, run on the current system |
| Cache geometry | CPUID reported 48 KiB L1 data, 32 KiB L1 instruction, 1.25 MiB L2, and 12 MiB L3, with 64-byte cache lines | Deterministic cache parameters reported by the executing logical CPU. The probe did not pin itself to a core or fully characterize per-core differences on this hybrid CPU. Do not treat this as a complete topology map or as a substitute for configurable cache inputs. |
| Windows frequency/utilization counters | `Processor Information` exposes counters including `Actual Frequency`, `% Processor Performance`, and `% Processor Utility` | A short sample showed changing frequency values, illustrating that frequency is dynamic. These are OS performance counters, not retired-cycle or instruction counts. |
| Windows cache counters | The `Cache` counter set exposes Cache Manager/file-cache counters such as data-map and read-ahead activity | These are not L1/L2/LLC CPU cache miss counters. |
| ETW tools | `wpr` and `xperf` are installed; WPR lists `CPU` and `GeneralProfile` profiles | Confirms ETW CPU tracing is available. It does not confirm that requested PMU events can be captured. |
| Privileges | Current process is not elevated | This can limit trace collection and should be recorded in any profiling report. |
| Linux `perf` | WSL2 Ubuntu is configured, but `perf` was not installed (`perf: not found`) | No package was installed and no perf event collection was attempted. Native Linux perf is therefore not currently available in the inspected WSL environment. |
| Vendor tools | Intel VTune CLI (`vtune`) and AMD uProf CLI (`amduprof`) were not found in PATH | Their use was not available in the inspected environment. AMD uProf would also not be the vendor tool for this Intel CPU. |

WMI also reports cache-size fields, but WMI cache records were not used to establish the table above: the records are not a sufficiently clear per-level topology description for this hybrid CPU. The CPUID figures are a point-in-time enumeration, not a claim that every logical processor has identical private caches.

## Hardware-counter availability

The `Processor Information` performance-counter set does **not** list counters for:

- CPU cycles or unhalted core cycles
- Instructions retired
- L1 data-cache misses
- L2 cache misses
- LLC misses
- Branch mispredictions

The Windows `Cache` performance-counter set describes Windows Cache Manager activity, not CPU cache events. Therefore, this audit did not verify reliable collection of any of the requested PMU counts through the ordinary Windows performance-counter paths queried.

WPR/xperf and their CPU trace profiles are installed and can collect ETW traces. That is useful for CPU usage, scheduling, sampled activity, and system-level investigation, but **does not by itself establish** that cycle, retired-instruction, cache-miss, or branch-misprediction events are enabled or accessible. No ETW profile was run to test PMU access. Such collection may require a suitable hardware/OS configuration, a profile that explicitly requests supported PMU events, and elevated permissions. Treat those event capabilities as unverified until a small, controlled trace demonstrates them and its output is validated.

| Measurement | Feasibility in inspected environment |
|---|---|
| Wall-clock elapsed time | Available portably through the existing `std::chrono::steady_clock` benchmark path |
| CPU utilization/frequency indicators | Available through Windows Processor Information counters; useful as run context, not as hardware event counts |
| Cycles/instructions/cache/branch PMU counts | Not exposed by the counter sets queried; ETW PMU availability remains unverified |
| Windows CPU trace | WPR/xperf CPU profile is available; profile presence alone does not provide the requested PMU counts |
| Intel VTune | CLI not found; not currently available in PATH |
| AMD uProf | CLI not found; not applicable to the currently identified Intel CPU |
| Linux perf | Not installed in the configured WSL2 Ubuntu distribution; unavailable without a separate installation and permissions check |

## Existing benchmark quality

### GEMM benchmark

The existing GEMM benchmark uses `std::chrono::steady_clock`, performs 3 warm-up calls and 10 measured calls for each configuration, and reports median latency, derived GFLOPS, and correctness. Inputs are deterministic and the benchmark compares the same matrix data across implementations. The measured call includes the GEMM function's output construction/allocation, so the latency is end-to-end for the current API rather than a kernel-only measurement with preallocated output.

It does not report mean, spread/variance, per-run samples, CPU frequency, temperature, affinity, background load, or run-to-run uncertainty. Ten measurements and one median provide a useful baseline, but offer limited characterization of noisy or thermally changing runs. Deterministic inputs make the workload reproducible; they do not make timing conditions reproducible.

### Tile optimizer benchmark

The tile optimizer benchmark uses 3 warm-ups and 10 timed calls, reports median latency, and compares fixed tiles with the cache-model-selected tile. Cache capacities and source are explicit inputs to the model, not machine facts discovered by the benchmark. The benchmark reports no hardware counter values and does not measure cache misses. The selected tile is a deterministic model result, not a measured optimum.

### Shared limitations

- OS scheduling, background work, core migration, power management, turbo behavior, and thermal limits can all change latency.
- A frequency counter sampled separately from each short kernel call is not a precise per-call effective-frequency measurement.
- GFLOPS derived from nominal operation count and elapsed time is throughput, not a direct count of executed floating-point instructions.
- Median reduces sensitivity to isolated outliers but hides run-to-run spread and does not remove systematic conditions such as throttling.
- Comparisons should use the same build configuration, input, process conditions, and measurement protocol. Re-running and recording raw samples is necessary to assess stability.

## Recommended profiling architecture

Keep portable timing as the required baseline and make hardware counters an optional, explicitly capability-checked layer.

1. **Portable benchmark runner:** Use `steady_clock` around each measured operation. Preserve correctness checking and deterministic inputs. Record individual sample durations as well as median, mean, and a spread statistic (for example p25/p75 or standard deviation). Keep warm-up and measured-run counts configurable and include them in the output.
2. **Run metadata:** Record kernel/backend, tile size, dimensions, data type, seed, compiler/build mode, iteration counts, OS, CPU identification, timestamp, and relevant launch options. Optionally collect Windows frequency/utilization indicators before and after a batch and label them as contextual OS counters, not per-kernel PMU events.
3. **Optional counter-provider interface:** Add a provider that first enumerates supported events and reports its source, units, scope, permissions/errors, and availability. Keep provider implementations independent of GEMM. A provider returning “unavailable” must not prevent the portable benchmark from running; do not emit zero as a substitute for a missing event.
4. **Platform adapters:** Evaluate an explicitly configured ETW/WPR or vendor-profiler adapter on Windows. On a suitable native Linux environment, evaluate `perf stat` with the exact event names supported by that CPU. Keep profiler setup and any required elevation separate from ordinary benchmark execution. Validate counts on a trivial workload before using them to explain GEMM.
5. **Machine-readable output:** Export raw per-run rows and metadata to CSV, or a JSON document with run metadata, configurations, samples, derived statistics, correctness status, and a counter-availability object. Represent missing values as unavailable with a reason; include event names and units for collected counters.
6. **Fair comparisons:** Run naive, blocked, and SIMD kernels on identical inputs and dimensions. Use the same warm-up/sample protocol, avoid changing profiler state between configurations, and consider randomized or rotated configuration order to reduce systematic order and thermal bias. Report correctness alongside performance.

The first practical milestone should improve timing transparency and capture raw samples without claiming new counter capability. Separately test ETW hardware-counter collection on this machine. If validated PMU access is unavailable, retain timing-only results and state the limitation plainly.

## AMD relevance

This machine was identified as Intel, so AMD-specific tooling and event definitions were not tested. For a future AMD system, AMD uProf may provide CPU profiling and PMU-derived metrics when supported by the CPU, firmware, OS, and permissions. Its availability should be detected at runtime or as a separate profiling setup, not assumed by the benchmark.

To investigate whether GEMM is compute-bound or memory-bound, useful evidence includes:

- elapsed time and achieved GFLOPS;
- core cycles and retired instructions, with a clearly defined cycle event and a derived instructions-per-cycle value;
- floating-point/vector execution or dispatch activity, when the platform exposes meaningful events;
- L1D, L2, and LLC miss/refill events with exact event definitions;
- memory bandwidth and stall/backpressure indicators where supported;
- branch events mainly to identify control-flow overhead, which is often less central for a regular GEMM loop than data movement and floating-point throughput.

High sustained floating-point throughput with low memory-stall evidence is consistent with compute-bound execution. Cache refills, bandwidth pressure, or memory-stall evidence that rises while throughput falls is consistent with a memory-side limitation. Neither conclusion should be drawn from a single generic “cache miss” count: event semantics, normalization, cache sharing, hybrid core type, and sampling scope matter. Cache miss counts alone do not measure bytes transferred or prove the bottleneck.

## Summary

Portable wall-clock benchmarking is available and already implemented. Windows exposes useful CPU utilization/frequency context, and ETW CPU tracing tools are installed. This audit did not verify access to cycles, retired instructions, CPU cache misses, LLC misses, or branch mispredictions. WSL2 is present but lacks `perf`, and neither vendor profiler CLI was found. The reliable next step is to retain timing-only results, improve sample/context reporting, and independently validate an optional ETW or vendor PMU path before attributing performance to cache behavior.

## Milestone 8 provider follow-up (2026-12-23)

The current host reports Windows build `10.0.26300`, an Intel 12th Gen
Core i5-12450H, and MSYS2 UCRT64 GCC 16.2.0 with a Release/Ninja build.
`wpr.exe` and `xperf.exe` are installed, but their presence still does not
verify event-level PMU collection. The benchmark's Windows adapter therefore
reports `windows_etw_unverified`; a counter-enabled GEMM and Conv2D run
produced no raw counter values and retained successful timing/correctness
results.

The WSL2 environment reports an Ubuntu 26.04 userland on kernel
`6.18.33.2-microsoft-standard-WSL2`, x86_64, and Intel vendor, with
`perf_event_paranoid=2`. The Linux `perf_event_open` provider and both
counter-enabled benchmark paths compiled directly with the installed WSL
`g++` compiler; CMake/Ninja were not installed in that userland. All six
generic hardware events returned `ENOENT` (errno 2) from event-open attempts,
classified as unsupported; no cycles, instructions, cache, or branch counts
were collected. This is not a permission-denied result. Native Linux hardware
availability remains unverified.

The project now has a guarded Linux `perf_event_open` provider, explicit
Windows-unavailable behavior, opt-in GEMM/Conv2D integration, and report
fields for raw/scaled counts, event status, errors, IPC, and cache miss rate.
The host-specific result remains **zero verified PMU events available**.

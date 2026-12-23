#ifndef CACHESENSE_PROFILING_BENCHMARK_PROFILER_H
#define CACHESENSE_PROFILING_BENCHMARK_PROFILER_H

#include "profiling/hardware_counters.h"

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace cachesense
{
namespace profiling
{
struct MatMulShape
{
    std::size_t m;
    std::size_t k;
    std::size_t n;
};

struct BenchmarkOptions
{
    std::size_t warmupIterations = 3;
    std::size_t measuredIterations = 10;
    std::vector<std::size_t> blockSizes = {16, 32, 64, 128};
    bool collectHardwareCounters = false;
};

struct LatencyStatistics
{
    double medianMilliseconds;
    double minimumMilliseconds;
    double meanMilliseconds;
    double standardDeviationMilliseconds;
    double maximumMilliseconds = 0.0;
};

struct BenchmarkRecord
{
    MatMulShape shape;
    std::string kernelName;
    std::optional<std::size_t> blockSize;
    std::size_t warmupCount;
    std::size_t repetitionCount;
    LatencyStatistics latency;
    long double estimatedFlops;
    long double estimatedGflops;
    double speedupVsNaive;
    bool correctnessPassed;
    HardwareCounterMeasurement hardwareCounterMeasurement;
};

struct HardwareCounterStatus
{
    bool requested = false;
    bool available = false;
    std::string provider = "not_requested";
    std::string status = "not_requested";
    std::string reason = "Counter collection was not requested.";
    std::vector<CounterEventValue> events;
};

struct BenchmarkReport
{
    std::vector<BenchmarkRecord> records;
    HardwareCounterStatus hardwareCounters;
};

LatencyStatistics calculateLatencyStatistics(
    const std::vector<double>& elapsedMilliseconds);
double calculateSpeedup(double baselineMilliseconds, double candidateMilliseconds);

BenchmarkReport runGemmBenchmarks(
    const std::vector<MatMulShape>& shapes,
    const BenchmarkOptions& options = {});

std::string serializeCsv(const BenchmarkReport& report);
std::string serializeJson(const BenchmarkReport& report);
}
}

#endif

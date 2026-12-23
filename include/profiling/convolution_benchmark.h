#ifndef CACHESENSE_PROFILING_CONVOLUTION_BENCHMARK_H
#define CACHESENSE_PROFILING_CONVOLUTION_BENCHMARK_H

#include "profiling/benchmark_profiler.h"

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace cachesense
{
namespace profiling
{
struct Conv2DBenchmarkWorkload
{
    std::string id;
    std::size_t batch;
    std::size_t inputChannels;
    std::size_t inputHeight;
    std::size_t inputWidth;
    std::size_t outputChannels;
    std::size_t kernelHeight;
    std::size_t kernelWidth;
    std::size_t strideHeight;
    std::size_t strideWidth;
    std::size_t paddingHeight;
    std::size_t paddingWidth;
};

struct Conv2DBenchmarkOptions
{
    std::size_t warmupIterations = 2;
    std::size_t measuredIterations = 5;
    std::size_t tileSize = 16;
    double absoluteTolerance = 2.0e-4;
    double relativeTolerance = 2.0e-4;
    bool collectHardwareCounters = false;
};

struct Conv2DBenchmarkRecord
{
    Conv2DBenchmarkWorkload workload;
    std::size_t outputHeight;
    std::size_t outputWidth;
    std::string implementation;
    std::size_t warmupCount;
    std::size_t iterationCount;
    std::optional<LatencyStatistics> latency;
    double maximumAbsoluteError;
    double meanAbsoluteError;
    bool correctnessPassed;
    std::optional<double> speedupVsReference;
    HardwareCounterMeasurement hardwareCounterMeasurement;
};

struct Conv2DBenchmarkReport
{
    Conv2DBenchmarkOptions options;
    HardwareCounterAvailability counterAvailability{
        "not_requested",
        false,
        "not_requested",
        "Counter collection was not requested.",
        {}};
    std::vector<Conv2DBenchmarkRecord> records;
};

std::vector<Conv2DBenchmarkWorkload> defaultConv2DBenchmarkWorkloads();

Conv2DBenchmarkReport runConv2DBenchmarks(
    const std::vector<Conv2DBenchmarkWorkload>& workloads,
    const Conv2DBenchmarkOptions& options = {});

std::string serializeConv2DCsv(const Conv2DBenchmarkReport& report);
std::string serializeConv2DJson(const Conv2DBenchmarkReport& report);
}
}

#endif

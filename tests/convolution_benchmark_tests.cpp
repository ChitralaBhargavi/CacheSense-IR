#include "profiling/convolution_benchmark.h"

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
using namespace cachesense::profiling;

void check(bool condition, const std::string& message)
{
    if (!condition)
    {
        throw std::runtime_error("CHECK failed: " + message);
    }
}

template <typename Function>
void expectInvalidArgument(Function function, const std::string& message)
{
    try
    {
        function();
    }
    catch (const std::invalid_argument&)
    {
        return;
    }
    throw std::runtime_error("Expected invalid_argument: " + message);
}

void testDefaultWorkloads()
{
    const auto workloads = defaultConv2DBenchmarkWorkloads();
    check(workloads.size() >= 9, "multiple representative workloads exist");
    bool has16 = false;
    bool has32 = false;
    bool has64 = false;
    bool has1x1 = false;
    bool has3x3 = false;
    bool has5x5 = false;
    bool hasStride = false;
    bool hasPadded = false;
    bool hasValid = false;
    for (const auto& workload : workloads)
    {
        has16 = has16 || workload.inputHeight == 16;
        has32 = has32 || workload.inputHeight == 32;
        has64 = has64 || workload.inputHeight == 64;
        has1x1 = has1x1 ||
                 (workload.kernelHeight == 1 && workload.kernelWidth == 1);
        has3x3 = has3x3 ||
                 (workload.kernelHeight == 3 && workload.kernelWidth == 3);
        has5x5 = has5x5 ||
                 (workload.kernelHeight == 5 && workload.kernelWidth == 5);
        hasStride = hasStride ||
                    workload.strideHeight > 1 || workload.strideWidth > 1;
        hasPadded = hasPadded ||
                    workload.paddingHeight != 0 || workload.paddingWidth != 0;
        hasValid = hasValid ||
                   (workload.paddingHeight == 0 &&
                    workload.paddingWidth == 0);
    }
    check(has16 && has32 && has64, "16, 32, and 64 spatial sizes included");
    check(has1x1 && has3x3 && has5x5, "1x1, 3x3, and 5x5 included");
    check(hasStride && hasPadded && hasValid,
          "stride, padded, and valid cases included");
}

void testBenchmarkAndSerialization()
{
    Conv2DBenchmarkOptions options;
    options.warmupIterations = 1;
    options.measuredIterations = 3;
    options.tileSize = 4;
    const std::vector<Conv2DBenchmarkWorkload> workloads{
        {"small_bias", 1, 2, 5, 6, 3, 3, 2, 1, 1, 1, 0},
        {"multi_batch", 2, 2, 4, 5, 2, 1, 1, 2, 1, 0, 0}};
    const Conv2DBenchmarkReport report =
        runConv2DBenchmarks(workloads, options);
    check(report.records.size() == 4, "two implementations per workload");
    check(report.counterAvailability.status == "not_requested",
          "counter collection remains opt-in for Conv2D");
    for (std::size_t workloadIndex = 0;
         workloadIndex < workloads.size();
         ++workloadIndex)
    {
        const auto& reference = report.records[workloadIndex * 2];
        const auto& blocked = report.records[workloadIndex * 2 + 1];
        check(reference.implementation == "Reference",
              "reference precedes blocked");
        check(blocked.implementation == "Blocked",
              "blocked result is included");
        check(reference.correctnessPassed && blocked.correctnessPassed,
              "both configurations pass correctness gate");
        check(reference.outputHeight == blocked.outputHeight &&
                  reference.outputWidth == blocked.outputWidth,
              "output dimensions agree");
        check(reference.latency.has_value() && blocked.latency.has_value(),
              "valid implementations have measured latency");
        check(reference.warmupCount == 1 && blocked.warmupCount == 1,
              "warm-up count is reported");
        check(reference.iterationCount == 3 && blocked.iterationCount == 3,
              "measured iteration count is reported");
        check(blocked.maximumAbsoluteError <= 2.0e-4,
              "blocked maximum error is within tolerance");
        check(blocked.meanAbsoluteError <= 2.0e-4,
              "blocked mean error is within tolerance");
        check(reference.latency->minimumMilliseconds <=
                  reference.latency->medianMilliseconds &&
                  reference.latency->medianMilliseconds <=
                      reference.latency->maximumMilliseconds,
              "latency minimum, median, and maximum are consistent");
        check(reference.speedupVsReference == std::optional<double>{1.0},
              "reference speedup is one when both timing medians are valid");
        check(blocked.speedupVsReference.has_value(),
              "blocked speedup uses measured medians");
        check(std::fabs(
                  *blocked.speedupVsReference -
                  reference.latency->medianMilliseconds /
                      blocked.latency->medianMilliseconds) < 1.0e-12,
              "reported speedup is computed from measured values");
    }

    const std::string csv = serializeConv2DCsv(report);
    check(csv.find("workload_id,n,cin,hin,win") == 0,
          "CSV contains the documented workload dimensions");
    check(csv.find("minimum_ms,maximum_ms,standard_deviation_ms") !=
              std::string::npos,
          "CSV reports maximum latency in the declared column");
    check(csv.find("maximum_absolute_error") != std::string::npos,
          "CSV reports maximum absolute error");
    check(csv.find("standard_deviation_ms") != std::string::npos,
          "CSV reports standard deviation");
    check(csv.find(",PASS,") != std::string::npos,
          "CSV records correctness");

    const std::string json = serializeConv2DJson(report);
    check(json.find("\"records\": [") != std::string::npos,
          "JSON contains records array");
    check(json.find("\"maximum\": ") != std::string::npos,
          "JSON reports maximum latency");
    check(json.find("\"speedup_vs_reference\": ") != std::string::npos,
          "JSON reports speedup");
    check(json.find("\"correctness\": \"PASS\"") != std::string::npos,
          "JSON records correctness");

    Conv2DBenchmarkReport withCounters = report;
    withCounters.counterAvailability.provider = "test_provider";
    withCounters.counterAvailability.available = true;
    withCounters.counterAvailability.status = "available";
    CounterEventValue cycles;
    cycles.name = "cpu_cycles";
    cycles.available = true;
    cycles.rawValue = 900;
    cycles.scaledValue = 900.0;
    cycles.status = "available";
    withCounters.records.front().hardwareCounterMeasurement.provider =
        "test_provider";
    withCounters.records.front().hardwareCounterMeasurement.status =
        "available";
    withCounters.records.front().hardwareCounterMeasurement.events = {cycles};
    withCounters.records.front().hardwareCounterMeasurement.ipc = 1.5;
    const std::string countersCsv = serializeConv2DCsv(withCounters);
    check(countersCsv.find("counter_provider,counter_event,event_available") !=
              std::string::npos &&
              countersCsv.find("cpu_cycles") != std::string::npos &&
              countersCsv.find(",900,900") != std::string::npos,
          "Conv2D CSV includes raw and scaled event counts");
    const std::string countersJson = serializeConv2DJson(withCounters);
    check(countersJson.find("\"raw_value\": 900") != std::string::npos &&
              countersJson.find("\"ipc\": 1.5") != std::string::npos,
          "Conv2D JSON includes raw values and IPC");

    Conv2DBenchmarkReport rejected;
    rejected.records.push_back(Conv2DBenchmarkRecord{
        workloads.front(),
        5,
        5,
        "Blocked",
        options.warmupIterations,
        options.measuredIterations,
        std::nullopt,
        std::numeric_limits<double>::infinity(),
        std::numeric_limits<double>::infinity(),
        false,
        std::nullopt});
    const std::string rejectedJson = serializeConv2DJson(rejected);
    check(rejectedJson.find("\"latency_ms\": null") != std::string::npos,
          "incorrect candidate has no timing");
    check(rejectedJson.find("\"speedup_vs_reference\": null") !=
              std::string::npos,
          "incorrect candidate has no speedup");
    check(rejectedJson.find("\"correctness\": \"FAIL\"") !=
              std::string::npos,
          "incorrect candidate remains explicitly rejected");
}

void testInvalidConfigurations()
{
    const auto validWorkload = defaultConv2DBenchmarkWorkloads().front();
    Conv2DBenchmarkOptions noIterations;
    noIterations.measuredIterations = 0;
    expectInvalidArgument(
        [&] { runConv2DBenchmarks({validWorkload}, noIterations); },
        "zero measured iterations rejected");

    Conv2DBenchmarkOptions noTile;
    noTile.tileSize = 0;
    expectInvalidArgument(
        [&] { runConv2DBenchmarks({validWorkload}, noTile); },
        "zero tile size rejected");

    Conv2DBenchmarkOptions invalidTolerance;
    invalidTolerance.absoluteTolerance =
        std::numeric_limits<double>::quiet_NaN();
    expectInvalidArgument(
        [&] { runConv2DBenchmarks({validWorkload}, invalidTolerance); },
        "non-finite tolerance rejected");

    auto invalidStride = validWorkload;
    invalidStride.strideHeight = 0;
    expectInvalidArgument(
        [&] { runConv2DBenchmarks({invalidStride}); },
        "invalid stride rejected by convolution shape validation");

    expectInvalidArgument(
        [&] { runConv2DBenchmarks({validWorkload, validWorkload}); },
        "duplicate workload identifiers rejected");
    expectInvalidArgument(
        [] { runConv2DBenchmarks({}); }, "empty workload list rejected");
}
}

int main()
{
    try
    {
        testDefaultWorkloads();
        testBenchmarkAndSerialization();
        testInvalidConfigurations();
        std::cout << "All Conv2D benchmark tests passed.\n";
        return 0;
    }
    catch (const std::exception& exception)
    {
        std::cerr << exception.what() << '\n';
        return 1;
    }
}

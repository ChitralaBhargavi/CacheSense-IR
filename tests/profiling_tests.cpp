#include "profiling/benchmark_profiler.h"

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

void testLatencyStatistics()
{
    const LatencyStatistics odd =
        calculateLatencyStatistics({1.0, 2.0, 3.0});
    check(odd.medianMilliseconds == 2.0, "odd-sample median");
    check(odd.minimumMilliseconds == 1.0, "minimum latency");
    check(odd.maximumMilliseconds == 3.0, "maximum latency");
    check(odd.meanMilliseconds == 2.0, "mean latency");
    check(std::fabs(odd.standardDeviationMilliseconds -
                    std::sqrt(2.0 / 3.0)) < 1.0e-12,
          "population standard deviation");

    const LatencyStatistics even =
        calculateLatencyStatistics({1.0, 3.0});
    check(even.medianMilliseconds == 2.0, "even-sample median");
    check(even.standardDeviationMilliseconds == 1.0,
          "two-sample population standard deviation");

    expectInvalidArgument(
        [] { calculateLatencyStatistics({}); }, "empty samples rejected");
    expectInvalidArgument(
        [] { calculateLatencyStatistics({1.0, -1.0}); },
        "negative latency rejected");
    expectInvalidArgument(
        [] { calculateLatencyStatistics({1.0, INFINITY}); },
        "infinite latency rejected");
}

void testSpeedup()
{
    check(calculateSpeedup(8.0, 2.0) == 4.0,
          "speedup is baseline divided by candidate latency");
    check(calculateSpeedup(2.0, 4.0) == 0.5,
          "slower candidates report fractional speedup");
    expectInvalidArgument(
        [] { calculateSpeedup(0.0, 1.0); }, "zero baseline rejected");
    expectInvalidArgument(
        [] { calculateSpeedup(1.0, 0.0); }, "zero candidate rejected");
}

void testBenchmarkAndSerialization()
{
    BenchmarkOptions options;
    options.warmupIterations = 0;
    options.measuredIterations = 2;
    options.blockSizes = {2};
    const BenchmarkReport report =
        runGemmBenchmarks({MatMulShape{3, 5, 4}}, options);
    check(report.records.size() == 3,
          "one size generates naive, blocked, and SIMD records");
    check(!report.hardwareCounters.available,
          "hardware counters stay unavailable without a provider");
    check(!report.hardwareCounters.reason.empty(),
          "counter absence is explained");

    const BenchmarkRecord& naive = report.records[0];
    check(naive.kernelName == "Naive", "naive row comes first");
    check(naive.speedupVsNaive == 1.0, "naive speedup is one");
    check(naive.shape.m == 3 && naive.shape.k == 5 && naive.shape.n == 4,
          "rectangular dimensions are recorded");
    for (const BenchmarkRecord& record : report.records)
    {
        check(record.correctnessPassed, "all selected GEMM implementations pass");
        check(record.repetitionCount == 2, "repetition count is recorded");
        check(record.estimatedFlops == 120.0L, "estimated FLOPs are 2*M*N*K");
        check(record.estimatedGflops > 0.0L, "GFLOP/s is populated");
        check(record.latency.minimumMilliseconds <=
                  record.latency.medianMilliseconds,
              "minimum does not exceed median");
        check(record.latency.medianMilliseconds <=
                  record.latency.meanMilliseconds * 2.0,
              "timing statistics are in a plausible ordering");
        const double expectedSpeedup =
            naive.latency.medianMilliseconds /
            record.latency.medianMilliseconds;
        check(std::fabs(expectedSpeedup - record.speedupVsNaive) < 1.0e-12,
              "speedup matches baseline and candidate medians");
    }

    const std::string csv = serializeCsv(report);
    check(csv.find("estimated_flops") != std::string::npos,
          "CSV has the FLOP column");
    check(csv.find("hardware_counters_available") != std::string::npos,
          "CSV records counter availability");
    check(csv.find("\"Blocked\"") != std::string::npos,
          "CSV records kernel names");

    const std::string json = serializeJson(report);
    check(json.find("\"hardware_counters\": {\"available\": false") !=
              std::string::npos,
          "JSON explains unavailable counters");
    check(json.find("\"events\": []") != std::string::npos,
          "JSON does not fabricate counter values");
    check(json.find("\"speedup_vs_naive\"") != std::string::npos,
          "JSON contains speedup");
    check(json.find("\"correctness\": \"PASS\"") != std::string::npos,
          "JSON contains correctness status");

    BenchmarkReport measuredCounters = report;
    measuredCounters.hardwareCounters.requested = true;
    measuredCounters.hardwareCounters.provider = "test_provider";
    measuredCounters.hardwareCounters.status = "available";
    measuredCounters.hardwareCounters.available = true;
    CounterEventValue cycleEvent;
    cycleEvent.name = "cpu_cycles";
    cycleEvent.available = true;
    cycleEvent.rawValue = 1200;
    cycleEvent.scaledValue = 1200.0;
    cycleEvent.status = "available";
    measuredCounters.records.front().hardwareCounterMeasurement.provider =
        "test_provider";
    measuredCounters.records.front().hardwareCounterMeasurement.status =
        "available";
    measuredCounters.records.front().hardwareCounterMeasurement.events = {
        cycleEvent};
    measuredCounters.records.front().hardwareCounterMeasurement.ipc = 2.0;
    const std::string counterCsv = serializeCsv(measuredCounters);
    check(counterCsv.find("counter_provider,counter_event,event_available") !=
              std::string::npos,
          "CSV schema exposes per-event measurement fields");
    check(counterCsv.find("cpu_cycles") != std::string::npos &&
              counterCsv.find(",1200,1200") != std::string::npos,
          "CSV serializes measured counter values");
    const std::string counterJson = serializeJson(measuredCounters);
    check(counterJson.find("\"raw_value\": 1200") != std::string::npos,
          "JSON serializes raw counter value");
    check(counterJson.find("\"ipc\": 2") != std::string::npos,
          "JSON serializes derived IPC");

    BenchmarkReport escaped;
    escaped.hardwareCounters.reason = "not verified, \"no provider\"";
    escaped.records.push_back(BenchmarkRecord{
        MatMulShape{1, 1, 1},
        "Kernel,\"quoted\"",
        std::nullopt,
        0,
        1,
        LatencyStatistics{1.0, 1.0, 1.0, 0.0},
        2.0L,
        0.000002L,
        1.0,
        false});
    const std::string escapedCsv = serializeCsv(escaped);
    check(escapedCsv.find("\"not verified, \"\"no provider\"\"\"") !=
              std::string::npos,
          "CSV string fields escape quotes and commas");
    check(escapedCsv.find("\"Kernel,\"\"quoted\"\"\"") !=
              std::string::npos,
          "CSV kernel name escapes quotes and commas");
    check(escapedCsv.find(",FAIL,") != std::string::npos,
          "CSV retains failed correctness status");
    const std::string escapedJson = serializeJson(escaped);
    check(escapedJson.find("not verified, \\\"no provider\\\"") !=
              std::string::npos,
          "JSON string fields escape quotes");
    check(escapedJson.find("\"correctness\": \"FAIL\"") !=
              std::string::npos,
          "JSON retains failed correctness status");
}

void testInvalidBenchmarkOptions()
{
    BenchmarkOptions noRepetitions;
    noRepetitions.measuredIterations = 0;
    expectInvalidArgument(
        [&] { runGemmBenchmarks({MatMulShape{2, 2, 2}}, noRepetitions); },
        "zero repetitions rejected");

    expectInvalidArgument(
        [] { runGemmBenchmarks({MatMulShape{0, 2, 2}}); },
        "zero dimension rejected");

    expectInvalidArgument(
        [] {
            runGemmBenchmarks(
                {MatMulShape{std::numeric_limits<std::size_t>::max(), 2, 1}});
        },
        "overflowing matrix element count rejected");

    BenchmarkOptions zeroBlock;
    zeroBlock.blockSizes = {0};
    expectInvalidArgument(
        [&] { runGemmBenchmarks({MatMulShape{2, 2, 2}}, zeroBlock); },
        "zero block size rejected");

    expectInvalidArgument(
        [] { runGemmBenchmarks({}); }, "empty shape list rejected");
}
}

int main()
{
    try
    {
        testLatencyStatistics();
        testSpeedup();
        testBenchmarkAndSerialization();
        testInvalidBenchmarkOptions();
        std::cout << "All profiling tests passed.\n";
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}

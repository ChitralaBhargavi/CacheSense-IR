#include "profiling/performance_regression.h"

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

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

SystemMetadata testMetadata()
{
    return {"TestOS 1", "x86_64", "Test CPU", "Test compiler", "Release"};
}

BenchmarkConfiguration configuration(
    const std::string& workload,
    const std::string& implementation,
    const std::string& identity,
    double median,
    double mean,
    double standardDeviation,
    std::size_t sampleCount = 5)
{
    return BenchmarkConfiguration{
        workload,
        implementation,
        identity,
        median,
        mean,
        standardDeviation,
        median * 0.9,
        median * 1.1,
        sampleCount,
        true,
        "not_requested",
        "not_requested"};
}

BenchmarkSnapshot snapshot(
    std::vector<BenchmarkConfiguration> configurations,
    SystemMetadata metadata = testMetadata())
{
    return BenchmarkSnapshot{"gemm_fp64", std::move(metadata),
                             std::move(configurations)};
}

PerformanceBaseline baseline(BenchmarkSnapshot data)
{
    return PerformanceBaseline{"test-baseline", "2026-12-23T00:00:00Z",
                               std::move(data)};
}

std::filesystem::path temporaryPath(const std::string& suffix)
{
    const auto ticks =
        std::chrono::steady_clock::now().time_since_epoch().count();
    return std::filesystem::temp_directory_path() /
           ("cachesense-regression-" + std::to_string(ticks) + suffix);
}

void writeText(const std::filesystem::path& path, const std::string& text)
{
    std::ofstream output(path, std::ios::binary);
    output << text;
    if (!output)
    {
        throw std::runtime_error("Unable to create regression test fixture.");
    }
}

void testBaselineStoreRoundTripAndValidation()
{
    const auto reportPath = temporaryPath("-benchmark.json");
    const auto storePath = temporaryPath("-baselines.json");
    const std::string report =
        "{"
        "\"benchmark\":\"gemm_fp64\","
        "\"metadata\":{\"os\":\"TestOS 1\",\"architecture\":\"x86_64\","
        "\"cpu\":\"Test CPU\",\"compiler\":\"Test compiler\","
        "\"build_type\":\"Release\"},"
        "\"records\":[{"
        "\"m\":2,\"k\":3,\"n\":4,\"kernel\":\"Naive\","
        "\"block_size\":null,\"repetition_count\":5,"
        "\"latency_ms\":{\"median\":1.0,\"minimum\":0.9,"
        "\"mean\":1.0,\"maximum\":1.1,\"standard_deviation\":0.01},"
        "\"correctness\":\"PASS\","
        "\"hardware_counters\":{\"provider\":\"none\","
        "\"status\":\"not_requested\"}}]}";
    writeText(reportPath, report);
    const BenchmarkSnapshot loaded = loadBenchmarkSnapshot(reportPath.string());
    check(loaded.benchmark == "gemm_fp64", "GEMM report is identified");
    check(loaded.configurations.size() == 1,
          "benchmark configuration is loaded");
    check(loaded.configurations.front().sampleCount == 5,
          "sample count is preserved");
    check(loaded.configurations.front().workload == "matmul:2x3x4",
          "workload identity preserves shape");

    BaselineStore store;
    addPerformanceBaseline(store, "fixture", loaded);
    saveBaselineStore(storePath.string(), store);
    const BaselineStore reloaded = loadBaselineStore(storePath.string());
    check(reloaded.baselines.size() == 1, "saved baseline reloads");
    check(reloaded.baselines.front().name == "fixture",
          "baseline name persists");
    check(reloaded.baselines.front()
                  .snapshot.configurations.front()
                  .identity == loaded.configurations.front().identity,
          "configuration identity persists");
    expectInvalidArgument(
        [&] { addPerformanceBaseline(store, "fixture", loaded); },
        "duplicate baseline name rejected");
    BenchmarkSnapshot incorrect = loaded;
    incorrect.configurations.front().correctnessPassed = false;
    expectInvalidArgument(
        [&] { addPerformanceBaseline(store, "incorrect", incorrect); },
        "incorrect results cannot become a baseline");

    writeText(reportPath, "{\"schema_version\":1,\"baselines\":[}");
    expectInvalidArgument(
        [&] { loadBaselineStore(reportPath.string()); },
        "malformed JSON rejected");
    writeText(reportPath, "{\"schema_version\":9,\"baselines\":[]}");
    expectInvalidArgument(
        [&] { loadBaselineStore(reportPath.string()); },
        "unsupported store schema rejected");
    writeText(reportPath, "{}");
    expectInvalidArgument(
        [&] { loadBenchmarkSnapshot(reportPath.string()); },
        "unrecognized benchmark report rejected");

    std::filesystem::remove(reportPath);
    std::filesystem::remove(storePath);
}

void testRegressionStatusesAndThresholds()
{
    const auto baseConfig =
        configuration("matmul:8x8x8", "Naive", "gemm|8x8x8|Naive", 10.0,
                      10.0, 0.1);
    const PerformanceBaseline stableBase = baseline(snapshot({baseConfig}));

    auto exactlyWarning =
        configuration("matmul:8x8x8", "Naive", "gemm|8x8x8|Naive", 10.5,
                      10.5, 0.1);
    RegressionThresholds thresholds;
    RegressionReport report = compareBenchmarkSnapshots(
        stableBase, snapshot({exactlyWarning}), thresholds);
    check(report.comparisons.front().percentageChange ==
              std::optional<double>{5.0},
          "percentage change uses the median formula");
    check(report.comparisons.front().status == "WARNING",
          "warning threshold is inclusive");
    check(!report.hasFailure, "warning does not trip failure result");

    auto exactlyFailure =
        configuration("matmul:8x8x8", "Naive", "gemm|8x8x8|Naive", 11.0,
                      11.0, 0.1);
    report = compareBenchmarkSnapshots(
        stableBase, snapshot({exactlyFailure}), thresholds);
    check(report.comparisons.front().status == "REGRESSION",
          "failure threshold is inclusive");
    check(report.hasFailure, "failure threshold sets CI failure result");
    check(report.comparisons.front().explanation.find(
              "not a statistical significance claim") != std::string::npos,
          "threshold outcome does not claim statistical significance");

    auto faster =
        configuration("matmul:8x8x8", "Naive", "gemm|8x8x8|Naive", 9.0,
                      9.0, 0.1);
    report = compareBenchmarkSnapshots(stableBase, snapshot({faster}));
    check(report.comparisons.front().status == "IMPROVEMENT",
          "faster median is identified as improvement");

    auto unstable =
        configuration("matmul:8x8x8", "Naive", "gemm|8x8x8|Naive", 12.0,
                      10.0, 2.0);
    report = compareBenchmarkSnapshots(stableBase, snapshot({unstable}));
    check(report.comparisons.front().status == "INCONCLUSIVE",
          "unstable timing is inconclusive rather than regression");
    check(!report.hasFailure, "unstable timing does not claim confirmed failure");

    auto tooFew =
        configuration("matmul:8x8x8", "Naive", "gemm|8x8x8|Naive", 12.0,
                      12.0, 0.1, 2);
    report = compareBenchmarkSnapshots(stableBase, snapshot({tooFew}));
    check(report.comparisons.front().status == "INCONCLUSIVE",
          "insufficient samples are inconclusive");
}

void testMissingAndIncompatibleConfigurations()
{
    const auto baseNaive =
        configuration("matmul:8x8x8", "Naive", "base-naive", 10.0, 10.0,
                      0.1);
    const auto baseBlocked =
        configuration("matmul:8x8x8", "Blocked", "base-block-16", 9.0, 9.0,
                      0.1);
    const PerformanceBaseline original =
        baseline(snapshot({baseNaive, baseBlocked}));

    auto changedTile =
        configuration("matmul:8x8x8", "Blocked", "current-block-32", 9.0, 9.0,
                      0.1);
    auto newWorkload =
        configuration("matmul:16x16x16", "Naive", "new-naive", 20.0, 20.0,
                      0.1);
    RegressionReport report = compareBenchmarkSnapshots(
        original, snapshot({changedTile, newWorkload}));
    check(report.comparisons[0].status == "MISSING_CURRENT",
          "removed baseline workload is identified");
    check(report.comparisons[1].status == "CONFIGURATION_MISMATCH",
          "changed tile is not compared with incompatible baseline");
    check(!report.comparisons[1].percentageChange.has_value(),
          "configuration mismatch has no percentage");
    check(report.comparisons.back().status == "NEW_CONFIGURATION",
          "new workload is identified");

    SystemMetadata different = testMetadata();
    different.cpu = "Different CPU";
    report = compareBenchmarkSnapshots(
        original, snapshot({baseNaive, baseBlocked}, different));
    check(report.comparisons.front().status == "INCOMPATIBLE_ENVIRONMENT",
          "different hardware metadata prevents latency comparison");
    check(!report.comparisons.front().percentageChange.has_value(),
          "environment mismatch has no percentage comparison");

    BenchmarkSnapshot counterMode = snapshot({baseNaive, baseBlocked});
    counterMode.configurations.front().counterProvider = "different_provider";
    counterMode.configurations.front().counterStatus = "available";
    report = compareBenchmarkSnapshots(original, counterMode);
    check(report.comparisons.front().status == "INCOMPATIBLE_COUNTER_MODE",
          "counter collection mode differences prevent comparison");

    BenchmarkSnapshot otherBenchmark = snapshot({baseNaive});
    otherBenchmark.benchmark = "conv2d_fp32";
    expectInvalidArgument(
        [&] { compareBenchmarkSnapshots(original, otherBenchmark); },
        "different benchmark types rejected");
}

void testInvalidLatenciesThresholdsAndReports()
{
    auto zeroBaseline =
        configuration("matmul:1x1x1", "Naive", "zero-base", 0.0, 0.0, 0.0);
    expectInvalidArgument(
        [&] { compareBenchmarkSnapshots(baseline(snapshot({zeroBaseline})),
                                        snapshot({zeroBaseline})); },
        "zero baseline latency rejected");

    auto good =
        configuration("matmul:1x1x1", "Naive", "good", 1.0, 1.0, 0.01);
    BenchmarkSnapshot invalidCurrent = snapshot({good});
    invalidCurrent.configurations.front().maximumMilliseconds = 0.5;
    expectInvalidArgument(
        [&] {
            compareBenchmarkSnapshots(
                baseline(snapshot({good})), invalidCurrent);
        },
        "inconsistent latency summary rejected");

    RegressionThresholds invalidThreshold;
    invalidThreshold.failurePercent = invalidThreshold.warningPercent;
    expectInvalidArgument(
        [&] {
            compareBenchmarkSnapshots(
                baseline(snapshot({good})), snapshot({good}), invalidThreshold);
        },
        "failure threshold must exceed warning threshold");

    const auto slower =
        configuration("matmul:1x1x1", "Naive", "good", 1.2, 1.2, 0.01);
    const RegressionReport report = compareBenchmarkSnapshots(
        baseline(snapshot({good})), snapshot({slower}));
    const std::string json = serializeRegressionJson(report);
    check(json.find("\"percentage_change\": 19.999") != std::string::npos ||
              json.find("\"percentage_change\": 20") != std::string::npos,
          "JSON contains percentage difference");
    check(json.find("\"baseline_metadata\"") != std::string::npos,
          "JSON includes baseline machine metadata");
    const std::string csv = serializeRegressionCsv(report);
    check(csv.find("baseline_median_ms,current_median_ms") !=
              std::string::npos,
          "CSV has comparison latency schema");
    check(csv.find("REGRESSION") != std::string::npos,
          "CSV identifies regression status");
}
}

int main()
{
    try
    {
        testBaselineStoreRoundTripAndValidation();
        testRegressionStatusesAndThresholds();
        testMissingAndIncompatibleConfigurations();
        testInvalidLatenciesThresholdsAndReports();
        std::cout << "All performance regression tests passed.\n";
    }
    catch (const std::exception& exception)
    {
        std::cerr << exception.what() << '\n';
        return 1;
    }
    return 0;
}

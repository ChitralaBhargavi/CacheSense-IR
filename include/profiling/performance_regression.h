#ifndef CACHESENSE_PROFILING_PERFORMANCE_REGRESSION_H
#define CACHESENSE_PROFILING_PERFORMANCE_REGRESSION_H

#include "profiling/hardware_counters.h"

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace cachesense
{
namespace profiling
{
struct SystemMetadata
{
    std::string os;
    std::string architecture;
    std::string cpu;
    std::string compiler;
    std::string buildType;
};

struct RegressionThresholds
{
    double warningPercent = 5.0;
    double failurePercent = 10.0;
    std::size_t minimumSamples = 3;
    double maximumCoefficientOfVariation = 0.10;
};

struct BenchmarkConfiguration
{
    std::string workload;
    std::string implementation;
    std::string identity;
    double medianMilliseconds = 0.0;
    double meanMilliseconds = 0.0;
    double standardDeviationMilliseconds = 0.0;
    double minimumMilliseconds = 0.0;
    std::optional<double> maximumMilliseconds;
    std::size_t sampleCount = 0;
    bool correctnessPassed = false;
    std::string counterProvider = "not_requested";
    std::string counterStatus = "not_requested";
};

struct BenchmarkSnapshot
{
    std::string benchmark;
    SystemMetadata metadata;
    std::vector<BenchmarkConfiguration> configurations;
};

struct PerformanceBaseline
{
    std::string name;
    std::string createdAtUtc;
    BenchmarkSnapshot snapshot;
};

struct BaselineStore
{
    std::vector<PerformanceBaseline> baselines;
};

struct RegressionComparison
{
    std::string workload;
    std::string implementation;
    std::string status;
    std::optional<double> baselineMedianMilliseconds;
    std::optional<double> currentMedianMilliseconds;
    std::optional<double> absoluteDifferenceMilliseconds;
    std::optional<double> percentageChange;
    std::optional<double> thresholdPercent;
    std::size_t baselineSampleCount = 0;
    std::size_t currentSampleCount = 0;
    std::string explanation;
    std::string counterProvider;
    std::string counterStatus;
};

struct RegressionReport
{
    std::string baselineName;
    RegressionThresholds thresholds;
    SystemMetadata baselineMetadata;
    SystemMetadata currentMetadata;
    std::string counterAvailability;
    std::vector<RegressionComparison> comparisons;
    bool hasFailure = false;
};

SystemMetadata collectSystemMetadata();
std::string serializeSystemMetadataJson(const SystemMetadata& metadata);

BenchmarkSnapshot loadBenchmarkSnapshot(const std::string& path);
BaselineStore loadBaselineStore(const std::string& path);
void saveBaselineStore(const std::string& path, const BaselineStore& store);
void addPerformanceBaseline(
    BaselineStore& store,
    const std::string& name,
    BenchmarkSnapshot snapshot);

RegressionReport compareBenchmarkSnapshots(
    const PerformanceBaseline& baseline,
    const BenchmarkSnapshot& current,
    const RegressionThresholds& thresholds = {});

std::string serializeBaselineStoreJson(const BaselineStore& store);
std::string serializeRegressionJson(const RegressionReport& report);
std::string serializeRegressionCsv(const RegressionReport& report);
}
}

#endif

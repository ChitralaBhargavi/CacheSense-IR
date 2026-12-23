#include "profiling/performance_regression.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <system_error>

namespace
{
using namespace cachesense::profiling;

std::size_t parseSize(
    const std::string& value,
    const std::string& option,
    std::size_t minimum)
{
    std::size_t parsedValue = 0;
    const auto parsed = std::from_chars(
        value.data(), value.data() + value.size(), parsedValue);
    if (value.empty() || parsed.ec != std::errc{} ||
        parsed.ptr != value.data() + value.size() || parsedValue < minimum)
    {
        throw std::invalid_argument(
            option + " must be an integer greater than or equal to " +
            std::to_string(minimum) + ".");
    }
    return parsedValue;
}

double parseNonNegativeDouble(
    const std::string& value,
    const std::string& option)
{
    char* end = nullptr;
    const double parsedValue = std::strtod(value.c_str(), &end);
    if (value.empty() || end != value.c_str() + value.size() ||
        !std::isfinite(parsedValue) || parsedValue < 0.0)
    {
        throw std::invalid_argument(
            option + " must be a finite non-negative number.");
    }
    return parsedValue;
}

std::string requiredOption(
    int& index,
    int argc,
    char** argv,
    const std::string& option)
{
    if (index + 1 >= argc)
    {
        throw std::invalid_argument("Missing value for " + option + ".");
    }
    return argv[++index];
}

void writeFile(const std::string& path, const std::string& contents)
{
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    if (!output)
    {
        throw std::runtime_error("Unable to open report file: " + path);
    }
    output << contents;
    output.flush();
    if (!output)
    {
        throw std::runtime_error("Unable to write report file: " + path);
    }
}

void printUsage(const char* executable)
{
    std::cout
        << "Usage:\n"
        << "  " << executable
        << " baseline save --input REPORT.json --name NAME"
           " [--store FILE]\n"
        << "  " << executable
        << " baseline compare --input REPORT.json --baseline NAME"
           " [--store FILE] [--warning-percent N] [--failure-percent N]"
           " [--min-samples N] [--max-cv-percent N]"
           " [--json FILE] [--csv FILE]\n"
        << "  " << executable << " baseline list [--store FILE]\n"
        << "Default store: reports/performance_baselines.json\n"
        << "Compare report defaults: reports/regression_report.json/.csv\n";
}

int runSave(int argc, char** argv)
{
    std::string inputPath;
    std::string name;
    std::string storePath = "reports/performance_baselines.json";
    for (int index = 3; index < argc; ++index)
    {
        const std::string option = argv[index];
        if (option == "--input")
        {
            inputPath = requiredOption(index, argc, argv, option);
        }
        else if (option == "--name")
        {
            name = requiredOption(index, argc, argv, option);
        }
        else if (option == "--store")
        {
            storePath = requiredOption(index, argc, argv, option);
        }
        else
        {
            throw std::invalid_argument("Unknown option: " + option);
        }
    }
    if (inputPath.empty() || name.empty())
    {
        throw std::invalid_argument("--input and --name are required.");
    }
    BaselineStore store;
    std::ifstream existing(storePath, std::ios::binary);
    if (existing.good())
    {
        existing.close();
        store = loadBaselineStore(storePath);
    }
    addPerformanceBaseline(store, name, loadBenchmarkSnapshot(inputPath));
    saveBaselineStore(storePath, store);
    std::cout << "Saved baseline '" << name << "' with "
              << store.baselines.back().snapshot.configurations.size()
              << " measured configurations to " << storePath << '\n';
    return 0;
}

int runList(int argc, char** argv)
{
    std::string storePath = "reports/performance_baselines.json";
    for (int index = 3; index < argc; ++index)
    {
        const std::string option = argv[index];
        if (option == "--store")
        {
            storePath = requiredOption(index, argc, argv, option);
        }
        else
        {
            throw std::invalid_argument("Unknown option: " + option);
        }
    }
    const BaselineStore store = loadBaselineStore(storePath);
    if (store.baselines.empty())
    {
        std::cout << "No baselines in " << storePath << '\n';
        return 0;
    }
    for (const PerformanceBaseline& baseline : store.baselines)
    {
        std::cout << baseline.name << '\t' << baseline.createdAtUtc << '\t'
                  << baseline.snapshot.benchmark << '\t'
                  << baseline.snapshot.configurations.size()
                  << " configurations\n";
    }
    return 0;
}

int runCompare(int argc, char** argv)
{
    std::string inputPath;
    std::string baselineName;
    std::string storePath = "reports/performance_baselines.json";
    std::string jsonPath = "reports/regression_report.json";
    std::string csvPath = "reports/regression_report.csv";
    RegressionThresholds thresholds;
    for (int index = 3; index < argc; ++index)
    {
        const std::string option = argv[index];
        if (option == "--input")
        {
            inputPath = requiredOption(index, argc, argv, option);
        }
        else if (option == "--baseline")
        {
            baselineName = requiredOption(index, argc, argv, option);
        }
        else if (option == "--store")
        {
            storePath = requiredOption(index, argc, argv, option);
        }
        else if (option == "--warning-percent")
        {
            thresholds.warningPercent = parseNonNegativeDouble(
                requiredOption(index, argc, argv, option), option);
        }
        else if (option == "--failure-percent")
        {
            thresholds.failurePercent = parseNonNegativeDouble(
                requiredOption(index, argc, argv, option), option);
        }
        else if (option == "--min-samples")
        {
            thresholds.minimumSamples = parseSize(
                requiredOption(index, argc, argv, option), option, 2);
        }
        else if (option == "--max-cv-percent")
        {
            thresholds.maximumCoefficientOfVariation =
                parseNonNegativeDouble(
                    requiredOption(index, argc, argv, option), option) / 100.0;
        }
        else if (option == "--json")
        {
            jsonPath = requiredOption(index, argc, argv, option);
        }
        else if (option == "--csv")
        {
            csvPath = requiredOption(index, argc, argv, option);
        }
        else
        {
            throw std::invalid_argument("Unknown option: " + option);
        }
    }
    if (inputPath.empty() || baselineName.empty())
    {
        throw std::invalid_argument(
            "--input and --baseline are required.");
    }
    const BaselineStore store = loadBaselineStore(storePath);
    const auto found = std::find_if(
        store.baselines.begin(), store.baselines.end(),
        [&baselineName](const PerformanceBaseline& baseline) {
            return baseline.name == baselineName;
        });
    if (found == store.baselines.end())
    {
        throw std::invalid_argument(
            "Baseline not found: " + baselineName);
    }
    const BenchmarkSnapshot current = loadBenchmarkSnapshot(inputPath);
    const RegressionReport report =
        compareBenchmarkSnapshots(*found, current, thresholds);
    std::cout << std::left << std::setw(34) << "Workload"
              << std::setw(14) << "Implementation"
              << std::right << std::setw(12) << "Baseline ms"
              << std::setw(12) << "Current ms"
              << std::setw(12) << "Change %"
              << std::setw(24) << "Status" << '\n'
              << std::string(108, '-') << '\n';
    for (const RegressionComparison& comparison : report.comparisons)
    {
        std::cout << std::left << std::setw(34) << comparison.workload
                  << std::setw(14) << comparison.implementation
                  << std::right << std::setw(12);
        if (comparison.baselineMedianMilliseconds.has_value())
        {
            std::cout << std::fixed << std::setprecision(4)
                      << *comparison.baselineMedianMilliseconds;
        }
        else
        {
            std::cout << "n/a";
        }
        std::cout << std::setw(12);
        if (comparison.currentMedianMilliseconds.has_value())
        {
            std::cout << std::fixed << std::setprecision(4)
                      << *comparison.currentMedianMilliseconds;
        }
        else
        {
            std::cout << "n/a";
        }
        std::cout << std::setw(12);
        if (comparison.percentageChange.has_value())
        {
            std::cout << std::fixed << std::setprecision(2)
                      << *comparison.percentageChange;
        }
        else
        {
            std::cout << "n/a";
        }
        std::cout << std::setw(24) << comparison.status << '\n';
    }
    writeFile(jsonPath, serializeRegressionJson(report));
    writeFile(csvPath, serializeRegressionCsv(report));
    std::cout << "JSON: " << jsonPath << "\nCSV: " << csvPath << '\n';
    if (report.hasFailure)
    {
        std::cout << "Confirmed threshold regression(s) detected.\n";
        return 2;
    }
    const bool incompatible = std::any_of(
        report.comparisons.begin(), report.comparisons.end(),
        [](const RegressionComparison& comparison) {
            return comparison.status == "INCOMPATIBLE_ENVIRONMENT" ||
                   comparison.status == "INCOMPATIBLE_COUNTER_MODE" ||
                   comparison.status == "CONFIGURATION_MISMATCH" ||
                   comparison.status == "MISSING_CURRENT";
        });
    if (incompatible)
    {
        std::cout << "Comparison was incomplete or incompatible.\n";
        return 3;
    }
    return 0;
}

int run(int argc, char** argv)
{
    if (argc < 3 || std::string(argv[1]) != "baseline")
    {
        printUsage(argv[0]);
        return 1;
    }
    const std::string command = argv[2];
    if (command == "save")
    {
        return runSave(argc, argv);
    }
    if (command == "compare")
    {
        return runCompare(argc, argv);
    }
    if (command == "list")
    {
        return runList(argc, argv);
    }
    if (command == "--help" || command == "-h")
    {
        printUsage(argv[0]);
        return 0;
    }
    throw std::invalid_argument("Unknown baseline command: " + command);
}
}

int main(int argc, char** argv)
{
    try
    {
        return run(argc, argv);
    }
    catch (const std::exception& exception)
    {
        std::cerr << "Performance regression error: " << exception.what()
                  << '\n';
        return 1;
    }
}

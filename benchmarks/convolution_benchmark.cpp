#include "profiling/convolution_benchmark.h"

#include <algorithm>
#include <charconv>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace
{
using cachesense::profiling::Conv2DBenchmarkOptions;
using cachesense::profiling::Conv2DBenchmarkRecord;
using cachesense::profiling::Conv2DBenchmarkWorkload;

std::size_t parseSize(
    const std::string& value,
    const char* name,
    bool allowZero)
{
    if (value.empty())
    {
        throw std::invalid_argument(std::string(name) + " cannot be empty.");
    }
    std::size_t result = 0;
    const auto parsed =
        std::from_chars(value.data(), value.data() + value.size(), result);
    if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() ||
        (!allowZero && result == 0))
    {
        throw std::invalid_argument(
            std::string(name) +
            (allowZero ? " must be a non-negative integer."
                       : " must be a positive integer."));
    }
    return result;
}

void printUsage(const char* executable)
{
    std::cout
        << "Usage: " << executable
        << " [--warmups N] [--iterations N] [--tile-size N]"
           " [--output-dir PATH] [--workloads ID[,ID...]] [--counters]\n"
        << "Defaults: --warmups 2 --iterations 5 --tile-size 16"
           " --output-dir reports/conv2d (all default workloads)\n"
        << "Use --workloads list to print workload identifiers. "
           "--counters requests optional platform hardware events.\n";
}

std::vector<std::string> parseWorkloadIds(const std::string& value)
{
    std::vector<std::string> ids;
    std::size_t start = 0;
    while (start < value.size())
    {
        const std::size_t separator = value.find(',', start);
        const std::size_t end =
            separator == std::string::npos ? value.size() : separator;
        if (end == start)
        {
            throw std::invalid_argument(
                "--workloads cannot contain empty identifiers.");
        }
        ids.push_back(value.substr(start, end - start));
        if (separator == std::string::npos)
        {
            start = value.size();
        }
        else
        {
            start = separator + 1;
            if (start == value.size())
            {
                throw std::invalid_argument(
                    "--workloads cannot end with a comma.");
            }
        }
    }
    if (ids.empty())
    {
        throw std::invalid_argument("--workloads cannot be empty.");
    }
    return ids;
}

std::vector<Conv2DBenchmarkWorkload> selectWorkloads(
    const std::vector<Conv2DBenchmarkWorkload>& all,
    const std::vector<std::string>& requested)
{
    if (requested.empty())
    {
        return all;
    }
    std::set<std::string> seen;
    std::vector<Conv2DBenchmarkWorkload> selected;
    for (const std::string& id : requested)
    {
        if (!seen.insert(id).second)
        {
            throw std::invalid_argument(
                "Duplicate workload selection: " + id);
        }
        const auto match = std::find_if(
            all.begin(), all.end(),
            [&id](const Conv2DBenchmarkWorkload& workload) {
                return workload.id == id;
            });
        if (match == all.end())
        {
            throw std::invalid_argument("Unknown workload identifier: " + id);
        }
        selected.push_back(*match);
    }
    return selected;
}

void writeFile(
    const std::filesystem::path& path,
    const std::string& contents)
{
    std::ofstream output(path, std::ios::binary);
    if (!output)
    {
        throw std::runtime_error(
            "Unable to open Conv2D benchmark report: " + path.string());
    }
    output << contents;
    if (!output)
    {
        throw std::runtime_error(
            "Unable to write Conv2D benchmark report: " + path.string());
    }
}

void printRecords(const std::vector<Conv2DBenchmarkRecord>& records)
{
    std::cout << std::left << std::setw(34) << "Workload"
              << std::setw(12) << "Kernel"
              << std::right << std::setw(12) << "Median ms"
              << std::setw(12) << "Mean ms"
              << std::setw(12) << "Max error"
              << std::setw(11) << "Speedup"
              << std::setw(13) << "Correctness" << '\n'
              << std::string(106, '-') << '\n';
    for (const Conv2DBenchmarkRecord& record : records)
    {
        std::cout << std::left << std::setw(34) << record.workload.id
                  << std::setw(12) << record.implementation << std::right;
        if (record.latency.has_value())
        {
            std::cout << std::setw(12) << std::fixed << std::setprecision(4)
                      << record.latency->medianMilliseconds
                      << std::setw(12) << record.latency->meanMilliseconds;
        }
        else
        {
            std::cout << std::setw(12) << "n/a" << std::setw(12) << "n/a";
        }
        if (record.implementation == "Blocked")
        {
            std::cout << std::setw(12) << std::scientific << std::setprecision(2)
                      << record.maximumAbsoluteError;
        }
        else
        {
            std::cout << std::setw(12) << "-";
        }
        if (record.speedupVsReference.has_value())
        {
            std::cout << std::setw(11) << std::fixed << std::setprecision(3)
                      << *record.speedupVsReference;
        }
        else
        {
            std::cout << std::setw(11) << "n/a";
        }
        std::cout << std::setw(13)
                  << (record.correctnessPassed ? "PASS" : "FAIL") << '\n';
    }
}

void listWorkloads(const std::vector<Conv2DBenchmarkWorkload>& workloads)
{
    std::cout << "Available workloads:\n";
    for (const Conv2DBenchmarkWorkload& workload : workloads)
    {
        std::cout << "  " << workload.id << '\n';
    }
}
}

int main(int argc, char** argv)
{
    try
    {
        Conv2DBenchmarkOptions options;
        std::filesystem::path outputDirectory = "reports/conv2d";
        std::vector<std::string> requestedWorkloads;
        const auto workloads =
            cachesense::profiling::defaultConv2DBenchmarkWorkloads();
        for (int index = 1; index < argc; ++index)
        {
            const std::string argument = argv[index];
            if (argument == "--help" || argument == "-h")
            {
                printUsage(argv[0]);
                return 0;
            }
            if (argument == "--counters")
            {
                options.collectHardwareCounters = true;
                continue;
            }
            if (argument == "--workloads" && index + 1 < argc)
            {
                const std::string value = argv[++index];
                if (value == "list")
                {
                    listWorkloads(workloads);
                    return 0;
                }
                requestedWorkloads = parseWorkloadIds(value);
            }
            else if (argument == "--warmups" && index + 1 < argc)
            {
                options.warmupIterations =
                    parseSize(argv[++index], "--warmups", true);
            }
            else if (argument == "--iterations" && index + 1 < argc)
            {
                options.measuredIterations =
                    parseSize(argv[++index], "--iterations", false);
            }
            else if (argument == "--tile-size" && index + 1 < argc)
            {
                options.tileSize =
                    parseSize(argv[++index], "--tile-size", false);
            }
            else if (argument == "--output-dir" && index + 1 < argc)
            {
                outputDirectory = argv[++index];
                if (outputDirectory.empty())
                {
                    throw std::invalid_argument(
                        "--output-dir cannot be empty.");
                }
            }
            else
            {
                throw std::invalid_argument(
                    "Unknown or incomplete option: " + argument);
            }
        }

        const auto selected =
            selectWorkloads(workloads, requestedWorkloads);
        const auto report =
            cachesense::profiling::runConv2DBenchmarks(selected, options);

        std::error_code error;
        std::filesystem::create_directories(outputDirectory, error);
        if (error)
        {
            throw std::runtime_error(
                "Unable to create report directory " +
                outputDirectory.string() + ": " + error.message());
        }
        const auto csvPath = outputDirectory / "convolution_benchmark.csv";
        const auto jsonPath = outputDirectory / "convolution_benchmark.json";
        writeFile(
            csvPath,
            cachesense::profiling::serializeConv2DCsv(report));
        writeFile(
            jsonPath,
            cachesense::profiling::serializeConv2DJson(report));
        printRecords(report.records);
        if (options.collectHardwareCounters)
        {
            std::cout << "Hardware counters: "
                      << report.counterAvailability.status << " (provider "
                      << report.counterAvailability.provider << ")";
            if (!report.counterAvailability.error.empty())
            {
                std::cout << " - " << report.counterAvailability.error;
            }
            std::cout << '\n';
        }
        std::cout << "CSV: " << csvPath.string() << '\n'
                  << "JSON: " << jsonPath.string() << '\n';
        for (const Conv2DBenchmarkRecord& record : report.records)
        {
            if (!record.correctnessPassed)
            {
                return 2;
            }
        }
        return 0;
    }
    catch (const std::exception& exception)
    {
        std::cerr << "Conv2D benchmark error: " << exception.what() << '\n';
        return 1;
    }
}

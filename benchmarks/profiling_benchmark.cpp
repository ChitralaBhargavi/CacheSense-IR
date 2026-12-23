#include "profiling/benchmark_profiler.h"

#include <charconv>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace
{
using cachesense::profiling::BenchmarkOptions;
using cachesense::profiling::BenchmarkRecord;
using cachesense::profiling::MatMulShape;

std::size_t parsePositiveSize(const std::string& text, const char* name)
{
    if (text.empty())
    {
        throw std::invalid_argument(std::string(name) + " cannot be empty.");
    }

    std::size_t value = 0;
    const char* first = text.data();
    const char* last = first + text.size();
    const auto parsed = std::from_chars(first, last, value);
    if (parsed.ec != std::errc{} || parsed.ptr != last || value == 0)
    {
        throw std::invalid_argument(
            std::string(name) + " must be a positive integer.");
    }
    return value;
}

std::size_t parseNonNegativeSize(const std::string& text, const char* name)
{
    if (text.empty())
    {
        throw std::invalid_argument(std::string(name) + " cannot be empty.");
    }

    std::size_t value = 0;
    const char* first = text.data();
    const char* last = first + text.size();
    const auto parsed = std::from_chars(first, last, value);
    if (parsed.ec != std::errc{} || parsed.ptr != last)
    {
        throw std::invalid_argument(
            std::string(name) + " must be a non-negative integer.");
    }
    return value;
}

std::vector<std::size_t> parseSizeList(
    const std::string& text,
    const char* name)
{
    std::vector<std::size_t> values;
    std::size_t start = 0;
    while (start < text.size())
    {
        const std::size_t separator = text.find(',', start);
        const std::size_t end =
            separator == std::string::npos ? text.size() : separator;
        if (end == start)
        {
            throw std::invalid_argument(
                std::string(name) + " contains an empty list item.");
        }
        values.push_back(parsePositiveSize(text.substr(start, end - start), name));
        if (separator == std::string::npos)
        {
            start = text.size();
        }
        else
        {
            start = separator + 1;
            if (start == text.size())
            {
                throw std::invalid_argument(
                    std::string(name) + " cannot end with a comma.");
            }
        }
    }
    if (values.empty())
    {
        throw std::invalid_argument(std::string(name) + " cannot be empty.");
    }
    return values;
}

void printUsage(const char* executable)
{
    std::cout
        << "Usage: " << executable
        << " [--sizes N[,N...]] [--warmups N] [--repetitions N]"
           " [--blocks N[,N...]] [--counters] [--csv PATH] [--json PATH]\n"
        << "Defaults: --sizes 64,128 --warmups 3 --repetitions 10"
           " --blocks 16,32,64,128\n"
        << "Each size benchmarks square FP64 GEMM. --counters requests "
           "optional platform hardware events.\n";
}

void writeFile(const std::string& path, const std::string& contents)
{
    std::ofstream output(path, std::ios::binary);
    if (!output)
    {
        throw std::runtime_error("Unable to open report file: " + path);
    }
    output << contents;
    if (!output)
    {
        throw std::runtime_error("Unable to write report file: " + path);
    }
}

void printRecords(const std::vector<BenchmarkRecord>& records)
{
    std::cout << std::left << std::setw(13) << "M x K x N"
              << std::setw(14) << "Kernel"
              << std::right << std::setw(10) << "Block"
              << std::setw(11) << "Median ms"
              << std::setw(11) << "Min ms"
              << std::setw(11) << "Mean ms"
              << std::setw(11) << "StdDev"
              << std::setw(12) << "GFLOP/s"
              << std::setw(12) << "Speedup"
              << std::setw(13) << "Correctness" << '\n'
              << std::string(118, '-') << '\n';

    for (const BenchmarkRecord& record : records)
    {
        const std::string dimensions =
            std::to_string(record.shape.m) + "x" +
            std::to_string(record.shape.k) + "x" +
            std::to_string(record.shape.n);
        std::cout << std::left << std::setw(13) << dimensions
                  << std::setw(14) << record.kernelName
                  << std::right << std::setw(10);
        if (record.blockSize)
        {
            std::cout << *record.blockSize;
        }
        else
        {
            std::cout << '-';
        }
        std::cout << std::fixed << std::setprecision(4)
                  << std::setw(11) << record.latency.medianMilliseconds
                  << std::setw(11) << record.latency.minimumMilliseconds
                  << std::setw(11) << record.latency.meanMilliseconds
                  << std::setw(11)
                  << record.latency.standardDeviationMilliseconds
                  << std::setw(12)
                  << static_cast<double>(record.estimatedGflops)
                  << std::setw(12) << record.speedupVsNaive
                  << std::setw(13)
                  << (record.correctnessPassed ? "PASS" : "FAIL") << '\n';
    }
}

int run(int argc, char** argv)
{
    BenchmarkOptions options;
    std::vector<std::size_t> sizes = {64, 128};
    std::string csvPath = "reports/profiling_report.csv";
    std::string jsonPath = "reports/profiling_report.json";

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
        if (index + 1 >= argc)
        {
            throw std::invalid_argument(
                "Missing value for command-line option " + argument + ".");
        }
        const std::string value = argv[++index];
        if (argument == "--sizes")
        {
            sizes = parseSizeList(value, "Matrix size");
        }
        else if (argument == "--warmups")
        {
            options.warmupIterations =
                parseNonNegativeSize(value, "Warm-up count");
        }
        else if (argument == "--repetitions")
        {
            options.measuredIterations =
                parsePositiveSize(value, "Repetition count");
        }
        else if (argument == "--blocks")
        {
            options.blockSizes = parseSizeList(value, "Block size");
        }
        else if (argument == "--csv")
        {
            if (value.empty())
            {
                throw std::invalid_argument("CSV path cannot be empty.");
            }
            csvPath = value;
        }
        else if (argument == "--json")
        {
            if (value.empty())
            {
                throw std::invalid_argument("JSON path cannot be empty.");
            }
            jsonPath = value;
        }
        else
        {
            throw std::invalid_argument("Unknown option: " + argument);
        }
    }

    std::vector<MatMulShape> shapes;
    shapes.reserve(sizes.size());
    for (const std::size_t size : sizes)
    {
        shapes.push_back(MatMulShape{size, size, size});
    }

    const auto report =
        cachesense::profiling::runGemmBenchmarks(shapes, options);
    printRecords(report.records);
    std::cout << "\nHardware counters: "
              << report.hardwareCounters.status << " (provider "
              << report.hardwareCounters.provider << ")";
    if (!report.hardwareCounters.reason.empty())
    {
        std::cout << " - " << report.hardwareCounters.reason;
    }
    std::cout << '\n';

    writeFile(csvPath, cachesense::profiling::serializeCsv(report));
    writeFile(jsonPath, cachesense::profiling::serializeJson(report));
    std::cout << "CSV report: " << csvPath << '\n'
              << "JSON report: " << jsonPath << '\n';

    for (const BenchmarkRecord& record : report.records)
    {
        if (!record.correctnessPassed)
        {
            return 1;
        }
    }
    return 0;
}
}

int main(int argc, char** argv)
{
    try
    {
        return run(argc, argv);
    }
    catch (const std::exception& error)
    {
        std::cerr << "Profiling benchmark failed: " << error.what() << '\n';
        return 2;
    }
}

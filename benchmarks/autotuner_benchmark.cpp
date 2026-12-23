#include "ir/autotuner.h"

#include "gemm.h"

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace
{
using cachesense::ir::AutotuneOptions;
using cachesense::ir::CandidateEvaluation;
using cachesense::ir::GemmBackend;
using cachesense::ir::KernelCandidate;
using cachesense::profiling::BenchmarkRecord;
using cachesense::profiling::MatMulShape;

std::size_t parseSize(const std::string& text, const char* name, bool allowZero)
{
    std::size_t value = 0;
    const auto parsed =
        std::from_chars(text.data(), text.data() + text.size(), value);
    if (text.empty() || parsed.ec != std::errc{} ||
        parsed.ptr != text.data() + text.size() || (!allowZero && value == 0))
    {
        throw std::invalid_argument(
            std::string(name) + (allowZero ? " must be non-negative."
                                           : " must be positive."));
    }
    return value;
}

std::vector<std::size_t> parseList(const std::string& text, const char* name)
{
    std::vector<std::size_t> values;
    std::size_t begin = 0;
    while (begin < text.size())
    {
        const std::size_t comma = text.find(',', begin);
        const std::size_t end =
            comma == std::string::npos ? text.size() : comma;
        if (end == begin)
        {
            throw std::invalid_argument(
                std::string(name) + " contains an empty list item.");
        }
        values.push_back(parseSize(text.substr(begin, end - begin), name, false));
        if (comma == std::string::npos)
        {
            begin = text.size();
        }
        else
        {
            begin = comma + 1;
            if (begin == text.size())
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

Matrix makeInputMatrix(
    std::size_t rows,
    std::size_t columns,
    std::size_t seed)
{
    Matrix matrix(rows, std::vector<double>(columns));
    for (std::size_t row = 0; row < rows; ++row)
    {
        for (std::size_t column = 0; column < columns; ++column)
        {
            const std::size_t value = (row * 3 + column * 5 + seed) % 17;
            matrix[row][column] =
                static_cast<double>(static_cast<int>(value) - 8) / 8.0;
        }
    }
    return matrix;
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

std::string candidateName(const KernelCandidate& candidate)
{
    std::string name = cachesense::ir::backendName(candidate.backend);
    if (candidate.backend != GemmBackend::Naive)
    {
        name += " " + std::to_string(candidate.tileSize);
    }
    return name;
}

int run(int argc, char** argv)
{
    std::vector<std::size_t> sizes = {64, 128};
    AutotuneOptions options;
    bool avx2Available = false;
    std::string csvPath = "reports/autotuner_report.csv";
    std::string jsonPath = "reports/autotuner_report.json";

    for (int index = 1; index < argc; ++index)
    {
        const std::string argument = argv[index];
        if (argument == "--help" || argument == "-h")
        {
            std::cout
                << "Usage: " << argv[0]
                << " [--sizes N[,N...]] [--warmups N] [--repetitions N]"
                   " [--blocks N[,N...]] [--simd-blocks N[,N...]]"
                   " [--avx2] [--no-simd] [--csv PATH] [--json PATH]\n"
                << "Default matrix sizes: 64,128; SIMD candidates require the "
                   "explicit --avx2 capability declaration.\n";
            return 0;
        }
        if (argument == "--avx2")
        {
            avx2Available = true;
            continue;
        }
        if (argument == "--no-simd")
        {
            options.includeSimd = false;
            continue;
        }
        if (index + 1 >= argc)
        {
            throw std::invalid_argument("Missing value for " + argument + ".");
        }
        const std::string value = argv[++index];
        if (argument == "--sizes")
        {
            sizes = parseList(value, "Matrix size");
        }
        else if (argument == "--warmups")
        {
            options.warmupIterations = parseSize(value, "Warm-up count", true);
        }
        else if (argument == "--repetitions")
        {
            options.measuredIterations =
                parseSize(value, "Repetition count", false);
        }
        else if (argument == "--blocks")
        {
            options.blockedTileSizes = parseList(value, "Blocked tile size");
        }
        else if (argument == "--simd-blocks")
        {
            options.simdTileSizes = parseList(value, "SIMD tile size");
        }
        else if (argument == "--csv")
        {
            csvPath = value;
        }
        else if (argument == "--json")
        {
            jsonPath = value;
        }
        else
        {
            throw std::invalid_argument("Unknown option: " + argument);
        }
    }

    cachesense::profiling::BenchmarkReport report;
    bool allCorrect = true;
    for (std::size_t shapeIndex = 0; shapeIndex < sizes.size(); ++shapeIndex)
    {
        const std::size_t size = sizes[shapeIndex];
        const std::size_t firstRecordIndex = report.records.size();
        const Matrix a = makeInputMatrix(size, size, 1 + shapeIndex);
        const Matrix b = makeInputMatrix(size, size, 7 + shapeIndex);
        const auto tuned = cachesense::ir::autotuneGemm(
            a, b, cachesense::ir::SelectionPolicy{},
            cachesense::ir::HardwareCapabilities{avx2Available}, options);
        const MatMulShape shape{size, size, size};
        const long double flops =
            2.0L * static_cast<long double>(size) *
            static_cast<long double>(size) * static_cast<long double>(size);

        std::cout << "\n" << size << " x " << size
                  << " candidate comparison\n"
                  << std::left << std::setw(20) << "Candidate"
                  << std::right << std::setw(14) << "Median ms"
                  << std::setw(14) << "Min ms"
                  << std::setw(14) << "Mean ms"
                  << std::setw(14) << "StdDev ms"
                  << std::setw(14) << "Correctness" << '\n'
                  << std::string(90, '-') << '\n';

        for (const CandidateEvaluation& evaluation :
             tuned.candidateEvaluations)
        {
            const std::string status =
                !evaluation.supported
                    ? "UNSUPPORTED"
                    : evaluation.correctnessPassed ? "PASS" : "FAIL";
            std::cout << std::left << std::setw(20)
                      << candidateName(evaluation.candidate) << std::right;
            if (evaluation.latency.has_value())
            {
                const auto& latency = *evaluation.latency;
                std::cout << std::fixed << std::setprecision(4)
                          << std::setw(14) << latency.medianMilliseconds
                          << std::setw(14) << latency.minimumMilliseconds
                          << std::setw(14) << latency.meanMilliseconds
                          << std::setw(14)
                          << latency.standardDeviationMilliseconds;
            }
            else
            {
                std::cout << std::setw(14) << "-"
                          << std::setw(14) << "-"
                          << std::setw(14) << "-"
                          << std::setw(14) << "-";
            }
            std::cout << std::setw(14) << status << '\n';
            if (evaluation.supported && !evaluation.correctnessPassed)
            {
                allCorrect = false;
            }
            if (!evaluation.supported || !evaluation.latency.has_value())
            {
                continue;
            }

            const cachesense::profiling::LatencyStatistics latency =
                *evaluation.latency;
            const std::optional<std::size_t> blockSize =
                evaluation.candidate.backend == GemmBackend::Naive
                    ? std::nullopt
                    : std::optional<std::size_t>(
                          evaluation.candidate.tileSize);
            const long double gflops =
                latency.medianMilliseconds > 0.0
                    ? flops /
                          (static_cast<long double>(
                               latency.medianMilliseconds) *
                           1.0e6L)
                    : 0.0L;
            report.records.push_back(BenchmarkRecord{
                shape,
                cachesense::ir::backendName(evaluation.candidate.backend),
                blockSize,
                options.warmupIterations,
                options.measuredIterations,
                latency,
                flops,
                gflops,
                0.0,
                evaluation.correctnessPassed});
        }
        std::cout << "Selected: " << candidateName(KernelCandidate{
                          tuned.selectedKernel.backend,
                          tuned.selectedKernel.blockSize})
                  << "\nReason: " << tuned.selectionExplanation << '\n';

        const auto baseline = std::find_if(
            report.records.begin() +
                static_cast<std::ptrdiff_t>(firstRecordIndex),
            report.records.end(),
            [](const BenchmarkRecord& record) {
                return record.kernelName == "Naive" &&
                       record.latency.medianMilliseconds > 0.0;
            });
        if (baseline != report.records.end())
        {
            for (auto record = baseline; record != report.records.end(); ++record)
            {
                if (record->latency.medianMilliseconds > 0.0 &&
                    record->correctnessPassed)
                {
                    record->speedupVsNaive =
                        cachesense::profiling::calculateSpeedup(
                            baseline->latency.medianMilliseconds,
                            record->latency.medianMilliseconds);
                }
            }
        }
    }

    writeFile(csvPath, cachesense::profiling::serializeCsv(report));
    writeFile(jsonPath, cachesense::profiling::serializeJson(report));
    std::cout << "\nCSV report: " << csvPath << "\nJSON report: " << jsonPath
              << '\n';
    return allCorrect ? 0 : 1;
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
        std::cerr << "Autotuner benchmark failed: " << error.what() << '\n';
        return 1;
    }
}

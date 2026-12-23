#include "gemm.h"

#include "ir/cache_geometry.h"
#include "ir/tile_optimizer.h"

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
constexpr int warmupRuns = 3;
constexpr int measuredRuns = 10;

std::size_t parseSize(const char* text, const char* name)
{
    if (text == nullptr || *text == '\0')
    {
        throw std::runtime_error(
            std::string(name) + " must be a positive integer.");
    }

    std::size_t result = 0;
    for (const char* digit = text; *digit != '\0'; ++digit)
    {
        if (*digit < '0' || *digit > '9')
        {
            throw std::runtime_error(
                std::string(name) + " must be a positive integer.");
        }
        const std::size_t value = static_cast<std::size_t>(*digit - '0');
        if (result >
            (std::numeric_limits<std::size_t>::max() - value) / 10)
        {
            throw std::runtime_error(std::string(name) + " is too large.");
        }
        result = result * 10 + value;
    }
    if (result == 0)
    {
        throw std::runtime_error(
            std::string(name) + " must be a positive integer.");
    }
    return result;
}

Matrix makeMatrix(std::size_t rows, std::size_t columns, int seed)
{
    Matrix matrix(rows, std::vector<double>(columns));
    for (std::size_t row = 0; row < rows; ++row)
    {
        for (std::size_t column = 0; column < columns; ++column)
        {
            matrix[row][column] =
                static_cast<double>(static_cast<int>(
                    (row * 3 + column * 5 + seed) % 11) - 5);
        }
    }
    return matrix;
}

double median(std::vector<double> values)
{
    std::sort(values.begin(), values.end());
    const std::size_t middle = values.size() / 2;
    return (values[middle - 1] + values[middle]) / 2.0;
}

template <typename Function>
double measureMedian(Function function)
{
    for (int run = 0; run < warmupRuns; ++run)
    {
        const Matrix result = function();
        if (result.empty() || result.back().empty())
        {
            throw std::runtime_error("GEMM returned an empty output.");
        }
    }

    std::vector<double> times;
    times.reserve(measuredRuns);
    volatile double resultSink = 0.0;
    for (int run = 0; run < measuredRuns; ++run)
    {
        const auto start = std::chrono::steady_clock::now();
        const Matrix result = function();
        const auto end = std::chrono::steady_clock::now();
        resultSink = result.back().back();
        times.push_back(
            std::chrono::duration<double, std::milli>(end - start).count());
    }
    return median(std::move(times));
}
}

int main(int argc, char** argv)
{
    if (argc != 4 && argc != 5)
    {
        std::cerr << "Usage: tile_optimizer_benchmark "
                     "<L1-data-bytes> <L2-bytes> <cache-line-bytes> "
                     "[source-label]\n"
                  << "Cache geometry must be explicitly supplied; no hardware "
                     "specifications are assumed.\n";
        return 2;
    }

    try
    {
        const std::string source =
            argc == 5 ? argv[4] : "command-line input";
        const cachesense::ir::CacheGeometry cacheGeometry{
            parseSize(argv[1], "L1 capacity"),
            parseSize(argv[2], "L2 capacity"),
            parseSize(argv[3], "Cache line size"),
            std::nullopt,
            source};
        cachesense::ir::validateCacheGeometry(cacheGeometry);

        const std::vector<std::size_t> sizes = {128, 256, 512};
        const std::vector<std::size_t> fixedTiles = {16, 32, 64, 128};
        const cachesense::ir::TileCandidatePolicy tilePolicy;

        std::cout << "Cache geometry source: " << cacheGeometry.source << '\n'
                  << "Configured L1/L2/line bytes: "
                  << cacheGeometry.l1DataCapacityBytes << '/'
                  << cacheGeometry.l2CapacityBytes << '/'
                  << cacheGeometry.cacheLineSizeBytes << "\n\n";
        std::cout << std::left << std::setw(12) << "Matrix Size"
                  << std::setw(22) << "Configuration"
                  << std::right << std::setw(20) << "Median Time (ms)"
                  << '\n'
                  << std::string(54, '-') << '\n';

        for (const std::size_t size : sizes)
        {
            const Matrix a = makeMatrix(size, size, 1);
            const Matrix b = makeMatrix(size, size, 5);
            for (const std::size_t tileSize : fixedTiles)
            {
                const double time = measureMedian([&] {
                    return gemm_blocked(a, b, tileSize);
                });
                std::cout << std::left << std::setw(12) << size
                          << std::setw(22)
                          << ("Fixed " + std::to_string(tileSize))
                          << std::right << std::fixed << std::setprecision(3)
                          << std::setw(20) << time << '\n';
            }

            const cachesense::ir::TileSelection selection =
                cachesense::ir::selectCacheAwareTile(
                    size, size, size, cacheGeometry, tilePolicy);
            const double selectedTime = measureMedian([&] {
                return gemm_blocked(a, b, selection.tileSize);
            });
            std::cout << std::left << std::setw(12) << size
                      << std::setw(22)
                      << ("Cache-selected " +
                          std::to_string(selection.tileSize))
                      << std::right << std::fixed << std::setprecision(3)
                      << std::setw(20) << selectedTime << '\n';
        }
    }
    catch (const std::exception& error)
    {
        std::cerr << "Benchmark configuration or execution failed: "
                  << error.what() << '\n';
        return 1;
    }
    return 0;
}

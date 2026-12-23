#include "gemm.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

namespace
{
constexpr int warmupRuns = 3;
constexpr int measuredRuns = 10;
const std::vector<std::size_t> blockSizes = {16, 32, 64, 128};

Matrix makeMatrix(std::size_t rows, std::size_t columns, int seed)
{
    Matrix matrix(rows, std::vector<double>(columns));
    for (std::size_t row = 0; row < rows; ++row)
    {
        for (std::size_t column = 0; column < columns; ++column)
        {
            const int value = static_cast<int>(
                (row * 3 + column * 5 + static_cast<std::size_t>(seed)) % 11) - 5;
            matrix[row][column] = static_cast<double>(value);
        }
    }
    return matrix;
}

std::vector<std::vector<long double>> referenceGemm(
    const Matrix& a,
    const Matrix& b)
{
    const std::size_t rows = a.size();
    const std::size_t columns = b.front().size();
    const std::size_t innerSize = b.size();
    std::vector<std::vector<long double>> reference(
        rows, std::vector<long double>(columns, 0.0L));

    for (std::size_t row = 0; row < rows; ++row)
    {
        for (std::size_t column = 0; column < columns; ++column)
        {
            for (std::size_t inner = 0; inner < innerSize; ++inner)
            {
                reference[row][column] +=
                    static_cast<long double>(a[row][inner]) * b[inner][column];
            }
        }
    }
    return reference;
}

bool matchesReference(
    const Matrix& result,
    const std::vector<std::vector<long double>>& reference)
{
    constexpr long double tolerance = 1.0e-9L;
    if (result.size() != reference.size())
    {
        return false;
    }

    for (std::size_t row = 0; row < result.size(); ++row)
    {
        if (result[row].size() != reference[row].size())
        {
            return false;
        }
        for (std::size_t column = 0; column < result[row].size(); ++column)
        {
            const long double expected = reference[row][column];
            const long double actual = result[row][column];
            const long double allowedError =
                tolerance * std::max(1.0L, std::fabs(expected));
            if (!std::isfinite(result[row][column]) ||
                std::fabs(actual - expected) > allowedError)
            {
                return false;
            }
        }
    }
    return true;
}

double median(std::vector<double> values)
{
    std::sort(values.begin(), values.end());
    const std::size_t middle = values.size() / 2;
    return (values[middle - 1] + values[middle]) / 2.0;
}

template <typename GemmFunction>
bool checkCorrectness(
    const std::string& label,
    const Matrix& a,
    const Matrix& b,
    const std::vector<std::vector<long double>>& reference,
    GemmFunction gemmFunction)
{
    const bool correct = matchesReference(gemmFunction(a, b), reference);
    std::cout << "Correctness " << label << ": "
              << (correct ? "PASS" : "FAIL") << '\n';
    return correct;
}

template <typename GemmFunction>
void benchmarkConfiguration(
    std::size_t size,
    const std::string& configuration,
    const Matrix& a,
    const Matrix& b,
    const std::vector<std::vector<long double>>& reference,
    GemmFunction gemmFunction,
    bool& allCorrect)
{
    volatile double resultSink = 0.0;
    for (int run = 0; run < warmupRuns; ++run)
    {
        const Matrix warmupResult = gemmFunction(a, b);
        resultSink = warmupResult.back().back();
    }

    std::vector<double> elapsedTimes;
    elapsedTimes.reserve(measuredRuns);
    Matrix lastResult;
    for (int run = 0; run < measuredRuns; ++run)
    {
        const auto start = std::chrono::steady_clock::now();
        Matrix result = gemmFunction(a, b);
        const auto end = std::chrono::steady_clock::now();

        elapsedTimes.push_back(
            std::chrono::duration<double, std::milli>(end - start).count());
        resultSink = result.back().back();
        if (run == measuredRuns - 1)
        {
            lastResult = std::move(result);
        }
    }

    const double medianMilliseconds = median(elapsedTimes);
    const double operations =
        2.0 * static_cast<double>(size) * size * size;
    const double gflops =
        operations / (medianMilliseconds / 1000.0) / 1.0e9;
    const bool correct = matchesReference(lastResult, reference);
    allCorrect = allCorrect && correct;

    std::cout << std::left << std::setw(12) << size
              << std::setw(18) << configuration
              << std::right << std::fixed << std::setprecision(3)
              << std::setw(18) << medianMilliseconds
              << std::setw(12) << gflops
              << std::setw(14) << (correct ? "PASS" : "FAIL") << '\n';
}
}

int main()
{
    const std::vector<std::size_t> sizes = {64, 128, 256, 512, 1024};
    bool allCorrect = true;

    const Matrix squareA = makeMatrix(45, 45, 0);
    const Matrix squareB = makeMatrix(45, 45, 4);
    const auto squareReference = referenceGemm(squareA, squareB);
    allCorrect = checkCorrectness(
        "square 45x45 (non-multiple edges)",
        squareA,
        squareB,
        squareReference,
        gemm_naive) && allCorrect;
    for (const std::size_t blockSize : blockSizes)
    {
        allCorrect = checkCorrectness(
            "square 45x45, block " + std::to_string(blockSize),
            squareA,
            squareB,
            squareReference,
            [blockSize](const Matrix& a, const Matrix& b) {
                return gemm_blocked(a, b, blockSize);
            }) && allCorrect;
    }
    allCorrect = checkCorrectness(
        "square 45x45, SIMD",
        squareA,
        squareB,
        squareReference,
        [](const Matrix& a, const Matrix& b) {
            return gemm_simd(a, b);
        }) && allCorrect;

    const Matrix rectangularA = makeMatrix(19, 23, 1);
    const Matrix rectangularB = makeMatrix(23, 37, 6);
    const auto rectangularReference = referenceGemm(rectangularA, rectangularB);
    allCorrect = checkCorrectness(
        "rectangular 19x23x37",
        rectangularA,
        rectangularB,
        rectangularReference,
        gemm_naive) && allCorrect;
    for (const std::size_t blockSize : blockSizes)
    {
        allCorrect = checkCorrectness(
            "rectangular 19x23x37, block " + std::to_string(blockSize),
            rectangularA,
            rectangularB,
            rectangularReference,
            [blockSize](const Matrix& a, const Matrix& b) {
                return gemm_blocked(a, b, blockSize);
            }) && allCorrect;
    }
    allCorrect = checkCorrectness(
        "rectangular 19x23x37, SIMD",
        rectangularA,
        rectangularB,
        rectangularReference,
        [](const Matrix& a, const Matrix& b) {
            return gemm_simd(a, b);
        }) && allCorrect;

    std::cout << "\n" << std::left << std::setw(12) << "Matrix Size"
              << std::setw(18) << "Configuration"
              << std::right << std::setw(18) << "Median Time (ms)"
              << std::setw(12) << "GFLOPS"
              << std::setw(14) << "Correctness" << '\n';
    std::cout << std::string(74, '-') << '\n';

    for (const std::size_t size : sizes)
    {
        const Matrix a = makeMatrix(size, size, 0);
        const Matrix b = makeMatrix(size, size, 4);
        const auto reference = referenceGemm(a, b);

        benchmarkConfiguration(
            size, "Naive", a, b, reference, gemm_naive, allCorrect);
        for (const std::size_t blockSize : blockSizes)
        {
            benchmarkConfiguration(
                size,
                "Blocked " + std::to_string(blockSize),
                a,
                b,
                reference,
                [blockSize](const Matrix& left, const Matrix& right) {
                    return gemm_blocked(left, right, blockSize);
                },
                allCorrect);
        }
        benchmarkConfiguration(
            size,
            "SIMD",
            a,
            b,
            reference,
            [](const Matrix& left, const Matrix& right) {
                return gemm_simd(left, right);
            },
            allCorrect);
    }

    return allCorrect ? 0 : 1;
}

#include "gemm_typed.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace
{
template <typename MatrixType>
std::size_t columnCount(const MatrixType& matrix, const char* name)
{
    if (matrix.empty() || matrix.front().empty())
    {
        throw std::invalid_argument(
            std::string(name) + " must have at least one row and one column.");
    }
    const std::size_t columns = matrix.front().size();
    for (const auto& row : matrix)
    {
        if (row.size() != columns)
        {
            throw std::invalid_argument(
                std::string(name) + " must be rectangular.");
        }
    }
    return columns;
}

template <typename MatrixA, typename MatrixB>
void validateGemmInputs(const MatrixA& a, const MatrixB& b)
{
    if (columnCount(a, "A") != b.size())
    {
        throw std::invalid_argument("A's column count must match B's row count.");
    }
    columnCount(b, "B");
}

void validateBlockSize(std::size_t blockSize)
{
    if (blockSize == 0)
    {
        throw std::invalid_argument("Block size must be greater than zero.");
    }
}

std::int32_t checkedAccumulatorAdd(std::int32_t current, std::int64_t product)
{
    const std::int64_t next = static_cast<std::int64_t>(current) + product;
    if (next < std::numeric_limits<std::int32_t>::min() ||
        next > std::numeric_limits<std::int32_t>::max())
    {
        throw std::overflow_error(
            "INT8 GEMM accumulator exceeded the INT32 range.");
    }
    return static_cast<std::int32_t>(next);
}

template <typename Function>
Int32Matrix int8Accumulate(
    const Int8Matrix& a,
    const Int8Matrix& b,
    const Int8Quantization& quantization,
    Function&& visit)
{
    validateGemmInputs(a, b);
    validateInt8Quantization(quantization);
    const std::size_t m = a.size();
    const std::size_t n = b.front().size();
    const std::size_t k = a.front().size();
    Int32Matrix output(m, std::vector<std::int32_t>(n, 0));
    visit(m, n, k, [&](std::size_t row, std::size_t inner, std::size_t column) {
        const std::int64_t left =
            static_cast<std::int32_t>(a[row][inner]) -
            quantization.zeroPointA;
        const std::int64_t right =
            static_cast<std::int32_t>(b[inner][column]) -
            quantization.zeroPointB;
        output[row][column] = checkedAccumulatorAdd(
            output[row][column], left * right);
    });
    return output;
}

template <typename MatrixType>
void validateRectangular(const MatrixType& matrix, const char* name)
{
    columnCount(matrix, name);
}

std::int8_t requantizeOne(
    std::int32_t value,
    const Int8Quantization& inputQuantization,
    const Int8Requantization& outputQuantization)
{
    const long double scaled =
        static_cast<long double>(value) *
        static_cast<long double>(inputQuantization.scaleA) *
        static_cast<long double>(inputQuantization.scaleB) /
        static_cast<long double>(outputQuantization.outputScale);
    if (!std::isfinite(scaled))
    {
        return scaled < 0.0L
            ? std::numeric_limits<std::int8_t>::min()
            : std::numeric_limits<std::int8_t>::max();
    }

    const long double rounded =
        std::round(scaled) +
        static_cast<long double>(outputQuantization.outputZeroPoint);
    if (rounded <=
        static_cast<long double>(std::numeric_limits<std::int8_t>::min()))
    {
        return std::numeric_limits<std::int8_t>::min();
    }
    if (rounded >=
        static_cast<long double>(std::numeric_limits<std::int8_t>::max()))
    {
        return std::numeric_limits<std::int8_t>::max();
    }
    return static_cast<std::int8_t>(rounded);
}
}

void validateInt8Quantization(const Int8Quantization& quantization)
{
    if (!std::isfinite(quantization.scaleA) || quantization.scaleA <= 0.0 ||
        !std::isfinite(quantization.scaleB) || quantization.scaleB <= 0.0)
    {
        throw std::invalid_argument(
            "INT8 input quantization scales must be finite and positive.");
    }
    if (quantization.zeroPointA < -128 || quantization.zeroPointA > 127 ||
        quantization.zeroPointB < -128 || quantization.zeroPointB > 127)
    {
        throw std::invalid_argument(
            "INT8 input zero points must be in [-128, 127].");
    }
}

void validateInt8Requantization(const Int8Requantization& requantization)
{
    if (!std::isfinite(requantization.outputScale) ||
        requantization.outputScale <= 0.0)
    {
        throw std::invalid_argument(
            "INT8 output quantization scale must be finite and positive.");
    }
    if (requantization.outputZeroPoint < -128 ||
        requantization.outputZeroPoint > 127)
    {
        throw std::invalid_argument(
            "INT8 output zero point must be in [-128, 127].");
    }
}

FloatMatrix gemm_fp32_naive(const FloatMatrix& a, const FloatMatrix& b)
{
    validateGemmInputs(a, b);
    const std::size_t m = a.size();
    const std::size_t n = b.front().size();
    const std::size_t k = a.front().size();
    FloatMatrix output(m, std::vector<float>(n, 0.0F));
    for (std::size_t row = 0; row < m; ++row)
    {
        for (std::size_t column = 0; column < n; ++column)
        {
            for (std::size_t inner = 0; inner < k; ++inner)
            {
                output[row][column] += a[row][inner] * b[inner][column];
            }
        }
    }
    return output;
}

FloatMatrix gemm_fp32_blocked(
    const FloatMatrix& a,
    const FloatMatrix& b,
    std::size_t blockSize)
{
    validateGemmInputs(a, b);
    validateBlockSize(blockSize);
    const std::size_t m = a.size();
    const std::size_t n = b.front().size();
    const std::size_t k = a.front().size();
    FloatMatrix output(m, std::vector<float>(n, 0.0F));
    for (std::size_t rowBlock = 0; rowBlock < m;)
    {
        const std::size_t rowEnd =
            rowBlock + std::min(blockSize, m - rowBlock);
        for (std::size_t innerBlock = 0; innerBlock < k;)
        {
            const std::size_t innerEnd =
                innerBlock + std::min(blockSize, k - innerBlock);
            for (std::size_t columnBlock = 0; columnBlock < n;)
            {
                const std::size_t columnEnd =
                    columnBlock + std::min(blockSize, n - columnBlock);
                for (std::size_t row = rowBlock; row < rowEnd; ++row)
                {
                    for (std::size_t inner = innerBlock; inner < innerEnd; ++inner)
                    {
                        const float value = a[row][inner];
                        for (std::size_t column = columnBlock;
                             column < columnEnd; ++column)
                        {
                            output[row][column] +=
                                value * b[inner][column];
                        }
                    }
                }
                columnBlock = columnEnd;
            }
            innerBlock = innerEnd;
        }
        rowBlock = rowEnd;
    }
    return output;
}

Int32Matrix gemm_int8_accumulate_naive(
    const Int8Matrix& a,
    const Int8Matrix& b,
    const Int8Quantization& quantization)
{
    return int8Accumulate(
        a, b, quantization,
        [](std::size_t m, std::size_t n, std::size_t k, const auto& update) {
            for (std::size_t row = 0; row < m; ++row)
            {
                for (std::size_t column = 0; column < n; ++column)
                {
                    for (std::size_t inner = 0; inner < k; ++inner)
                    {
                        update(row, inner, column);
                    }
                }
            }
        });
}

Int32Matrix gemm_int8_accumulate_blocked(
    const Int8Matrix& a,
    const Int8Matrix& b,
    const Int8Quantization& quantization,
    std::size_t blockSize)
{
    validateBlockSize(blockSize);
    return int8Accumulate(
        a, b, quantization,
        [blockSize](std::size_t m, std::size_t n, std::size_t k,
                    const auto& update) {
            for (std::size_t rowBlock = 0; rowBlock < m;)
            {
                const std::size_t rowEnd =
                    rowBlock + std::min(blockSize, m - rowBlock);
                for (std::size_t innerBlock = 0; innerBlock < k;)
                {
                    const std::size_t innerEnd =
                        innerBlock + std::min(blockSize, k - innerBlock);
                    for (std::size_t columnBlock = 0; columnBlock < n;)
                    {
                        const std::size_t columnEnd =
                            columnBlock + std::min(blockSize, n - columnBlock);
                        for (std::size_t row = rowBlock; row < rowEnd; ++row)
                        {
                            for (std::size_t inner = innerBlock;
                                 inner < innerEnd; ++inner)
                            {
                                for (std::size_t column = columnBlock;
                                     column < columnEnd; ++column)
                                {
                                    update(row, inner, column);
                                }
                            }
                        }
                        columnBlock = columnEnd;
                    }
                    innerBlock = innerEnd;
                }
                rowBlock = rowEnd;
            }
        });
}

Int8Matrix gemm_int8_requantize(
    const Int32Matrix& accumulator,
    const Int8Quantization& inputQuantization,
    const Int8Requantization& outputQuantization)
{
    validateRectangular(accumulator, "Accumulator");
    validateInt8Quantization(inputQuantization);
    validateInt8Requantization(outputQuantization);
    Int8Matrix output(
        accumulator.size(),
        std::vector<std::int8_t>(accumulator.front().size()));
    for (std::size_t row = 0; row < accumulator.size(); ++row)
    {
        for (std::size_t column = 0; column < accumulator[row].size(); ++column)
        {
            output[row][column] = requantizeOne(
                accumulator[row][column], inputQuantization,
                outputQuantization);
        }
    }
    return output;
}

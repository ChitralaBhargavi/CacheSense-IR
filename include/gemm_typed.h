#ifndef CACHESENSE_TYPED_GEMM_H
#define CACHESENSE_TYPED_GEMM_H

#include <cstddef>
#include <cstdint>
#include <vector>

using FloatMatrix = std::vector<std::vector<float>>;
using Int8Matrix = std::vector<std::vector<std::int8_t>>;
using Int32Matrix = std::vector<std::vector<std::int32_t>>;

struct Int8Quantization
{
    double scaleA = 1.0;
    std::int32_t zeroPointA = 0;
    double scaleB = 1.0;
    std::int32_t zeroPointB = 0;
};

struct Int8Requantization
{
    double outputScale = 1.0;
    std::int32_t outputZeroPoint = 0;
};

void validateInt8Quantization(const Int8Quantization& quantization);
void validateInt8Requantization(const Int8Requantization& requantization);

FloatMatrix gemm_fp32_naive(const FloatMatrix& a, const FloatMatrix& b);
FloatMatrix gemm_fp32_blocked(
    const FloatMatrix& a,
    const FloatMatrix& b,
    std::size_t blockSize);

Int32Matrix gemm_int8_accumulate_naive(
    const Int8Matrix& a,
    const Int8Matrix& b,
    const Int8Quantization& quantization);
Int32Matrix gemm_int8_accumulate_blocked(
    const Int8Matrix& a,
    const Int8Matrix& b,
    const Int8Quantization& quantization,
    std::size_t blockSize);
Int8Matrix gemm_int8_requantize(
    const Int32Matrix& accumulator,
    const Int8Quantization& inputQuantization,
    const Int8Requantization& outputQuantization);

#endif

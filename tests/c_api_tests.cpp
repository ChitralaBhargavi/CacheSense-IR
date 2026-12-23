#include "gemm_c_api.h"

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
void check(bool condition, const std::string& message)
{
    if (!condition)
    {
        throw std::runtime_error("CHECK failed: " + message);
    }
}

void testFp32Functions()
{
    const float a[] = {1, 2, 3, 4, 5, 6};
    const float b[] = {7, 8, 9, 10, 11, 12};
    float naive[4] = {};
    float blocked[4] = {};
    check(cachesense_gemm_fp32_naive(a, b, naive, 2, 2, 3) ==
              CACHESENSE_GEMM_SUCCESS,
          "FP32 naive C ABI succeeds");
    check(cachesense_gemm_fp32_blocked(a, b, blocked, 2, 2, 3, 2) ==
              CACHESENSE_GEMM_SUCCESS,
          "FP32 blocked C ABI succeeds");
    check(std::vector<float>(naive, naive + 4) ==
              std::vector<float>({58, 64, 139, 154}) &&
              std::vector<float>(blocked, blocked + 4) ==
                  std::vector<float>({58, 64, 139, 154}),
          "FP32 C ABI output layout is row-major");
    check(cachesense_gemm_fp32_blocked(a, b, blocked, 2, 2, 3, 0) ==
              CACHESENSE_GEMM_INVALID_ARGUMENT,
          "FP32 zero tile is rejected");
    check(cachesense_gemm_fp32_naive(nullptr, b, blocked, 2, 2, 3) ==
              CACHESENSE_GEMM_INVALID_ARGUMENT,
          "FP32 null input is rejected");
    check(cachesense_gemm_fp32_naive(a, b, blocked, 0, 2, 3) ==
              CACHESENSE_GEMM_INVALID_ARGUMENT,
          "FP32 zero dimension is rejected");
}

void testInt8Functions()
{
    const std::int8_t a[] = {3, 4};
    const std::int8_t b[] = {5, 7};
    std::int32_t accumulator = 0;
    check(cachesense_gemm_int8_accumulate(
              a, b, &accumulator, 1, 1, 2, 2,
              0.5, 2, 0.25, 1) == CACHESENSE_GEMM_SUCCESS,
          "INT8 C ABI accumulation succeeds");
    check(accumulator == 16,
          "INT8 C ABI output uses centered INT32 accumulation");

    const std::int32_t values[] = {-1000, -1, 1, 1000};
    std::int8_t requantized[4] = {};
    check(cachesense_gemm_int8_requantize(
              values, requantized, 2, 2,
              1.0, 0, 1.0, 0, 2.0, 10) == CACHESENSE_GEMM_SUCCESS,
          "INT8 requantization C ABI succeeds");
    check(std::vector<std::int8_t>(requantized, requantized + 4) ==
              std::vector<std::int8_t>({-128, 9, 11, 127}),
          "INT8 C ABI requantization rounds and saturates");

    check(cachesense_gemm_int8_accumulate(
              a, b, &accumulator, 1, 1, 2, 2,
              0.0, 0, 1.0, 0) == CACHESENSE_GEMM_INVALID_ARGUMENT,
          "invalid scale is rejected");
    check(cachesense_gemm_int8_accumulate(
              nullptr, b, &accumulator, 1, 1, 2, 2,
              1.0, 0, 1.0, 0) == CACHESENSE_GEMM_INVALID_ARGUMENT,
          "null INT8 input is rejected");
    check(cachesense_gemm_int8_accumulate(
              a, b, &accumulator, 0, 1, 2, 2,
              1.0, 0, 1.0, 0) == CACHESENSE_GEMM_INVALID_ARGUMENT,
          "zero INT8 dimension is rejected");
    check(cachesense_gemm_int8_accumulate(
              a, b, &accumulator, 1, 1, 2, 0,
              1.0, 0, 1.0, 0) == CACHESENSE_GEMM_INVALID_ARGUMENT,
          "zero INT8 block is rejected");
    check(cachesense_gemm_int8_accumulate(
              a, b, &accumulator, 1, 1, 2, 2,
              1.0, 128, 1.0, 0) == CACHESENSE_GEMM_INVALID_ARGUMENT,
          "out-of-range INT8 zero point is rejected");
    check(cachesense_gemm_int8_requantize(
              values, nullptr, 2, 2,
              1.0, 0, 1.0, 0, 1.0, 0) ==
              CACHESENSE_GEMM_INVALID_ARGUMENT,
          "null requantized output is rejected");
    check(cachesense_gemm_int8_requantize(
              values, requantized, 2, 2,
              1.0, 0, 1.0, 0, -1.0, 0) ==
              CACHESENSE_GEMM_INVALID_ARGUMENT,
          "invalid output scale is rejected");

    const std::size_t k = 133145;
    std::vector<std::int8_t> largeA(k, 127);
    std::vector<std::int8_t> largeB(k, 127);
    std::int32_t overflowOutput = 0;
    check(cachesense_gemm_int8_accumulate(
              largeA.data(), largeB.data(), &overflowOutput, 1, 1, k, 1024,
              1.0, 0, 1.0, 0) == CACHESENSE_GEMM_OVERFLOW,
          "INT8 C ABI reports INT32 accumulator overflow distinctly");
    const char* error = cachesense_gemm_last_error();
    check(error != nullptr &&
              std::string(error).find("INT32 range") != std::string::npos,
          "overflow C ABI provides a diagnostic");
}

void testConvolutionFunctions()
{
    const float input[] = {1, 2, 3, 4};
    const float weights[] = {2};
    const float bias[] = {1};
    float output[4] = {};
    check(cachesense_conv2d_fp32_blocked(
              input, weights, bias, output,
              1, 1, 2, 2, 1, 1, 1, 1, 1, 0, 0, 2) ==
              CACHESENSE_GEMM_SUCCESS,
          "FP32 Conv2D C ABI succeeds");
    check(std::vector<float>(output, output + 4) ==
              std::vector<float>({3, 5, 7, 9}),
          "FP32 Conv2D C ABI returns NCHW output with bias");
    check(cachesense_conv2d_fp32_blocked(
              input, weights, nullptr, output,
              1, 1, 2, 2, 1, 1, 1, 1, 1, 0, 0, 2) ==
              CACHESENSE_GEMM_SUCCESS &&
              std::vector<float>(output, output + 4) ==
                  std::vector<float>({2, 4, 6, 8}),
          "null bias means no bias");

    const std::int8_t quantizedInput[] = {2, 3, 4, 5};
    const std::int8_t quantizedWeights[] = {3};
    const std::int32_t quantizedBias[] = {1};
    std::int32_t accumulated[4] = {};
    check(cachesense_conv2d_int8_accumulate_blocked(
              quantizedInput, quantizedWeights, quantizedBias, accumulated,
              1, 1, 2, 2, 1, 1, 1, 1, 1, 0, 0, 2,
              0.5, 1, 0.25, 2) == CACHESENSE_GEMM_SUCCESS,
          "INT8 Conv2D C ABI succeeds");
    check(std::vector<std::int32_t>(accumulated, accumulated + 4) ==
              std::vector<std::int32_t>({2, 3, 4, 5}),
          "INT8 Conv2D applies zero points and INT32 bias");
    check(cachesense_conv2d_fp32_blocked(
              input, weights, nullptr, output,
              1, 1, 2, 2, 1, 1, 1, 0, 1, 0, 0, 2) ==
              CACHESENSE_GEMM_INVALID_ARGUMENT,
          "zero convolution stride is rejected");
    check(cachesense_conv2d_fp32_blocked(
              nullptr, weights, nullptr, output,
              1, 1, 2, 2, 1, 1, 1, 1, 1, 0, 0, 2) ==
              CACHESENSE_GEMM_INVALID_ARGUMENT,
          "null convolution input is rejected");
    check(cachesense_conv2d_int8_accumulate_blocked(
                  quantizedInput, quantizedWeights, nullptr, accumulated,
                  1, 1, 2, 2, 1, 1, 1, 1, 1, 0, 0, 2,
                  1.0, 128, 1.0, 0) == CACHESENSE_GEMM_INVALID_ARGUMENT,
              "invalid INT8 convolution zero point is rejected");
}
}

int main()
{
    try
    {
        testFp32Functions();
        testInt8Functions();
        testConvolutionFunctions();
        std::cout << "All typed C ABI tests passed.\n";
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}

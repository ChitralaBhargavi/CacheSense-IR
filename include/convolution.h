#ifndef CACHESENSE_CONVOLUTION_H
#define CACHESENSE_CONVOLUTION_H

#include "gemm_typed.h"

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

struct Conv2DShape
{
    std::size_t batch;
    std::size_t inputChannels;
    std::size_t inputHeight;
    std::size_t inputWidth;
    std::size_t outputChannels;
    std::size_t kernelHeight;
    std::size_t kernelWidth;
};

struct Conv2DParams
{
    Conv2DShape shape;
    std::size_t strideHeight = 1;
    std::size_t strideWidth = 1;
    std::size_t paddingHeight = 0;
    std::size_t paddingWidth = 0;
};

std::pair<std::size_t, std::size_t> conv2dOutputSpatialShape(
    const Conv2DParams& params);

std::vector<float> conv2d_fp32_naive(
    const std::vector<float>& input,
    const std::vector<float>& weights,
    const std::vector<float>& bias,
    const Conv2DParams& params);

std::vector<float> conv2d_fp32_blocked(
    const std::vector<float>& input,
    const std::vector<float>& weights,
    const std::vector<float>& bias,
    const Conv2DParams& params,
    std::size_t tileSize);

std::vector<std::int32_t> conv2d_int8_accumulate_naive(
    const std::vector<std::int8_t>& input,
    const std::vector<std::int8_t>& weights,
    const std::vector<std::int32_t>& bias,
    const Conv2DParams& params,
    const Int8Quantization& quantization);

std::vector<std::int32_t> conv2d_int8_accumulate_blocked(
    const std::vector<std::int8_t>& input,
    const std::vector<std::int8_t>& weights,
    const std::vector<std::int32_t>& bias,
    const Conv2DParams& params,
    const Int8Quantization& quantization,
    std::size_t tileSize);

std::vector<std::int8_t> conv2d_int8_requantize(
    const std::vector<std::int32_t>& accumulator,
    const Conv2DParams& params,
    const Int8Quantization& inputQuantization,
    const Int8Requantization& outputQuantization);

#endif

#include "convolution.h"
#include "ir/diagnostic.h"
#include "ir/graph.h"
#include "ir/lowering.h"
#include "ir/shape_inference.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
using namespace cachesense::ir;

void check(bool condition, const std::string& message)
{
    if (!condition)
    {
        throw std::runtime_error("CHECK failed: " + message);
    }
}

template <typename Function>
void expectException(Function function, const std::string& message)
{
    try
    {
        function();
    }
    catch (const std::exception&)
    {
        return;
    }
    throw std::runtime_error("Expected exception: " + message);
}

TensorDescriptor tensor(
    TensorId id,
    const std::vector<std::size_t>& shape,
    DataType type)
{
    return TensorDescriptor{
        id, shape, type, MemoryLayout::RowMajor,
        makeContiguousStrides(shape, MemoryLayout::RowMajor)};
}

ComputationalGraph makeConvGraph(
    DataType type,
    DataType outputType,
    const Conv2DAttributes& attributes,
    bool withBias)
{
    ComputationalGraph graph;
    graph.addTensor(tensor(1, {2, 2, 4, 5}, type));
    graph.addTensor(tensor(2, {3, 2, 3, 2}, type));
    if (withBias)
    {
        graph.addTensor(tensor(
            3, {3}, type == DataType::Float32 ? DataType::Float32
                                               : DataType::Int32));
    }
    graph.addTensor(tensor(4, {2, 3, 2, 4}, outputType));
    graph.addGraphInput(1);
    graph.addGraphInput(2);
    if (withBias)
    {
        graph.addGraphInput(3);
    }
    graph.addGraphOutput(4);
    graph.addOperator(OperatorNode{
        9,
        OperatorType::Conv2D,
        withBias ? std::vector<TensorId>{1, 2, 3}
                 : std::vector<TensorId>{1, 2},
        4,
        attributes});
    return graph;
}

bool closeVectors(
    const std::vector<float>& left,
    const std::vector<float>& right,
    float tolerance = 1.0e-5F)
{
    if (left.size() != right.size())
    {
        return false;
    }
    for (std::size_t index = 0; index < left.size(); ++index)
    {
        if (std::fabs(left[index] - right[index]) >
            tolerance * (1.0F + std::fabs(right[index])))
        {
            return false;
        }
    }
    return true;
}

void testFp32Kernels()
{
    const Conv2DParams oneByOne{
        Conv2DShape{1, 1, 2, 3, 1, 1, 1}, 1, 1, 0, 0};
    check(conv2dOutputSpatialShape(oneByOne) ==
              std::pair<std::size_t, std::size_t>{2, 3},
          "1x1 output dimensions");
    const auto oneByOneOutput = conv2d_fp32_naive(
        {1, 2, 3, 4, 5, 6}, {2}, {1}, oneByOne);
    check(oneByOneOutput == std::vector<float>({3, 5, 7, 9, 11, 13}),
          "1x1 convolution with bias");

    const Conv2DParams threeByThree{
        Conv2DShape{1, 1, 3, 3, 1, 3, 3}, 1, 1, 1, 1};
    const auto threeByThreeOutput = conv2d_fp32_naive(
        {1, 2, 3, 4, 5, 6, 7, 8, 9},
        std::vector<float>(9, 1.0F), {}, threeByThree);
    check(threeByThreeOutput ==
              std::vector<float>({12, 21, 16, 27, 45, 33, 24, 39, 28}),
          "3x3 same-padded convolution");

    const Conv2DParams multiChannel{
        Conv2DShape{2, 2, 4, 5, 3, 3, 2}, 2, 1, 1, 0};
    const auto spatial = conv2dOutputSpatialShape(multiChannel);
    check(spatial == std::pair<std::size_t, std::size_t>{2, 4},
          "stride and asymmetric spatial sizes use floor output formula");
    std::vector<float> input(2 * 2 * 4 * 5);
    std::vector<float> weights(3 * 2 * 3 * 2);
    std::vector<float> bias{0.25F, -0.5F, 1.0F};
    for (std::size_t index = 0; index < input.size(); ++index)
    {
        input[index] = static_cast<float>(static_cast<int>(index % 11) - 5) / 4.0F;
    }
    for (std::size_t index = 0; index < weights.size(); ++index)
    {
        weights[index] =
            static_cast<float>(static_cast<int>(index % 7) - 3) / 5.0F;
    }
    const auto reference =
        conv2d_fp32_naive(input, weights, bias, multiChannel);
    const auto tiled =
        conv2d_fp32_blocked(input, weights, bias, multiChannel, 3);
    check(reference.size() == 2 * 3 * 2 * 4,
          "multi-batch output element count");
    check(closeVectors(tiled, reference),
          "blocked im2col convolution matches scalar reference");
    expectException(
        [&] { conv2d_fp32_blocked(input, weights, bias, multiChannel, 0); },
        "zero tile size is invalid");
}

void testInt8Kernels()
{
    const Conv2DParams params{
        Conv2DShape{1, 1, 3, 3, 1, 3, 3}, 1, 1, 1, 1};
    const Int8Quantization quantization{0.5, 5, 0.25, 3};
    const std::vector<std::int8_t> input(9, 1);
    const std::vector<std::int8_t> weights(9, 1);
    const std::vector<std::int32_t> bias{1};
    const auto reference = conv2d_int8_accumulate_naive(
        input, weights, bias, params, quantization);
    const auto tiled = conv2d_int8_accumulate_blocked(
        input, weights, bias, params, quantization, 2);
    check(reference ==
              std::vector<std::int32_t>(
                  {33, 49, 33, 49, 73, 49, 33, 49, 33}),
          "asymmetric zero points, real-zero padding, and INT32 bias");
    check(tiled == reference,
          "blocked INT8 convolution matches scalar reference exactly");

    const Conv2DParams requantParams{
        Conv2DShape{1, 1, 1, 4, 1, 1, 1}, 1, 1, 0, 0};
    const auto requantized = conv2d_int8_requantize(
        {-1000, -1, 1, 1000}, requantParams,
        Int8Quantization{1.0, 0, 1.0, 0},
        Int8Requantization{2.0, 10});
    check(requantized == std::vector<std::int8_t>({-128, 9, 11, 127}),
          "INT8 output requantization ties and saturation");

    const std::size_t reduction = 133145;
    const Conv2DParams overflowParams{
        Conv2DShape{1, 1, 1, reduction, 1, 1, reduction}, 1, 1, 0, 0};
    expectException(
        [&] {
            conv2d_int8_accumulate_naive(
                std::vector<std::int8_t>(reduction, 127),
                std::vector<std::int8_t>(reduction, 127), {},
                overflowParams, Int8Quantization{});
        },
        "INT32 accumulation overflow is reported");
    expectException(
        [&] {
            conv2d_int8_accumulate_blocked(
                {1}, {1}, {std::numeric_limits<std::int32_t>::max()},
                Conv2DParams{
                    Conv2DShape{1, 1, 1, 1, 1, 1, 1}, 1, 1, 0, 0},
                Int8Quantization{}, 1);
        },
        "INT32 bias addition overflow is reported");
    const Conv2DParams cancellationParams{
        Conv2DShape{1, 1, 1, 2, 1, 1, 2}, 1, 1, 0, 0};
    const auto cancellationReference = conv2d_int8_accumulate_naive(
        {1, -1}, {1, 1}, {std::numeric_limits<std::int32_t>::max()},
        cancellationParams, Int8Quantization{});
    const auto cancellationTiled = conv2d_int8_accumulate_blocked(
        {1, -1}, {1, 1}, {std::numeric_limits<std::int32_t>::max()},
        cancellationParams, Int8Quantization{}, 1);
    check(cancellationReference == cancellationTiled &&
              cancellationReference.front() ==
                  std::numeric_limits<std::int32_t>::max(),
          "both INT8 algorithms accumulate products before adding bias");
}

void testInvalidInputs()
{
    expectException(
        [] {
            conv2dOutputSpatialShape(
                Conv2DParams{Conv2DShape{1, 1, 3, 3, 1, 3, 3}, 0, 1, 0, 0});
        },
        "zero stride is rejected");
    expectException(
        [] {
            conv2dOutputSpatialShape(Conv2DParams{
                Conv2DShape{
                    1, 1, 3, 3, 1, 1, 1},
                1, 1, std::numeric_limits<std::size_t>::max(), 0});
        },
        "padding overflow is rejected");
    expectException(
        [] {
            conv2d_fp32_naive(
                {}, {1}, {}, Conv2DParams{
                                  Conv2DShape{1, 1, 1, 1, 1, 1, 1},
                                  1, 1, 0, 0});
        },
        "short buffers are rejected");

    Conv2DAttributes attrs;
    ComputationalGraph mismatch;
    mismatch.addTensor(tensor(1, {1, 2, 3, 3}, DataType::Float32));
    mismatch.addTensor(tensor(2, {1, 1, 1, 1}, DataType::Float32));
    mismatch.addTensor(tensor(3, {1, 1, 3, 3}, DataType::Float32));
    mismatch.addGraphInput(1);
    mismatch.addGraphInput(2);
    mismatch.addGraphOutput(3);
    mismatch.addOperator(OperatorNode{
        1, OperatorType::Conv2D, {1, 2}, 3, attrs});
    expectException(
        [&] { mismatch.validate(); },
        "channel mismatch must fail IR validation");
}

void testIrLoweringAndTileSelection()
{
    Conv2DAttributes attrs;
    attrs.strideHeight = 2;
    attrs.strideWidth = 1;
    attrs.paddingHeight = 1;
    const auto graph = makeConvGraph(
        DataType::Float32, DataType::Float32, attrs, true);
    graph.validate();
    SelectionPolicy policy;
    policy.naiveMaxOperations = 0;
    policy.simdMinOperations = 1;
    policy.blockSize = 3;
    const auto lowered = lowerConv2D(
        graph, 9, policy, HardwareCapabilities{true});
    check(lowered.selection.backend == GemmBackend::Blocked &&
              lowered.selection.blockSize == 3,
          "Conv2D selection chooses blocked path without claiming SIMD");
    std::vector<float> input(2 * 2 * 4 * 5, 0.5F);
    std::vector<float> weights(3 * 2 * 3 * 2, 0.25F);
    const auto output =
        lowered.execute(input, weights, std::vector<float>{1, 2, 3});
    check(output.size() == 2 * 3 * 2 * 4,
          "lowered Conv2D executes with optional bias");

    const LoweredConv2D cacheTuned = lowerConv2D(
        graph, 9, policy, HardwareCapabilities{false},
        CacheGeometry{65536, 1048576, 64, {}, "unit test"});
    check(cacheTuned.tileSelection.has_value() &&
              cacheTuned.selection.blockSize ==
                  cacheTuned.tileSelection->tileSize,
          "cache-aware Conv2D tile reaches executable lowering");

    Conv2DAttributes quantized;
    quantized.inputScale = 0.5;
    quantized.inputZeroPoint = 2;
    quantized.weightScale = 0.25;
    quantized.weightZeroPoint = -1;
    quantized.strideHeight = 2;
    quantized.strideWidth = 1;
    quantized.paddingHeight = 1;
    quantized.outputScale = 0.125;
    quantized.outputZeroPoint = 7;
    const auto int8Graph = makeConvGraph(
        DataType::Int8, DataType::Int8, quantized, true);
    const auto loweredInt8 =
        lowerConv2D(int8Graph, 9, policy, HardwareCapabilities{});
    const auto int8Output = loweredInt8.executeInt8Requantized(
        std::vector<std::int8_t>(2 * 2 * 4 * 5, 3),
        std::vector<std::int8_t>(3 * 2 * 3 * 2, 1),
        std::vector<std::int32_t>{1, -2, 3});
    check(int8Output.size() == 2 * 3 * 2 * 4,
          "lowered quantized Conv2D output shape and execution");

    Conv2DAttributes accumulatorAttributes = quantized;
    accumulatorAttributes.outputScale.reset();
    accumulatorAttributes.outputZeroPoint.reset();
    const auto int32Graph = makeConvGraph(
        DataType::Int8, DataType::Int32, accumulatorAttributes, true);
    const auto loweredAccumulator =
        lowerConv2D(int32Graph, 9, policy, HardwareCapabilities{});
    const std::vector<std::int8_t> int8Input(2 * 2 * 4 * 5, 3);
    const std::vector<std::int8_t> int8Weights(3 * 2 * 3 * 2, 1);
    const std::vector<std::int32_t> int8Bias{1, -2, 3};
    const auto loweredAccumulation = loweredAccumulator.executeInt8(
        int8Input, int8Weights, int8Bias);
    const auto directAccumulation = conv2d_int8_accumulate_naive(
        int8Input, int8Weights, int8Bias,
        Conv2DParams{
            Conv2DShape{2, 2, 4, 5, 3, 3, 2}, 2, 1, 1, 0},
        Int8Quantization{0.5, 2, 0.25, -1});
    check(loweredAccumulation == directAccumulation,
          "IR INT8 accumulation produces the exact INT32 reference output");

    const auto explicitTile = lowerConv2D(
        graph, 9,
        KernelSelection{GemmBackend::Blocked, 2, 0.0L, "explicit tile"});
    check(explicitTile.selection.blockSize == 2 &&
              explicitTile.execute(input, weights, {1, 2, 3}).size() ==
                  output.size(),
          "explicit Conv2D block size propagates to execution");
    expectException(
        [&] {
            lowerConv2D(
                graph, 9,
                KernelSelection{
                    GemmBackend::SimdDispatcher, 2, 0.0L, "unsupported"});
        },
        "unsupported Conv2D SIMD is rejected");
}
}

int main()
{
    try
    {
        testFp32Kernels();
        testInt8Kernels();
        testInvalidInputs();
        testIrLoweringAndTileSelection();
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
    std::cout << "All convolution tests passed.\n";
    return 0;
}

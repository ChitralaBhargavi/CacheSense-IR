#include "gemm_typed.h"
#include "ir/autotuner.h"
#include "ir/diagnostic.h"
#include "ir/graph.h"
#include "ir/lowering.h"
#include "ir/shape_inference.h"
#include "ir/tile_optimizer.h"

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
    std::vector<std::size_t> shape,
    DataType type)
{
    return TensorDescriptor{
        id, shape, type, MemoryLayout::RowMajor,
        makeContiguousStrides(shape, MemoryLayout::RowMajor)};
}

ComputationalGraph makeTypedGraph(
    DataType inputType,
    DataType outputType,
    MatMulAttributes attributes)
{
    ComputationalGraph graph;
    graph.addTensor(tensor(1, {2, 3}, inputType));
    graph.addTensor(tensor(2, {3, 2}, inputType));
    graph.addTensor(tensor(3, {2, 2}, outputType));
    graph.addGraphInput(1);
    graph.addGraphInput(2);
    graph.addGraphOutput(3);
    graph.addOperator(OperatorNode{
        7, OperatorType::MatMul, {1, 2}, 3, attributes});
    return graph;
}

void testFp32Gemm()
{
    const FloatMatrix a = {
        {1.25F, -2.0F, 3.5F, 0.125F, 5.0F, -1.0F, 2.25F},
        {2.0F, 1.0F, -4.0F, 3.0F, 0.5F, 2.0F, -1.25F},
        {0.5F, 1.5F, 2.5F, 3.5F, 4.5F, 5.5F, 6.5F},
        {-1.0F, -2.0F, -3.0F, -4.0F, -5.0F, -6.0F, -7.0F},
        {8.0F, 4.0F, 2.0F, 1.0F, 0.5F, 0.25F, 0.125F}};
    const FloatMatrix b = {
        {1.0F, 2.0F, -1.0F},
        {3.0F, -2.0F, 0.5F},
        {-4.0F, 1.0F, 2.0F},
        {0.25F, -0.5F, 3.0F},
        {2.0F, 1.5F, -2.5F},
        {-1.0F, 2.0F, 4.0F},
        {5.0F, -3.0F, 0.75F}};
    const FloatMatrix reference = gemm_fp32_naive(a, b);
    const FloatMatrix blocked = gemm_fp32_blocked(a, b, 4);
    check(blocked.size() == reference.size() && blocked[0].size() == 3,
          "FP32 blocked output supports rectangular edge tiles");
    for (std::size_t row = 0; row < reference.size(); ++row)
    {
        for (std::size_t column = 0; column < reference[row].size(); ++column)
        {
            const double tolerance =
                1.0e-6 + 1.0e-5 * std::fabs(reference[row][column]);
            check(std::fabs(static_cast<double>(blocked[row][column]) -
                            reference[row][column]) <= tolerance,
                  "FP32 result matches reference within documented tolerance");
        }
    }
    expectException(
        [&] { gemm_fp32_blocked(a, b, 0); },
        "zero FP32 block size must fail");
    expectException(
        [&] { gemm_fp32_naive(FloatMatrix{{1.0F}}, FloatMatrix{{1.0F}, {2.0F}}); },
        "incompatible FP32 dimensions must fail");
    expectException(
        [&] { gemm_fp32_naive(FloatMatrix{}, FloatMatrix{{1.0F}}); },
        "zero FP32 dimensions must fail");
}

void testInt8AccumulationAndRequantization()
{
    const Int8Quantization quantization{0.25, 2, 0.5, 1};
    const Int8Matrix a = {{3, 4, 5}, {2, 1, 0}};
    const Int8Matrix b = {{5, 7}, {4, 9}, {3, -2}};
    const Int32Matrix naive =
        gemm_int8_accumulate_naive(a, b, quantization);
    const Int32Matrix blocked =
        gemm_int8_accumulate_blocked(a, b, quantization, 2);
    check(naive == blocked, "blocked INT8 accumulation matches reference order");
    check(naive == Int32Matrix({{16, 13}, {-7, -2}}),
          "asymmetric zero points produce centered INT32 dot products");

    const Int32Matrix accumulator{{-1, 1, -1000, 1000}};
    const Int8Matrix requantized = gemm_int8_requantize(
        accumulator,
        Int8Quantization{1.0, 0, 1.0, 0},
        Int8Requantization{2.0, 10});
    check(requantized ==
              Int8Matrix({{9, 11, -128, 127}}),
          "requantization rounds ties away from zero and saturates endpoints");

    const Int8Matrix ties = gemm_int8_requantize(
        Int32Matrix{{1, -1}},
        Int8Quantization{1.0, 0, 1.0, 0},
        Int8Requantization{2.0, 0});
    check(ties == Int8Matrix({{1, -1}}),
          "positive and negative half-way values round away from zero");

    expectException(
        [&] {
            gemm_int8_accumulate_naive(
                Int8Matrix{{1}}, Int8Matrix{{1}},
                Int8Quantization{0.0, 0, 1.0, 0});
        },
        "zero input scale must fail");
    expectException(
        [&] {
            gemm_int8_accumulate_naive(
                Int8Matrix{{1}}, Int8Matrix{{1}},
                Int8Quantization{1.0, 128, 1.0, 0});
        },
        "out-of-range input zero point must fail");
    expectException(
        [&] {
            gemm_int8_accumulate_naive(
                Int8Matrix{}, Int8Matrix{{1}}, Int8Quantization{});
        },
        "zero INT8 dimensions must fail");
    expectException(
        [&] {
            gemm_int8_requantize(
                Int32Matrix{{1}}, Int8Quantization{},
                Int8Requantization{1.0, -129});
        },
        "out-of-range output zero point must fail");

    const std::size_t overflowK = 133145;
    const Int8Matrix largeA(1, std::vector<std::int8_t>(overflowK, 127));
    const Int8Matrix largeB(overflowK, std::vector<std::int8_t>(1, 127));
    expectException(
        [&] {
            gemm_int8_accumulate_naive(
                largeA, largeB, Int8Quantization{});
        },
        "INT32 accumulation overflow must be reported");
}

void testTypedIrDispatchAndTileSizes()
{
    SelectionPolicy policy;
    policy.naiveMaxOperations = 0;
    policy.simdMinOperations = 1;
    policy.blockSize = 2;
    const HardwareCapabilities avx2{true};
    MatMulAttributes ordinary;
    const ComputationalGraph floatGraph =
        makeTypedGraph(DataType::Float32, DataType::Float32, ordinary);
    const LoweredMatMul loweredFloat =
        lowerMatMul(floatGraph, 7, policy, avx2);
    check(loweredFloat.selection.backend == GemmBackend::Blocked,
          "FP32 does not claim the FP64-only SIMD implementation");
    check(loweredFloat.selection.blockSize == policy.blockSize,
          "FP32 lowering propagates the selected tile size");
    const std::vector<float> floatResult = loweredFloat.execute(
        std::vector<float>{1, 2, 3, 4, 5, 6},
        std::vector<float>{7, 8, 9, 10, 11, 12});
    check(floatResult == std::vector<float>({58, 64, 139, 154}),
          "typed FP32 lowering executes the existing FP32 GEMM");

    MatMulAttributes quantized;
    quantized.inputScaleA = 0.5;
    quantized.inputZeroPointA = 1;
    quantized.inputScaleB = 0.25;
    quantized.inputZeroPointB = -2;
    const ComputationalGraph int32Graph =
        makeTypedGraph(DataType::Int8, DataType::Int32, quantized);
    const LoweredMatMul loweredInt8 =
        lowerMatMul(int32Graph, 7, policy, avx2);
    check(loweredInt8.selection.backend == GemmBackend::Blocked,
          "INT8 dispatch does not claim unsupported SIMD");
    const std::vector<std::int32_t> int8Result = loweredInt8.executeInt8(
        std::vector<std::int8_t>{2, 3, 4, 1, 1, 1},
        std::vector<std::int8_t>{0, 1, 2, 3, 4, 5});
    check(int8Result.size() == 4,
          "INT8 lowered execution returns the inferred INT32 output size");

    quantized.outputScale = 0.125;
    quantized.outputZeroPoint = 5;
    const ComputationalGraph int8OutputGraph =
        makeTypedGraph(DataType::Int8, DataType::Int8, quantized);
    const LoweredMatMul loweredRequantized =
        lowerMatMul(int8OutputGraph, 7, policy, avx2);
    const std::vector<std::int8_t> requantized =
        loweredRequantized.executeInt8Requantized(
            std::vector<std::int8_t>{2, 3, 4, 1, 1, 1},
            std::vector<std::int8_t>{0, 1, 2, 3, 4, 5});
    check(requantized.size() == 4,
          "INT8 requantized lowering returns the inferred INT8 output size");

    const LoweredMatMul explicitlyTiled = lowerMatMul(
        floatGraph, 7,
        KernelSelection{GemmBackend::Blocked, 3, 0.0L, "explicit test tile"},
        avx2);
    check(explicitlyTiled.selection.blockSize == 3 &&
              explicitlyTiled.execute(
                  std::vector<float>{1, 2, 3, 4, 5, 6},
                  std::vector<float>{7, 8, 9, 10, 11, 12}) == floatResult,
          "explicit typed tile selection reaches an executable GEMM backend");

    const TileCandidateEvaluation fp64Footprint = evaluateTileCandidate(
        64, 64, 64, 16, CacheGeometry{65536, 1048576, 64, {}, "test"},
        TileCandidatePolicy{}, 8, 8);
    const TileCandidateEvaluation fp32Footprint = evaluateTileCandidate(
        64, 64, 64, 16, CacheGeometry{65536, 1048576, 64, {}, "test"},
        TileCandidatePolicy{}, 4, 4);
    const TileCandidateEvaluation int8Footprint = evaluateTileCandidate(
        64, 64, 64, 16, CacheGeometry{65536, 1048576, 64, {}, "test"},
        TileCandidatePolicy{}, 1, 4);
    check(fp32Footprint.estimatedL2WorkingSetBytes <
              fp64Footprint.estimatedL2WorkingSetBytes &&
              int8Footprint.estimatedL2WorkingSetBytes <
                  fp32Footprint.estimatedL2WorkingSetBytes,
          "tile footprints use typed input and output element sizes");

    expectException(
        [&] {
            autotuneMatMul(
                floatGraph, 7, std::vector<double>(6, 1.0),
                std::vector<double>(6, 1.0), policy, avx2);
        },
        "FP64 autotuner rejects typed FP32 input");
}

void testTypeValidationAndInference()
{
    expectException(
        [] {
            validateTensorDescriptor(tensor(
                1, {2, 2}, static_cast<DataType>(99)));
        },
        "unknown descriptor type rejected");
    expectException(
        [] {
            inferMatMulOutput(
                3, tensor(1, {2, 2}, DataType::Int32),
                tensor(2, {2, 2}, DataType::Int32));
        },
        "INT32 inputs are unsupported");

    MatMulAttributes incomplete;
    incomplete.outputScale = 0.5;
    expectException(
        [&] {
            inferMatMulOutput(
                3, tensor(1, {2, 2}, DataType::Int8),
                tensor(2, {2, 2}, DataType::Int8), incomplete);
        },
        "output quantization fields are paired");
}
}

int main()
{
    try
    {
        testFp32Gemm();
        testInt8AccumulationAndRequantization();
        testTypedIrDispatchAndTileSizes();
        testTypeValidationAndInference();
        std::cout << "All typed GEMM tests passed.\n";
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}

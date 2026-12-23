#include "ir/diagnostic.h"
#include "ir/graph.h"
#include "ir/kernel_selection.h"
#include "ir/lowering.h"
#include "ir/tensor_descriptor.h"

#include <cmath>
#include <iostream>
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
void expectValidationError(Function function, const std::string& fragment)
{
    try
    {
        function();
    }
    catch (const ValidationError& error)
    {
        check(std::string(error.what()).find(fragment) != std::string::npos,
              "expected diagnostic fragment '" + fragment + "', got '" +
                  error.what() + "'");
        return;
    }
    throw std::runtime_error("Expected ValidationError containing " + fragment);
}

TensorDescriptor descriptor(
    TensorId id,
    const std::vector<std::size_t>& shape,
    MemoryLayout layout = MemoryLayout::RowMajor,
    DataType type = DataType::Float64)
{
    return TensorDescriptor{
        id, shape, type, layout, makeContiguousStrides(shape, layout)};
}

OperatorNode matmul(OperatorId id, TensorId a, TensorId b, TensorId c)
{
    return OperatorNode{id, OperatorType::MatMul, {a, b}, c, MatMulAttributes{}};
}

std::vector<double> referenceGemm(
    const std::vector<double>& a,
    const std::vector<double>& b,
    std::size_t m,
    std::size_t n,
    std::size_t k)
{
    std::vector<double> result(m * n, 0.0);
    for (std::size_t row = 0; row < m; ++row)
    {
        for (std::size_t column = 0; column < n; ++column)
        {
            for (std::size_t inner = 0; inner < k; ++inner)
            {
                result[row * n + column] +=
                    a[row * k + inner] * b[inner * n + column];
            }
        }
    }
    return result;
}

ComputationalGraph makeGraph()
{
    ComputationalGraph graph;
    graph.addTensor(descriptor(1, {2, 3}));
    graph.addTensor(descriptor(2, {3, 2}));
    graph.addTensor(descriptor(3, {2, 2}));
    graph.addGraphInput(1);
    graph.addGraphInput(2);
    graph.addGraphOutput(3);
    graph.addOperator(matmul(7, 1, 2, 3));
    graph.validate();
    return graph;
}

void testKernelSelection()
{
    const TensorDescriptor a = descriptor(1, {8, 8});
    const TensorDescriptor b = descriptor(2, {8, 8});
    const TensorDescriptor c = descriptor(3, {8, 8});
    SelectionPolicy policy;
    policy.naiveMaxOperations = 1000;
    policy.simdMinOperations = 5000;

    const KernelSelection naive =
        selectMatMulKernel(a, b, c, policy, HardwareCapabilities{true});
    check(naive.backend == GemmBackend::Naive,
          "small operation should select naive backend");

    const TensorDescriptor largeA = descriptor(4, {64, 64});
    const TensorDescriptor largeB = descriptor(5, {64, 64});
    const TensorDescriptor largeC = descriptor(6, {64, 64});
    const KernelSelection blocked =
        selectMatMulKernel(
            largeA, largeB, largeC, policy, HardwareCapabilities{false});
    check(blocked.backend == GemmBackend::Blocked,
          "large operation without AVX2 should select blocked backend");
    check(blocked.blockSize == policy.blockSize,
          "blocked selection should use policy block size");

    const KernelSelection simd =
        selectMatMulKernel(
            largeA, largeB, largeC, policy, HardwareCapabilities{true});
    check(simd.backend == GemmBackend::SimdDispatcher,
          "large operation with AVX2 should select SIMD dispatcher");
}

void testInvalidPolicyAndDescriptors()
{
    SelectionPolicy invalidPolicy;
    invalidPolicy.blockSize = 0;
    expectValidationError(
        [&] {
            validateSelectionPolicy(invalidPolicy);
        },
        "block size");

    invalidPolicy.blockSize = 32;
    invalidPolicy.naiveMaxOperations = 100;
    invalidPolicy.simdMinOperations = 100;
    expectValidationError(
        [&] {
            validateSelectionPolicy(invalidPolicy);
        },
        "must exceed");

    const TensorDescriptor nonCompactA{
        1, {4, 4}, DataType::Float64, MemoryLayout::RowMajor, {5, 1}};
    const TensorDescriptor b = descriptor(2, {4, 4});
    const TensorDescriptor c = descriptor(3, {4, 4});
    expectValidationError(
        [&] {
            selectMatMulKernel(
                nonCompactA, b, c, SelectionPolicy{}, HardwareCapabilities{});
        },
        "compact row-major");

    const TensorDescriptor unsupportedType{
        1,
        {4, 4},
        static_cast<DataType>(99),
        MemoryLayout::RowMajor,
        {4, 1}};
    expectValidationError(
        [&] {
            selectMatMulKernel(
                unsupportedType, b, c, SelectionPolicy{}, HardwareCapabilities{});
        },
        "unsupported data type");
}

void testLoweredExecution()
{
    const ComputationalGraph graph = makeGraph();
    SelectionPolicy policy;
    policy.naiveMaxOperations = 1000;
    policy.simdMinOperations = 2000;
    policy.blockSize = 16;
    const HardwareCapabilities hardware{true};
    const LoweredMatMul lowered = lowerMatMul(graph, 7, policy, hardware);

    const std::vector<double> a = {1, 2, 3, 4, 5, 6};
    const std::vector<double> b = {7, 8, 9, 10, 11, 12};
    const std::vector<double> expected = {58, 64, 139, 154};
    const std::vector<double> result = lowered.execute(a, b);
    check(result.size() == expected.size(),
          "lowered operation should return expected output size");
    for (std::size_t i = 0; i < result.size(); ++i)
    {
        check(std::fabs(result[i] - expected[i]) < 1.0e-12,
              "lowered GEMM should match reference");
    }

    expectValidationError(
        [&] { lowered.execute({1.0}, b); },
        "expected 6");
}

void testBlockedAndSimdExecution()
{
    ComputationalGraph graph;
    graph.addTensor(descriptor(11, {5, 7}));
    graph.addTensor(descriptor(12, {7, 6}));
    graph.addTensor(descriptor(13, {5, 6}));
    graph.addGraphInput(11);
    graph.addGraphInput(12);
    graph.addGraphOutput(13);
    graph.addOperator(matmul(17, 11, 12, 13));

    SelectionPolicy policy;
    policy.naiveMaxOperations = 0;
    policy.simdMinOperations = 1;
    policy.blockSize = 4;
    const LoweredMatMul blocked =
        lowerMatMul(graph, 17, policy, HardwareCapabilities{false});
    const LoweredMatMul simd =
        lowerMatMul(graph, 17, policy, HardwareCapabilities{true});
    check(blocked.selection.backend == GemmBackend::Blocked,
          "no-AVX2 policy should select blocked fallback");
    check(simd.selection.backend == GemmBackend::SimdDispatcher,
          "AVX2-capable profile should select SIMD dispatcher");

    std::vector<double> a(35);
    std::vector<double> b(42);
    for (std::size_t i = 0; i < a.size(); ++i)
    {
        a[i] = static_cast<double>(static_cast<int>(i % 7) - 3);
    }
    for (std::size_t i = 0; i < b.size(); ++i)
    {
        b[i] = static_cast<double>(static_cast<int>(i % 5) - 2);
    }

    const std::vector<double> flatReference = referenceGemm(a, b, 5, 6, 7);
    const auto blockedResult = blocked.execute(a, b);
    const auto simdResult = simd.execute(a, b);
    check(blockedResult == flatReference,
          "lowered blocked result should match independent reference");
    check(simdResult == flatReference,
          "lowered SIMD result/fallback should match independent reference");
}

void testLoweringRejectsInvalidGraph()
{
    ComputationalGraph graph;
    graph.addTensor(descriptor(1, {2, 3}));
    graph.addTensor(descriptor(2, {4, 2}));
    graph.addTensor(descriptor(3, {2, 2}));
    graph.addGraphInput(1);
    graph.addGraphInput(2);
    graph.addOperator(matmul(9, 1, 2, 3));
    expectValidationError(
        [&] {
            lowerMatMul(graph, 9, SelectionPolicy{}, HardwareCapabilities{});
        },
        "incompatible");
}
}

int main()
{
    try
    {
        testKernelSelection();
        testInvalidPolicyAndDescriptors();
        testLoweredExecution();
        testBlockedAndSimdExecution();
        testLoweringRejectsInvalidGraph();
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }

    std::cout << "All IR lowering tests passed.\n";
    return 0;
}

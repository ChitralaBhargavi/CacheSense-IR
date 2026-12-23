#include "ir/diagnostic.h"
#include "ir/graph.h"
#include "ir/shape_inference.h"
#include "ir/tensor_descriptor.h"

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
void expectValidationError(Function function, const std::string& expectedText)
{
    try
    {
        function();
    }
    catch (const ValidationError& error)
    {
        check(std::string(error.what()).find(expectedText) != std::string::npos,
              "diagnostic should contain '" + expectedText + "', got '" +
                  error.what() + "'");
        return;
    }
    throw std::runtime_error("Expected ValidationError containing '" +
                             expectedText + "'.");
}

TensorDescriptor tensor(
    TensorId id,
    std::vector<std::size_t> shape,
    MemoryLayout layout = MemoryLayout::RowMajor)
{
    return TensorDescriptor{
        id,
        shape,
        DataType::Float64,
        layout,
        makeContiguousStrides(shape, layout)};
}

OperatorNode matmul(
    OperatorId id,
    TensorId a,
    TensorId b,
    TensorId output)
{
    return OperatorNode{
        id,
        OperatorType::MatMul,
        {a, b},
        output,
        MatMulAttributes{}};
}

void testTensorDescriptors()
{
    const TensorDescriptor matrix = tensor(1, {3, 5});
    check(validateTensorDescriptor(matrix) == 15,
          "element count should be the checked shape product");
    check(matrix.strides == std::vector<std::size_t>({5, 1}),
          "row-major strides should be compact");

    const TensorDescriptor columnMajor =
        tensor(2, {3, 5}, MemoryLayout::ColumnMajor);
    check(columnMajor.strides == std::vector<std::size_t>({1, 3}),
          "column-major strides should be compact");

    expectValidationError(
        [] { validateTensorDescriptor(tensor(3, {2, 0})); },
        "greater than zero");
    expectValidationError(
        [] {
            TensorDescriptor invalid{4, {2, 3}, DataType::Float64,
                                     MemoryLayout::RowMajor, {3}};
            validateTensorDescriptor(invalid);
        },
        "ranks must match");
    expectValidationError(
        [] {
            const std::vector<std::size_t> shape = {
                std::numeric_limits<std::size_t>::max(), 2};
            TensorDescriptor invalid{
                5, shape, DataType::Float64, MemoryLayout::RowMajor, {2, 1}};
            validateTensorDescriptor(invalid);
        },
        "overflows size_t");
    expectValidationError(
        [] {
            makeContiguousStrides(
                {std::numeric_limits<std::size_t>::max(), 2},
                MemoryLayout::RowMajor);
        },
        "overflows size_t");
}

void testMatMulShapeInference()
{
    const TensorDescriptor a = tensor(1, {4, 7});
    const TensorDescriptor b = tensor(2, {7, 3});
    const TensorDescriptor output = inferMatMulOutput(3, a, b);
    check(output.shape == std::vector<std::size_t>({4, 3}),
          "MatMul output shape should be M x N");
    check(output.dataType == DataType::Float64,
          "MatMul output dtype should match inputs");
    check(output.strides == std::vector<std::size_t>({3, 1}),
          "MatMul output should be compact row-major");

    expectValidationError(
        [&] { inferMatMulOutput(4, tensor(4, {2, 3, 4}), tensor(5, {4, 2})); },
        "rank 2");
    expectValidationError(
        [&] { inferMatMulOutput(6, tensor(6, {2, 3}), tensor(7, {4, 5})); },
        "incompatible");
}

void testDuplicateIdsAndMissingInputs()
{
    ComputationalGraph duplicateTensorGraph;
    duplicateTensorGraph.addTensor(tensor(1, {2, 2}));
    expectValidationError(
        [&] { duplicateTensorGraph.addTensor(tensor(1, {2, 2})); },
        "Duplicate tensor ID");

    ComputationalGraph duplicateOperatorGraph;
    duplicateOperatorGraph.addTensor(tensor(1, {2, 2}));
    duplicateOperatorGraph.addTensor(tensor(2, {2, 2}));
    duplicateOperatorGraph.addTensor(tensor(3, {2, 2}));
    duplicateOperatorGraph.addOperator(matmul(10, 1, 2, 3));
    expectValidationError(
        [&] { duplicateOperatorGraph.addOperator(matmul(10, 1, 2, 3)); },
        "Duplicate operator ID");

    ComputationalGraph missingInputGraph;
    missingInputGraph.addTensor(tensor(1, {2, 2}));
    missingInputGraph.addTensor(tensor(3, {2, 2}));
    missingInputGraph.addGraphInput(1);
    missingInputGraph.addOperator(matmul(10, 1, 99, 3));
    expectValidationError(
        [&] { missingInputGraph.validate(); },
        "missing input tensor 99");
}

void testDependenciesAndTopologicalOrder()
{
    ComputationalGraph graph;
    graph.addTensor(tensor(1, {2, 3}));
    graph.addTensor(tensor(2, {3, 4}));
    graph.addTensor(tensor(3, {2, 4}));
    graph.addTensor(tensor(4, {4, 5}));
    graph.addTensor(tensor(5, {2, 5}));
    graph.addTensor(tensor(6, {2, 2}));
    graph.addTensor(tensor(7, {2, 2}));
    graph.addGraphInput(1);
    graph.addGraphInput(2);
    graph.addGraphInput(4);
    graph.addGraphInput(6);
    graph.addGraphInput(7);

    graph.addOperator(matmul(20, 3, 4, 5));
    graph.addOperator(matmul(10, 1, 2, 3));
    graph.addOperator(matmul(30, 6, 7, 8));
    graph.addTensor(tensor(8, {2, 2}));
    graph.addGraphOutput(5);
    graph.addGraphOutput(8);
    graph.validate();

    const std::vector<OperatorId> order = graph.topologicalOrder();
    check(order == std::vector<OperatorId>({10, 30, 20}),
          "topological order should be valid and stable for independent nodes");
    check(graph.producer(3) == 10, "intermediate tensor producer should be tracked");
    check(graph.consumers(3) == std::vector<OperatorId>({20}),
          "tensor consumers should be tracked");
    check(graph.graphInputs().size() == 5, "graph inputs should be retained");
}

void testCycleAndInvalidOutputDescriptor()
{
    ComputationalGraph cyclic;
    cyclic.addTensor(tensor(1, {2, 2}));
    cyclic.addTensor(tensor(2, {2, 2}));
    cyclic.addTensor(tensor(3, {2, 2}));
    cyclic.addGraphInput(3);
    cyclic.addOperator(matmul(10, 2, 3, 1));
    cyclic.addOperator(matmul(11, 1, 3, 2));
    expectValidationError([&] { cyclic.validate(); }, "cycle");

    ComputationalGraph badOutput;
    badOutput.addTensor(tensor(1, {2, 3}));
    badOutput.addTensor(tensor(2, {3, 4}));
    badOutput.addTensor(tensor(3, {2, 5}));
    badOutput.addGraphInput(1);
    badOutput.addGraphInput(2);
    badOutput.addOperator(matmul(10, 1, 2, 3));
    expectValidationError(
        [&] { badOutput.validate(); },
        "does not match inferred");
}
}

int main()
{
    try
    {
        testTensorDescriptors();
        testMatMulShapeInference();
        testDuplicateIdsAndMissingInputs();
        testDependenciesAndTopologicalOrder();
        testCycleAndInvalidOutputDescriptor();
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }

    std::cout << "All IR core tests passed.\n";
    return 0;
}

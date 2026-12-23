#include "ir/lowering.h"

#include "convolution.h"
#include "gemm.h"
#include "gemm_typed.h"

#include "ir/diagnostic.h"
#include "ir/shape_inference.h"

#include <algorithm>
#include <cstddef>
#include <string>
#include <utility>

namespace cachesense
{
namespace ir
{
namespace
{
Matrix unpackRowMajor(
    const std::vector<double>& values,
    const TensorDescriptor& descriptor,
    const char* name)
{
    const std::size_t expectedCount = validateTensorDescriptor(descriptor);
    if (values.size() != expectedCount)
    {
        throw ValidationError(
            std::string(name) + " runtime value has " +
            std::to_string(values.size()) + " elements; expected " +
            std::to_string(expectedCount) + ".");
    }

    Matrix matrix(
        descriptor.shape[0],
        std::vector<double>(descriptor.shape[1]));
    for (std::size_t row = 0; row < descriptor.shape[0]; ++row)
    {
        for (std::size_t column = 0; column < descriptor.shape[1]; ++column)
        {
            matrix[row][column] =
                values[row * descriptor.shape[1] + column];
        }
    }
    return matrix;
}

template <typename Scalar, typename TypedMatrix>
TypedMatrix unpackTypedRowMajor(
    const std::vector<Scalar>& values,
    const TensorDescriptor& descriptor,
    const char* name)
{
    const std::size_t expectedCount = validateTensorDescriptor(descriptor);
    if (values.size() != expectedCount)
    {
        throw ValidationError(
            std::string(name) + " runtime value has " +
            std::to_string(values.size()) + " elements; expected " +
            std::to_string(expectedCount) + ".");
    }
    TypedMatrix matrix(
        descriptor.shape[0],
        std::vector<Scalar>(descriptor.shape[1]));
    for (std::size_t row = 0; row < descriptor.shape[0]; ++row)
    {
        std::copy_n(
            values.begin() + static_cast<std::ptrdiff_t>(
                                row * descriptor.shape[1]),
            descriptor.shape[1],
            matrix[row].begin());
    }
    return matrix;
}

template <typename Scalar, typename TypedMatrix>
std::vector<Scalar> flattenTyped(const TypedMatrix& matrix)
{
    std::vector<Scalar> output;
    for (const auto& row : matrix)
    {
        output.insert(output.end(), row.begin(), row.end());
    }
    return output;
}

Matrix runGemm(
    const Matrix& a,
    const Matrix& b,
    const KernelSelection& selection)
{
    switch (selection.backend)
    {
    case GemmBackend::Naive:
        return gemm_naive(a, b);
    case GemmBackend::Blocked:
        return gemm_blocked(a, b, selection.blockSize);
    case GemmBackend::SimdDispatcher:
        return gemm_simd(a, b, selection.blockSize);
    }
    throw ValidationError("Lowered MatMul has an unknown GEMM backend.");
}
}

namespace
{
FloatMatrix runFp32Gemm(
    const FloatMatrix& a,
    const FloatMatrix& b,
    const KernelSelection& selection)
{
    switch (selection.backend)
    {
    case GemmBackend::Naive:
        return gemm_fp32_naive(a, b);
    case GemmBackend::Blocked:
        return gemm_fp32_blocked(a, b, selection.blockSize);
    case GemmBackend::SimdDispatcher:
        throw ValidationError("FP32 SIMD GEMM is not implemented.");
    }
    throw ValidationError("Lowered MatMul has an unknown GEMM backend.");
}

Int32Matrix runInt8Gemm(
    const Int8Matrix& a,
    const Int8Matrix& b,
    const KernelSelection& selection,
    const MatMulAttributes& attributes)
{
    const Int8Quantization quantization{
        attributes.inputScaleA,
        attributes.inputZeroPointA,
        attributes.inputScaleB,
        attributes.inputZeroPointB};
    switch (selection.backend)
    {
    case GemmBackend::Naive:
        return gemm_int8_accumulate_naive(a, b, quantization);
    case GemmBackend::Blocked:
        return gemm_int8_accumulate_blocked(
            a, b, quantization, selection.blockSize);
    case GemmBackend::SimdDispatcher:
        throw ValidationError("INT8 SIMD GEMM is not implemented.");
    }
    throw ValidationError("Lowered MatMul has an unknown GEMM backend.");
}
}

std::vector<double> LoweredMatMul::execute(
    const std::vector<double>& aValues,
    const std::vector<double>& bValues) const
{
    if (a.dataType != DataType::Float64 ||
        b.dataType != DataType::Float64 ||
        output.dataType != DataType::Float64)
    {
        throw ValidationError("FP64 execute requires FP64 MatMul descriptors.");
    }
    const Matrix left = unpackRowMajor(aValues, a, "A");
    const Matrix right = unpackRowMajor(bValues, b, "B");
    const Matrix result = runGemm(left, right, selection);

    const std::size_t expectedOutputCount = validateTensorDescriptor(output);
    std::vector<double> flatOutput;
    flatOutput.reserve(expectedOutputCount);
    for (const auto& row : result)
    {
        flatOutput.insert(flatOutput.end(), row.begin(), row.end());
    }
    if (flatOutput.size() != expectedOutputCount)
    {
        throw ValidationError(
            "GEMM backend returned an output with an unexpected element count.");
    }
    return flatOutput;
}

std::vector<float> LoweredMatMul::execute(
    const std::vector<float>& aValues,
    const std::vector<float>& bValues) const
{
    if (a.dataType != DataType::Float32 ||
        b.dataType != DataType::Float32 ||
        output.dataType != DataType::Float32)
    {
        throw ValidationError("FP32 execute requires FP32 MatMul descriptors.");
    }
    const FloatMatrix left =
        unpackTypedRowMajor<float, FloatMatrix>(aValues, a, "A");
    const FloatMatrix right =
        unpackTypedRowMajor<float, FloatMatrix>(bValues, b, "B");
    const FloatMatrix result = runFp32Gemm(left, right, selection);
    std::vector<float> flatOutput = flattenTyped<float>(result);
    if (flatOutput.size() != validateTensorDescriptor(output))
    {
        throw ValidationError(
            "FP32 GEMM returned an output with an unexpected element count.");
    }
    return flatOutput;
}

std::vector<std::int32_t> LoweredMatMul::executeInt8(
    const std::vector<std::int8_t>& aValues,
    const std::vector<std::int8_t>& bValues) const
{
    if (a.dataType != DataType::Int8 ||
        b.dataType != DataType::Int8 ||
        output.dataType != DataType::Int32)
    {
        throw ValidationError(
            "INT8 accumulator execute requires INT8 inputs and INT32 output.");
    }
    const Int8Matrix left =
        unpackTypedRowMajor<std::int8_t, Int8Matrix>(aValues, a, "A");
    const Int8Matrix right =
        unpackTypedRowMajor<std::int8_t, Int8Matrix>(bValues, b, "B");
    const Int32Matrix result =
        runInt8Gemm(left, right, selection, attributes);
    std::vector<std::int32_t> flatOutput =
        flattenTyped<std::int32_t>(result);
    if (flatOutput.size() != validateTensorDescriptor(output))
    {
        throw ValidationError(
            "INT8 GEMM returned an output with an unexpected element count.");
    }
    return flatOutput;
}

std::vector<std::int8_t> LoweredMatMul::executeInt8Requantized(
    const std::vector<std::int8_t>& aValues,
    const std::vector<std::int8_t>& bValues) const
{
    if (a.dataType != DataType::Int8 ||
        b.dataType != DataType::Int8 ||
        output.dataType != DataType::Int8 ||
        !attributes.outputScale.has_value() ||
        !attributes.outputZeroPoint.has_value())
    {
        throw ValidationError(
            "INT8 requantized execute requires INT8 inputs and quantized INT8 output attributes.");
    }
    const Int8Matrix left =
        unpackTypedRowMajor<std::int8_t, Int8Matrix>(aValues, a, "A");
    const Int8Matrix right =
        unpackTypedRowMajor<std::int8_t, Int8Matrix>(bValues, b, "B");
    const Int32Matrix accumulated =
        runInt8Gemm(left, right, selection, attributes);
    const Int8Matrix result = gemm_int8_requantize(
        accumulated,
        Int8Quantization{
            attributes.inputScaleA,
            attributes.inputZeroPointA,
            attributes.inputScaleB,
            attributes.inputZeroPointB},
        Int8Requantization{
            *attributes.outputScale, *attributes.outputZeroPoint});
    std::vector<std::int8_t> flatOutput =
        flattenTyped<std::int8_t>(result);
    if (flatOutput.size() != validateTensorDescriptor(output))
    {
        throw ValidationError(
            "INT8 GEMM returned an output with an unexpected element count.");
    }
    return flatOutput;
}

std::vector<float> LoweredConv2D::execute(
    const std::vector<float>& inputValues,
    const std::vector<float>& weightValues,
    const std::vector<float>& biasValues) const
{
    if (input.dataType != DataType::Float32 ||
        weights.dataType != DataType::Float32 ||
        output.dataType != DataType::Float32)
    {
        throw ValidationError("FP32 Conv2D requires FP32 input, weights, and output.");
    }
    if (bias.has_value() != !biasValues.empty())
    {
        throw ValidationError(
            "Runtime FP32 Conv2D bias presence does not match the IR node.");
    }
    const Conv2DParams params{
        Conv2DShape{
            input.shape[0], input.shape[1], input.shape[2], input.shape[3],
            weights.shape[0], weights.shape[2], weights.shape[3]},
        attributes.strideHeight,
        attributes.strideWidth,
        attributes.paddingHeight,
        attributes.paddingWidth};
    std::vector<float> result;
    if (selection.backend == GemmBackend::Naive)
    {
        result = conv2d_fp32_naive(
            inputValues, weightValues, biasValues, params);
    }
    else if (selection.backend == GemmBackend::Blocked)
    {
        result = conv2d_fp32_blocked(
            inputValues, weightValues, biasValues, params, selection.blockSize);
    }
    else
    {
        throw ValidationError("Conv2D does not support SIMD dispatch.");
    }
    if (result.size() != validateTensorDescriptor(output))
    {
        throw ValidationError(
            "FP32 Conv2D returned an output with an unexpected element count.");
    }
    return result;
}

std::vector<std::int32_t> LoweredConv2D::executeInt8(
    const std::vector<std::int8_t>& inputValues,
    const std::vector<std::int8_t>& weightValues,
    const std::vector<std::int32_t>& biasValues) const
{
    if (input.dataType != DataType::Int8 ||
        weights.dataType != DataType::Int8 ||
        output.dataType != DataType::Int32)
    {
        throw ValidationError(
            "INT8 Conv2D accumulation requires INT8 inputs and INT32 output.");
    }
    if (bias.has_value() != !biasValues.empty())
    {
        throw ValidationError(
            "Runtime INT8 Conv2D bias presence does not match the IR node.");
    }
    const Conv2DParams params{
        Conv2DShape{
            input.shape[0], input.shape[1], input.shape[2], input.shape[3],
            weights.shape[0], weights.shape[2], weights.shape[3]},
        attributes.strideHeight,
        attributes.strideWidth,
        attributes.paddingHeight,
        attributes.paddingWidth};
    std::vector<std::int32_t> result;
    if (selection.backend == GemmBackend::Naive)
    {
        result = conv2d_int8_accumulate_naive(
            inputValues, weightValues, biasValues, params,
            Int8Quantization{
                attributes.inputScale, attributes.inputZeroPoint,
                attributes.weightScale, attributes.weightZeroPoint});
    }
    else if (selection.backend == GemmBackend::Blocked)
    {
        result = conv2d_int8_accumulate_blocked(
            inputValues, weightValues, biasValues, params,
            Int8Quantization{
                attributes.inputScale, attributes.inputZeroPoint,
                attributes.weightScale, attributes.weightZeroPoint},
            selection.blockSize);
    }
    else
    {
        throw ValidationError("Conv2D does not support SIMD dispatch.");
    }
    if (result.size() != validateTensorDescriptor(output))
    {
        throw ValidationError(
            "INT8 Conv2D returned an output with an unexpected element count.");
    }
    return result;
}

std::vector<std::int8_t> LoweredConv2D::executeInt8Requantized(
    const std::vector<std::int8_t>& inputValues,
    const std::vector<std::int8_t>& weightValues,
    const std::vector<std::int32_t>& biasValues) const
{
    if (input.dataType != DataType::Int8 ||
        weights.dataType != DataType::Int8 ||
        output.dataType != DataType::Int8 ||
        !attributes.outputScale.has_value() ||
        !attributes.outputZeroPoint.has_value())
    {
        throw ValidationError(
            "Requantized Conv2D requires INT8 output quantization attributes.");
    }
    if (bias.has_value() != !biasValues.empty())
    {
        throw ValidationError(
            "Runtime INT8 Conv2D bias presence does not match the IR node.");
    }
    const Conv2DParams params{
        Conv2DShape{
            input.shape[0], input.shape[1], input.shape[2], input.shape[3],
            weights.shape[0], weights.shape[2], weights.shape[3]},
        attributes.strideHeight,
        attributes.strideWidth,
        attributes.paddingHeight,
        attributes.paddingWidth};
    std::vector<std::int32_t> accumulated;
    const Int8Quantization inputQuantization{
        attributes.inputScale, attributes.inputZeroPoint,
        attributes.weightScale, attributes.weightZeroPoint};
    if (selection.backend == GemmBackend::Naive)
    {
        accumulated = conv2d_int8_accumulate_naive(
            inputValues, weightValues, biasValues, params,
            inputQuantization);
    }
    else if (selection.backend == GemmBackend::Blocked)
    {
        accumulated = conv2d_int8_accumulate_blocked(
            inputValues, weightValues, biasValues, params,
            inputQuantization, selection.blockSize);
    }
    else
    {
        throw ValidationError("Conv2D does not support SIMD dispatch.");
    }
    return conv2d_int8_requantize(
        accumulated, params, inputQuantization,
        Int8Requantization{
            *attributes.outputScale, *attributes.outputZeroPoint});
}

namespace
{
LoweredMatMul lowerMatMulImpl(
    const ComputationalGraph& graph,
    OperatorId operatorId,
    const SelectionPolicy& policy,
    const HardwareCapabilities& hardware,
    const CacheGeometry* cacheGeometry,
    const TileCandidatePolicy& tilePolicy,
    const KernelSelection* explicitSelection = nullptr)
{
    if (cacheGeometry != nullptr)
    {
        validateCacheGeometry(*cacheGeometry);
        generateTileCandidates(tilePolicy);
    }

    graph.validate();
    const OperatorNode& node = graph.operation(operatorId);
    if (node.type != OperatorType::MatMul)
    {
        throw ValidationError("Only MatMul operators can be lowered in this milestone.");
    }
    if (node.inputs.size() != 2)
    {
        throw ValidationError(
            "MatMul lowering requires exactly two input tensor IDs.");
    }

    const TensorDescriptor& a = graph.tensor(node.inputs[0]);
    const TensorDescriptor& b = graph.tensor(node.inputs[1]);
    const TensorDescriptor& output = graph.tensor(node.output);
    const TensorDescriptor inferred = inferOperatorOutput(node, a, b);
    if (output.shape != inferred.shape ||
        output.dataType != inferred.dataType ||
        output.layout != inferred.layout ||
        output.strides != inferred.strides)
    {
        throw ValidationError(
            "MatMul output descriptor does not match inferred output.");
    }

    KernelSelection selection;
    if (explicitSelection != nullptr)
    {
        selectMatMulKernel(
            a, b, output,
            std::get<MatMulAttributes>(node.attributes), policy, hardware);
        switch (explicitSelection->backend)
        {
        case GemmBackend::Naive:
            if (explicitSelection->blockSize != 0)
            {
                throw ValidationError(
                    "Explicit naive GEMM selection must not specify a tile size.");
            }
            break;
        case GemmBackend::Blocked:
            if (explicitSelection->blockSize == 0)
            {
                throw ValidationError(
                    "Explicit blocked GEMM selection requires a positive tile size.");
            }
            break;
        case GemmBackend::SimdDispatcher:
            if (explicitSelection->blockSize == 0)
            {
                throw ValidationError(
                    "Explicit SIMD selection requires a positive tile size.");
            }
            if (!policy.allowSimd || !hardware.avx2Available)
            {
                throw ValidationError(
                    "Explicit SIMD selection is unsupported by the supplied policy or hardware.");
            }
            if (a.dataType != DataType::Float64)
            {
                throw ValidationError(
                    "SIMD dispatcher selection is only implemented for FP64 MatMul.");
            }
            break;
        default:
            throw ValidationError(
                "Explicit MatMul selection has an unknown GEMM backend.");
        }
        selection = *explicitSelection;
    }
    else
    {
        selection = selectMatMulKernel(
            a, b, output,
            std::get<MatMulAttributes>(node.attributes), policy, hardware);
    }
    std::optional<TileSelection> tileSelection;
    if (explicitSelection == nullptr &&
        selection.backend != GemmBackend::Naive && cacheGeometry != nullptr)
    {
        tileSelection = selectCacheAwareTile(
            a.shape[0], b.shape[1], a.shape[1], *cacheGeometry, tilePolicy,
            dataTypeSizeBytes(a.dataType), dataTypeSizeBytes(output.dataType));
        selection.blockSize = tileSelection->tileSize;
        selection.reason += " " + tileSelection->reason;
    }
    return LoweredMatMul{
        node.id, a, b, output, std::move(selection),
        std::get<MatMulAttributes>(node.attributes), std::move(tileSelection)};
}
}

LoweredMatMul lowerMatMul(
    const ComputationalGraph& graph,
    OperatorId operatorId,
    const SelectionPolicy& policy,
    const HardwareCapabilities& hardware)
{
    return lowerMatMulImpl(
        graph, operatorId, policy, hardware, nullptr, TileCandidatePolicy{});
}

LoweredMatMul lowerMatMul(
    const ComputationalGraph& graph,
    OperatorId operatorId,
    const KernelSelection& selection,
    const HardwareCapabilities& hardware)
{
    return lowerMatMulImpl(
        graph, operatorId, SelectionPolicy{}, hardware, nullptr,
        TileCandidatePolicy{}, &selection);
}

LoweredMatMul lowerMatMul(
    const ComputationalGraph& graph,
    OperatorId operatorId,
    const SelectionPolicy& policy,
    const HardwareCapabilities& hardware,
    const CacheGeometry& cacheGeometry,
    const TileCandidatePolicy& tilePolicy)
{
    return lowerMatMulImpl(
        graph, operatorId, policy, hardware, &cacheGeometry, tilePolicy);
}

namespace
{
LoweredConv2D lowerConv2DImpl(
    const ComputationalGraph& graph,
    OperatorId operatorId,
    const SelectionPolicy& policy,
    const CacheGeometry* cacheGeometry,
    const TileCandidatePolicy& tilePolicy,
    const KernelSelection* explicitSelection)
{
    if (cacheGeometry != nullptr)
    {
        validateCacheGeometry(*cacheGeometry);
        generateTileCandidates(tilePolicy);
    }

    graph.validate();
    const OperatorNode& node = graph.operation(operatorId);
    if (node.type != OperatorType::Conv2D ||
        !std::holds_alternative<Conv2DAttributes>(node.attributes) ||
        (node.inputs.size() != 2 && node.inputs.size() != 3))
    {
        throw ValidationError(
            "Conv2D lowering requires a Conv2D node with input, weights, "
            "optional bias, and Conv2D attributes.");
    }
    const TensorDescriptor& input = graph.tensor(node.inputs[0]);
    const TensorDescriptor& weights = graph.tensor(node.inputs[1]);
    const TensorDescriptor* bias = node.inputs.size() == 3
        ? &graph.tensor(node.inputs[2])
        : nullptr;
    const TensorDescriptor& output = graph.tensor(node.output);
    const Conv2DAttributes& attributes =
        std::get<Conv2DAttributes>(node.attributes);
    const TensorDescriptor inferred =
        inferConv2DOutput(node.output, input, weights, bias, attributes);
    if (output.shape != inferred.shape ||
        output.dataType != inferred.dataType ||
        output.layout != inferred.layout ||
        output.strides != inferred.strides)
    {
        throw ValidationError(
            "Conv2D output descriptor does not match inferred output.");
    }

    KernelSelection selection;
    if (explicitSelection == nullptr)
    {
        selection = selectConv2DKernel(
            input, weights, bias, output, attributes, policy);
    }
    else
    {
        switch (explicitSelection->backend)
        {
        case GemmBackend::Naive:
            if (explicitSelection->blockSize != 0)
            {
                throw ValidationError(
                    "Explicit naive Conv2D selection must not specify a tile size.");
            }
            break;
        case GemmBackend::Blocked:
            if (explicitSelection->blockSize == 0)
            {
                throw ValidationError(
                    "Explicit blocked Conv2D selection requires a positive tile size.");
            }
            break;
        case GemmBackend::SimdDispatcher:
            throw ValidationError(
                "SIMD dispatch is not implemented for Conv2D.");
        default:
            throw ValidationError(
                "Explicit Conv2D selection has an unknown backend.");
        }
        selection = *explicitSelection;
    }

    std::optional<TileSelection> tileSelection;
    if (explicitSelection == nullptr &&
        selection.backend == GemmBackend::Blocked &&
        cacheGeometry != nullptr)
    {
        const std::size_t spatialPositions =
            output.shape[0] * output.shape[2] * output.shape[3];
        const std::size_t reduction =
            input.shape[1] * weights.shape[2] * weights.shape[3];
        const std::size_t accumulatorElementSize =
            input.dataType == DataType::Int8
                ? sizeof(std::int32_t)
                : dataTypeSizeBytes(output.dataType);
        tileSelection = selectCacheAwareTile(
            output.shape[1], spatialPositions, reduction,
            *cacheGeometry, tilePolicy,
            dataTypeSizeBytes(input.dataType),
            accumulatorElementSize);
        selection.blockSize = tileSelection->tileSize;
        selection.reason += " " + tileSelection->reason;
    }

    return LoweredConv2D{
        node.id, input, weights,
        bias == nullptr ? std::optional<TensorDescriptor>{}
                        : std::optional<TensorDescriptor>{*bias},
        output, attributes, std::move(selection), std::move(tileSelection)};
}
}

LoweredConv2D lowerConv2D(
    const ComputationalGraph& graph,
    OperatorId operatorId,
    const SelectionPolicy& policy,
    const HardwareCapabilities& hardware)
{
    static_cast<void>(hardware);
    return lowerConv2DImpl(
        graph, operatorId, policy, nullptr, TileCandidatePolicy{}, nullptr);
}

LoweredConv2D lowerConv2D(
    const ComputationalGraph& graph,
    OperatorId operatorId,
    const KernelSelection& selection)
{
    return lowerConv2DImpl(
        graph, operatorId, SelectionPolicy{}, nullptr,
        TileCandidatePolicy{}, &selection);
}

LoweredConv2D lowerConv2D(
    const ComputationalGraph& graph,
    OperatorId operatorId,
    const SelectionPolicy& policy,
    const HardwareCapabilities& hardware,
    const CacheGeometry& cacheGeometry,
    const TileCandidatePolicy& tilePolicy)
{
    static_cast<void>(hardware);
    return lowerConv2DImpl(
        graph, operatorId, policy, &cacheGeometry, tilePolicy, nullptr);
}
}
}

#include "ir/shape_inference.h"

#include "convolution.h"
#include "ir/diagnostic.h"

#include <algorithm>
#include <cmath>
#include <string>

namespace cachesense
{
namespace ir
{
TensorDescriptor inferMatMulOutput(
    TensorId outputId,
    const TensorDescriptor& a,
    const TensorDescriptor& b)
{
    return inferMatMulOutput(outputId, a, b, MatMulAttributes{});
}

TensorDescriptor inferMatMulOutput(
    TensorId outputId,
    const TensorDescriptor& a,
    const TensorDescriptor& b,
    const MatMulAttributes& attributes)
{
    validateTensorDescriptor(a);
    validateTensorDescriptor(b);

    if (a.shape.size() != 2 || b.shape.size() != 2)
    {
        throw ValidationError("MatMul inputs must both have rank 2.");
    }
    if (a.shape[1] != b.shape[0])
    {
        throw ValidationError(
            "MatMul inner dimensions are incompatible: A has K=" +
            std::to_string(a.shape[1]) + " while B has K=" +
            std::to_string(b.shape[0]) + ".");
    }
    if (a.dataType != b.dataType)
    {
        throw ValidationError("MatMul input data types must match.");
    }

    DataType outputType = a.dataType;
    if (a.dataType == DataType::Int8)
    {
        if (!std::isfinite(attributes.inputScaleA) ||
            attributes.inputScaleA <= 0.0 ||
            !std::isfinite(attributes.inputScaleB) ||
            attributes.inputScaleB <= 0.0)
        {
            throw ValidationError(
                "INT8 MatMul input scales must be finite and positive.");
        }
        if (attributes.inputZeroPointA < -128 ||
            attributes.inputZeroPointA > 127 ||
            attributes.inputZeroPointB < -128 ||
            attributes.inputZeroPointB > 127)
        {
            throw ValidationError(
                "INT8 MatMul input zero points must be in [-128, 127].");
        }
        if (attributes.outputScale.has_value() !=
            attributes.outputZeroPoint.has_value())
        {
            throw ValidationError(
                "INT8 output scale and zero point must be supplied together.");
        }
        if (attributes.outputScale.has_value())
        {
            if (!std::isfinite(*attributes.outputScale) ||
                *attributes.outputScale <= 0.0)
            {
                throw ValidationError(
                    "INT8 output scale must be finite and positive.");
            }
            if (*attributes.outputZeroPoint < -128 ||
                *attributes.outputZeroPoint > 127)
            {
                throw ValidationError(
                    "INT8 output zero point must be in [-128, 127].");
            }
            outputType = DataType::Int8;
        }
        else
        {
            outputType = DataType::Int32;
        }
    }
    else if (attributes.inputScaleA != 1.0 ||
             attributes.inputScaleB != 1.0 ||
             attributes.inputZeroPointA != 0 ||
             attributes.inputZeroPointB != 0 ||
             attributes.outputScale.has_value() ||
             attributes.outputZeroPoint.has_value())
    {
        throw ValidationError(
            "Quantization attributes are only valid for INT8 MatMul.");
    }
    if (a.dataType == DataType::Int32)
    {
        throw ValidationError("INT32 MatMul inputs are not supported.");
    }

    const std::vector<std::size_t> outputShape = {a.shape[0], b.shape[1]};
    TensorDescriptor output{
        outputId,
        outputShape,
        outputType,
        MemoryLayout::RowMajor,
        makeContiguousStrides(outputShape, MemoryLayout::RowMajor)};
    validateTensorDescriptor(output);
    return output;
}

TensorDescriptor inferOperatorOutput(
    const OperatorNode& node,
    const TensorDescriptor& a,
    const TensorDescriptor& b)
{
    return inferOperatorOutput(node, std::vector<const TensorDescriptor*>{
                                         &a, &b});
}

TensorDescriptor inferConv2DOutput(
    TensorId outputId,
    const TensorDescriptor& input,
    const TensorDescriptor& weights,
    const TensorDescriptor* bias,
    const Conv2DAttributes& attributes)
{
    validateTensorDescriptor(input);
    validateTensorDescriptor(weights);
    if (input.shape.size() != 4 || weights.shape.size() != 4)
    {
        throw ValidationError(
            "Conv2D input and weights must have rank 4 (NCHW and OIHW).");
    }
    if (input.dataType != weights.dataType ||
        (input.dataType != DataType::Float32 &&
         input.dataType != DataType::Int8))
    {
        throw ValidationError(
            "Conv2D inputs and weights must both be FP32 or both be INT8.");
    }
    if (input.layout != MemoryLayout::RowMajor ||
        weights.layout != MemoryLayout::RowMajor ||
        input.strides !=
            makeContiguousStrides(input.shape, MemoryLayout::RowMajor) ||
        weights.strides !=
            makeContiguousStrides(weights.shape, MemoryLayout::RowMajor))
    {
        throw ValidationError(
            "Conv2D requires contiguous row-major NCHW input and OIHW weights.");
    }
    if (input.shape[1] != weights.shape[1])
    {
        throw ValidationError(
            "Conv2D input channel count must match the weight input channel dimension.");
    }
    if (bias != nullptr)
    {
        validateTensorDescriptor(*bias);
        const DataType expectedBiasType = input.dataType == DataType::Float32
            ? DataType::Float32
            : DataType::Int32;
        if (bias->shape.size() != 1 ||
            bias->shape[0] != weights.shape[0] ||
            bias->dataType != expectedBiasType ||
            bias->layout != MemoryLayout::RowMajor ||
            bias->strides != std::vector<std::size_t>{1})
        {
            throw ValidationError(
                "Conv2D bias must be a contiguous vector of output channels "
                "with the corresponding FP32 or INT32 type.");
        }
    }

    DataType outputType = input.dataType;
    if (input.dataType == DataType::Int8)
    {
        if (!std::isfinite(attributes.inputScale) ||
            attributes.inputScale <= 0.0 ||
            !std::isfinite(attributes.weightScale) ||
            attributes.weightScale <= 0.0)
        {
            throw ValidationError(
                "INT8 Conv2D scales must be finite and positive.");
        }
        if (attributes.inputZeroPoint < -128 ||
            attributes.inputZeroPoint > 127 ||
            attributes.weightZeroPoint < -128 ||
            attributes.weightZeroPoint > 127)
        {
            throw ValidationError(
                "INT8 Conv2D zero points must be in [-128, 127].");
        }
        if (attributes.outputScale.has_value() !=
            attributes.outputZeroPoint.has_value())
        {
            throw ValidationError(
                "INT8 Conv2D output scale and zero point must be supplied together.");
        }
        if (attributes.outputScale.has_value())
        {
            if (!std::isfinite(*attributes.outputScale) ||
                *attributes.outputScale <= 0.0 ||
                *attributes.outputZeroPoint < -128 ||
                *attributes.outputZeroPoint > 127)
            {
                throw ValidationError(
                    "INT8 Conv2D output quantization parameters are invalid.");
            }
            outputType = DataType::Int8;
        }
        else
        {
            outputType = DataType::Int32;
        }
    }
    else if (attributes.inputScale != 1.0 ||
             attributes.inputZeroPoint != 0 ||
             attributes.weightScale != 1.0 ||
             attributes.weightZeroPoint != 0 ||
             attributes.outputScale.has_value() ||
             attributes.outputZeroPoint.has_value())
    {
        throw ValidationError(
            "Quantization attributes are only valid for INT8 Conv2D.");
    }

    Conv2DParams params{
        Conv2DShape{
            input.shape[0], input.shape[1], input.shape[2], input.shape[3],
            weights.shape[0], weights.shape[2], weights.shape[3]},
        attributes.strideHeight,
        attributes.strideWidth,
        attributes.paddingHeight,
        attributes.paddingWidth};
    std::pair<std::size_t, std::size_t> outputSpatial;
    try
    {
        outputSpatial = conv2dOutputSpatialShape(params);
    }
    catch (const std::invalid_argument& error)
    {
        throw ValidationError(error.what());
    }

    const std::vector<std::size_t> outputShape{
        input.shape[0], weights.shape[0],
        outputSpatial.first, outputSpatial.second};
    TensorDescriptor output{
        outputId,
        outputShape,
        outputType,
        MemoryLayout::RowMajor,
        makeContiguousStrides(outputShape, MemoryLayout::RowMajor)};
    validateTensorDescriptor(output);
    return output;
}

TensorDescriptor inferOperatorOutput(
    const OperatorNode& node,
    const std::vector<const TensorDescriptor*>& inputs)
{
    if (std::any_of(inputs.begin(), inputs.end(),
                    [](const TensorDescriptor* input) {
                        return input == nullptr;
                    }))
    {
        throw ValidationError("Operator input descriptor cannot be null.");
    }
    if (node.type == OperatorType::MatMul)
    {
        if (inputs.size() != 2 ||
            !std::holds_alternative<MatMulAttributes>(node.attributes))
        {
            throw ValidationError(
                "MatMul operator " + std::to_string(node.id) +
                " requires two inputs and MatMul attributes.");
        }
        return inferMatMulOutput(
            node.output, *inputs[0], *inputs[1],
            std::get<MatMulAttributes>(node.attributes));
    }

    if (node.type == OperatorType::Conv2D)
    {
        if ((inputs.size() != 2 && inputs.size() != 3) ||
            !std::holds_alternative<Conv2DAttributes>(node.attributes))
        {
            throw ValidationError(
                "Conv2D operator " + std::to_string(node.id) +
                " requires input, weights, optional bias, and Conv2D attributes.");
        }
        return inferConv2DOutput(
            node.output, *inputs[0], *inputs[1],
            inputs.size() == 3 ? inputs[2] : nullptr,
            std::get<Conv2DAttributes>(node.attributes));
    }
    throw ValidationError("Operator " + std::to_string(node.id) +
                          " has an unsupported operator type.");
}
}
}

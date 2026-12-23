#include "convolution.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace
{
std::size_t checkedMultiply(std::size_t left, std::size_t right)
{
    if (right != 0 && left > std::numeric_limits<std::size_t>::max() / right)
    {
        throw std::invalid_argument("Convolution dimensions overflow size_t.");
    }
    return left * right;
}

std::size_t inputElementCount(const Conv2DShape& shape)
{
    return checkedMultiply(
        checkedMultiply(checkedMultiply(shape.batch, shape.inputChannels),
                        shape.inputHeight),
        shape.inputWidth);
}

std::size_t weightElementCount(const Conv2DShape& shape)
{
    return checkedMultiply(
        checkedMultiply(checkedMultiply(shape.outputChannels,
                                        shape.inputChannels),
                        shape.kernelHeight),
        shape.kernelWidth);
}

std::size_t outputElementCount(
    const Conv2DShape& shape,
    std::size_t outputHeight,
    std::size_t outputWidth)
{
    return checkedMultiply(
        checkedMultiply(checkedMultiply(shape.batch, shape.outputChannels),
                        outputHeight),
        outputWidth);
}

std::size_t reductionSize(const Conv2DShape& shape)
{
    return checkedMultiply(
        checkedMultiply(shape.inputChannels, shape.kernelHeight),
        shape.kernelWidth);
}

void validateBuffers(
    std::size_t inputSize,
    std::size_t weightSize,
    std::size_t biasSize,
    const Conv2DParams& params)
{
    const Conv2DShape& shape = params.shape;
    const auto outputSpatial = conv2dOutputSpatialShape(params);
    if (inputSize != inputElementCount(shape))
    {
        throw std::invalid_argument("Convolution input buffer size mismatch.");
    }
    if (weightSize != weightElementCount(shape))
    {
        throw std::invalid_argument("Convolution weight buffer size mismatch.");
    }
    if (biasSize != 0 && biasSize != shape.outputChannels)
    {
        throw std::invalid_argument(
            "Convolution bias must be empty or have one value per output channel.");
    }
    outputElementCount(shape, outputSpatial.first, outputSpatial.second);
}

void validateTileSize(std::size_t tileSize)
{
    if (tileSize == 0)
    {
        throw std::invalid_argument("Convolution tile size must be positive.");
    }
}

std::size_t inputIndex(
    const Conv2DShape& shape,
    std::size_t batch,
    std::size_t channel,
    std::size_t height,
    std::size_t width)
{
    return ((batch * shape.inputChannels + channel) * shape.inputHeight +
            height) *
               shape.inputWidth +
           width;
}

std::size_t weightIndex(
    const Conv2DShape& shape,
    std::size_t outputChannel,
    std::size_t inputChannel,
    std::size_t kernelHeight,
    std::size_t kernelWidth)
{
    return ((outputChannel * shape.inputChannels + inputChannel) *
                shape.kernelHeight +
            kernelHeight) *
               shape.kernelWidth +
           kernelWidth;
}

std::size_t outputIndex(
    const Conv2DShape& shape,
    std::size_t outputHeight,
    std::size_t outputWidth,
    std::size_t batch,
    std::size_t outputChannel,
    std::size_t height,
    std::size_t width)
{
    return ((batch * shape.outputChannels + outputChannel) * outputHeight +
            height) *
               outputWidth +
           width;
}

std::int32_t checkedBiasAdd(std::int32_t accumulator, std::int32_t bias)
{
    const std::int64_t result =
        static_cast<std::int64_t>(accumulator) + bias;
    if (result < std::numeric_limits<std::int32_t>::min() ||
        result > std::numeric_limits<std::int32_t>::max())
    {
        throw std::overflow_error(
            "INT8 convolution bias addition exceeded the INT32 range.");
    }
    return static_cast<std::int32_t>(result);
}

template <typename Scalar>
std::vector<Scalar> makeIm2ColChunk(
    const std::vector<Scalar>& input,
    const Conv2DParams& params,
    std::size_t firstPosition,
    std::size_t positionCount,
    std::size_t outputHeight,
    std::size_t outputWidth,
    Scalar paddingValue)
{
    const Conv2DShape& shape = params.shape;
    const std::size_t reduction = reductionSize(shape);
    std::vector<Scalar> columns(
        checkedMultiply(reduction, positionCount), paddingValue);
    const std::size_t positionsPerBatch =
        checkedMultiply(outputHeight, outputWidth);
    for (std::size_t localPosition = 0;
         localPosition < positionCount;
         ++localPosition)
    {
        const std::size_t flatPosition = firstPosition + localPosition;
        const std::size_t batch = flatPosition / positionsPerBatch;
        const std::size_t outputPosition = flatPosition % positionsPerBatch;
        const std::size_t outputY = outputPosition / outputWidth;
        const std::size_t outputX = outputPosition % outputWidth;
        std::size_t reductionIndex = 0;
        for (std::size_t inputChannel = 0;
             inputChannel < shape.inputChannels;
             ++inputChannel)
        {
            for (std::size_t kernelY = 0;
                 kernelY < shape.kernelHeight;
                 ++kernelY)
            {
                for (std::size_t kernelX = 0;
                     kernelX < shape.kernelWidth;
                     ++kernelX, ++reductionIndex)
                {
                    const std::size_t paddedY =
                        outputY * params.strideHeight + kernelY;
                    const std::size_t paddedX =
                        outputX * params.strideWidth + kernelX;
                    if (paddedY < params.paddingHeight ||
                        paddedX < params.paddingWidth)
                    {
                        continue;
                    }
                    const std::size_t inputY = paddedY - params.paddingHeight;
                    const std::size_t inputX = paddedX - params.paddingWidth;
                    if (inputY < shape.inputHeight &&
                        inputX < shape.inputWidth)
                    {
                        columns[reductionIndex * positionCount + localPosition] =
                            input[inputIndex(
                                shape, batch, inputChannel, inputY, inputX)];
                    }
                }
            }
        }
    }
    return columns;
}

template <typename Scalar>
std::vector<std::vector<Scalar>> unpackMatrix(
    const std::vector<Scalar>& values,
    std::size_t rows,
    std::size_t columns)
{
    std::vector<std::vector<Scalar>> matrix(
        rows, std::vector<Scalar>(columns));
    for (std::size_t row = 0; row < rows; ++row)
    {
        std::copy_n(
            values.begin() + static_cast<std::ptrdiff_t>(row * columns),
            columns,
            matrix[row].begin());
    }
    return matrix;
}
}

std::pair<std::size_t, std::size_t> conv2dOutputSpatialShape(
    const Conv2DParams& params)
{
    const Conv2DShape& shape = params.shape;
    if (shape.batch == 0 || shape.inputChannels == 0 ||
        shape.inputHeight == 0 || shape.inputWidth == 0 ||
        shape.outputChannels == 0 || shape.kernelHeight == 0 ||
        shape.kernelWidth == 0)
    {
        throw std::invalid_argument(
            "Convolution dimensions must all be greater than zero.");
    }
    if (params.strideHeight == 0 || params.strideWidth == 0)
    {
        throw std::invalid_argument("Convolution strides must be positive.");
    }

    const std::size_t maxSize = std::numeric_limits<std::size_t>::max();
    if (params.paddingHeight > (maxSize - shape.inputHeight) / 2 ||
        params.paddingWidth > (maxSize - shape.inputWidth) / 2)
    {
        throw std::invalid_argument("Convolution padding overflows size_t.");
    }
    const std::size_t paddedHeight =
        shape.inputHeight + 2 * params.paddingHeight;
    const std::size_t paddedWidth =
        shape.inputWidth + 2 * params.paddingWidth;
    if (shape.kernelHeight > paddedHeight ||
        shape.kernelWidth > paddedWidth)
    {
        throw std::invalid_argument(
            "Convolution kernel exceeds the padded input dimensions.");
    }
    return {
        (paddedHeight - shape.kernelHeight) / params.strideHeight + 1,
        (paddedWidth - shape.kernelWidth) / params.strideWidth + 1};
}

std::vector<float> conv2d_fp32_naive(
    const std::vector<float>& input,
    const std::vector<float>& weights,
    const std::vector<float>& bias,
    const Conv2DParams& params)
{
    const Conv2DShape& shape = params.shape;
    const auto outputSpatial = conv2dOutputSpatialShape(params);
    validateBuffers(input.size(), weights.size(), bias.size(), params);
    std::vector<float> output(
        outputElementCount(shape, outputSpatial.first, outputSpatial.second),
        0.0F);
    for (std::size_t batch = 0; batch < shape.batch; ++batch)
    {
        for (std::size_t outputChannel = 0;
             outputChannel < shape.outputChannels;
             ++outputChannel)
        {
            for (std::size_t outputY = 0;
                 outputY < outputSpatial.first;
                 ++outputY)
            {
                for (std::size_t outputX = 0;
                     outputX < outputSpatial.second;
                     ++outputX)
                {
                    float sum = bias.empty() ? 0.0F : bias[outputChannel];
                    for (std::size_t inputChannel = 0;
                         inputChannel < shape.inputChannels;
                         ++inputChannel)
                    {
                        for (std::size_t kernelY = 0;
                             kernelY < shape.kernelHeight;
                             ++kernelY)
                        {
                            for (std::size_t kernelX = 0;
                                 kernelX < shape.kernelWidth;
                                 ++kernelX)
                            {
                                const std::size_t paddedY =
                                    outputY * params.strideHeight + kernelY;
                                const std::size_t paddedX =
                                    outputX * params.strideWidth + kernelX;
                                if (paddedY < params.paddingHeight ||
                                    paddedX < params.paddingWidth)
                                {
                                    continue;
                                }
                                const std::size_t inputY =
                                    paddedY - params.paddingHeight;
                                const std::size_t inputX =
                                    paddedX - params.paddingWidth;
                                if (inputY >= shape.inputHeight ||
                                    inputX >= shape.inputWidth)
                                {
                                    continue;
                                }
                                sum +=
                                    input[inputIndex(shape, batch, inputChannel,
                                                     inputY, inputX)] *
                                    weights[weightIndex(
                                        shape, outputChannel, inputChannel,
                                        kernelY, kernelX)];
                            }
                        }
                    }
                    output[outputIndex(
                        shape, outputSpatial.first, outputSpatial.second,
                        batch, outputChannel, outputY, outputX)] = sum;
                }
            }
        }
    }
    return output;
}

std::vector<float> conv2d_fp32_blocked(
    const std::vector<float>& input,
    const std::vector<float>& weights,
    const std::vector<float>& bias,
    const Conv2DParams& params,
    std::size_t tileSize)
{
    validateTileSize(tileSize);
    const Conv2DShape& shape = params.shape;
    const auto outputSpatial = conv2dOutputSpatialShape(params);
    validateBuffers(input.size(), weights.size(), bias.size(), params);
    const std::size_t positionsPerBatch =
        checkedMultiply(outputSpatial.first, outputSpatial.second);
    const std::size_t totalPositions =
        checkedMultiply(shape.batch, positionsPerBatch);
    const std::size_t reduction = reductionSize(shape);
    const auto weightMatrix = unpackMatrix(
        weights, shape.outputChannels, reduction);
    std::vector<float> output(
        outputElementCount(shape, outputSpatial.first, outputSpatial.second),
        0.0F);

    for (std::size_t firstPosition = 0;
         firstPosition < totalPositions;)
    {
        const std::size_t positionCount =
            std::min(tileSize, totalPositions - firstPosition);
        const std::vector<float> columns = makeIm2ColChunk(
            input, params, firstPosition, positionCount,
            outputSpatial.first, outputSpatial.second, 0.0F);
        const FloatMatrix columnMatrix =
            unpackMatrix(columns, reduction, positionCount);
        const FloatMatrix product =
            gemm_fp32_blocked(weightMatrix, columnMatrix, tileSize);
        for (std::size_t outputChannel = 0;
             outputChannel < shape.outputChannels;
             ++outputChannel)
        {
            for (std::size_t localPosition = 0;
                 localPosition < positionCount;
                 ++localPosition)
            {
                const std::size_t flatPosition = firstPosition + localPosition;
                const std::size_t batch = flatPosition / positionsPerBatch;
                const std::size_t spatial = flatPosition % positionsPerBatch;
                const std::size_t outputY = spatial / outputSpatial.second;
                const std::size_t outputX = spatial % outputSpatial.second;
                output[outputIndex(
                    shape, outputSpatial.first, outputSpatial.second,
                    batch, outputChannel, outputY, outputX)] =
                    product[outputChannel][localPosition] +
                    (bias.empty() ? 0.0F : bias[outputChannel]);
            }
        }
        firstPosition += positionCount;
    }
    return output;
}

std::vector<std::int32_t> conv2d_int8_accumulate_naive(
    const std::vector<std::int8_t>& input,
    const std::vector<std::int8_t>& weights,
    const std::vector<std::int32_t>& bias,
    const Conv2DParams& params,
    const Int8Quantization& quantization)
{
    validateInt8Quantization(quantization);
    const Conv2DShape& shape = params.shape;
    const auto outputSpatial = conv2dOutputSpatialShape(params);
    validateBuffers(input.size(), weights.size(), bias.size(), params);
    std::vector<std::int32_t> output(
        outputElementCount(shape, outputSpatial.first, outputSpatial.second),
        0);
    for (std::size_t batch = 0; batch < shape.batch; ++batch)
    {
        for (std::size_t outputChannel = 0;
             outputChannel < shape.outputChannels;
             ++outputChannel)
        {
            for (std::size_t outputY = 0;
                 outputY < outputSpatial.first;
                 ++outputY)
            {
                for (std::size_t outputX = 0;
                     outputX < outputSpatial.second;
                     ++outputX)
                {
                    std::int32_t sum = 0;
                    for (std::size_t inputChannel = 0;
                         inputChannel < shape.inputChannels;
                         ++inputChannel)
                    {
                        for (std::size_t kernelY = 0;
                             kernelY < shape.kernelHeight;
                             ++kernelY)
                        {
                            for (std::size_t kernelX = 0;
                                 kernelX < shape.kernelWidth;
                                 ++kernelX)
                            {
                                const std::size_t paddedY =
                                    outputY * params.strideHeight + kernelY;
                                const std::size_t paddedX =
                                    outputX * params.strideWidth + kernelX;
                                if (paddedY < params.paddingHeight ||
                                    paddedX < params.paddingWidth)
                                {
                                    continue;
                                }
                                const std::size_t inputY =
                                    paddedY - params.paddingHeight;
                                const std::size_t inputX =
                                    paddedX - params.paddingWidth;
                                if (inputY >= shape.inputHeight ||
                                    inputX >= shape.inputWidth)
                                {
                                    continue;
                                }
                                const std::int64_t left =
                                    static_cast<std::int32_t>(input[inputIndex(
                                        shape, batch, inputChannel, inputY,
                                        inputX)]) - quantization.zeroPointA;
                                const std::int64_t right =
                                    static_cast<std::int32_t>(weights[weightIndex(
                                        shape, outputChannel, inputChannel,
                                        kernelY, kernelX)]) -
                                    quantization.zeroPointB;
                                const std::int64_t next =
                                    static_cast<std::int64_t>(sum) +
                                    left * right;
                                if (next <
                                        std::numeric_limits<std::int32_t>::min() ||
                                    next >
                                        std::numeric_limits<std::int32_t>::max())
                                {
                                    throw std::overflow_error(
                                        "INT8 convolution exceeded the INT32 range.");
                                }
                                sum = static_cast<std::int32_t>(next);
                            }
                        }
                    }
                    if (!bias.empty())
                    {
                        sum = checkedBiasAdd(sum, bias[outputChannel]);
                    }
                    output[outputIndex(
                        shape, outputSpatial.first, outputSpatial.second,
                        batch, outputChannel, outputY, outputX)] =
                        sum;
                }
            }
        }
    }
    return output;
}

std::vector<std::int32_t> conv2d_int8_accumulate_blocked(
    const std::vector<std::int8_t>& input,
    const std::vector<std::int8_t>& weights,
    const std::vector<std::int32_t>& bias,
    const Conv2DParams& params,
    const Int8Quantization& quantization,
    std::size_t tileSize)
{
    validateTileSize(tileSize);
    validateInt8Quantization(quantization);
    const Conv2DShape& shape = params.shape;
    const auto outputSpatial = conv2dOutputSpatialShape(params);
    validateBuffers(input.size(), weights.size(), bias.size(), params);
    const std::size_t positionsPerBatch =
        checkedMultiply(outputSpatial.first, outputSpatial.second);
    const std::size_t totalPositions =
        checkedMultiply(shape.batch, positionsPerBatch);
    const std::size_t reduction = reductionSize(shape);
    const auto weightMatrix = unpackMatrix(
        weights, shape.outputChannels, reduction);
    std::vector<std::int32_t> output(
        outputElementCount(shape, outputSpatial.first, outputSpatial.second),
        0);

    for (std::size_t firstPosition = 0;
         firstPosition < totalPositions;)
    {
        const std::size_t positionCount =
            std::min(tileSize, totalPositions - firstPosition);
        const std::vector<std::int8_t> columns = makeIm2ColChunk(
            input, params, firstPosition, positionCount,
            outputSpatial.first, outputSpatial.second,
            static_cast<std::int8_t>(quantization.zeroPointA));
        const Int8Matrix columnMatrix =
            unpackMatrix(columns, reduction, positionCount);
        const Int8Quantization gemmQuantization{
            quantization.scaleB,
            quantization.zeroPointB,
            quantization.scaleA,
            quantization.zeroPointA};
        const Int32Matrix product = gemm_int8_accumulate_blocked(
            weightMatrix, columnMatrix, gemmQuantization, tileSize);
        for (std::size_t outputChannel = 0;
             outputChannel < shape.outputChannels;
             ++outputChannel)
        {
            for (std::size_t localPosition = 0;
                 localPosition < positionCount;
                 ++localPosition)
            {
                const std::size_t flatPosition = firstPosition + localPosition;
                const std::size_t batch = flatPosition / positionsPerBatch;
                const std::size_t spatial = flatPosition % positionsPerBatch;
                const std::size_t outputY = spatial / outputSpatial.second;
                const std::size_t outputX = spatial % outputSpatial.second;
                const std::int32_t value = bias.empty()
                    ? product[outputChannel][localPosition]
                    : checkedBiasAdd(
                          product[outputChannel][localPosition],
                          bias[outputChannel]);
                output[outputIndex(
                    shape, outputSpatial.first, outputSpatial.second,
                    batch, outputChannel, outputY, outputX)] = value;
            }
        }
        firstPosition += positionCount;
    }
    return output;
}

std::vector<std::int8_t> conv2d_int8_requantize(
    const std::vector<std::int32_t>& accumulator,
    const Conv2DParams& params,
    const Int8Quantization& inputQuantization,
    const Int8Requantization& outputQuantization)
{
    const auto outputSpatial = conv2dOutputSpatialShape(params);
    const std::size_t expected =
        outputElementCount(params.shape, outputSpatial.first, outputSpatial.second);
    if (accumulator.size() != expected)
    {
        throw std::invalid_argument(
            "Convolution accumulator buffer size mismatch.");
    }
    const Int32Matrix matrix{accumulator};
    const Int8Matrix quantized = gemm_int8_requantize(
        matrix, inputQuantization, outputQuantization);
    return quantized.front();
}

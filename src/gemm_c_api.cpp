#include "gemm_c_api.h"

#include "gemm.h"
#include "gemm_typed.h"
#include "convolution.h"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>

namespace
{
thread_local std::string lastError;

template <typename GemmFunction>
int executeGemm(
    const double* aData,
    const double* bData,
    double* outputData,
    std::size_t m,
    std::size_t n,
    std::size_t k,
    GemmFunction gemmFunction)
{
    lastError.clear();

    if (aData == nullptr || bData == nullptr || outputData == nullptr ||
        m == 0 || n == 0 || k == 0)
    {
        lastError = "Matrix pointers and dimensions must be non-zero.";
        return CACHESENSE_GEMM_INVALID_ARGUMENT;
    }

    const std::size_t maxSize = std::numeric_limits<std::size_t>::max();
    if (m > maxSize / k || k > maxSize / n || m > maxSize / n)
    {
        lastError = "Matrix dimensions exceed the supported size.";
        return CACHESENSE_GEMM_INVALID_ARGUMENT;
    }

    try
    {
        Matrix a(m, std::vector<double>(k));
        Matrix b(k, std::vector<double>(n));

        for (std::size_t row = 0; row < m; ++row)
        {
            for (std::size_t column = 0; column < k; ++column)
            {
                a[row][column] = aData[row * k + column];
            }
        }
        for (std::size_t row = 0; row < k; ++row)
        {
            for (std::size_t column = 0; column < n; ++column)
            {
                b[row][column] = bData[row * n + column];
            }
        }

        const Matrix result = gemmFunction(a, b);
        for (std::size_t row = 0; row < m; ++row)
        {
            for (std::size_t column = 0; column < n; ++column)
            {
                outputData[row * n + column] = result[row][column];
            }
        }
        return CACHESENSE_GEMM_SUCCESS;
    }
    catch (const std::invalid_argument& error)
    {
        lastError = error.what();
        return CACHESENSE_GEMM_INVALID_ARGUMENT;
    }
    catch (const std::bad_alloc&)
    {
        lastError = "Insufficient memory for GEMM matrices.";
        return CACHESENSE_GEMM_ERROR;
    }
    catch (const std::overflow_error& error)
    {
        lastError = error.what();
        return CACHESENSE_GEMM_OVERFLOW;
    }
    catch (const std::exception& error)
    {
        lastError = error.what();
        return CACHESENSE_GEMM_ERROR;
    }
    catch (...)
    {
        lastError = "Unknown error while executing GEMM.";
        return CACHESENSE_GEMM_ERROR;
    }
}

template <typename Scalar, typename MatrixType, typename GemmFunction>
int executeTypedGemm(
    const Scalar* aData,
    const Scalar* bData,
    Scalar* outputData,
    std::size_t m,
    std::size_t n,
    std::size_t k,
    GemmFunction gemmFunction)
{
    lastError.clear();
    if (aData == nullptr || bData == nullptr || outputData == nullptr ||
        m == 0 || n == 0 || k == 0)
    {
        lastError = "Matrix pointers and dimensions must be non-zero.";
        return CACHESENSE_GEMM_INVALID_ARGUMENT;
    }
    const std::size_t maximum = std::numeric_limits<std::size_t>::max();
    if (m > maximum / k || k > maximum / n || m > maximum / n)
    {
        lastError = "Matrix dimensions exceed the supported size.";
        return CACHESENSE_GEMM_INVALID_ARGUMENT;
    }

    try
    {
        MatrixType a(m, std::vector<Scalar>(k));
        MatrixType b(k, std::vector<Scalar>(n));
        for (std::size_t row = 0; row < m; ++row)
        {
            for (std::size_t column = 0; column < k; ++column)
            {
                a[row][column] = aData[row * k + column];
            }
        }
        for (std::size_t row = 0; row < k; ++row)
        {
            for (std::size_t column = 0; column < n; ++column)
            {
                b[row][column] = bData[row * n + column];
            }
        }

        const MatrixType result = gemmFunction(a, b);
        for (std::size_t row = 0; row < m; ++row)
        {
            for (std::size_t column = 0; column < n; ++column)
            {
                outputData[row * n + column] = result[row][column];
            }
        }
        return CACHESENSE_GEMM_SUCCESS;
    }
    catch (const std::invalid_argument& error)
    {
        lastError = error.what();
        return CACHESENSE_GEMM_INVALID_ARGUMENT;
    }
    catch (const std::bad_alloc&)
    {
        lastError = "Insufficient memory for GEMM matrices.";
        return CACHESENSE_GEMM_ERROR;
    }
    catch (const std::overflow_error& error)
    {
        lastError = error.what();
        return CACHESENSE_GEMM_OVERFLOW;
    }
    catch (const std::exception& error)
    {
        lastError = error.what();
        return CACHESENSE_GEMM_ERROR;
    }
    catch (...)
    {
        lastError = "Unknown error while executing typed GEMM.";
        return CACHESENSE_GEMM_ERROR;
    }
}

int validateRawDimensions(
    const void* input,
    void* output,
    std::size_t m,
    std::size_t n)
{
    lastError.clear();
    if (input == nullptr || output == nullptr || m == 0 || n == 0)
    {
        lastError = "Matrix pointers and dimensions must be non-zero.";
        return CACHESENSE_GEMM_INVALID_ARGUMENT;
    }
    const std::size_t maximum = std::numeric_limits<std::size_t>::max();
    if (m > maximum / n)
    {
        lastError = "Matrix dimensions exceed the supported size.";
        return CACHESENSE_GEMM_INVALID_ARGUMENT;
    }
    return CACHESENSE_GEMM_SUCCESS;
}

struct Conv2DBufferCounts
{
    std::size_t input;
    std::size_t weights;
    std::size_t output;
};

std::size_t checkedProduct(std::size_t left, std::size_t right)
{
    if (right != 0 &&
        left > std::numeric_limits<std::size_t>::max() / right)
    {
        throw std::invalid_argument(
            "Convolution dimensions exceed the supported size.");
    }
    return left * right;
}

Conv2DBufferCounts conv2dBufferCounts(const Conv2DParams& params)
{
    const Conv2DShape& shape = params.shape;
    const auto outputSpatial = conv2dOutputSpatialShape(params);
    const std::size_t inputCount = checkedProduct(
        checkedProduct(
            checkedProduct(shape.batch, shape.inputChannels),
            shape.inputHeight),
        shape.inputWidth);
    const std::size_t weightCount = checkedProduct(
        checkedProduct(
            checkedProduct(shape.outputChannels, shape.inputChannels),
            shape.kernelHeight),
        shape.kernelWidth);
    const std::size_t outputCount = checkedProduct(
        checkedProduct(
            checkedProduct(shape.batch, shape.outputChannels),
            outputSpatial.first),
        outputSpatial.second);
    return {inputCount, weightCount, outputCount};
}

template <
    typename Scalar,
    typename BiasScalar,
    typename OutputScalar,
    typename Function>
int executeConv2D(
    const Scalar* input,
    const Scalar* weights,
    const BiasScalar* bias,
    OutputScalar* output,
    const Conv2DParams& params,
    std::size_t tileSize,
    Function&& function)
{
    lastError.clear();
    if (input == nullptr || weights == nullptr || output == nullptr)
    {
        lastError = "Convolution input, weights, and output pointers are required.";
        return CACHESENSE_GEMM_INVALID_ARGUMENT;
    }
    if (tileSize == 0)
    {
        lastError = "Convolution tile size must be positive.";
        return CACHESENSE_GEMM_INVALID_ARGUMENT;
    }

    try
    {
        const Conv2DBufferCounts counts = conv2dBufferCounts(params);
        const std::size_t maximumPointerBytes =
            static_cast<std::size_t>(
                std::numeric_limits<std::ptrdiff_t>::max());
        if (counts.input > maximumPointerBytes / sizeof(Scalar) ||
            counts.weights > maximumPointerBytes / sizeof(Scalar) ||
            counts.output > maximumPointerBytes / sizeof(OutputScalar) ||
            params.shape.outputChannels >
                maximumPointerBytes / sizeof(BiasScalar))
        {
            lastError = "Convolution buffer size exceeds the supported size.";
            return CACHESENSE_GEMM_INVALID_ARGUMENT;
        }
        const std::vector<Scalar> inputValues(input, input + counts.input);
        const std::vector<Scalar> weightValues(
            weights, weights + counts.weights);
        const std::vector<BiasScalar> biasValues = bias == nullptr
            ? std::vector<BiasScalar>{}
            : std::vector<BiasScalar>(
                  bias, bias + params.shape.outputChannels);
        const std::vector<OutputScalar> result = function(
            inputValues, weightValues, biasValues, params, tileSize);
        if (result.size() != counts.output)
        {
            lastError = "Convolution backend returned an unexpected output size.";
            return CACHESENSE_GEMM_ERROR;
        }
        std::copy(result.begin(), result.end(), output);
        return CACHESENSE_GEMM_SUCCESS;
    }
    catch (const std::invalid_argument& error)
    {
        lastError = error.what();
        return CACHESENSE_GEMM_INVALID_ARGUMENT;
    }
    catch (const std::overflow_error& error)
    {
        lastError = error.what();
        return CACHESENSE_GEMM_OVERFLOW;
    }
    catch (const std::bad_alloc&)
    {
        lastError = "Insufficient memory for convolution buffers.";
        return CACHESENSE_GEMM_ERROR;
    }
    catch (const std::exception& error)
    {
        lastError = error.what();
        return CACHESENSE_GEMM_ERROR;
    }
    catch (...)
    {
        lastError = "Unknown error while executing Conv2D.";
        return CACHESENSE_GEMM_ERROR;
    }
}
}

extern "C" int cachesense_gemm(
    const double* a,
    const double* b,
    double* output,
    size_t m,
    size_t n,
    size_t k,
    CachesenseGemmAlgorithm algorithm,
    size_t block_size)
{
    switch (algorithm)
    {
    case CACHESENSE_GEMM_NAIVE:
        return cachesense_gemm_naive(a, b, output, m, n, k);
    case CACHESENSE_GEMM_BLOCKED:
        return cachesense_gemm_blocked(a, b, output, m, n, k, block_size);
    case CACHESENSE_GEMM_SIMD:
        return cachesense_gemm_simd(a, b, output, m, n, k, block_size);
    default:
        lastError = "Unknown GEMM algorithm.";
        return CACHESENSE_GEMM_INVALID_ARGUMENT;
    }
}

extern "C" int cachesense_gemm_naive(
    const double* a,
    const double* b,
    double* output,
    size_t m,
    size_t n,
    size_t k)
{
    return executeGemm(
        a, b, output, m, n, k,
        [](const Matrix& left, const Matrix& right) {
            return gemm_naive(left, right);
        });
}

extern "C" int cachesense_gemm_blocked(
    const double* a,
    const double* b,
    double* output,
    size_t m,
    size_t n,
    size_t k,
    size_t block_size)
{
    if (block_size == 0)
    {
        lastError = "Block size must be greater than zero.";
        return CACHESENSE_GEMM_INVALID_ARGUMENT;
    }
    return executeGemm(
        a, b, output, m, n, k,
        [block_size](const Matrix& left, const Matrix& right) {
            return gemm_blocked(left, right, block_size);
        });
}

extern "C" int cachesense_gemm_simd(
    const double* a,
    const double* b,
    double* output,
    size_t m,
    size_t n,
    size_t k,
    size_t block_size)
{
    if (block_size == 0)
    {
        lastError = "Block size must be greater than zero.";
        return CACHESENSE_GEMM_INVALID_ARGUMENT;
    }
    return executeGemm(
        a, b, output, m, n, k,
        [block_size](const Matrix& left, const Matrix& right) {
            return gemm_simd(left, right, block_size);
        });
}

extern "C" int cachesense_gemm_fp32_naive(
    const float* a,
    const float* b,
    float* output,
    size_t m,
    size_t n,
    size_t k)
{
    return executeTypedGemm<float, FloatMatrix>(
        a, b, output, m, n, k,
        [](const FloatMatrix& left, const FloatMatrix& right) {
            return gemm_fp32_naive(left, right);
        });
}

extern "C" int cachesense_gemm_fp32_blocked(
    const float* a,
    const float* b,
    float* output,
    size_t m,
    size_t n,
    size_t k,
    size_t block_size)
{
    if (block_size == 0)
    {
        lastError = "Block size must be greater than zero.";
        return CACHESENSE_GEMM_INVALID_ARGUMENT;
    }
    return executeTypedGemm<float, FloatMatrix>(
        a, b, output, m, n, k,
        [block_size](const FloatMatrix& left, const FloatMatrix& right) {
            return gemm_fp32_blocked(left, right, block_size);
        });
}

extern "C" int cachesense_gemm_int8_accumulate(
    const int8_t* a,
    const int8_t* b,
    int32_t* output,
    size_t m,
    size_t n,
    size_t k,
    size_t block_size,
    double scale_a,
    int32_t zero_point_a,
    double scale_b,
    int32_t zero_point_b)
{
    lastError.clear();
    if (a == nullptr || b == nullptr || output == nullptr ||
        m == 0 || n == 0 || k == 0)
    {
        lastError = "Matrix pointers and dimensions must be non-zero.";
        return CACHESENSE_GEMM_INVALID_ARGUMENT;
    }
    const std::size_t maximum = std::numeric_limits<std::size_t>::max();
    if (m > maximum / k || k > maximum / n || m > maximum / n ||
        m * k > maximum / sizeof(std::int8_t) ||
        k * n > maximum / sizeof(std::int8_t) ||
        m * n > maximum / sizeof(std::int32_t))
    {
        lastError = "Matrix dimensions exceed the supported size.";
        return CACHESENSE_GEMM_INVALID_ARGUMENT;
    }
    if (block_size == 0)
    {
        lastError = "Block size must be greater than zero.";
        return CACHESENSE_GEMM_INVALID_ARGUMENT;
    }
    try
    {
        const Int8Quantization quantization{
            scale_a, zero_point_a, scale_b, zero_point_b};
        Int8Matrix left(m, std::vector<std::int8_t>(k));
        Int8Matrix right(k, std::vector<std::int8_t>(n));
        for (std::size_t row = 0; row < m; ++row)
        {
            for (std::size_t column = 0; column < k; ++column)
            {
                left[row][column] = a[row * k + column];
            }
        }
        for (std::size_t row = 0; row < k; ++row)
        {
            for (std::size_t column = 0; column < n; ++column)
            {
                right[row][column] = b[row * n + column];
            }
        }
        const Int32Matrix accumulated = gemm_int8_accumulate_blocked(
            left, right, quantization, block_size);
        for (std::size_t row = 0; row < m; ++row)
        {
            for (std::size_t column = 0; column < n; ++column)
            {
                output[row * n + column] = accumulated[row][column];
            }
        }
        return CACHESENSE_GEMM_SUCCESS;
    }
    catch (const std::overflow_error& error)
    {
        lastError = error.what();
        return CACHESENSE_GEMM_OVERFLOW;
    }
    catch (const std::invalid_argument& error)
    {
        lastError = error.what();
        return CACHESENSE_GEMM_INVALID_ARGUMENT;
    }
    catch (const std::bad_alloc&)
    {
        lastError = "Insufficient memory for GEMM matrices.";
        return CACHESENSE_GEMM_ERROR;
    }
    catch (const std::exception& error)
    {
        lastError = error.what();
        return CACHESENSE_GEMM_ERROR;
    }
    catch (...)
    {
        lastError = "Unknown error while executing INT8 GEMM.";
        return CACHESENSE_GEMM_ERROR;
    }
}

extern "C" int cachesense_gemm_int8_requantize(
    const int32_t* accumulator,
    int8_t* output,
    size_t m,
    size_t n,
    double scale_a,
    int32_t zero_point_a,
    double scale_b,
    int32_t zero_point_b,
    double output_scale,
    int32_t output_zero_point)
{
    const int dimensionsStatus =
        validateRawDimensions(accumulator, output, m, n);
    if (dimensionsStatus != CACHESENSE_GEMM_SUCCESS)
    {
        return dimensionsStatus;
    }
    try
    {
        const Int8Quantization inputQuantization{
            scale_a, zero_point_a, scale_b, zero_point_b};
        const Int8Requantization outputQuantization{
            output_scale, output_zero_point};
        Int32Matrix values(m, std::vector<std::int32_t>(n));
        for (std::size_t row = 0; row < m; ++row)
        {
            for (std::size_t column = 0; column < n; ++column)
            {
                values[row][column] = accumulator[row * n + column];
            }
        }
        const Int8Matrix result = gemm_int8_requantize(
            values, inputQuantization, outputQuantization);
        for (std::size_t row = 0; row < m; ++row)
        {
            for (std::size_t column = 0; column < n; ++column)
            {
                output[row * n + column] = result[row][column];
            }
        }
        lastError.clear();
        return CACHESENSE_GEMM_SUCCESS;
    }
    catch (const std::invalid_argument& error)
    {
        lastError = error.what();
        return CACHESENSE_GEMM_INVALID_ARGUMENT;
    }
    catch (const std::exception& error)
    {
        lastError = error.what();
        return CACHESENSE_GEMM_ERROR;
    }
    catch (...)
    {
        lastError = "Unknown error while requantizing INT8 output.";
        return CACHESENSE_GEMM_ERROR;
    }
}

extern "C" int cachesense_conv2d_fp32_blocked(
    const float* input,
    const float* weights,
    const float* bias,
    float* output,
    size_t batch,
    size_t input_channels,
    size_t input_height,
    size_t input_width,
    size_t output_channels,
    size_t kernel_height,
    size_t kernel_width,
    size_t stride_height,
    size_t stride_width,
    size_t padding_height,
    size_t padding_width,
    size_t tile_size)
{
    const Conv2DParams params{
        Conv2DShape{
            batch, input_channels, input_height, input_width,
            output_channels, kernel_height, kernel_width},
        stride_height, stride_width, padding_height, padding_width};
    return executeConv2D<float, float, float>(
        input, weights, bias, output, params, tile_size,
        [](const std::vector<float>& inputValues,
           const std::vector<float>& weightValues,
           const std::vector<float>& biasValues,
           const Conv2DParams& convParams,
           std::size_t tile) {
            return conv2d_fp32_blocked(
                inputValues, weightValues, biasValues, convParams, tile);
        });
}

extern "C" int cachesense_conv2d_int8_accumulate_blocked(
    const int8_t* input,
    const int8_t* weights,
    const int32_t* bias,
    int32_t* output,
    size_t batch,
    size_t input_channels,
    size_t input_height,
    size_t input_width,
    size_t output_channels,
    size_t kernel_height,
    size_t kernel_width,
    size_t stride_height,
    size_t stride_width,
    size_t padding_height,
    size_t padding_width,
    size_t tile_size,
    double input_scale,
    int32_t input_zero_point,
    double weight_scale,
    int32_t weight_zero_point)
{
    lastError.clear();
    const Conv2DParams params{
        Conv2DShape{
            batch, input_channels, input_height, input_width,
            output_channels, kernel_height, kernel_width},
        stride_height, stride_width, padding_height, padding_width};
    const Int8Quantization quantization{
        input_scale, input_zero_point, weight_scale, weight_zero_point};
    return executeConv2D<std::int8_t, std::int32_t, std::int32_t>(
        input, weights, bias, output, params, tile_size,
        [&quantization](const std::vector<std::int8_t>& inputValues,
                        const std::vector<std::int8_t>& weightValues,
                        const std::vector<std::int32_t>& biasValues,
                        const Conv2DParams& convParams,
                        std::size_t tile) {
            return conv2d_int8_accumulate_blocked(
                inputValues, weightValues, biasValues, convParams,
                quantization, tile);
        });
}

extern "C" const char* cachesense_gemm_last_error(void)
{
    return lastError.c_str();
}

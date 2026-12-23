#ifndef CACHESENSE_GEMM_C_API_H
#define CACHESENSE_GEMM_C_API_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#if defined(CACHESENSE_GEMM_BUILD)
#define CACHESENSE_GEMM_API __declspec(dllexport)
#else
#define CACHESENSE_GEMM_API __declspec(dllimport)
#endif
#else
#define CACHESENSE_GEMM_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C"
{
#endif

typedef enum CachesenseGemmStatus
{
    CACHESENSE_GEMM_SUCCESS = 0,
    CACHESENSE_GEMM_INVALID_ARGUMENT = 1,
    CACHESENSE_GEMM_ERROR = 2,
    CACHESENSE_GEMM_OVERFLOW = 3
} CachesenseGemmStatus;

typedef enum CachesenseGemmAlgorithm
{
    CACHESENSE_GEMM_NAIVE = 0,
    CACHESENSE_GEMM_BLOCKED = 1,
    CACHESENSE_GEMM_SIMD = 2
} CachesenseGemmAlgorithm;

/* Inputs and output use contiguous row-major FP64 storage:
   A is M x K, B is K x N, and output is M x N. */
CACHESENSE_GEMM_API int cachesense_gemm(
    const double* a,
    const double* b,
    double* output,
    size_t m,
    size_t n,
    size_t k,
    CachesenseGemmAlgorithm algorithm,
    size_t block_size);

CACHESENSE_GEMM_API int cachesense_gemm_naive(
    const double* a,
    const double* b,
    double* output,
    size_t m,
    size_t n,
    size_t k);

CACHESENSE_GEMM_API int cachesense_gemm_blocked(
    const double* a,
    const double* b,
    double* output,
    size_t m,
    size_t n,
    size_t k,
    size_t block_size);

CACHESENSE_GEMM_API int cachesense_gemm_simd(
    const double* a,
    const double* b,
    double* output,
    size_t m,
    size_t n,
    size_t k,
    size_t block_size);

/* FP32 row-major GEMM. The caller owns all buffers; output holds M x N values. */
CACHESENSE_GEMM_API int cachesense_gemm_fp32_naive(
    const float* a,
    const float* b,
    float* output,
    size_t m,
    size_t n,
    size_t k);

CACHESENSE_GEMM_API int cachesense_gemm_fp32_blocked(
    const float* a,
    const float* b,
    float* output,
    size_t m,
    size_t n,
    size_t k,
    size_t block_size);

/* INT8 inputs are signed quantized values. Accumulator output is row-major
   INT32. Exact centered accumulation outside INT32 returns OVERFLOW. */
CACHESENSE_GEMM_API int cachesense_gemm_int8_accumulate(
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
    int32_t zero_point_b);

/* Requantize row-major INT32 accumulators to signed INT8. Uses
   round-to-nearest with ties away from zero and saturates to [-128, 127]. */
CACHESENSE_GEMM_API int cachesense_gemm_int8_requantize(
    const int32_t* accumulator,
    int8_t* output,
    size_t m,
    size_t n,
    double scale_a,
    int32_t zero_point_a,
    double scale_b,
    int32_t zero_point_b,
    double output_scale,
    int32_t output_zero_point);

/* Blocked NCHW/OIHW Conv2D. Bias is optional (pass NULL). All buffers are
   caller-owned contiguous arrays. INT8 bias is INT32 in accumulator units. */
CACHESENSE_GEMM_API int cachesense_conv2d_fp32_blocked(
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
    size_t tile_size);

CACHESENSE_GEMM_API int cachesense_conv2d_int8_accumulate_blocked(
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
    int32_t weight_zero_point);

/* Returns a thread-local error message valid until the next API call. */
CACHESENSE_GEMM_API const char* cachesense_gemm_last_error(void);

#ifdef __cplusplus
}
#endif

#endif

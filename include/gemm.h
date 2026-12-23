#ifndef CACHESENSE_GEMM_H
#define CACHESENSE_GEMM_H

#include <cstddef>
#include <vector>

using Matrix = std::vector<std::vector<double>>;

Matrix gemm(const Matrix& a, const Matrix& b);
Matrix gemm_naive(const Matrix& a, const Matrix& b);
Matrix gemm_blocked(const Matrix& a, const Matrix& b, std::size_t blockSize);
Matrix gemm_simd(
    const Matrix& a,
    const Matrix& b,
    std::size_t blockSize = 64);

#endif

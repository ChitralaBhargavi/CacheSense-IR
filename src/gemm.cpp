#include "gemm.h"

#include <algorithm>
#include <stdexcept>
#include <string>

#if defined(__GNUC__) && (defined(__i386__) || defined(__x86_64__))
#include <immintrin.h>
#define CACHESENSE_HAS_TARGET_AVX2 1
#else
#define CACHESENSE_HAS_TARGET_AVX2 0
#endif

namespace
{
std::size_t getColumnCount(const Matrix& matrix, const char* name)
{
    if (matrix.empty() || matrix.front().empty())
    {
        throw std::invalid_argument(std::string(name) + " must have at least one row and one column");
    }

    const std::size_t columnCount = matrix.front().size();
    for (const auto& row : matrix)
    {
        if (row.size() != columnCount)
        {
            throw std::invalid_argument(std::string(name) + " must be rectangular");
        }
    }

    return columnCount;
}

#if CACHESENSE_HAS_TARGET_AVX2
__attribute__((target("avx2")))
Matrix gemmSimdAvx2(
    const Matrix& a,
    const Matrix& b,
    std::size_t blockSize)
{
    const std::size_t m = a.size();
    const std::size_t n = b.front().size();
    const std::size_t k = a.front().size();
    Matrix c(m, std::vector<double>(n, 0.0));

    for (std::size_t iBlock = 0; iBlock < m; iBlock += blockSize)
    {
        const std::size_t iEnd = iBlock + std::min(blockSize, m - iBlock);
        for (std::size_t kBlock = 0; kBlock < k; kBlock += blockSize)
        {
            const std::size_t kEnd = kBlock + std::min(blockSize, k - kBlock);
            for (std::size_t jBlock = 0; jBlock < n; jBlock += blockSize)
            {
                const std::size_t jEnd = jBlock + std::min(blockSize, n - jBlock);

                for (std::size_t i = iBlock; i < iEnd; ++i)
                {
                    for (std::size_t inner = kBlock; inner < kEnd; ++inner)
                    {
                        const __m256d aValues = _mm256_set1_pd(a[i][inner]);
                        std::size_t j = jBlock;
                        for (; j + 4 <= jEnd; j += 4)
                        {
                            const __m256d bValues =
                                _mm256_loadu_pd(&b[inner][j]);
                            const __m256d cValues = _mm256_loadu_pd(&c[i][j]);
                            const __m256d products =
                                _mm256_mul_pd(aValues, bValues);
                            _mm256_storeu_pd(
                                &c[i][j], _mm256_add_pd(cValues, products));
                        }

                        for (; j < jEnd; ++j)
                        {
                            c[i][j] += a[i][inner] * b[inner][j];
                        }
                    }
                }
            }
        }
    }

    return c;
}
#endif
}

Matrix gemm_naive(const Matrix& a, const Matrix& b)
{
    const std::size_t aColumns = getColumnCount(a, "A");
    const std::size_t bColumns = getColumnCount(b, "B");

    if (aColumns != b.size())
    {
        throw std::invalid_argument("A's column count must match B's row count");
    }

    const std::size_t m = a.size();
    const std::size_t n = bColumns;
    const std::size_t k = aColumns;
    Matrix c(m, std::vector<double>(n, 0.0));

    for (std::size_t i = 0; i < m; ++i)
    {
        for (std::size_t j = 0; j < n; ++j)
        {
            for (std::size_t inner = 0; inner < k; ++inner)
            {
                c[i][j] += a[i][inner] * b[inner][j];
            }
        }
    }

    return c;
}

Matrix gemm(const Matrix& a, const Matrix& b)
{
    return gemm_naive(a, b);
}

Matrix gemm_blocked(const Matrix& a, const Matrix& b, std::size_t blockSize)
{
    const std::size_t aColumns = getColumnCount(a, "A");
    const std::size_t bColumns = getColumnCount(b, "B");

    if (aColumns != b.size())
    {
        throw std::invalid_argument("A's column count must match B's row count");
    }
    if (blockSize == 0)
    {
        throw std::invalid_argument("Block size must be greater than zero");
    }

    const std::size_t m = a.size();
    const std::size_t n = bColumns;
    const std::size_t k = aColumns;
    Matrix c(m, std::vector<double>(n, 0.0));

    for (std::size_t iBlock = 0; iBlock < m; iBlock += blockSize)
    {
        const std::size_t iEnd = iBlock + std::min(blockSize, m - iBlock);
        for (std::size_t kBlock = 0; kBlock < k; kBlock += blockSize)
        {
            const std::size_t kEnd = kBlock + std::min(blockSize, k - kBlock);
            for (std::size_t jBlock = 0; jBlock < n; jBlock += blockSize)
            {
                const std::size_t jEnd = jBlock + std::min(blockSize, n - jBlock);

                for (std::size_t i = iBlock; i < iEnd; ++i)
                {
                    for (std::size_t inner = kBlock; inner < kEnd; ++inner)
                    {
                        const double aValue = a[i][inner];
                        for (std::size_t j = jBlock; j < jEnd; ++j)
                        {
                            c[i][j] += aValue * b[inner][j];
                        }
                    }
                }
            }
        }
    }

    return c;
}

Matrix gemm_simd(const Matrix& a, const Matrix& b, std::size_t blockSize)
{
    const std::size_t aColumns = getColumnCount(a, "A");
    getColumnCount(b, "B");

    if (aColumns != b.size())
    {
        throw std::invalid_argument("A's column count must match B's row count");
    }
    if (blockSize == 0)
    {
        throw std::invalid_argument("Block size must be greater than zero");
    }

#if CACHESENSE_HAS_TARGET_AVX2
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2"))
    {
        return gemmSimdAvx2(a, b, blockSize);
    }
#endif

    return gemm_blocked(a, b, blockSize);
}

#include "gemm.h"

#include <chrono>
#include <iostream>

namespace
{
void printMatrix(const char* label, const Matrix& matrix)
{
    std::cout << label << ":\n";
    for (const auto& row : matrix)
    {
        std::cout << "[ ";
        for (double value : row)
        {
            std::cout << value << ' ';
        }
        std::cout << "]\n";
    }
}
}

int main()
{
    const Matrix a = {{1, 2, 3}, {4, 5, 6}};
    const Matrix b = {{7, 8}, {9, 10}, {11, 12}};
    const Matrix expected = {{58, 64}, {139, 154}};

    std::cout << "CacheSense-IR Engine\n"
              << "Engine Status: Started\n"
              << "Compiler: C++17\n"
              << "Module: GEMM Kernel Development\n\n";

    printMatrix("A", a);
    printMatrix("B", b);

    const auto start = std::chrono::steady_clock::now();
    const Matrix c = gemm(a, b);
    const auto end = std::chrono::steady_clock::now();
    const auto elapsed =
        std::chrono::duration<double, std::milli>(end - start).count();

    printMatrix("C = A x B", c);
    std::cout << "Execution time: " << elapsed << " ms\n";

    if (c != expected)
    {
        std::cerr << "GEMM test failed: output does not match expected matrix.\n";
        return 1;
    }

    std::cout << "GEMM test passed.\n";
    return 0;
}

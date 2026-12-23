#include "ir/cache_geometry.h"
#include "ir/diagnostic.h"
#include "ir/graph.h"
#include "ir/lowering.h"
#include "ir/tile_optimizer.h"

#include <cmath>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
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
              "expected diagnostic containing '" + expectedText + "', got '" +
                  error.what() + "'");
        return;
    }
    throw std::runtime_error("Expected ValidationError containing '" +
                             expectedText + "'.");
}

CacheGeometry geometry(
    std::size_t l1,
    std::size_t l2,
    std::string source = "explicit test configuration")
{
    return CacheGeometry{l1, l2, 64, std::nullopt, std::move(source)};
}

TensorDescriptor tensor(TensorId id, std::vector<std::size_t> shape)
{
    return TensorDescriptor{
        id,
        shape,
        DataType::Float64,
        MemoryLayout::RowMajor,
        makeContiguousStrides(shape, MemoryLayout::RowMajor)};
}

ComputationalGraph makeGraph()
{
    ComputationalGraph graph;
    graph.addTensor(tensor(1, {5, 7}));
    graph.addTensor(tensor(2, {7, 6}));
    graph.addTensor(tensor(3, {5, 6}));
    graph.addGraphInput(1);
    graph.addGraphInput(2);
    graph.addGraphOutput(3);
    graph.addOperator(OperatorNode{
        1, OperatorType::MatMul, {1, 2}, 3, MatMulAttributes{}});
    return graph;
}

std::vector<double> reference(
    const std::vector<double>& a,
    const std::vector<double>& b,
    std::size_t m,
    std::size_t n,
    std::size_t k)
{
    std::vector<double> result(m * n, 0.0);
    for (std::size_t i = 0; i < m; ++i)
    {
        for (std::size_t j = 0; j < n; ++j)
        {
            for (std::size_t inner = 0; inner < k; ++inner)
            {
                result[i * n + j] += a[i * k + inner] * b[inner * n + j];
            }
        }
    }
    return result;
}

void testCandidateGenerationAndFiltering()
{
    TileCandidatePolicy policy;
    policy.choices = {64, 0, 16, 32, 16, 128};
    const auto candidates = generateTileCandidates(policy);
    check(candidates == std::vector<std::size_t>({16, 32, 64, 128}),
          "candidate generator should filter zero/duplicates and sort");

    const TileSelection selected =
        selectCacheAwareTile(64, 64, 64, geometry(4096, 8192), policy);
    check(selected.tileSize == 16,
          "only the smallest candidate should fit the constrained L2 budget");
    check(selected.candidates.size() == 4,
          "evaluation should report every valid unique candidate");
    check(selected.candidates.front().feasible,
          "small candidate should fit");
    check(!selected.candidates.back().feasible,
          "large candidate should be rejected by configured cache budget");
}

void testCacheCapacityAndDeterminism()
{
    TileCandidatePolicy policy;
    const CacheGeometry small = geometry(4096, 32768);
    const CacheGeometry large = geometry(65536, 1048576);

    const TileSelection smallResult =
        selectCacheAwareTile(512, 512, 512, small, policy);
    const TileSelection largeResult =
        selectCacheAwareTile(512, 512, 512, large, policy);
    const TileSelection repeat =
        selectCacheAwareTile(512, 512, 512, large, policy);
    check(smallResult.tileSize < largeResult.tileSize,
          "larger configured caches should permit a larger candidate");
    check(largeResult.tileSize == repeat.tileSize &&
              largeResult.reason == repeat.reason,
          "selection should be deterministic");

    const TileSelection smallMatrix =
        selectCacheAwareTile(4, 8, 3, large, policy);
    check(smallMatrix.tileSize == 128,
          "working-set dimensions should shrink for small matrices");
}

void testInvalidGeometryAndPolicy()
{
    expectValidationError(
        [] { validateCacheGeometry(geometry(0, 32768)); },
        "greater than zero");
    expectValidationError(
        [] { validateCacheGeometry(geometry(8192, 4096)); },
        "cannot exceed");
    expectValidationError(
        [] {
            CacheGeometry invalid{4096, 32768, 64, 0, "test"};
            validateCacheGeometry(invalid);
        },
        "associativity");
    expectValidationError(
        [] {
            TileCandidatePolicy invalid;
            invalid.choices = {0, 0};
            generateTileCandidates(invalid);
        },
        "at least one positive");
    expectValidationError(
        [] {
            TileCandidatePolicy invalid;
            invalid.l2BudgetFraction = 1.1L;
            generateTileCandidates(invalid);
        },
        "in (0, 1]");
    expectValidationError(
        [] {
            selectCacheAwareTile(0, 2, 2, geometry(4096, 32768));
        },
        "dimensions");
    expectValidationError(
        [] {
            selectCacheAwareTile(64, 64, 64, geometry(64, 64));
        },
        "No tile candidate fits");
}

void testTilePropagatesAndExecutes()
{
    const ComputationalGraph graph = makeGraph();
    SelectionPolicy kernelPolicy;
    kernelPolicy.naiveMaxOperations = 0;
    kernelPolicy.simdMinOperations = 1;

    TileCandidatePolicy tilePolicy;
    tilePolicy.choices = {16, 32, 64, 128};
    const CacheGeometry configuredGeometry = geometry(4096, 8192);
    const TileSelection expectedSelection =
        selectCacheAwareTile(5, 6, 7, configuredGeometry, tilePolicy);
    const LoweredMatMul lowered = lowerMatMul(
        graph,
        1,
        kernelPolicy,
        HardwareCapabilities{false},
        configuredGeometry,
        tilePolicy);
    const LoweredMatMul simdLowered = lowerMatMul(
        graph,
        1,
        kernelPolicy,
        HardwareCapabilities{true},
        configuredGeometry,
        tilePolicy);

    check(lowered.tileSelection.has_value(),
          "cache-aware lowering should retain the tile selection report");
    check(lowered.selection.blockSize == expectedSelection.tileSize,
          "selected tile should propagate to the GEMM execution setting");
    check(lowered.selection.backend == GemmBackend::Blocked,
          "SIMD-disabled hardware profile should dispatch blocked GEMM");
    check(simdLowered.selection.backend == GemmBackend::SimdDispatcher,
          "SIMD-capable hardware profile should select SIMD dispatcher");
    check(simdLowered.selection.blockSize == expectedSelection.tileSize,
          "cache-selected tile should propagate to SIMD dispatch");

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
    const auto actual = lowered.execute(a, b);
    const auto simdActual = simdLowered.execute(a, b);
    const auto expected = reference(a, b, 5, 6, 7);
    check(actual.size() == expected.size(),
          "lowered cache-aware GEMM output should have correct size");
    for (std::size_t i = 0; i < actual.size(); ++i)
    {
        check(std::fabs(actual[i] - expected[i]) < 1.0e-12,
              "cache-aware lowered result should match independent reference");
        check(std::fabs(simdActual[i] - expected[i]) < 1.0e-12,
              "cache-aware SIMD result should match independent reference");
    }
}
}

int main()
{
    try
    {
        testCandidateGenerationAndFiltering();
        testCacheCapacityAndDeterminism();
        testInvalidGeometryAndPolicy();
        testTilePropagatesAndExecutes();
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }

    std::cout << "All tile optimizer tests passed.\n";
    return 0;
}

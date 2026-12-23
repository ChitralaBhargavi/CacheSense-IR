#include "ir/autotuner.h"
#include "ir/diagnostic.h"
#include "ir/graph.h"
#include "ir/tensor_descriptor.h"

#include <cmath>
#include <iostream>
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
void expectValidationError(Function function, const std::string& fragment)
{
    try
    {
        function();
    }
    catch (const ValidationError& error)
    {
        check(std::string(error.what()).find(fragment) != std::string::npos,
              "expected diagnostic fragment '" + fragment + "', got '" +
                  error.what() + "'");
        return;
    }
    throw std::runtime_error("Expected ValidationError containing " + fragment);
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
    graph.addTensor(tensor(1, {2, 3}));
    graph.addTensor(tensor(2, {3, 2}));
    graph.addTensor(tensor(3, {2, 2}));
    graph.addGraphInput(1);
    graph.addGraphInput(2);
    graph.addGraphOutput(3);
    graph.addOperator(OperatorNode{
        7, OperatorType::MatMul, {1, 2}, 3, MatMulAttributes{}});
    return graph;
}

std::vector<double> fixedSamples(
    const KernelCandidate& candidate,
    const std::function<Matrix()>&,
    std::size_t,
    std::size_t repetitions)
{
    double sample = 3.0;
    if (candidate.backend == GemmBackend::Naive)
    {
        sample = 5.0;
    }
    else if (candidate.backend == GemmBackend::Blocked &&
             candidate.tileSize == 16)
    {
        sample = 2.0;
    }
    return std::vector<double>(repetitions, sample);
}

void testCandidateGeneration()
{
    AutotuneOptions options;
    options.blockedTileSizes = {64, 0, 16, 16, 32};
    options.simdTileSizes = {32};
    const CandidateGenerationResult generated = generateAutotuneCandidates(
        8, 6, 7, SelectionPolicy{}, HardwareCapabilities{false}, options);
    check(generated.candidates.size() == 4,
          "candidate generation keeps naive and distinct positive blocked sizes");
    check(generated.candidates.front().backend == GemmBackend::Naive,
          "naive is the first deterministic candidate");
    check(generated.candidates[1].backend == GemmBackend::Blocked &&
              generated.candidates[1].tileSize == 16 &&
              generated.candidates[2].tileSize == 32 &&
              generated.candidates[3].tileSize == 64,
          "blocked sizes are sorted and deduplicated");
    check(generated.rejectedCandidates.size() == 2,
          "zero tile and unsupported SIMD candidates are explicitly rejected");
    check(!generated.rejectedCandidates[0].supported,
          "invalid tile candidate is marked unsupported");
    check(generated.rejectedCandidates[1].candidate.backend ==
              GemmBackend::SimdDispatcher,
          "SIMD rejection is retained in evaluation results");

    const CandidateGenerationResult simdGenerated =
        generateAutotuneCandidates(
            8, 6, 7, SelectionPolicy{}, HardwareCapabilities{true}, options);
    check(simdGenerated.candidates.back().backend ==
              GemmBackend::SimdDispatcher,
          "SIMD candidates are generated when policy and hardware allow them");

    AutotuneOptions cacheOptions;
    cacheOptions.includeNaive = false;
    cacheOptions.simdTileSizes.clear();
    cacheOptions.blockedTileSizes = {16, 64};
    cacheOptions.cacheGeometry =
        CacheGeometry{1024, 8192, 64, std::nullopt, "test"};
    const CandidateGenerationResult cacheGenerated =
        generateAutotuneCandidates(
            64, 64, 64, SelectionPolicy{}, HardwareCapabilities{}, cacheOptions);
    check(cacheGenerated.candidates.size() == 1 &&
              cacheGenerated.candidates.front().tileSize == 16,
          "cache geometry excludes working sets that exceed configured budgets");
}

void testAutotuningSelectionAndStatistics()
{
    AutotuneOptions options;
    options.warmupIterations = 2;
    options.measuredIterations = 3;
    options.includeSimd = false;
    options.blockedTileSizes = {32, 16};

    const AutotuneResult result = autotuneGemm(
        {{1.0, 2.0}, {3.0, 4.0}},
        {{5.0, 6.0}, {7.0, 8.0}},
        SelectionPolicy{},
        HardwareCapabilities{},
        options,
        {},
        fixedSamples);
    check(result.correctnessPassed, "selected candidate passed correctness");
    check(result.selectedKernel.backend == GemmBackend::Blocked &&
              result.selectedTileSize == 16,
          "lowest measured median selects the blocked tile");
    check(result.latency.medianMilliseconds == 2.0 &&
              result.latency.minimumMilliseconds == 2.0 &&
              result.latency.meanMilliseconds == 2.0 &&
              result.latency.standardDeviationMilliseconds == 0.0,
          "existing profiler statistics are reused for autotuning");
    check(result.candidateEvaluations.size() == 3,
          "candidate evaluation results include all measured candidates");
    check(!result.selectionExplanation.empty(),
          "selection explanation is retained");
}

void testIncorrectCandidateIsRejected()
{
    AutotuneOptions options;
    options.includeNaive = false;
    options.includeSimd = false;
    options.blockedTileSizes = {16, 32};
    const CandidateExecutor executor =
        [](const KernelCandidate& candidate, const Matrix& a, const Matrix& b) {
            Matrix output = gemm_naive(a, b);
            if (candidate.tileSize == 32)
            {
                output[0][0] += 1.0;
            }
            return output;
        };
    const CandidateMeasurement measurement =
        [](const KernelCandidate&, const std::function<Matrix()>&,
           std::size_t, std::size_t repetitions) {
            return std::vector<double>(repetitions, 1.0);
        };

    const AutotuneResult result = autotuneGemm(
        {{1.0, 2.0}, {3.0, 4.0}},
        {{5.0, 6.0}, {7.0, 8.0}},
        SelectionPolicy{},
        HardwareCapabilities{},
        options,
        executor,
        measurement);
    check(result.selectedKernel.blockSize == 16,
          "an incorrect candidate is never selected");
    check(result.candidateEvaluations.size() == 2 &&
              result.candidateEvaluations[1].supported &&
              !result.candidateEvaluations[1].correctnessPassed &&
              !result.candidateEvaluations[1].latency.has_value(),
          "incorrect candidates are recorded and not timed");
}

void testDeterministicTiesAndAllFail()
{
    AutotuneOptions options;
    options.includeSimd = false;
    options.blockedTileSizes = {32, 16};
    const CandidateMeasurement tiedMeasurement =
        [](const KernelCandidate&, const std::function<Matrix()>&,
           std::size_t, std::size_t repetitions) {
            return std::vector<double>(repetitions, 2.0);
        };
    const AutotuneResult tied = autotuneGemm(
        {{1.0}}, {{2.0}}, SelectionPolicy{}, HardwareCapabilities{},
        options, {}, tiedMeasurement);
    check(tied.selectedKernel.backend == GemmBackend::Naive,
          "ties preserve naive-first deterministic candidate order");

    options.includeNaive = false;
    const CandidateExecutor incorrect =
        [](const KernelCandidate&, const Matrix&, const Matrix&) {
            return Matrix{{-100.0}};
        };
    expectValidationError(
        [&] {
            autotuneGemm(
                {{1.0}}, {{2.0}}, SelectionPolicy{}, HardwareCapabilities{},
                options, incorrect, tiedMeasurement);
        },
        "no correctness-passing");
}

void testInvalidCandidatesAndRepetitionCount()
{
    AutotuneOptions invalidRepetitions;
    invalidRepetitions.measuredIterations = 0;
    expectValidationError(
        [&] {
            autotuneGemm(
                {{1.0}}, {{2.0}}, SelectionPolicy{}, HardwareCapabilities{},
                invalidRepetitions);
        },
        "repetitions");

    AutotuneOptions invalidTile;
    invalidTile.includeNaive = false;
    invalidTile.includeSimd = false;
    invalidTile.blockedTileSizes = {0};
    bool executorCalled = false;
    const CandidateExecutor executor =
        [&executorCalled](const KernelCandidate&, const Matrix&, const Matrix&) {
            executorCalled = true;
            return Matrix{{2.0}};
        };
    expectValidationError(
        [&] {
            autotuneGemm(
                {{1.0}}, {{2.0}}, SelectionPolicy{}, HardwareCapabilities{},
                invalidTile, executor);
        },
        "no correctness-passing");
    check(!executorCalled, "zero-sized tile is rejected before execution");

    AutotuneOptions unsupportedSimd;
    unsupportedSimd.includeNaive = false;
    unsupportedSimd.includeBlocked = false;
    expectValidationError(
        [&] {
            autotuneGemm(
                {{1.0}}, {{2.0}}, SelectionPolicy{},
                HardwareCapabilities{false}, unsupportedSimd);
        },
        "no correctness-passing");
}

void testAutotuneLoweringAndTileExecution()
{
    AutotuneOptions options;
    options.includeSimd = false;
    options.blockedTileSizes = {16, 32};
    const CandidateMeasurement measurement =
        [](const KernelCandidate& candidate, const std::function<Matrix()>&,
           std::size_t, std::size_t repetitions) {
            const double latency = candidate.backend == GemmBackend::Naive
                ? 5.0
                : candidate.tileSize == 32 ? 1.0 : 2.0;
            return std::vector<double>(repetitions, latency);
        };
    const std::vector<double> a = {1, 2, 3, 4, 5, 6};
    const std::vector<double> b = {7, 8, 9, 10, 11, 12};
    const AutotunedMatMul tuned = autotuneMatMul(
        makeGraph(), 7, a, b, SelectionPolicy{}, HardwareCapabilities{},
        options, {}, measurement);
    check(tuned.lowered.selection.blockSize == 32,
          "selected tile propagates into lowered GEMM configuration");
    check(tuned.lowered.execute(a, b) ==
              std::vector<double>({58, 64, 139, 154}),
          "selected configuration executes through existing lowering GEMM");

    expectValidationError(
        [&] {
            lowerMatMul(
                makeGraph(), 7,
                KernelSelection{GemmBackend::Blocked, 0, 0.0L, "invalid"},
                HardwareCapabilities{});
        },
        "positive tile");
}
}

int main()
{
    try
    {
        testCandidateGeneration();
        testAutotuningSelectionAndStatistics();
        testIncorrectCandidateIsRejected();
        testDeterministicTiesAndAllFail();
        testInvalidCandidatesAndRepetitionCount();
        testAutotuneLoweringAndTileExecution();
        std::cout << "All autotuner tests passed.\n";
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}

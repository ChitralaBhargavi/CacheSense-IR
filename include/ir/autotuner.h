#ifndef CACHESENSE_IR_AUTOTUNER_H
#define CACHESENSE_IR_AUTOTUNER_H

#include "gemm.h"
#include "ir/lowering.h"
#include "profiling/benchmark_profiler.h"

#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace cachesense
{
namespace ir
{
struct KernelCandidate
{
    GemmBackend backend;
    std::size_t tileSize = 0;
};

struct AutotuneOptions
{
    std::size_t warmupIterations = 3;
    std::size_t measuredIterations = 10;
    bool includeNaive = true;
    bool includeBlocked = true;
    bool includeSimd = true;
    std::vector<std::size_t> blockedTileSizes = {16, 32, 64, 128};
    std::vector<std::size_t> simdTileSizes = {16, 32, 64, 128};
    long double numericalTolerance = 1.0e-9L;
    std::optional<CacheGeometry> cacheGeometry;
    TileCandidatePolicy tilePolicy;
};

struct CandidateEvaluation
{
    KernelCandidate candidate;
    bool supported;
    bool correctnessPassed;
    std::optional<profiling::LatencyStatistics> latency;
    std::string reason;
};

struct CandidateGenerationResult
{
    std::vector<KernelCandidate> candidates;
    std::vector<CandidateEvaluation> rejectedCandidates;
};

struct AutotuneResult
{
    KernelSelection selectedKernel;
    std::optional<std::size_t> selectedTileSize;
    profiling::LatencyStatistics latency;
    bool correctnessPassed;
    std::vector<CandidateEvaluation> candidateEvaluations;
    std::string selectionExplanation;
};

using CandidateExecutor = std::function<::Matrix(
    const KernelCandidate&, const ::Matrix&, const ::Matrix&)>;
using CandidateMeasurement = std::function<std::vector<double>(
    const KernelCandidate&,
    const std::function<::Matrix()>&,
    std::size_t,
    std::size_t)>;

CandidateGenerationResult generateAutotuneCandidates(
    std::size_t m,
    std::size_t n,
    std::size_t k,
    const SelectionPolicy& selectionPolicy,
    const HardwareCapabilities& hardware,
    const AutotuneOptions& options = {});

AutotuneResult autotuneGemm(
    const ::Matrix& a,
    const ::Matrix& b,
    const SelectionPolicy& selectionPolicy,
    const HardwareCapabilities& hardware,
    const AutotuneOptions& options = {},
    const CandidateExecutor& executor = {},
    const CandidateMeasurement& measurement = {});

struct AutotunedMatMul
{
    LoweredMatMul lowered;
    AutotuneResult tuning;
};

AutotunedMatMul autotuneMatMul(
    const ComputationalGraph& graph,
    OperatorId operatorId,
    const std::vector<double>& aValues,
    const std::vector<double>& bValues,
    const SelectionPolicy& selectionPolicy,
    const HardwareCapabilities& hardware,
    const AutotuneOptions& options = {},
    const CandidateExecutor& executor = {},
    const CandidateMeasurement& measurement = {});
}
}

#endif

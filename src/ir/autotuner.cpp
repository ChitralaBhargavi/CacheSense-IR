#include "ir/autotuner.h"

#include "gemm.h"
#include "ir/diagnostic.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <sstream>
#include <utility>

namespace cachesense
{
namespace ir
{
namespace
{
using LongMatrix = std::vector<std::vector<long double>>;

std::size_t matrixColumns(const ::Matrix& matrix, const char* name)
{
    if (matrix.empty() || matrix.front().empty())
    {
        throw ValidationError(
            std::string(name) + " must have at least one row and one column.");
    }
    const std::size_t columns = matrix.front().size();
    for (const auto& row : matrix)
    {
        if (row.size() != columns)
        {
            throw ValidationError(std::string(name) + " must be rectangular.");
        }
    }
    return columns;
}

void validateInputs(const ::Matrix& a, const ::Matrix& b)
{
    if (matrixColumns(a, "A") != b.size())
    {
        throw ValidationError("A's column count must match B's row count.");
    }
    matrixColumns(b, "B");
}

LongMatrix calculateReference(const ::Matrix& a, const ::Matrix& b)
{
    const std::size_t m = a.size();
    const std::size_t k = a.front().size();
    const std::size_t n = b.front().size();
    LongMatrix reference(m, std::vector<long double>(n, 0.0L));
    for (std::size_t row = 0; row < m; ++row)
    {
        for (std::size_t inner = 0; inner < k; ++inner)
        {
            const long double aValue = a[row][inner];
            for (std::size_t column = 0; column < n; ++column)
            {
                reference[row][column] +=
                    aValue * static_cast<long double>(b[inner][column]);
            }
        }
    }
    return reference;
}

bool matchesReference(
    const ::Matrix& actual,
    const LongMatrix& reference,
    long double tolerance)
{
    if (actual.size() != reference.size())
    {
        return false;
    }
    for (std::size_t row = 0; row < actual.size(); ++row)
    {
        if (actual[row].size() != reference[row].size())
        {
            return false;
        }
        for (std::size_t column = 0; column < actual[row].size(); ++column)
        {
            const long double expected = reference[row][column];
            const long double value = actual[row][column];
            const long double allowed =
                tolerance * std::max(1.0L, std::fabs(expected));
            if (!std::isfinite(actual[row][column]) ||
                std::fabs(value - expected) > allowed)
            {
                return false;
            }
        }
    }
    return true;
}

::Matrix executeCandidate(
    const KernelCandidate& candidate,
    const ::Matrix& a,
    const ::Matrix& b)
{
    switch (candidate.backend)
    {
    case GemmBackend::Naive:
        return gemm_naive(a, b);
    case GemmBackend::Blocked:
        return gemm_blocked(a, b, candidate.tileSize);
    case GemmBackend::SimdDispatcher:
        return gemm_simd(a, b, candidate.tileSize);
    }
    throw ValidationError("Autotuner encountered an unknown GEMM backend.");
}

std::vector<double> measureCandidate(
    const std::function<::Matrix()>& execute,
    std::size_t warmups,
    std::size_t repetitions)
{
    volatile double resultSink = 0.0;
    for (std::size_t run = 0; run < warmups; ++run)
    {
        const ::Matrix result = execute();
        if (!result.empty() && !result.back().empty())
        {
            resultSink = result.back().back();
        }
    }

    std::vector<double> samples;
    samples.reserve(repetitions);
    for (std::size_t run = 0; run < repetitions; ++run)
    {
        const auto start = std::chrono::steady_clock::now();
        const ::Matrix result = execute();
        const auto end = std::chrono::steady_clock::now();
        if (!result.empty() && !result.back().empty())
        {
            resultSink = result.back().back();
        }
        samples.push_back(
            std::chrono::duration<double, std::milli>(end - start).count());
    }
    return samples;
}

void validateOptions(const AutotuneOptions& options)
{
    if (options.measuredIterations == 0)
    {
        throw ValidationError(
            "Autotuning measurement repetitions must be greater than zero.");
    }
    if (!std::isfinite(options.numericalTolerance) ||
        options.numericalTolerance < 0.0L)
    {
        throw ValidationError(
            "Autotuning numerical tolerance must be finite and non-negative.");
    }
    generateTileCandidates(options.tilePolicy);
    if (options.cacheGeometry.has_value())
    {
        validateCacheGeometry(*options.cacheGeometry);
    }
}

std::vector<std::size_t> normalizedTileSizes(
    const std::vector<std::size_t>& sizes)
{
    std::vector<std::size_t> normalized;
    for (const std::size_t size : sizes)
    {
        if (size != 0 &&
            std::find(normalized.begin(), normalized.end(), size) ==
                normalized.end())
        {
            normalized.push_back(size);
        }
    }
    std::sort(normalized.begin(), normalized.end());
    return normalized;
}

int backendOrder(GemmBackend backend)
{
    switch (backend)
    {
    case GemmBackend::Naive:
        return 0;
    case GemmBackend::Blocked:
        return 1;
    case GemmBackend::SimdDispatcher:
        return 2;
    }
    return 3;
}

void appendTileCandidates(
    CandidateGenerationResult& result,
    GemmBackend backend,
    const std::vector<std::size_t>& requestedSizes,
    const AutotuneOptions& options,
    bool backendSupported,
    const std::string& unsupportedReason,
    const std::size_t m,
    const std::size_t n,
    const std::size_t k)
{
    for (const std::size_t size : requestedSizes)
    {
        if (size == 0)
        {
            result.rejectedCandidates.push_back(CandidateEvaluation{
                KernelCandidate{backend, size}, false, false, std::nullopt,
                "Tile size must be greater than zero."});
        }
    }

    for (const std::size_t size : normalizedTileSizes(requestedSizes))
    {
        const KernelCandidate candidate{backend, size};
        if (!backendSupported)
        {
            result.rejectedCandidates.push_back(CandidateEvaluation{
                candidate, false, false, std::nullopt, unsupportedReason});
            continue;
        }
        if (options.cacheGeometry.has_value())
        {
            const TileCandidateEvaluation cacheEvaluation =
                evaluateTileCandidate(
                    m, n, k, size, *options.cacheGeometry, options.tilePolicy);
            if (!cacheEvaluation.feasible)
            {
                result.rejectedCandidates.push_back(CandidateEvaluation{
                    candidate, false, false, std::nullopt,
                    cacheEvaluation.reason});
                continue;
            }
        }
        result.candidates.push_back(candidate);
    }
}

::Matrix unpackInput(
    const std::vector<double>& values,
    const TensorDescriptor& descriptor,
    const char* name)
{
    const std::size_t elementCount = validateTensorDescriptor(descriptor);
    if (values.size() != elementCount)
    {
        throw ValidationError(
            std::string(name) + " runtime value has " +
            std::to_string(values.size()) + " elements; expected " +
            std::to_string(elementCount) + ".");
    }
    ::Matrix matrix(
        descriptor.shape[0],
        std::vector<double>(descriptor.shape[1]));
    for (std::size_t row = 0; row < descriptor.shape[0]; ++row)
    {
        std::copy_n(
            values.begin() + static_cast<std::ptrdiff_t>(
                                row * descriptor.shape[1]),
            descriptor.shape[1],
            matrix[row].begin());
    }
    return matrix;
}
}

CandidateGenerationResult generateAutotuneCandidates(
    std::size_t m,
    std::size_t n,
    std::size_t k,
    const SelectionPolicy& selectionPolicy,
    const HardwareCapabilities& hardware,
    const AutotuneOptions& options)
{
    validateSelectionPolicy(selectionPolicy);
    validateOptions(options);
    if (m == 0 || n == 0 || k == 0)
    {
        throw ValidationError(
            "Autotuning dimensions M, N, and K must be greater than zero.");
    }

    CandidateGenerationResult result;
    if (options.includeNaive)
    {
        result.candidates.push_back(KernelCandidate{GemmBackend::Naive, 0});
    }
    if (options.includeBlocked)
    {
        appendTileCandidates(
            result, GemmBackend::Blocked, options.blockedTileSizes, options,
            true, "", m, n, k);
    }
    if (options.includeSimd)
    {
        const bool simdSupported =
            selectionPolicy.allowSimd && hardware.avx2Available;
        std::string reason;
        if (!selectionPolicy.allowSimd)
        {
            reason = "SIMD is disabled by the kernel selection policy.";
        }
        else if (!hardware.avx2Available)
        {
            reason = "SIMD candidate requires AVX2 in the supplied hardware profile.";
        }
        appendTileCandidates(
            result, GemmBackend::SimdDispatcher, options.simdTileSizes, options,
            simdSupported, reason, m, n, k);
    }
    return result;
}

AutotuneResult autotuneGemm(
    const ::Matrix& a,
    const ::Matrix& b,
    const SelectionPolicy& selectionPolicy,
    const HardwareCapabilities& hardware,
    const AutotuneOptions& options,
    const CandidateExecutor& executor,
    const CandidateMeasurement& measurement)
{
    validateInputs(a, b);
    validateOptions(options);
    validateSelectionPolicy(selectionPolicy);

    const std::size_t m = a.size();
    const std::size_t k = a.front().size();
    const std::size_t n = b.front().size();
    CandidateGenerationResult generated = generateAutotuneCandidates(
        m, n, k, selectionPolicy, hardware, options);

    const LongMatrix reference = calculateReference(a, b);
    std::vector<CandidateEvaluation> pendingEvaluations =
        std::move(generated.rejectedCandidates);
    for (const KernelCandidate& candidate : generated.candidates)
    {
        pendingEvaluations.push_back(CandidateEvaluation{
            candidate, true, false, std::nullopt, ""});
    }
    std::stable_sort(
        pendingEvaluations.begin(), pendingEvaluations.end(),
        [](const CandidateEvaluation& left, const CandidateEvaluation& right) {
            const int leftBackend = backendOrder(left.candidate.backend);
            const int rightBackend = backendOrder(right.candidate.backend);
            if (leftBackend != rightBackend)
            {
                return leftBackend < rightBackend;
            }
            return left.candidate.tileSize < right.candidate.tileSize;
        });

    std::vector<CandidateEvaluation> evaluations;
    const CandidateExecutor runCandidate = executor
        ? executor
        : CandidateExecutor(executeCandidate);
    const CandidateMeasurement measure = measurement
        ? measurement
        : CandidateMeasurement(
              [](const KernelCandidate&, const std::function<::Matrix()>& run,
                 std::size_t warmups, std::size_t repetitions) {
                  return measureCandidate(run, warmups, repetitions);
              });

    std::optional<std::size_t> selectedEvaluationIndex;
    for (CandidateEvaluation& pending : pendingEvaluations)
    {
        const KernelCandidate candidate = pending.candidate;
        if (!pending.supported)
        {
            evaluations.push_back(std::move(pending));
            continue;
        }
        const auto execute = [&]() {
            return runCandidate(candidate, a, b);
        };
        try
        {
            const ::Matrix correctnessResult = execute();
            if (!matchesReference(
                    correctnessResult, reference, options.numericalTolerance))
            {
                evaluations.push_back(CandidateEvaluation{
                    candidate, true, false, std::nullopt,
                    "Candidate output does not match the independent reference."});
                continue;
            }
        }
        catch (const std::exception& error)
        {
            evaluations.push_back(CandidateEvaluation{
                candidate, true, false, std::nullopt,
                std::string("Candidate execution failed: ") + error.what()});
            continue;
        }

        const std::vector<double> samples = measure(
            candidate, execute, options.warmupIterations,
            options.measuredIterations);
        if (samples.size() != options.measuredIterations)
        {
            throw ValidationError(
                "Candidate measurement returned a sample count different from "
                "the configured repetition count.");
        }
        const profiling::LatencyStatistics latency =
            profiling::calculateLatencyStatistics(samples);
        if (!std::isfinite(latency.medianMilliseconds) ||
            latency.medianMilliseconds < 0.0)
        {
            throw ValidationError(
                "Candidate measurement returned an invalid median latency.");
        }
        evaluations.push_back(CandidateEvaluation{
            candidate, true, true, latency,
            "Candidate passed independent numerical correctness validation."});

        const std::size_t evaluationIndex = evaluations.size() - 1;
        if (!selectedEvaluationIndex.has_value() ||
            latency.medianMilliseconds <
                evaluations[*selectedEvaluationIndex]
                    .latency->medianMilliseconds)
        {
            selectedEvaluationIndex = evaluationIndex;
        }
    }

    if (!selectedEvaluationIndex.has_value())
    {
        std::ostringstream message;
        message << "Autotuning found no correctness-passing, supported "
                   "candidate for "
                << m << "x" << k << "x" << n << ".";
        throw ValidationError(message.str());
    }

    const CandidateEvaluation& selected =
        evaluations[*selectedEvaluationIndex];
    const long double operations =
        static_cast<long double>(m) * static_cast<long double>(n) *
        static_cast<long double>(k);
    KernelSelection selectedKernel{
        selected.candidate.backend,
        selected.candidate.tileSize,
        operations,
        "Selected the correctness-passing candidate with the lowest measured "
        "median latency; ties preserve deterministic candidate order."};
    return AutotuneResult{
        selectedKernel,
        selected.candidate.backend == GemmBackend::Naive
            ? std::nullopt
            : std::optional<std::size_t>(selected.candidate.tileSize),
        *selected.latency,
        true,
        std::move(evaluations),
        selectedKernel.reason};
}

AutotunedMatMul autotuneMatMul(
    const ComputationalGraph& graph,
    OperatorId operatorId,
    const std::vector<double>& aValues,
    const std::vector<double>& bValues,
    const SelectionPolicy& selectionPolicy,
    const HardwareCapabilities& hardware,
    const AutotuneOptions& options,
    const CandidateExecutor& executor,
    const CandidateMeasurement& measurement)
{
    const LoweredMatMul validated = lowerMatMul(
        graph, operatorId, selectionPolicy, hardware);
    if (validated.a.dataType != DataType::Float64)
    {
        throw ValidationError(
            "The existing autotuner supports FP64 MatMul only.");
    }
    const ::Matrix a = unpackInput(aValues, validated.a, "A");
    const ::Matrix b = unpackInput(bValues, validated.b, "B");
    AutotuneResult tuning = autotuneGemm(
        a, b, selectionPolicy, hardware, options, executor, measurement);
    LoweredMatMul lowered = lowerMatMul(
        graph, operatorId, tuning.selectedKernel, hardware);
    return AutotunedMatMul{std::move(lowered), std::move(tuning)};
}
}
}

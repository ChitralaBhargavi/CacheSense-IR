#include "ir/tile_optimizer.h"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <utility>

namespace cachesense
{
namespace ir
{
namespace
{
long double roundUpToCacheLine(long double bytes, std::size_t lineSizeBytes)
{
    const long double lineSize = static_cast<long double>(lineSizeBytes);
    return std::ceil(bytes / lineSize) * lineSize;
}

void validateDimensions(std::size_t m, std::size_t n, std::size_t k)
{
    if (m == 0 || n == 0 || k == 0)
    {
        throw ValidationError(
            "Tile selection dimensions M, N, and K must be greater than zero.");
    }
}

void validateCandidatePolicy(const TileCandidatePolicy& policy)
{
    if (!std::isfinite(policy.l1BudgetFraction) ||
        !std::isfinite(policy.l2BudgetFraction) ||
        policy.l1BudgetFraction <= 0.0L ||
        policy.l2BudgetFraction <= 0.0L ||
        policy.l1BudgetFraction > 1.0L ||
        policy.l2BudgetFraction > 1.0L)
    {
        throw ValidationError(
            "Cache budget fractions must be finite values in (0, 1].");
    }
}
}

std::vector<std::size_t> generateTileCandidates(
    const TileCandidatePolicy& policy)
{
    validateCandidatePolicy(policy);

    std::vector<std::size_t> candidates;
    candidates.reserve(policy.choices.size());
    for (const std::size_t choice : policy.choices)
    {
        if (choice != 0 &&
            std::find(candidates.begin(), candidates.end(), choice) ==
                candidates.end())
        {
            candidates.push_back(choice);
        }
    }
    std::sort(candidates.begin(), candidates.end());
    if (candidates.empty())
    {
        throw ValidationError(
            "Tile candidate policy must contain at least one positive tile size.");
    }
    return candidates;
}

TileCandidateEvaluation evaluateTileCandidate(
    std::size_t m,
    std::size_t n,
    std::size_t k,
    std::size_t tileSize,
    const CacheGeometry& geometry,
    const TileCandidatePolicy& policy,
    std::size_t inputElementSizeBytes,
    std::size_t outputElementSizeBytes)
{
    validateDimensions(m, n, k);
    validateCacheGeometry(geometry);
    validateCandidatePolicy(policy);
    if (tileSize == 0)
    {
        throw ValidationError("Tile candidate must be greater than zero.");
    }
    if (inputElementSizeBytes == 0)
    {
        throw ValidationError("Tile input element size must be greater than zero.");
    }
    if (outputElementSizeBytes == 0)
    {
        outputElementSizeBytes = inputElementSizeBytes;
    }

    const std::size_t tileM = std::min(m, tileSize);
    const std::size_t tileN = std::min(n, tileSize);
    const std::size_t tileK = std::min(k, tileSize);

    // L1 estimate models one A scalar and one B/C row segment.
    const long double l1Bytes = roundUpToCacheLine(
        static_cast<long double>(inputElementSizeBytes) *
                (1.0L + static_cast<long double>(tileN)) +
            static_cast<long double>(outputElementSizeBytes) *
                static_cast<long double>(tileN),
        geometry.cacheLineSizeBytes);
    // L2 estimate models the active A, B, and C tiles.
    const long double l2Bytes = roundUpToCacheLine(
        static_cast<long double>(inputElementSizeBytes) *
                (static_cast<long double>(tileM) * tileK +
                 static_cast<long double>(tileK) * tileN) +
            static_cast<long double>(outputElementSizeBytes) *
                static_cast<long double>(tileM) * tileN,
        geometry.cacheLineSizeBytes);
    const long double l1Budget =
        static_cast<long double>(geometry.l1DataCapacityBytes) *
        policy.l1BudgetFraction;
    const long double l2Budget =
        static_cast<long double>(geometry.l2CapacityBytes) *
        policy.l2BudgetFraction;

    const bool l1Fits = l1Bytes <= l1Budget;
    const bool l2Fits = l2Bytes <= l2Budget;
    std::string reason;
    if (l1Fits && l2Fits)
    {
        reason = "Estimated L1 and L2 working sets fit their configured budgets.";
    }
    else if (!l1Fits && !l2Fits)
    {
        reason = "Estimated working set exceeds both configured cache budgets.";
    }
    else if (!l1Fits)
    {
        reason = "Estimated L1 working set exceeds its configured budget.";
    }
    else
    {
        reason = "Estimated L2 working set exceeds its configured budget.";
    }

    return TileCandidateEvaluation{
        tileSize, l1Bytes, l2Bytes, l1Budget, l2Budget, l1Fits && l2Fits,
        std::move(reason)};
}

TileSelection selectCacheAwareTile(
    std::size_t m,
    std::size_t n,
    std::size_t k,
    const CacheGeometry& geometry,
    const TileCandidatePolicy& policy,
    std::size_t inputElementSizeBytes,
    std::size_t outputElementSizeBytes)
{
    validateDimensions(m, n, k);
    validateCacheGeometry(geometry);
    const std::vector<std::size_t> candidates = generateTileCandidates(policy);

    std::vector<TileCandidateEvaluation> evaluations;
    evaluations.reserve(candidates.size());
    for (const std::size_t candidate : candidates)
    {
        evaluations.push_back(evaluateTileCandidate(
            m, n, k, candidate, geometry, policy,
            inputElementSizeBytes, outputElementSizeBytes));
    }

    const auto selected = std::find_if(
        evaluations.rbegin(),
        evaluations.rend(),
        [](const TileCandidateEvaluation& candidate) {
            return candidate.feasible;
        });
    if (selected == evaluations.rend())
    {
        std::ostringstream message;
        message << "No tile candidate fits the configured cache budgets (source: "
                << geometry.source << ").";
        throw ValidationError(message.str());
    }

    return TileSelection{
        selected->tileSize,
        selected->estimatedL1WorkingSetBytes,
        selected->estimatedL2WorkingSetBytes,
        std::move(evaluations),
        "Selected the largest configured candidate that fits both cache budgets; "
        "this deterministic heuristic is not an optimality guarantee."};
}
}
}

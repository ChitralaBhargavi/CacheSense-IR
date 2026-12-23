#ifndef CACHESENSE_IR_TILE_OPTIMIZER_H
#define CACHESENSE_IR_TILE_OPTIMIZER_H

#include "ir/cache_geometry.h"

#include <cstddef>
#include <string>
#include <vector>

namespace cachesense
{
namespace ir
{
struct TileCandidatePolicy
{
    std::vector<std::size_t> choices = {16, 32, 64, 128};
    long double l1BudgetFraction = 0.8L;
    long double l2BudgetFraction = 0.8L;
};

struct TileCandidateEvaluation
{
    std::size_t tileSize;
    long double estimatedL1WorkingSetBytes;
    long double estimatedL2WorkingSetBytes;
    long double l1BudgetBytes;
    long double l2BudgetBytes;
    bool feasible;
    std::string reason;
};

struct TileSelection
{
    std::size_t tileSize;
    long double estimatedL1WorkingSetBytes;
    long double estimatedL2WorkingSetBytes;
    std::vector<TileCandidateEvaluation> candidates;
    std::string reason;
};

std::vector<std::size_t> generateTileCandidates(
    const TileCandidatePolicy& policy);

TileCandidateEvaluation evaluateTileCandidate(
    std::size_t m,
    std::size_t n,
    std::size_t k,
    std::size_t tileSize,
    const CacheGeometry& geometry,
    const TileCandidatePolicy& policy,
    std::size_t inputElementSizeBytes = 8,
    std::size_t outputElementSizeBytes = 0);

TileSelection selectCacheAwareTile(
    std::size_t m,
    std::size_t n,
    std::size_t k,
    const CacheGeometry& geometry,
    const TileCandidatePolicy& policy = {},
    std::size_t inputElementSizeBytes = 8,
    std::size_t outputElementSizeBytes = 0);
}
}

#endif

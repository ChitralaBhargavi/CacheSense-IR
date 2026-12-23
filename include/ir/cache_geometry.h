#ifndef CACHESENSE_IR_CACHE_GEOMETRY_H
#define CACHESENSE_IR_CACHE_GEOMETRY_H

#include "ir/diagnostic.h"

#include <cstddef>
#include <optional>
#include <string>

namespace cachesense
{
namespace ir
{
struct CacheGeometry
{
    std::size_t l1DataCapacityBytes = 0;
    std::size_t l2CapacityBytes = 0;
    std::size_t cacheLineSizeBytes = 0;
    std::optional<std::size_t> associativity;
    std::string source;
};

inline void validateCacheGeometry(const CacheGeometry& geometry)
{
    if (geometry.l1DataCapacityBytes == 0 ||
        geometry.l2CapacityBytes == 0 ||
        geometry.cacheLineSizeBytes == 0)
    {
        throw ValidationError(
            "Cache capacities and line size must be greater than zero.");
    }
    if (geometry.l1DataCapacityBytes > geometry.l2CapacityBytes)
    {
        throw ValidationError("L1 data cache capacity cannot exceed L2 capacity.");
    }
    if (geometry.associativity.has_value() &&
        geometry.associativity.value() == 0)
    {
        throw ValidationError("Cache associativity must be greater than zero.");
    }
    if (geometry.source.empty())
    {
        throw ValidationError("Cache geometry source must be specified.");
    }
}
}
}

#endif

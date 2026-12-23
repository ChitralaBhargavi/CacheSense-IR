#ifndef CACHESENSE_IR_LOWERING_H
#define CACHESENSE_IR_LOWERING_H

#include "ir/graph.h"
#include "ir/cache_geometry.h"
#include "ir/kernel_selection.h"
#include "ir/tile_optimizer.h"
#include "gemm_typed.h"

#include <cstdint>
#include <optional>
#include <vector>

namespace cachesense
{
namespace ir
{
struct LoweredMatMul
{
    OperatorId operatorId;
    TensorDescriptor a;
    TensorDescriptor b;
    TensorDescriptor output;
    KernelSelection selection;
    MatMulAttributes attributes;
    std::optional<TileSelection> tileSelection;

    std::vector<double> execute(
        const std::vector<double>& aValues,
        const std::vector<double>& bValues) const;
    std::vector<float> execute(
        const std::vector<float>& aValues,
        const std::vector<float>& bValues) const;
    std::vector<std::int32_t> executeInt8(
        const std::vector<std::int8_t>& aValues,
        const std::vector<std::int8_t>& bValues) const;
    std::vector<std::int8_t> executeInt8Requantized(
        const std::vector<std::int8_t>& aValues,
        const std::vector<std::int8_t>& bValues) const;
};

struct LoweredConv2D
{
    OperatorId operatorId;
    TensorDescriptor input;
    TensorDescriptor weights;
    std::optional<TensorDescriptor> bias;
    TensorDescriptor output;
    Conv2DAttributes attributes;
    KernelSelection selection;
    std::optional<TileSelection> tileSelection;

    std::vector<float> execute(
        const std::vector<float>& inputValues,
        const std::vector<float>& weightValues,
        const std::vector<float>& biasValues = {}) const;
    std::vector<std::int32_t> executeInt8(
        const std::vector<std::int8_t>& inputValues,
        const std::vector<std::int8_t>& weightValues,
        const std::vector<std::int32_t>& biasValues = {}) const;
    std::vector<std::int8_t> executeInt8Requantized(
        const std::vector<std::int8_t>& inputValues,
        const std::vector<std::int8_t>& weightValues,
        const std::vector<std::int32_t>& biasValues = {}) const;
};

LoweredMatMul lowerMatMul(
    const ComputationalGraph& graph,
    OperatorId operatorId,
    const SelectionPolicy& policy,
    const HardwareCapabilities& hardware);

LoweredMatMul lowerMatMul(
    const ComputationalGraph& graph,
    OperatorId operatorId,
    const KernelSelection& selection,
    const HardwareCapabilities& hardware);

LoweredMatMul lowerMatMul(
    const ComputationalGraph& graph,
    OperatorId operatorId,
    const SelectionPolicy& policy,
    const HardwareCapabilities& hardware,
    const CacheGeometry& cacheGeometry,
    const TileCandidatePolicy& tilePolicy = {});

LoweredConv2D lowerConv2D(
    const ComputationalGraph& graph,
    OperatorId operatorId,
    const SelectionPolicy& policy,
    const HardwareCapabilities& hardware);

LoweredConv2D lowerConv2D(
    const ComputationalGraph& graph,
    OperatorId operatorId,
    const KernelSelection& selection);

LoweredConv2D lowerConv2D(
    const ComputationalGraph& graph,
    OperatorId operatorId,
    const SelectionPolicy& policy,
    const HardwareCapabilities& hardware,
    const CacheGeometry& cacheGeometry,
    const TileCandidatePolicy& tilePolicy = {});
}
}

#endif

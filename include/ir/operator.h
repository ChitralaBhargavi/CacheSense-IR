#ifndef CACHESENSE_IR_OPERATOR_H
#define CACHESENSE_IR_OPERATOR_H

#include "ir/tensor_descriptor.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <variant>
#include <vector>

namespace cachesense
{
namespace ir
{
using OperatorId = std::uint64_t;

enum class OperatorType
{
    MatMul,
    Conv2D
};

struct MatMulAttributes
{
    double inputScaleA = 1.0;
    std::int32_t inputZeroPointA = 0;
    double inputScaleB = 1.0;
    std::int32_t inputZeroPointB = 0;
    std::optional<double> outputScale;
    std::optional<std::int32_t> outputZeroPoint;
};

struct Conv2DAttributes
{
    std::size_t strideHeight = 1;
    std::size_t strideWidth = 1;
    std::size_t paddingHeight = 0;
    std::size_t paddingWidth = 0;
    double inputScale = 1.0;
    std::int32_t inputZeroPoint = 0;
    double weightScale = 1.0;
    std::int32_t weightZeroPoint = 0;
    std::optional<double> outputScale;
    std::optional<std::int32_t> outputZeroPoint;
};

using OperatorAttributes =
    std::variant<MatMulAttributes, Conv2DAttributes>;

struct OperatorNode
{
    OperatorId id;
    OperatorType type;
    std::vector<TensorId> inputs;
    TensorId output;
    OperatorAttributes attributes;
};
}
}

#endif

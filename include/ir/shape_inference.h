#ifndef CACHESENSE_IR_SHAPE_INFERENCE_H
#define CACHESENSE_IR_SHAPE_INFERENCE_H

#include "ir/operator.h"

#include <vector>

namespace cachesense
{
namespace ir
{
TensorDescriptor inferMatMulOutput(
    TensorId outputId,
    const TensorDescriptor& a,
    const TensorDescriptor& b);

TensorDescriptor inferMatMulOutput(
    TensorId outputId,
    const TensorDescriptor& a,
    const TensorDescriptor& b,
    const MatMulAttributes& attributes);

TensorDescriptor inferOperatorOutput(
    const OperatorNode& node,
    const TensorDescriptor& a,
    const TensorDescriptor& b);

TensorDescriptor inferConv2DOutput(
    TensorId outputId,
    const TensorDescriptor& input,
    const TensorDescriptor& weights,
    const TensorDescriptor* bias,
    const Conv2DAttributes& attributes);

TensorDescriptor inferOperatorOutput(
    const OperatorNode& node,
    const std::vector<const TensorDescriptor*>& inputs);
}
}

#endif

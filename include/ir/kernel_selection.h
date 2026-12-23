#ifndef CACHESENSE_IR_KERNEL_SELECTION_H
#define CACHESENSE_IR_KERNEL_SELECTION_H

#include "ir/operator.h"

#include <cstddef>
#include <string>

namespace cachesense
{
namespace ir
{
enum class GemmBackend
{
    Naive,
    Blocked,
    SimdDispatcher
};

struct HardwareCapabilities
{
    bool avx2Available = false;
};

struct SelectionPolicy
{
    std::size_t naiveMaxOperations = 32768;
    std::size_t simdMinOperations = 262144;
    std::size_t blockSize = 64;
    bool allowSimd = true;
};

struct KernelSelection
{
    GemmBackend backend;
    std::size_t blockSize;
    long double estimatedMultiplyAdds;
    std::string reason;
};

void validateSelectionPolicy(const SelectionPolicy& policy);
KernelSelection selectMatMulKernel(
    const TensorDescriptor& a,
    const TensorDescriptor& b,
    const TensorDescriptor& output,
    const SelectionPolicy& policy,
    const HardwareCapabilities& hardware);
KernelSelection selectMatMulKernel(
    const TensorDescriptor& a,
    const TensorDescriptor& b,
    const TensorDescriptor& output,
    const MatMulAttributes& attributes,
    const SelectionPolicy& policy,
    const HardwareCapabilities& hardware);
KernelSelection selectConv2DKernel(
    const TensorDescriptor& input,
    const TensorDescriptor& weights,
    const TensorDescriptor* bias,
    const TensorDescriptor& output,
    const Conv2DAttributes& attributes,
    const SelectionPolicy& policy);
const char* backendName(GemmBackend backend);
}
}

#endif

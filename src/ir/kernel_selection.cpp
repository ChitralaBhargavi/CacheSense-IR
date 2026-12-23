#include "ir/kernel_selection.h"

#include "ir/diagnostic.h"
#include "ir/shape_inference.h"

#include <limits>
#include <sstream>

namespace cachesense
{
namespace ir
{
namespace
{
bool isCompactRowMajor(const TensorDescriptor& tensor)
{
    return tensor.layout == MemoryLayout::RowMajor &&
           tensor.strides ==
               makeContiguousStrides(tensor.shape, MemoryLayout::RowMajor);
}

long double estimateMultiplyAdds(
    const TensorDescriptor& a,
    const TensorDescriptor& b)
{
    return static_cast<long double>(a.shape[0]) *
           static_cast<long double>(b.shape[1]) *
           static_cast<long double>(a.shape[1]);
}
}

void validateSelectionPolicy(const SelectionPolicy& policy)
{
    if (policy.blockSize == 0)
    {
        throw ValidationError("Kernel selection block size must be greater than zero.");
    }
    if (policy.allowSimd &&
        policy.simdMinOperations <= policy.naiveMaxOperations)
    {
        throw ValidationError(
            "SIMD operation threshold must exceed the naive operation threshold.");
    }
}

KernelSelection selectMatMulKernel(
    const TensorDescriptor& a,
    const TensorDescriptor& b,
    const TensorDescriptor& output,
    const SelectionPolicy& policy,
    const HardwareCapabilities& hardware)
{
    return selectMatMulKernel(
        a, b, output, MatMulAttributes{}, policy, hardware);
}

KernelSelection selectMatMulKernel(
    const TensorDescriptor& a,
    const TensorDescriptor& b,
    const TensorDescriptor& output,
    const MatMulAttributes& attributes,
    const SelectionPolicy& policy,
    const HardwareCapabilities& hardware)
{
    validateSelectionPolicy(policy);

    validateTensorDescriptor(a);
    validateTensorDescriptor(b);
    validateTensorDescriptor(output);
    const TensorDescriptor inferred =
        inferMatMulOutput(output.id, a, b, attributes);

    if (output.shape != inferred.shape ||
        output.dataType != inferred.dataType ||
        output.layout != inferred.layout ||
        output.strides != inferred.strides)
    {
        throw ValidationError(
            "MatMul output descriptor does not match inferred row-major output.");
    }
    if (!isCompactRowMajor(a) || !isCompactRowMajor(b))
    {
        throw ValidationError(
            "GEMM selection requires compact row-major input tensors.");
    }

    const long double work = estimateMultiplyAdds(a, b);
    if (work <= static_cast<long double>(policy.naiveMaxOperations))
    {
        return KernelSelection{
            GemmBackend::Naive,
            0,
            work,
            "Estimated multiply-add count is within the naive threshold."};
    }

    if (a.dataType == DataType::Float64 &&
        policy.allowSimd && hardware.avx2Available &&
        work >= static_cast<long double>(policy.simdMinOperations))
    {
        return KernelSelection{
            GemmBackend::SimdDispatcher,
            policy.blockSize,
            work,
            "Threshold and supplied hardware profile permit the SIMD dispatcher."};
    }

    std::ostringstream reason;
    if (a.dataType == DataType::Float64 && policy.allowSimd &&
        !hardware.avx2Available &&
        work >= static_cast<long double>(policy.simdMinOperations))
    {
        reason << "AVX2 unavailable; selected blocked GEMM fallback.";
    }
    else if (a.dataType == DataType::Float64 && !policy.allowSimd &&
             work >= static_cast<long double>(policy.simdMinOperations))
    {
        reason << "SIMD disabled by policy; selected blocked GEMM.";
    }
    else
    {
        reason << "Estimated multiply-add count is below the SIMD threshold.";
    }

    return KernelSelection{
        GemmBackend::Blocked, policy.blockSize, work, reason.str()};
}

KernelSelection selectConv2DKernel(
    const TensorDescriptor& input,
    const TensorDescriptor& weights,
    const TensorDescriptor* bias,
    const TensorDescriptor& output,
    const Conv2DAttributes& attributes,
    const SelectionPolicy& policy)
{
    validateSelectionPolicy(policy);
    const TensorDescriptor inferred =
        inferConv2DOutput(output.id, input, weights, bias, attributes);
    if (output.shape != inferred.shape ||
        output.dataType != inferred.dataType ||
        output.layout != inferred.layout ||
        output.strides != inferred.strides)
    {
        throw ValidationError(
            "Conv2D output descriptor does not match inferred output.");
    }

    long double operations = static_cast<long double>(input.shape[0]);
    operations *= static_cast<long double>(weights.shape[0]);
    operations *= static_cast<long double>(output.shape[2]);
    operations *= static_cast<long double>(output.shape[3]);
    operations *= static_cast<long double>(input.shape[1]);
    operations *= static_cast<long double>(weights.shape[2]);
    operations *= static_cast<long double>(weights.shape[3]);
    if (operations <= static_cast<long double>(policy.naiveMaxOperations))
    {
        return KernelSelection{
            GemmBackend::Naive, 0, operations,
            "Estimated convolution work is within the naive threshold."};
    }
    return KernelSelection{
        GemmBackend::Blocked, policy.blockSize, operations,
        "Selected tiled im2col convolution using the configured block size; "
        "SIMD dispatch is not implemented for Conv2D."};
}

const char* backendName(GemmBackend backend)
{
    switch (backend)
    {
    case GemmBackend::Naive:
        return "Naive";
    case GemmBackend::Blocked:
        return "Blocked";
    case GemmBackend::SimdDispatcher:
        return "SIMD dispatcher";
    }
    return "Unknown";
}
}
}

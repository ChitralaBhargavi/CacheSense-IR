#include "ir/tensor_descriptor.h"

#include "ir/diagnostic.h"

#include <limits>
#include <string>

namespace cachesense
{
namespace ir
{
std::size_t validateTensorDescriptor(const TensorDescriptor& tensor)
{
    if (tensor.shape.empty())
    {
        throw ValidationError("Tensor " + std::to_string(tensor.id) +
                              " must have at least one dimension.");
    }
    if (tensor.strides.size() != tensor.shape.size())
    {
        throw ValidationError("Tensor " + std::to_string(tensor.id) +
                              " shape and stride ranks must match.");
    }
    switch (tensor.dataType)
    {
    case DataType::Float64:
    case DataType::Float32:
    case DataType::Int8:
    case DataType::Int32:
        break;
    default:
        throw ValidationError("Tensor " + std::to_string(tensor.id) +
                              " has an unsupported data type.");
    }
    switch (tensor.layout)
    {
    case MemoryLayout::RowMajor:
    case MemoryLayout::ColumnMajor:
    case MemoryLayout::Strided:
        break;
    default:
        throw ValidationError("Tensor " + std::to_string(tensor.id) +
                              " has an unsupported memory layout.");
    }

    std::size_t elementCount = 1;
    for (std::size_t axis = 0; axis < tensor.shape.size(); ++axis)
    {
        if (tensor.shape[axis] == 0)
        {
            throw ValidationError("Tensor " + std::to_string(tensor.id) +
                                  " dimensions must be greater than zero.");
        }
        if (tensor.strides[axis] == 0)
        {
            throw ValidationError("Tensor " + std::to_string(tensor.id) +
                                  " strides must be greater than zero.");
        }
        if (elementCount >
            std::numeric_limits<std::size_t>::max() / tensor.shape[axis])
        {
            throw ValidationError("Tensor " + std::to_string(tensor.id) +
                                  " element count overflows size_t.");
        }
        elementCount *= tensor.shape[axis];
    }

    return elementCount;
}

std::size_t dataTypeSizeBytes(DataType dataType)
{
    switch (dataType)
    {
    case DataType::Float64:
        return sizeof(double);
    case DataType::Float32:
        return sizeof(float);
    case DataType::Int8:
        return sizeof(std::int8_t);
    case DataType::Int32:
        return sizeof(std::int32_t);
    }
    throw ValidationError("Cannot determine size for an unsupported data type.");
}

std::vector<std::size_t> makeContiguousStrides(
    const std::vector<std::size_t>& shape,
    MemoryLayout layout)
{
    if (shape.empty())
    {
        throw ValidationError("Cannot create strides for a scalar shape.");
    }
    if (layout != MemoryLayout::RowMajor &&
        layout != MemoryLayout::ColumnMajor)
    {
        throw ValidationError(
            "Contiguous strides require row-major or column-major layout.");
    }

    std::size_t elementCount = 1;
    for (const std::size_t dimension : shape)
    {
        if (dimension == 0)
        {
            throw ValidationError("Tensor dimensions must be greater than zero.");
        }
        if (elementCount >
            std::numeric_limits<std::size_t>::max() / dimension)
        {
            throw ValidationError("Contiguous element count overflows size_t.");
        }
        elementCount *= dimension;
    }

    std::vector<std::size_t> strides(shape.size());
    std::size_t runningStride = 1;
    if (layout == MemoryLayout::RowMajor)
    {
        for (std::size_t axis = shape.size(); axis-- > 0;)
        {
            if (shape[axis] == 0)
            {
                throw ValidationError("Tensor dimensions must be greater than zero.");
            }
            strides[axis] = runningStride;
            if (axis != 0)
                runningStride *= shape[axis];
        }
    }
    else
    {
        for (std::size_t axis = 0; axis < shape.size(); ++axis)
        {
            if (shape[axis] == 0)
            {
                throw ValidationError("Tensor dimensions must be greater than zero.");
            }
            strides[axis] = runningStride;
            if (axis + 1 < shape.size())
                runningStride *= shape[axis];
        }
    }
    return strides;
}
}
}

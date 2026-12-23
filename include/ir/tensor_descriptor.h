#ifndef CACHESENSE_IR_TENSOR_DESCRIPTOR_H
#define CACHESENSE_IR_TENSOR_DESCRIPTOR_H

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cachesense
{
namespace ir
{
using TensorId = std::uint64_t;

enum class DataType
{
    Float64,
    Float32,
    Int8,
    Int32
};

enum class MemoryLayout
{
    RowMajor,
    ColumnMajor,
    Strided
};

struct TensorDescriptor
{
    TensorId id;
    std::vector<std::size_t> shape;
    DataType dataType;
    MemoryLayout layout;
    std::vector<std::size_t> strides;
};

std::size_t validateTensorDescriptor(const TensorDescriptor& tensor);
std::size_t dataTypeSizeBytes(DataType dataType);
std::vector<std::size_t> makeContiguousStrides(
    const std::vector<std::size_t>& shape,
    MemoryLayout layout);
}
}

#endif

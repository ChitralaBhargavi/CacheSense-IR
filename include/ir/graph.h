#ifndef CACHESENSE_IR_GRAPH_H
#define CACHESENSE_IR_GRAPH_H

#include "ir/operator.h"

#include <cstddef>
#include <unordered_map>
#include <vector>

namespace cachesense
{
namespace ir
{
class ComputationalGraph
{
public:
    void addTensor(const TensorDescriptor& tensor);
    void addGraphInput(TensorId tensorId);
    void addGraphOutput(TensorId tensorId);
    void addOperator(const OperatorNode& node);

    void validate() const;
    std::vector<OperatorId> topologicalOrder() const;

    const TensorDescriptor& tensor(TensorId id) const;
    const OperatorNode& operation(OperatorId id) const;
    const std::vector<TensorId>& graphInputs() const;
    const std::vector<TensorId>& graphOutputs() const;
    const std::vector<OperatorId>& consumers(TensorId id) const;
    OperatorId producer(TensorId id) const;

private:
    std::vector<TensorDescriptor> tensors_;
    std::vector<OperatorNode> operators_;
    std::vector<TensorId> graphInputs_;
    std::vector<TensorId> graphOutputs_;
    std::unordered_map<TensorId, std::size_t> tensorIndices_;
    std::unordered_map<OperatorId, std::size_t> operatorIndices_;

    mutable std::unordered_map<TensorId, OperatorId> producers_;
    mutable std::unordered_map<TensorId, std::vector<OperatorId>> consumers_;
};
}
}

#endif

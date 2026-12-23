#include "ir/graph.h"

#include "ir/diagnostic.h"
#include "ir/shape_inference.h"

#include <algorithm>
#include <queue>
#include <string>
#include <unordered_set>

namespace cachesense
{
namespace ir
{
namespace
{
bool contains(const std::vector<TensorId>& ids, TensorId id)
{
    return std::find(ids.begin(), ids.end(), id) != ids.end();
}

bool matchesInferredDescriptor(
    const TensorDescriptor& declared,
    const TensorDescriptor& inferred)
{
    return declared.shape == inferred.shape &&
           declared.dataType == inferred.dataType &&
           declared.layout == inferred.layout &&
           declared.strides == inferred.strides;
}
}

void ComputationalGraph::addTensor(const TensorDescriptor& tensorDescriptor)
{
    validateTensorDescriptor(tensorDescriptor);
    if (tensorIndices_.find(tensorDescriptor.id) != tensorIndices_.end())
    {
        throw ValidationError("Duplicate tensor ID " +
                              std::to_string(tensorDescriptor.id) + ".");
    }

    tensorIndices_.emplace(tensorDescriptor.id, tensors_.size());
    tensors_.push_back(tensorDescriptor);
    consumers_.emplace(tensorDescriptor.id, std::vector<OperatorId>{});
}

void ComputationalGraph::addGraphInput(TensorId tensorId)
{
    if (tensorIndices_.find(tensorId) == tensorIndices_.end())
    {
        throw ValidationError("Cannot mark missing tensor " +
                              std::to_string(tensorId) + " as a graph input.");
    }
    if (contains(graphInputs_, tensorId))
    {
        throw ValidationError("Duplicate graph input tensor ID " +
                              std::to_string(tensorId) + ".");
    }
    graphInputs_.push_back(tensorId);
}

void ComputationalGraph::addGraphOutput(TensorId tensorId)
{
    if (tensorIndices_.find(tensorId) == tensorIndices_.end())
    {
        throw ValidationError("Cannot mark missing tensor " +
                              std::to_string(tensorId) + " as a graph output.");
    }
    if (contains(graphOutputs_, tensorId))
    {
        throw ValidationError("Duplicate graph output tensor ID " +
                              std::to_string(tensorId) + ".");
    }
    graphOutputs_.push_back(tensorId);
}

void ComputationalGraph::addOperator(const OperatorNode& node)
{
    if (operatorIndices_.find(node.id) != operatorIndices_.end())
    {
        throw ValidationError("Duplicate operator ID " +
                              std::to_string(node.id) + ".");
    }
    if (node.type == OperatorType::MatMul)
    {
        if (node.inputs.size() != 2 ||
            !std::holds_alternative<MatMulAttributes>(node.attributes))
        {
            throw ValidationError(
                "MatMul operator " + std::to_string(node.id) +
                " requires two inputs and MatMul attributes.");
        }
    }
    else if (node.type == OperatorType::Conv2D)
    {
        if ((node.inputs.size() != 2 && node.inputs.size() != 3) ||
            !std::holds_alternative<Conv2DAttributes>(node.attributes))
        {
            throw ValidationError(
                "Conv2D operator " + std::to_string(node.id) +
                " requires two or three inputs and Conv2D attributes.");
        }
    }
    else
    {
        throw ValidationError("Operator " + std::to_string(node.id) +
                              " has an unsupported operator type.");
    }

    operatorIndices_.emplace(node.id, operators_.size());
    operators_.push_back(node);
}

void ComputationalGraph::validate() const
{
    std::unordered_map<TensorId, OperatorId> producers;
    std::unordered_map<TensorId, std::vector<OperatorId>> consumers;
    for (const auto& descriptor : tensors_)
    {
        validateTensorDescriptor(descriptor);
        consumers.emplace(descriptor.id, std::vector<OperatorId>{});
    }

    for (const auto& node : operators_)
    {
        if (tensorIndices_.find(node.output) == tensorIndices_.end())
        {
            throw ValidationError("Operator " + std::to_string(node.id) +
                                  " references missing output tensor " +
                                  std::to_string(node.output) + ".");
        }
        if (!producers.emplace(node.output, node.id).second)
        {
            throw ValidationError("Tensor " + std::to_string(node.output) +
                                  " has more than one producer.");
        }

        for (const TensorId inputId : node.inputs)
        {
            if (tensorIndices_.find(inputId) == tensorIndices_.end())
            {
                throw ValidationError("Operator " + std::to_string(node.id) +
                                      " references missing input tensor " +
                                      std::to_string(inputId) + ".");
            }
            consumers.at(inputId).push_back(node.id);
        }
    }

    for (const TensorId inputId : graphInputs_)
    {
        if (producers.find(inputId) != producers.end())
        {
            throw ValidationError("Graph input tensor " +
                                  std::to_string(inputId) +
                                  " is also produced by an operator.");
        }
    }

    for (const auto& descriptor : tensors_)
    {
        if (producers.find(descriptor.id) == producers.end() &&
            !contains(graphInputs_, descriptor.id))
        {
            throw ValidationError("Tensor " + std::to_string(descriptor.id) +
                                  " has no producer and is not a graph input.");
        }
    }

    for (const TensorId outputId : graphOutputs_)
    {
        if (producers.find(outputId) == producers.end() &&
            !contains(graphInputs_, outputId))
        {
            throw ValidationError("Graph output tensor " +
                                  std::to_string(outputId) +
                                  " is neither produced nor an input.");
        }
    }

    const std::vector<OperatorId> order = topologicalOrder();
    for (const OperatorId operatorId : order)
    {
        const OperatorNode& node = operation(operatorId);
        std::vector<const TensorDescriptor*> inputDescriptors;
        inputDescriptors.reserve(node.inputs.size());
        for (const TensorId inputId : node.inputs)
        {
            inputDescriptors.push_back(&tensor(inputId));
        }
        const TensorDescriptor inferred =
            inferOperatorOutput(node, inputDescriptors);
        if (!matchesInferredDescriptor(tensor(node.output), inferred))
        {
            throw ValidationError(
                "Declared output descriptor for operator " +
                std::to_string(node.id) +
                " does not match inferred shape/layout/strides.");
        }
    }

    producers_ = std::move(producers);
    consumers_ = std::move(consumers);
}

std::vector<OperatorId> ComputationalGraph::topologicalOrder() const
{
    std::unordered_map<TensorId, OperatorId> producers;
    for (const auto& node : operators_)
    {
        if (tensorIndices_.find(node.output) == tensorIndices_.end())
        {
            throw ValidationError("Operator " + std::to_string(node.id) +
                                  " references missing output tensor " +
                                  std::to_string(node.output) + ".");
        }
        if (!producers.emplace(node.output, node.id).second)
        {
            throw ValidationError("Tensor " + std::to_string(node.output) +
                                  " has more than one producer.");
        }
    }

    std::unordered_map<OperatorId, std::size_t> indegree;
    std::unordered_map<OperatorId, std::vector<OperatorId>> dependents;
    for (const auto& node : operators_)
    {
        indegree.emplace(node.id, 0);
    }

    for (const auto& node : operators_)
    {
        for (const TensorId inputId : node.inputs)
        {
            if (tensorIndices_.find(inputId) == tensorIndices_.end())
            {
                throw ValidationError("Operator " + std::to_string(node.id) +
                                      " references missing input tensor " +
                                      std::to_string(inputId) + ".");
            }
            const auto producerIt = producers.find(inputId);
            if (producerIt != producers.end())
            {
                if (producerIt->second == node.id)
                {
                    throw ValidationError("Operator " + std::to_string(node.id) +
                                          " depends on its own output.");
                }
                ++indegree.at(node.id);
                dependents[producerIt->second].push_back(node.id);
            }
        }
    }

    std::queue<OperatorId> ready;
    for (const auto& node : operators_)
    {
        if (indegree.at(node.id) == 0)
        {
            ready.push(node.id);
        }
    }

    std::vector<OperatorId> result;
    result.reserve(operators_.size());
    while (!ready.empty())
    {
        const OperatorId current = ready.front();
        ready.pop();
        result.push_back(current);

        const auto dependentIt = dependents.find(current);
        if (dependentIt == dependents.end())
        {
            continue;
        }
        for (const OperatorId dependent : dependentIt->second)
        {
            std::size_t& degree = indegree.at(dependent);
            --degree;
            if (degree == 0)
            {
                ready.push(dependent);
            }
        }
    }

    if (result.size() != operators_.size())
    {
        throw ValidationError("Computational graph contains a dependency cycle.");
    }
    return result;
}

const TensorDescriptor& ComputationalGraph::tensor(TensorId id) const
{
    const auto it = tensorIndices_.find(id);
    if (it == tensorIndices_.end())
    {
        throw ValidationError("Unknown tensor ID " + std::to_string(id) + ".");
    }
    return tensors_[it->second];
}

const OperatorNode& ComputationalGraph::operation(OperatorId id) const
{
    const auto it = operatorIndices_.find(id);
    if (it == operatorIndices_.end())
    {
        throw ValidationError("Unknown operator ID " + std::to_string(id) + ".");
    }
    return operators_[it->second];
}

const std::vector<TensorId>& ComputationalGraph::graphInputs() const
{
    return graphInputs_;
}

const std::vector<TensorId>& ComputationalGraph::graphOutputs() const
{
    return graphOutputs_;
}

const std::vector<OperatorId>& ComputationalGraph::consumers(TensorId id) const
{
    validate();
    const auto it = consumers_.find(id);
    if (it == consumers_.end())
    {
        throw ValidationError("Unknown tensor ID " + std::to_string(id) + ".");
    }
    return it->second;
}

OperatorId ComputationalGraph::producer(TensorId id) const
{
    validate();
    const auto it = producers_.find(id);
    if (it == producers_.end())
    {
        throw ValidationError("Tensor " + std::to_string(id) +
                              " has no registered producer.");
    }
    return it->second;
}
}
}

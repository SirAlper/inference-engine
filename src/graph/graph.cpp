#include "graph/graph.hpp"

#include <functional>
#include <queue>
#include <set>

#include "ops/registry.hpp"

namespace engine
{
    std::int64_t Model::default_opset() const
    {
        auto it = opset_imports.find("");
        return it == opset_imports.end() ? 0 : it->second;
    }

    std::vector<std::string> check_model(const Model& model, const OpRegistry& registry)
    {
        std::vector<std::string> problems;

        const std::int64_t opset = model.default_opset();
        if(opset == 0)
        {
            problems.push_back("model does not import the default ONNX opset");
        }
        else if(opset < kMinSupportedOpset)
        {
            problems.push_back("opset " + std::to_string(opset) + " is older than the minimum supported " +
                               std::to_string(kMinSupportedOpset));
        }

        // Count each unsupported operator once, with how many nodes use it.
        std::map<std::string, int> unsupported;
        for(const Node& node : model.graph.nodes)
        {
            if(!node.domain.empty())
            {
                unsupported[node.domain + "::" + node.op_type]++;
            }
            else if(!registry.contains(node.op_type))
            {
                unsupported[node.op_type]++;
            }
        }
        for(const auto& [op, count] : unsupported)
        {
            problems.push_back("unsupported operator " + op + " (" + std::to_string(count) +
                               (count == 1 ? " node)" : " nodes)"));
        }
        return problems;
    }

    std::string node_label(const Node& node, std::size_t index)
    {
        return node.name.empty() ? node.op_type + " node #" + std::to_string(index)
                                 : "node '" + node.name + "'";
    }

    std::string format_dims(const std::optional<std::vector<Dim>>& shape)
    {
        if(!shape.has_value())
        {
            return "(unknown rank)";
        }

        std::string text = "{";
        for(std::size_t i = 0; i < shape->size(); i++)
        {
            const Dim& dim = (*shape)[i];
            if(i > 0)
            {
                text += ", ";
            }
            text += dim.is_known() ? std::to_string(dim.value) : (dim.param.empty() ? "?" : dim.param);
        }
        return text + "}";
    }

    std::vector<std::size_t> topological_order(const Graph& graph)
    {
        const std::size_t count = graph.nodes.size();

        // Values that exist before any node runs.
        std::set<std::string> available;
        for(const ValueInfo& input : graph.inputs)
        {
            available.insert(input.name);
        }
        for(const auto& entry : graph.initializers)
        {
            available.insert(entry.first);
        }

        std::map<std::string, std::size_t> producer;
        for(std::size_t i = 0; i < count; i++)
        {
            for(const std::string& out : graph.nodes[i].outputs)
            {
                if(out.empty())
                {
                    continue;
                }
                if(available.count(out) != 0 || !producer.emplace(out, i).second)
                {
                    throw GraphError("value '" + out + "' is defined more than once (" +
                                     node_label(graph.nodes[i], i) + ")");
                }
            }
        }

        // in_degree[i]: how many of node i's inputs are still waiting for their producer.
        // consumers[p]: nodes to notify when node p finishes (once per input, so a
        // node that reads the same value twice is decremented twice).
        std::vector<std::size_t> in_degree(count, 0);
        std::vector<std::vector<std::size_t>> consumers(count);
        for(std::size_t i = 0; i < count; i++)
        {
            for(const std::string& in : graph.nodes[i].inputs)
            {
                if(in.empty() || available.count(in) != 0)
                {
                    continue;
                }
                auto it = producer.find(in);
                if(it == producer.end())
                {
                    throw GraphError(node_label(graph.nodes[i], i) + ": input '" + in +
                                     "' is not a graph input, an initializer or a node output");
                }
                consumers[it->second].push_back(i);
                in_degree[i]++;
            }
        }

        // A min-heap instead of a FIFO queue: the lowest ready index runs first.
        std::priority_queue<std::size_t, std::vector<std::size_t>, std::greater<>> ready;
        for(std::size_t i = 0; i < count; i++)
        {
            if(in_degree[i] == 0)
            {
                ready.push(i);
            }
        }

        std::vector<std::size_t> order;
        order.reserve(count);
        while(!ready.empty())
        {
            const std::size_t node = ready.top();
            ready.pop();
            order.push_back(node);
            for(std::size_t consumer : consumers[node])
            {
                if(--in_degree[consumer] == 0)
                {
                    ready.push(consumer);
                }
            }
        }

        // Nodes left with in_degree > 0 wait on each other: a cycle.
        if(order.size() != count)
        {
            std::string stuck;
            for(std::size_t i = 0; i < count; i++)
            {
                if(in_degree[i] > 0)
                {
                    stuck += (stuck.empty() ? "" : ", ") + node_label(graph.nodes[i], i);
                }
            }
            throw GraphError("the graph has a cycle among: " + stuck);
        }
        return order;
    }
}

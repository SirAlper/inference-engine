#include "runtime/executor.hpp"

#include <exception>
#include <set>
#include <unordered_map>
#include <utility>

#include "ops/op.hpp"
#include "ops/registry.hpp"

namespace engine
{
    namespace
    {
        std::string join(const std::vector<std::string>& items, const std::string& separator)
        {
            std::string text;
            for(const std::string& item : items)
            {
                text += (text.empty() ? "" : separator) + item;
            }
            return text;
        }

        bool shape_matches(const std::vector<Dim>& declared, const std::vector<std::int64_t>& actual)
        {
            if(declared.size() != actual.size())
            {
                return false;
            }
            for(std::size_t i = 0; i < declared.size(); i++)
            {
                if(declared[i].is_known() && declared[i].value != actual[i])
                {
                    return false;
                }
            }
            return true;
        }
    }

    Executor::Executor(Model model, const OpRegistry& registry) : model_(std::move(model))
    {
        const std::vector<std::string> problems = check_model(model_, registry);
        if(!problems.empty())
        {
            throw ExecutionError("the model cannot run: " + join(problems, "; "));
        }

        const Graph& graph = model_.graph;
        order_ = topological_order(graph);

        ops_.reserve(graph.nodes.size());
        for(const Node& node : graph.nodes)
        {
            ops_.push_back(&registry.get(node.op_type));
        }

        // Every graph output has to come from somewhere.
        std::set<std::string> defined;
        for(const ValueInfo& input : graph.inputs)
        {
            defined.insert(input.name);
        }
        for(const auto& entry : graph.initializers)
        {
            defined.insert(entry.first);
        }
        for(const Node& node : graph.nodes)
        {
            defined.insert(node.outputs.begin(), node.outputs.end());
        }
        std::set<std::string> keep;   // never released
        for(const ValueInfo& output : graph.outputs)
        {
            if(defined.count(output.name) == 0)
            {
                throw GraphError("graph output '" + output.name + "' is never produced");
            }
            keep.insert(output.name);
        }

        // Liveness: a value produced by a node can be dropped after the last step
        // that reads it, or right after the producing step if nothing reads it.
        // Inputs and initializers are owned elsewhere, so they are not tracked.
        std::unordered_map<std::string, std::size_t> last_step;
        for(std::size_t step = 0; step < order_.size(); step++)
        {
            const Node& node = graph.nodes[order_[step]];
            for(const std::string& out : node.outputs)
            {
                if(!out.empty())
                {
                    last_step[out] = step;
                }
            }
            for(const std::string& in : node.inputs)
            {
                auto it = last_step.find(in);
                if(it != last_step.end())
                {
                    it->second = step;
                }
            }
        }

        release_plan_.resize(order_.size());
        for(const auto& [value, step] : last_step)
        {
            if(keep.count(value) == 0)
            {
                release_plan_[step].push_back(value);
            }
        }
    }

    void Executor::check_inputs(const std::map<std::string, Tensor>& inputs) const
    {
        std::set<std::string> expected;
        for(const ValueInfo& info : model_.graph.inputs)
        {
            expected.insert(info.name);

            auto it = inputs.find(info.name);
            if(it == inputs.end())
            {
                throw ExecutionError("missing input '" + info.name + "'");
            }

            const Tensor& t = it->second;
            if(t.dtype() != info.dtype)
            {
                throw ExecutionError("input '" + info.name + "': expected dtype " +
                                     std::string(dtype_name(info.dtype)) + ", got " +
                                     std::string(dtype_name(t.dtype())));
            }
            if(info.shape.has_value() && !shape_matches(*info.shape, t.shape()))
            {
                throw ExecutionError("input '" + info.name + "': expected shape " + format_dims(info.shape) +
                                     ", got " + format_shape(t.shape()));
            }
        }

        for(const auto& entry : inputs)
        {
            if(expected.count(entry.first) == 0)
            {
                throw ExecutionError("unknown input '" + entry.first + "'");
            }
        }
    }

    std::map<std::string, Tensor> Executor::run(const std::map<std::string, Tensor>& inputs) const
    {
        check_inputs(inputs);

        const Graph& graph = model_.graph;

        // The value table: every tensor that exists at this point of the run, by name.
        // Tensors share storage through shared_ptr, so these copies are cheap, and
        // erasing an entry frees the memory once nothing else refers to it.
        std::unordered_map<std::string, Tensor> values;
        for(const auto& entry : graph.initializers)
        {
            values.insert_or_assign(entry.first, entry.second);
        }
        for(const auto& entry : inputs)
        {
            values.insert_or_assign(entry.first, entry.second);
        }

        std::vector<Tensor> node_inputs;
        for(std::size_t step = 0; step < order_.size(); step++)
        {
            const std::size_t index = order_[step];
            const Node& node = graph.nodes[index];
            const std::string label = node_label(node, index) + " (" + node.op_type + ")";

            // An omitted optional input is written as "". Trailing ones simply shorten
            // the input list; one in the middle would shift the positions after it.
            std::size_t count = node.inputs.size();
            while(count > 0 && node.inputs[count - 1].empty())
            {
                count--;
            }

            node_inputs.clear();
            for(std::size_t i = 0; i < count; i++)
            {
                if(node.inputs[i].empty())
                {
                    throw ExecutionError(label + ": an omitted optional input before other inputs is not supported");
                }
                // Present: topological_order() checked that every input is defined
                // and that its producer runs earlier.
                node_inputs.push_back(values.at(node.inputs[i]));
            }

            std::vector<Tensor> outputs;
            try
            {
                outputs = ops_[index]->run(node_inputs, node.attrs);
            }
            catch(const std::exception& e)
            {
                throw ExecutionError(label + ": " + e.what());
            }

            for(std::size_t i = 0; i < node.outputs.size(); i++)
            {
                if(node.outputs[i].empty())
                {
                    continue;
                }
                if(i >= outputs.size())
                {
                    throw ExecutionError(label + ": the operator produced " + std::to_string(outputs.size()) +
                                         " outputs, but output '" + node.outputs[i] + "' is used");
                }
                values.insert_or_assign(node.outputs[i], std::move(outputs[i]));
            }

            for(const std::string& value : release_plan_[step])
            {
                values.erase(value);
            }
        }

        std::map<std::string, Tensor> results;
        for(const ValueInfo& output : graph.outputs)
        {
            results.insert_or_assign(output.name, values.at(output.name));
        }
        return results;
    }
}

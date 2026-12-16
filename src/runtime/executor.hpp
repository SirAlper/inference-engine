#pragma once

#include <cstddef>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "graph/graph.hpp"
#include "tensor/tensor.hpp"

namespace engine
{
    class Op;
    class OpRegistry;

    // Thrown when a model cannot be prepared (unsupported operators, old opset)
    // or a run fails (bad inputs, an operator error). Operator errors are
    // prefixed with the failing node, e.g. "node 'fc2' (Gemm): ...".
    class ExecutionError : public std::runtime_error
    {
        public:
            using std::runtime_error::runtime_error;
    };

    // Runs a model's nodes one after another on the calling thread.
    //
    // All planning happens once, in the constructor: the support check, the
    // topological order, the Op for every node, and when each intermediate value
    // can be freed. run() only executes that plan, so it can be called many times.
    class Executor
    {
        public:
            // The registry must outlive the Executor: it keeps pointers to its Ops.
            // Throws ExecutionError if check_model() finds problems, GraphError if the
            // graph is malformed (see topological_order()).
            Executor(Model model, const OpRegistry& registry);

            // Inputs by graph input name; returns every graph output by name.
            // Each input must have the declared dtype and match every known dim of
            // the declared shape (symbolic dims such as "batch" accept any size).
            std::map<std::string, Tensor> run(const std::map<std::string, Tensor>& inputs) const;

            const Model& model() const noexcept { return model_; }

            // Node indices in execution order.
            const std::vector<std::size_t>& order() const noexcept { return order_; }

            // release_plan()[step]: values dropped right after the node at order()[step]
            // runs, because no later node reads them. Graph outputs, graph inputs and
            // initializers are never in the plan.
            const std::vector<std::vector<std::string>>& release_plan() const noexcept { return release_plan_; }

        private:
            void check_inputs(const std::map<std::string, Tensor>& inputs) const;

            Model model_;
            std::vector<std::size_t> order_;
            std::vector<const Op*> ops_;   // indexed like model_.graph.nodes
            std::vector<std::vector<std::string>> release_plan_;
    };
}

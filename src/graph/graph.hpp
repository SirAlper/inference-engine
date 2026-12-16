#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <optional>
#include <string>
#include <vector>

#include "ops/attributes.hpp"
#include "tensor/dtype.hpp"
#include "tensor/tensor.hpp"

namespace engine
{
    class OpRegistry;

    // The engine's own model representation. The loader fills it from an .onnx
    // file; nothing here depends on protobuf, so the rest of the engine never
    // sees an onnx:: type.

    // One dimension of a declared input/output shape. ONNX allows symbolic
    // dims ("batch") and unknown dims, which are only fixed at run time.
    struct Dim
    {
        std::int64_t value = -1;   // -1 when symbolic or unknown
        std::string param;         // symbolic name, e.g. "batch"; empty for a fixed dim

        bool is_known() const noexcept { return value >= 0; }
    };

    // A graph input or output: name, element type and declared shape.
    struct ValueInfo
    {
        std::string name;
        DType dtype;
        // nullopt when the file gives no shape at all (rank unknown),
        // which is different from an empty vector (a scalar).
        std::optional<std::vector<Dim>> shape;
    };

    struct Node
    {
        std::string name;                  // optional in ONNX; may be empty
        std::string op_type;               // "Gemm", "Relu", ...
        std::string domain;                // "" is the default ONNX domain (ai.onnx)
        std::vector<std::string> inputs;   // value names; "" marks an omitted optional input
        std::vector<std::string> outputs;
        Attributes attrs;
    };

    struct Graph
    {
        std::string name;
        std::vector<ValueInfo> inputs;              // run-time inputs only, initializers excluded
        std::vector<ValueInfo> outputs;
        std::map<std::string, Tensor> initializers; // weights and other constants, by name
        std::vector<Node> nodes;                    // file order
    };

    struct Model
    {
        std::int64_t ir_version = 0;
        std::string producer_name;
        std::string producer_version;
        std::map<std::string, std::int64_t> opset_imports;   // domain -> version; "" = ai.onnx
        Graph graph;

        // Version of the default ONNX operator set, or 0 if the model does not import it.
        std::int64_t default_opset() const;
    };

    // Oldest default-domain opset the operators are written for. Several operators
    // changed meaning before it: Softmax (13) normalizes one axis instead of
    // flattening, and Reshape (5) takes the shape as an input instead of an attribute.
    inline constexpr std::int64_t kMinSupportedOpset = 13;

    // Thrown when the graph's structure is invalid: a value used but never
    // defined, a value defined twice, or a cycle.
    class GraphError : public std::runtime_error
    {
        public:
            using std::runtime_error::runtime_error;
    };

    // "node 'fc1'" or, for an unnamed node, "Gemm node #3"; for error messages.
    std::string node_label(const Node& node, std::size_t index);

    // "{batch, 4}" style text for a declared shape; "(unknown rank)" for nullopt.
    std::string format_dims(const std::optional<std::vector<Dim>>& shape);

    // Node indices in an order where every node comes after the nodes producing
    // its inputs (Kahn's algorithm). Among nodes that are ready at the same time
    // the lower file index goes first, so an already sorted graph keeps its order.
    // Throws GraphError for an undefined input, a value produced twice, or a cycle.
    std::vector<std::size_t> topological_order(const Graph& graph);

    // Everything that stops the engine from running the model: a missing or too
    // old opset, operators that are not registered, operators from other domains.
    // An empty result means every node can run.
    std::vector<std::string> check_model(const Model& model, const OpRegistry& registry);
}

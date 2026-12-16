#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "ops/attributes.hpp"
#include "tensor/dtype.hpp"
#include "tensor/tensor.hpp"

namespace engine
{
    // What shape inference knows about a tensor before running the graph.
    struct TensorSpec
    {
        TensorSpec(std::vector<std::int64_t> s, DType d) : shape(std::move(s)), dtype(d) {}

        std::vector<std::int64_t> shape;
        DType dtype;

        // The contents, when they are known before running (initializers, constants).
        // Needed by ops whose output shape depends on an input's values, such as Reshape.
        std::optional<Tensor> value;
    };

    // Shape and dtype only.
    inline TensorSpec spec_of(const Tensor& t)
    {
        return TensorSpec(t.shape(), t.dtype());
    }

    // Shape, dtype and contents.
    inline TensorSpec constant_spec(const Tensor& t)
    {
        TensorSpec spec = spec_of(t);
        spec.value = t;
        return spec;
    }

    // An operator kernel. An Op holds no per-node state: everything that differs
    // between two nodes of the same type arrives through inputs and attributes,
    // so one instance in the registry serves every node.
    class Op
    {
        public:
            virtual ~Op() = default;

            // Output shapes and dtypes from input shapes and dtypes (and the values of
            // constant inputs, where the op needs them).
            // Throws std::invalid_argument if the inputs are not valid for this op.
            virtual std::vector<TensorSpec> infer(std::span<const TensorSpec> inputs,
                                                  const Attributes& attrs) const = 0;

            // Computes the outputs. Inputs may be non-contiguous views. Outputs are
            // contiguous; shape-only ops (Reshape, Flatten) may return views that share
            // the input's storage instead of copying it.
            virtual std::vector<Tensor> run(std::span<const Tensor> inputs,
                                            const Attributes& attrs) const = 0;
    };

    // "{2, 3}" style text for error messages.
    std::string format_shape(const std::vector<std::int64_t>& shape);

    // Product of the dims; 1 for a scalar shape {}.
    std::int64_t shape_numel(std::span<const std::int64_t> shape);

    // Throws std::invalid_argument("<op>: expected N inputs, got M") on a count mismatch.
    void expect_input_count(std::string_view op, std::size_t got, std::size_t expected);

    // Throws std::invalid_argument unless got == expected.
    void expect_dtype(std::string_view op, DType got, DType expected);

    // Maps an axis in [-rank, rank - 1] to [0, rank - 1]; throws std::invalid_argument otherwise.
    std::int64_t normalize_axis(std::string_view op, std::int64_t axis, std::int64_t rank);
}

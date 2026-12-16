#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "ops/attributes.hpp"
#include "tensor/dtype.hpp"
#include "tensor/tensor.hpp"

namespace engine
{
    // What shape inference knows about a tensor before any data exists.
    struct TensorSpec
    {
        std::vector<std::int64_t> shape;
        DType dtype;
    };

    inline TensorSpec spec_of(const Tensor& t)
    {
        return TensorSpec{t.shape(), t.dtype()};
    }

    // An operator kernel. An Op holds no per-node state: everything that differs
    // between two nodes of the same type arrives through inputs and attributes,
    // so one instance in the registry serves every node.
    class Op
    {
        public:
            virtual ~Op() = default;

            // Output shapes and dtypes from input shapes and dtypes alone.
            // Throws std::invalid_argument if the inputs are not valid for this op.
            virtual std::vector<TensorSpec> infer(std::span<const TensorSpec> inputs,
                                                  const Attributes& attrs) const = 0;

            // Computes the outputs. Inputs may be non-contiguous views;
            // outputs are new contiguous tensors.
            virtual std::vector<Tensor> run(std::span<const Tensor> inputs,
                                            const Attributes& attrs) const = 0;
    };

    // "{2, 3}" style text for error messages.
    std::string format_shape(const std::vector<std::int64_t>& shape);

    // Throws std::invalid_argument("<op>: expected N inputs, got M") on a count mismatch.
    void expect_input_count(std::string_view op, std::size_t got, std::size_t expected);
}

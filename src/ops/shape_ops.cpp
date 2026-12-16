#include "ops/shape_ops.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "ops/registry.hpp"

namespace engine
{
    namespace
    {
        using Shape = std::vector<std::int64_t>;

        // ONNX Reshape rules for the requested shape:
        //   -1 : at most one; inferred from the element count.
        //    0 : with allowzero = 0, copy the input's dim at the same index;
        //        with allowzero = 1, a real zero-sized dim.
        Shape resolve_reshape(const Shape& input, const Shape& requested, bool allowzero)
        {
            Shape out = requested;
            std::int64_t infer_at = -1;
            std::int64_t known = 1;

            for(std::size_t i = 0; i < out.size(); i++)
            {
                if(out[i] == -1)
                {
                    if(infer_at != -1)
                    {
                        throw std::invalid_argument("Reshape: only one -1 dimension is allowed");
                    }
                    infer_at = static_cast<std::int64_t>(i);
                    continue;
                }
                if(out[i] == 0 && !allowzero)
                {
                    if(i >= input.size())
                    {
                        throw std::invalid_argument("Reshape: 0 at index " + std::to_string(i) +
                                                    " has no input dim to copy");
                    }
                    out[i] = input[i];
                }
                else if(out[i] < 0)
                {
                    throw std::invalid_argument("Reshape: invalid dimension " + std::to_string(out[i]));
                }
                known *= out[i];
            }

            const std::int64_t numel = shape_numel(input);
            if(infer_at != -1)
            {
                if(known == 0 || numel % known != 0)
                {
                    throw std::invalid_argument("Reshape: cannot infer -1 for " + format_shape(input) +
                                                " -> " + format_shape(requested));
                }
                out[static_cast<std::size_t>(infer_at)] = numel / known;
            }
            else if(known != numel)
            {
                throw std::invalid_argument("Reshape: element count differs: " + format_shape(input) +
                                            " -> " + format_shape(requested));
            }
            return out;
        }

        // Reads a 1-D int64 tensor as a shape vector.
        Shape read_shape_values(const Tensor& t)
        {
            const Tensor c = t.contiguous();
            const std::int64_t* p = c.data<std::int64_t>();
            return Shape(p, p + c.numel());
        }

        class ReshapeOp final : public Op
        {
            public:
                std::vector<TensorSpec> infer(std::span<const TensorSpec> inputs,
                                              const Attributes& attrs) const override
                {
                    expect_input_count("Reshape", inputs.size(), 2);
                    const TensorSpec& shape_in = inputs[1];
                    expect_dtype("Reshape", shape_in.dtype, DType::Int64);
                    if(shape_in.shape.size() != 1)
                    {
                        throw std::invalid_argument("Reshape: the shape input must be 1-D, got " +
                                                    format_shape(shape_in.shape));
                    }

                    // The output shape is in the *values* of input 1, so shapes alone are not enough.
                    if(!shape_in.value.has_value())
                    {
                        throw std::invalid_argument("Reshape: the shape input must be a known constant "
                                                    "to infer the output shape");
                    }

                    const bool allowzero = attrs.get_or<std::int64_t>("allowzero", 0) != 0;
                    Shape out = resolve_reshape(inputs[0].shape, read_shape_values(*shape_in.value), allowzero);
                    return {TensorSpec(std::move(out), inputs[0].dtype)};
                }

                std::vector<Tensor> run(std::span<const Tensor> inputs,
                                        const Attributes& attrs) const override
                {
                    expect_input_count("Reshape", inputs.size(), 2);
                    const TensorSpec specs[] = {spec_of(inputs[0]), constant_spec(inputs[1])};
                    const TensorSpec out_spec = infer(specs, attrs).front();

                    // A view when the input is contiguous, a copy otherwise.
                    return {inputs[0].reshape(out_spec.shape)};
                }
        };

        // Flattens to 2-D: {prod(dims[:axis]), prod(dims[axis:])}. axis is in [-rank, rank].
        class FlattenOp final : public Op
        {
            public:
                std::vector<TensorSpec> infer(std::span<const TensorSpec> inputs,
                                              const Attributes& attrs) const override
                {
                    expect_input_count("Flatten", inputs.size(), 1);
                    const Shape& shape = inputs[0].shape;
                    const auto rank = static_cast<std::int64_t>(shape.size());

                    std::int64_t axis = attrs.get_or<std::int64_t>("axis", 1);
                    if(axis < -rank || axis > rank)
                    {
                        throw std::invalid_argument("Flatten: axis " + std::to_string(axis) +
                                                    " is out of range for rank " + std::to_string(rank));
                    }
                    if(axis < 0)
                    {
                        axis += rank;
                    }

                    const std::span<const std::int64_t> dims(shape);
                    const auto split = static_cast<std::size_t>(axis);
                    Shape out{shape_numel(dims.first(split)), shape_numel(dims.subspan(split))};
                    return {TensorSpec(std::move(out), inputs[0].dtype)};
                }

                std::vector<Tensor> run(std::span<const Tensor> inputs,
                                        const Attributes& attrs) const override
                {
                    expect_input_count("Flatten", inputs.size(), 1);
                    const TensorSpec specs[] = {spec_of(inputs[0])};
                    return {inputs[0].reshape(infer(specs, attrs).front().shape)};
                }
        };

        // perm attribute, or reversed dims when it is missing (the ONNX default).
        Shape permutation(const Attributes& attrs, std::size_t rank)
        {
            if(attrs.has("perm"))
            {
                return attrs.get<Shape>("perm");
            }
            Shape perm(rank);
            for(std::size_t i = 0; i < rank; i++)
            {
                perm[i] = static_cast<std::int64_t>(rank - 1 - i);
            }
            return perm;
        }

        class TransposeOp final : public Op
        {
            public:
                std::vector<TensorSpec> infer(std::span<const TensorSpec> inputs,
                                              const Attributes& attrs) const override
                {
                    expect_input_count("Transpose", inputs.size(), 1);
                    const Shape& shape = inputs[0].shape;
                    const Shape perm = permutation(attrs, shape.size());

                    if(perm.size() != shape.size())
                    {
                        throw std::invalid_argument("Transpose: perm " + format_shape(perm) +
                                                    " does not match rank " + std::to_string(shape.size()));
                    }

                    Shape out(shape.size());
                    std::vector<bool> seen(shape.size(), false);
                    for(std::size_t i = 0; i < perm.size(); i++)
                    {
                        const std::int64_t d = perm[i];
                        if(d < 0 || d >= static_cast<std::int64_t>(shape.size()) ||
                           seen[static_cast<std::size_t>(d)])
                        {
                            throw std::invalid_argument("Transpose: invalid perm " + format_shape(perm));
                        }
                        seen[static_cast<std::size_t>(d)] = true;
                        out[i] = shape[static_cast<std::size_t>(d)];
                    }
                    return {TensorSpec(std::move(out), inputs[0].dtype)};
                }

                std::vector<Tensor> run(std::span<const Tensor> inputs,
                                        const Attributes& attrs) const override
                {
                    expect_input_count("Transpose", inputs.size(), 1);
                    const TensorSpec specs[] = {spec_of(inputs[0])};
                    infer(specs, attrs);

                    // permute is a free stride shuffle; contiguous() then does the one real copy,
                    // so the next op reads row-major data.
                    return {inputs[0].permute(permutation(attrs, inputs[0].shape().size())).contiguous()};
                }
        };

        // Joins tensors along one axis; every other dim must match.
        class ConcatOp final : public Op
        {
            public:
                std::vector<TensorSpec> infer(std::span<const TensorSpec> inputs,
                                              const Attributes& attrs) const override
                {
                    if(inputs.empty())
                    {
                        throw std::invalid_argument("Concat: expected at least 1 input");
                    }
                    if(!attrs.has("axis"))
                    {
                        throw std::invalid_argument("Concat: the axis attribute is required");
                    }

                    const Shape& first = inputs[0].shape;
                    const auto rank = static_cast<std::int64_t>(first.size());
                    const auto axis = static_cast<std::size_t>(
                        normalize_axis("Concat", attrs.get<std::int64_t>("axis"), rank));

                    Shape out = first;
                    out[axis] = 0;
                    for(const TensorSpec& in : inputs)
                    {
                        expect_dtype("Concat", in.dtype, inputs[0].dtype);
                        bool fits = in.shape.size() == first.size();
                        for(std::size_t d = 0; fits && d < first.size(); d++)
                        {
                            fits = d == axis || in.shape[d] == first[d];
                        }
                        if(!fits)
                        {
                            throw std::invalid_argument("Concat: " + format_shape(in.shape) + " does not fit " +
                                                        format_shape(first) + " on axis " + std::to_string(axis));
                        }
                        out[axis] += in.shape[axis];
                    }
                    return {TensorSpec(std::move(out), inputs[0].dtype)};
                }

                std::vector<Tensor> run(std::span<const Tensor> inputs,
                                        const Attributes& attrs) const override
                {
                    std::vector<TensorSpec> specs;
                    for(const Tensor& in : inputs)
                    {
                        specs.push_back(spec_of(in));
                    }
                    const TensorSpec out_spec = infer(specs, attrs).front();
                    const auto axis = static_cast<std::size_t>(
                        normalize_axis("Concat", attrs.get<std::int64_t>("axis"),
                                       static_cast<std::int64_t>(out_spec.shape.size())));

                    Tensor out = Tensor::empty(out_spec.shape, out_spec.dtype);
                    switch(out_spec.dtype)
                    {
                        case DType::Float32:
                            copy_parts<float>(inputs, out, axis);
                            break;
                        case DType::Int64:
                            copy_parts<std::int64_t>(inputs, out, axis);
                            break;
                    }
                    return {out};
                }

            private:
                // Seen as {outer, axis * inner}: each input contributes one contiguous
                // block per outer index, and the blocks of all inputs alternate in the output.
                template <typename T>
                static void copy_parts(std::span<const Tensor> inputs, Tensor& out, std::size_t axis)
                {
                    const std::span<const std::int64_t> dims(out.shape());
                    const std::int64_t outer = shape_numel(dims.first(axis));
                    const std::int64_t out_block = shape_numel(dims.subspan(axis));
                    T* po = out.data<T>();

                    std::int64_t position = 0;   // where this input's block starts within an output block
                    for(const Tensor& in : inputs)
                    {
                        const Tensor c = in.contiguous();
                        const std::int64_t block = c.shape()[axis] * shape_numel(std::span(c.shape()).subspan(axis + 1));
                        const T* pi = c.data<T>();
                        for(std::int64_t o = 0; o < outer; o++)
                        {
                            std::copy(pi + o * block, pi + (o + 1) * block, po + o * out_block + position);
                        }
                        position += block;
                    }
                }
        };
    }

    void register_shape_ops(OpRegistry& registry)
    {
        registry.add("Reshape", std::make_unique<ReshapeOp>());
        registry.add("Flatten", std::make_unique<FlattenOp>());
        registry.add("Transpose", std::make_unique<TransposeOp>());
        registry.add("Concat", std::make_unique<ConcatOp>());
    }
}

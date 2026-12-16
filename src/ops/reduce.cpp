#include "ops/reduce.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "ops/registry.hpp"

namespace engine
{
    namespace
    {
        using Shape = std::vector<std::int64_t>;

        // Which dims ReduceMean reduces. Since opset 18 the axes are an optional
        // second input (which must be a known constant for shape inference);
        // before, an attribute. No axes means every dim, unless
        // noop_with_empty_axes = 1, which makes the op an identity.
        std::vector<bool> reduced_dims(std::span<const TensorSpec> inputs, const Attributes& attrs)
        {
            const auto rank = static_cast<std::int64_t>(inputs[0].shape.size());

            Shape axes;
            bool has_axes = false;
            if(inputs.size() == 2)
            {
                expect_dtype("ReduceMean", inputs[1].dtype, DType::Int64);
                if(!inputs[1].value.has_value())
                {
                    throw std::invalid_argument("ReduceMean: the axes input must be a known constant");
                }
                const Tensor values = inputs[1].value->contiguous();
                axes.assign(values.data<std::int64_t>(), values.data<std::int64_t>() + values.numel());
                has_axes = true;
            }
            else if(attrs.has("axes"))
            {
                axes = attrs.get<Shape>("axes");
                has_axes = true;
            }

            std::vector<bool> reduce(static_cast<std::size_t>(rank), false);
            if(!has_axes || axes.empty())
            {
                const bool noop = attrs.get_or<std::int64_t>("noop_with_empty_axes", 0) != 0;
                reduce.assign(reduce.size(), !noop);
                return reduce;
            }
            for(std::int64_t axis : axes)
            {
                const auto d = static_cast<std::size_t>(normalize_axis("ReduceMean", axis, rank));
                if(reduce[d])
                {
                    throw std::invalid_argument("ReduceMean: repeated axis " + std::to_string(axis));
                }
                reduce[d] = true;
            }
            return reduce;
        }

        class ReduceMeanOp final : public Op
        {
            public:
                std::vector<TensorSpec> infer(std::span<const TensorSpec> inputs,
                                              const Attributes& attrs) const override
                {
                    check_inputs(inputs);
                    const std::vector<bool> reduce = reduced_dims(inputs, attrs);
                    return {TensorSpec(output_shape(inputs[0].shape, reduce, keepdims(attrs)), DType::Float32)};
                }

                std::vector<Tensor> run(std::span<const Tensor> inputs,
                                        const Attributes& attrs) const override
                {
                    if(inputs.empty() || inputs.size() > 2)
                    {
                        throw std::invalid_argument("ReduceMean: expected 1 or 2 inputs, got " +
                                                    std::to_string(inputs.size()));
                    }
                    std::vector<TensorSpec> specs{spec_of(inputs[0])};
                    if(inputs.size() == 2)
                    {
                        specs.push_back(constant_spec(inputs[1]));
                    }
                    check_inputs(specs);
                    const std::vector<bool> reduce = reduced_dims(specs, attrs);

                    const Tensor x = inputs[0].contiguous();
                    const Shape& shape = x.shape();

                    // The output, kept at the input's rank (reduced dims of size 1).
                    // Its strides are 0 on reduced dims, so every input element along a
                    // reduced dim adds into the same output element: broadcasting in reverse.
                    const Shape kept = output_shape(shape, reduce, true);
                    Tensor out = Tensor::zeros(kept, DType::Float32);
                    Shape out_strides = out.strides();
                    std::int64_t count = 1;
                    for(std::size_t d = 0; d < shape.size(); d++)
                    {
                        if(reduce[d])
                        {
                            out_strides[d] = 0;
                            count *= shape[d];
                        }
                    }

                    const float* px = x.data<float>();
                    float* po = out.data<float>();
                    Shape index(shape.size(), 0);
                    std::int64_t offset = 0;
                    for(std::int64_t i = 0; i < x.numel(); i++)
                    {
                        po[offset] += px[i];
                        for(std::size_t d = shape.size(); d-- > 0;)
                        {
                            index[d]++;
                            offset += out_strides[d];
                            if(index[d] < shape[d])
                            {
                                break;
                            }
                            offset -= out_strides[d] * shape[d];
                            index[d] = 0;
                        }
                    }
                    for(std::int64_t i = 0; i < out.numel(); i++)
                    {
                        po[i] /= static_cast<float>(count);
                    }

                    return {keepdims(attrs) ? out : out.reshape(output_shape(shape, reduce, false))};
                }

            private:
                static void check_inputs(std::span<const TensorSpec> inputs)
                {
                    if(inputs.size() != 1 && inputs.size() != 2)
                    {
                        throw std::invalid_argument("ReduceMean: expected 1 or 2 inputs, got " +
                                                    std::to_string(inputs.size()));
                    }
                    expect_dtype("ReduceMean", inputs[0].dtype, DType::Float32);
                }

                static bool keepdims(const Attributes& attrs)
                {
                    return attrs.get_or<std::int64_t>("keepdims", 1) != 0;
                }

                static Shape output_shape(const Shape& shape, const std::vector<bool>& reduce, bool keep)
                {
                    Shape out;
                    for(std::size_t d = 0; d < shape.size(); d++)
                    {
                        if(!reduce[d])
                        {
                            out.push_back(shape[d]);
                        }
                        else if(keep)
                        {
                            out.push_back(1);
                        }
                    }
                    return out;
                }
        };
    }

    void register_reduce_ops(OpRegistry& registry)
    {
        registry.add("ReduceMean", std::make_unique<ReduceMeanOp>());
    }
}

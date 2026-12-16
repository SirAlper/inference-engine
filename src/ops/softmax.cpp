#include "ops/softmax.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "ops/registry.hpp"

namespace engine
{
    namespace
    {
        // softmax(x)_j = exp(x_j) / sum_k exp(x_k), along one axis.
        //
        // Opset 13 semantics: only the given axis is normalized. Opsets 1-12 instead
        // flattened every dim from axis onward into one; the loader must check the
        // model's opset before mapping an old Softmax node here.
        class SoftmaxOp final : public Op
        {
            public:
                std::vector<TensorSpec> infer(std::span<const TensorSpec> inputs,
                                              const Attributes& attrs) const override
                {
                    expect_input_count("Softmax", inputs.size(), 1);
                    expect_dtype("Softmax", inputs[0].dtype, DType::Float32);
                    normalize_axis("Softmax", attrs.get_or<std::int64_t>("axis", -1),
                                   static_cast<std::int64_t>(inputs[0].shape.size()));
                    return {inputs[0]};
                }

                std::vector<Tensor> run(std::span<const Tensor> inputs,
                                        const Attributes& attrs) const override
                {
                    expect_input_count("Softmax", inputs.size(), 1);
                    const TensorSpec specs[] = {spec_of(inputs[0])};
                    infer(specs, attrs);

                    const Tensor x = inputs[0].contiguous();
                    const std::vector<std::int64_t>& shape = x.shape();
                    const auto axis = static_cast<std::size_t>(
                        normalize_axis("Softmax", attrs.get_or<std::int64_t>("axis", -1),
                                       x.rank()));

                    // View the contiguous data as {outer, n, inner}: element j of one
                    // softmax row sits at base + j * inner.
                    const std::span<const std::int64_t> dims(shape);
                    const std::int64_t outer = shape_numel(dims.first(axis));
                    const std::int64_t n = shape[axis];
                    const std::int64_t inner = shape_numel(dims.subspan(axis + 1));

                    Tensor out = Tensor::empty(shape, DType::Float32);
                    const float* px = x.data<float>();
                    float* po = out.data<float>();

                    for(std::int64_t o = 0; o < outer; o++)
                    {
                        for(std::int64_t in = 0; in < inner; in++)
                        {
                            const std::int64_t base = o * n * inner + in;
                            if(n == 0)
                            {
                                continue;
                            }

                            // exp(1000) overflows float to inf and inf / inf is nan.
                            // Softmax does not change if a constant is subtracted from every
                            // input, so subtracting the max keeps every exponent <= 0 and
                            // every exp() in (0, 1].
                            float max_value = px[base];
                            for(std::int64_t j = 1; j < n; j++)
                            {
                                max_value = std::fmax(max_value, px[base + j * inner]);
                            }

                            float sum = 0.0f;
                            for(std::int64_t j = 0; j < n; j++)
                            {
                                const float e = std::exp(px[base + j * inner] - max_value);
                                po[base + j * inner] = e;
                                sum += e;
                            }

                            for(std::int64_t j = 0; j < n; j++)
                            {
                                po[base + j * inner] /= sum;
                            }
                        }
                    }
                    return {out};
                }
        };
    }

    void register_softmax_ops(OpRegistry& registry)
    {
        registry.add("Softmax", std::make_unique<SoftmaxOp>());
    }
}

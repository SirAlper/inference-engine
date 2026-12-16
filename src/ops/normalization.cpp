#include "ops/normalization.hpp"

#include <cmath>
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
        // Inference-mode batch normalization over channel axis 1:
        //     y = scale * (x - mean) / sqrt(var + epsilon) + bias
        // Inputs: X {N, C, ...}, scale, bias, mean, var, each {C}.
        //
        // Per channel the formula is an affine map y = a * x + b with
        //     a = scale / sqrt(var + epsilon),   b = bias - mean * a,
        // so a and b are computed once per channel and each element costs one
        // multiply-add. Folding a and b into the preceding Conv's weights removes
        // the op entirely; that is the Conv+BN fusion of the optimization stage.
        class BatchNormalizationOp final : public Op
        {
            public:
                std::vector<TensorSpec> infer(std::span<const TensorSpec> inputs,
                                              const Attributes& attrs) const override
                {
                    expect_input_count("BatchNormalization", inputs.size(), 5);
                    for(const TensorSpec& in : inputs)
                    {
                        expect_dtype("BatchNormalization", in.dtype, DType::Float32);
                    }
                    if(attrs.get_or<std::int64_t>("training_mode", 0) != 0)
                    {
                        throw std::invalid_argument("BatchNormalization: training_mode is not supported");
                    }

                    const std::vector<std::int64_t>& x = inputs[0].shape;
                    if(x.size() < 2)
                    {
                        throw std::invalid_argument("BatchNormalization: input must have rank >= 2, got " +
                                                    format_shape(x));
                    }
                    const std::vector<std::int64_t> channel{x[1]};
                    for(std::size_t i = 1; i < inputs.size(); i++)
                    {
                        if(inputs[i].shape != channel)
                        {
                            throw std::invalid_argument("BatchNormalization: input " + std::to_string(i) +
                                                        " must have shape " + format_shape(channel) + ", got " +
                                                        format_shape(inputs[i].shape));
                        }
                    }
                    return {inputs[0]};
                }

                std::vector<Tensor> run(std::span<const Tensor> inputs,
                                        const Attributes& attrs) const override
                {
                    std::vector<TensorSpec> specs;
                    for(const Tensor& in : inputs)
                    {
                        specs.push_back(spec_of(in));
                    }
                    infer(specs, attrs);

                    const Tensor x = inputs[0].contiguous();
                    const Tensor scale = inputs[1].contiguous();
                    const Tensor bias = inputs[2].contiguous();
                    const Tensor mean = inputs[3].contiguous();
                    const Tensor var = inputs[4].contiguous();
                    const float epsilon = attrs.get_or<float>("epsilon", 1e-5f);

                    const std::int64_t n = x.shape()[0];
                    const std::int64_t c = x.shape()[1];
                    const std::int64_t inner = (n * c == 0) ? 0 : x.numel() / (n * c);

                    std::vector<float> a(static_cast<std::size_t>(c));
                    std::vector<float> b(static_cast<std::size_t>(c));
                    for(std::int64_t ch = 0; ch < c; ch++)
                    {
                        const auto i = static_cast<std::size_t>(ch);
                        a[i] = scale.data<float>()[ch] / std::sqrt(var.data<float>()[ch] + epsilon);
                        b[i] = bias.data<float>()[ch] - mean.data<float>()[ch] * a[i];
                    }

                    Tensor out = Tensor::empty(x.shape(), DType::Float32);
                    const float* px = x.data<float>();
                    float* po = out.data<float>();
                    for(std::int64_t img = 0; img < n; img++)
                    {
                        for(std::int64_t ch = 0; ch < c; ch++)
                        {
                            const auto i = static_cast<std::size_t>(ch);
                            const std::int64_t base = (img * c + ch) * inner;
                            for(std::int64_t k = 0; k < inner; k++)
                            {
                                po[base + k] = a[i] * px[base + k] + b[i];
                            }
                        }
                    }
                    return {out};
                }
        };
    }

    void register_normalization_ops(OpRegistry& registry)
    {
        registry.add("BatchNormalization", std::make_unique<BatchNormalizationOp>());
    }
}

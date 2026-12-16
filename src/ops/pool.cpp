#include "ops/pool.hpp"

#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "ops/registry.hpp"
#include "ops/window.hpp"

namespace engine
{
    namespace
    {
        enum class PoolKind
        {
            Max,
            Average
        };

        // One output pixel per window position, over each (image, channel) plane.
        //
        // Max ignores padding: only real input pixels compete.
        // Average divides by the number of real pixels in the window, or with
        // count_include_pad by the number of window positions inside the padded
        // input (positions that ceil_mode pushes past the end padding never count).
        Tensor pool2d(const Tensor& x_in, const Window2d& win, PoolKind kind, bool count_include_pad)
        {
            const Tensor x = x_in.contiguous();
            const std::int64_t planes = x.shape()[0] * x.shape()[1];
            const std::int64_t h = x.shape()[2];
            const std::int64_t w = x.shape()[3];

            Tensor out = Tensor::empty({x.shape()[0], x.shape()[1], win.out_h, win.out_w}, DType::Float32);
            const float* px = x.data<float>();
            float* po = out.data<float>();

            for(std::int64_t p = 0; p < planes; p++)
            {
                const float* plane = px + p * h * w;
                for(std::int64_t oh = 0; oh < win.out_h; oh++)
                {
                    for(std::int64_t ow = 0; ow < win.out_w; ow++)
                    {
                        float acc = kind == PoolKind::Max ? -std::numeric_limits<float>::infinity() : 0.0f;
                        std::int64_t real = 0;     // window positions on real pixels
                        std::int64_t padded = 0;   // positions on padding inside the padded input

                        for(std::int64_t kh = 0; kh < win.kernel_h; kh++)
                        {
                            const std::int64_t ih = oh * win.stride_h - win.pad_top + kh * win.dilation_h;
                            const bool row_inside = ih >= 0 && ih < h;
                            const bool row_in_pad = ih >= -win.pad_top && ih < h + win.pad_bottom;
                            for(std::int64_t kw = 0; kw < win.kernel_w; kw++)
                            {
                                const std::int64_t iw = ow * win.stride_w - win.pad_left + kw * win.dilation_w;
                                if(row_inside && iw >= 0 && iw < w)
                                {
                                    const float v = plane[ih * w + iw];
                                    acc = kind == PoolKind::Max ? (v > acc ? v : acc) : acc + v;
                                    real++;
                                }
                                else if(row_in_pad && iw >= -win.pad_left && iw < w + win.pad_right)
                                {
                                    padded++;
                                }
                            }
                        }

                        if(kind == PoolKind::Average)
                        {
                            const std::int64_t divisor = count_include_pad ? real + padded : real;
                            acc = divisor > 0 ? acc / static_cast<float>(divisor) : 0.0f;
                        }
                        po[(p * win.out_h + oh) * win.out_w + ow] = acc;
                    }
                }
            }
            return out;
        }

        class Pool2dOp final : public Op
        {
            public:
                Pool2dOp(std::string name, PoolKind kind) : name_(std::move(name)), kind_(kind) {}

                std::vector<TensorSpec> infer(std::span<const TensorSpec> inputs,
                                              const Attributes& attrs) const override
                {
                    const Window2d win = window(inputs, attrs);
                    const std::vector<std::int64_t>& x = inputs[0].shape;
                    return {TensorSpec({x[0], x[1], win.out_h, win.out_w}, DType::Float32)};
                }

                std::vector<Tensor> run(std::span<const Tensor> inputs,
                                        const Attributes& attrs) const override
                {
                    expect_input_count(name_, inputs.size(), 1);
                    const TensorSpec specs[] = {spec_of(inputs[0])};
                    const Window2d win = window(specs, attrs);
                    const bool include_pad = attrs.get_or<std::int64_t>("count_include_pad", 0) != 0;
                    return {pool2d(inputs[0], win, kind_, include_pad)};
                }

            private:
                Window2d window(std::span<const TensorSpec> inputs, const Attributes& attrs) const
                {
                    expect_input_count(name_, inputs.size(), 1);
                    expect_dtype(name_, inputs[0].dtype, DType::Float32);
                    const std::vector<std::int64_t>& x = inputs[0].shape;
                    if(x.size() != 4)
                    {
                        throw std::invalid_argument(name_ + ": only 2-D pooling (4-D input) is supported, got " +
                                                    format_shape(x));
                    }
                    if(kind_ == PoolKind::Max && attrs.get_or<std::int64_t>("storage_order", 0) != 0)
                    {
                        throw std::invalid_argument(name_ + ": storage_order = 1 is not supported");
                    }
                    // kernel_shape is required for pools: pass 0 so a missing one is an error.
                    return make_window2d(name_, attrs, x[2], x[3], 0, 0, true);
                }

                std::string name_;
                PoolKind kind_;
        };

        // Mean over every spatial dim: {N, C, d1, d2, ...} -> {N, C, 1, 1, ...}.
        class GlobalAveragePoolOp final : public Op
        {
            public:
                std::vector<TensorSpec> infer(std::span<const TensorSpec> inputs,
                                              const Attributes&) const override
                {
                    expect_input_count("GlobalAveragePool", inputs.size(), 1);
                    expect_dtype("GlobalAveragePool", inputs[0].dtype, DType::Float32);
                    std::vector<std::int64_t> shape = inputs[0].shape;
                    if(shape.size() < 3)
                    {
                        throw std::invalid_argument("GlobalAveragePool: input must have rank >= 3, got " +
                                                    format_shape(shape));
                    }
                    for(std::size_t d = 2; d < shape.size(); d++)
                    {
                        shape[d] = 1;
                    }
                    return {TensorSpec(std::move(shape), DType::Float32)};
                }

                std::vector<Tensor> run(std::span<const Tensor> inputs,
                                        const Attributes& attrs) const override
                {
                    expect_input_count("GlobalAveragePool", inputs.size(), 1);
                    const TensorSpec specs[] = {spec_of(inputs[0])};
                    const TensorSpec out_spec = infer(specs, attrs).front();

                    const Tensor x = inputs[0].contiguous();
                    const std::int64_t planes = x.shape()[0] * x.shape()[1];
                    const std::int64_t size = planes == 0 ? 0 : x.numel() / planes;

                    Tensor out = Tensor::empty(out_spec.shape, DType::Float32);
                    const float* px = x.data<float>();
                    float* po = out.data<float>();
                    for(std::int64_t p = 0; p < planes; p++)
                    {
                        float sum = 0.0f;
                        for(std::int64_t i = 0; i < size; i++)
                        {
                            sum += px[p * size + i];
                        }
                        po[p] = sum / static_cast<float>(size);
                    }
                    return {out};
                }
        };
    }

    void register_pool_ops(OpRegistry& registry)
    {
        registry.add("MaxPool", std::make_unique<Pool2dOp>("MaxPool", PoolKind::Max));
        registry.add("AveragePool", std::make_unique<Pool2dOp>("AveragePool", PoolKind::Average));
        registry.add("GlobalAveragePool", std::make_unique<GlobalAveragePoolOp>());
    }
}

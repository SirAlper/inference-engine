#include "ops/conv.hpp"

#include <cstddef>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "ops/gemm_kernel.hpp"
#include "ops/registry.hpp"

namespace engine
{
    namespace
    {
        // Sizes shared by both kernels.
        struct ConvDims
        {
            std::int64_t n, c, h, w;     // input
            std::int64_t m;              // output channels
            std::int64_t group;
            std::int64_t c_per_group;    // C / group: input channels each filter sees
            std::int64_t m_per_group;    // M / group: filters in each group
        };

        ConvDims dims_of(const Tensor& x, const Tensor& w, std::int64_t group)
        {
            return {x.shape()[0], x.shape()[1], x.shape()[2], x.shape()[3],
                    w.shape()[0], group, x.shape()[1] / group, w.shape()[0] / group};
        }

        void add_bias(Tensor& out, const Tensor* bias)
        {
            if(bias == nullptr)
            {
                return;
            }
            const Tensor b = bias->contiguous();
            const std::int64_t n = out.shape()[0];
            const std::int64_t m = out.shape()[1];
            const std::int64_t pixels = out.shape()[2] * out.shape()[3];
            float* po = out.data<float>();
            const float* pb = b.data<float>();

            for(std::int64_t i = 0; i < n * m; i++)
            {
                const float value = pb[i % m];
                for(std::int64_t p = 0; p < pixels; p++)
                {
                    po[i * pixels + p] += value;
                }
            }
        }
    }

    Tensor conv2d_direct(const Tensor& x_in, const Tensor& w_in, const Tensor* bias,
                         const Window2d& win, std::int64_t group)
    {
        const Tensor x = x_in.contiguous();
        const Tensor w = w_in.contiguous();
        const ConvDims d = dims_of(x, w, group);

        Tensor out = Tensor::zeros({d.n, d.m, win.out_h, win.out_w}, DType::Float32);
        const float* px = x.data<float>();
        const float* pw = w.data<float>();
        float* po = out.data<float>();

        for(std::int64_t n = 0; n < d.n; n++)
        {
            for(std::int64_t m = 0; m < d.m; m++)
            {
                const std::int64_t g = m / d.m_per_group;
                for(std::int64_t oh = 0; oh < win.out_h; oh++)
                {
                    for(std::int64_t ow = 0; ow < win.out_w; ow++)
                    {
                        float sum = 0.0f;
                        for(std::int64_t c = 0; c < d.c_per_group; c++)
                        {
                            const std::int64_t ic = g * d.c_per_group + c;
                            for(std::int64_t kh = 0; kh < win.kernel_h; kh++)
                            {
                                const std::int64_t ih = oh * win.stride_h - win.pad_top + kh * win.dilation_h;
                                if(ih < 0 || ih >= d.h)
                                {
                                    continue;   // padding: contributes 0
                                }
                                for(std::int64_t kw = 0; kw < win.kernel_w; kw++)
                                {
                                    const std::int64_t iw = ow * win.stride_w - win.pad_left + kw * win.dilation_w;
                                    if(iw < 0 || iw >= d.w)
                                    {
                                        continue;
                                    }
                                    sum += px[((n * d.c + ic) * d.h + ih) * d.w + iw] *
                                           pw[((m * d.c_per_group + c) * win.kernel_h + kh) * win.kernel_w + kw];
                                }
                            }
                        }
                        po[((n * d.m + m) * win.out_h + oh) * win.out_w + ow] = sum;
                    }
                }
            }
        }
        add_bias(out, bias);
        return out;
    }

    Tensor conv2d_im2col(const Tensor& x_in, const Tensor& w_in, const Tensor* bias,
                         const Window2d& win, std::int64_t group)
    {
        const Tensor x = x_in.contiguous();
        const Tensor w = w_in.contiguous();
        const ConvDims d = dims_of(x, w, group);

        Tensor out = Tensor::empty({d.n, d.m, win.out_h, win.out_w}, DType::Float32);
        const float* px = x.data<float>();
        const float* pw = w.data<float>();
        float* po = out.data<float>();

        // The column matrix for one (image, group): one row per (channel, kh, kw)
        // in the window, one column per output pixel. With it, convolution becomes
        //     out_group {M/g x pixels} = weights_group {M/g x K} * columns {K x pixels}
        // where the weights are already laid out as {M/g x K} rows. The copy costs
        // memory (K times the input), but turns the work into one large GEMM, which
        // is the operation later stages make fast with tiling and SIMD.
        const std::int64_t k = d.c_per_group * win.kernel_h * win.kernel_w;
        const std::int64_t pixels = win.out_h * win.out_w;
        std::vector<float> columns(static_cast<std::size_t>(k * pixels));

        for(std::int64_t n = 0; n < d.n; n++)
        {
            for(std::int64_t g = 0; g < d.group; g++)
            {
                // im2col
                for(std::int64_t c = 0; c < d.c_per_group; c++)
                {
                    const float* channel = px + ((n * d.c) + g * d.c_per_group + c) * d.h * d.w;
                    for(std::int64_t kh = 0; kh < win.kernel_h; kh++)
                    {
                        for(std::int64_t kw = 0; kw < win.kernel_w; kw++)
                        {
                            const std::int64_t row = (c * win.kernel_h + kh) * win.kernel_w + kw;
                            float* col = columns.data() + row * pixels;
                            for(std::int64_t oh = 0; oh < win.out_h; oh++)
                            {
                                const std::int64_t ih = oh * win.stride_h - win.pad_top + kh * win.dilation_h;
                                for(std::int64_t ow = 0; ow < win.out_w; ow++)
                                {
                                    const std::int64_t iw = ow * win.stride_w - win.pad_left + kw * win.dilation_w;
                                    const bool inside = ih >= 0 && ih < d.h && iw >= 0 && iw < d.w;
                                    col[oh * win.out_w + ow] = inside ? channel[ih * d.w + iw] : 0.0f;
                                }
                            }
                        }
                    }
                }

                // GEMM: weights of this group {M/g x K} times columns {K x pixels}.
                const detail::StridedMatrix<float> weights{pw, g * d.m_per_group * k, k, 1};
                const detail::StridedMatrix<float> cols{columns.data(), 0, pixels, 1};
                float* out_group = po + (n * d.m + g * d.m_per_group) * pixels;
                detail::matmul_2d(weights, cols, out_group, d.m_per_group, k, pixels);
            }
        }
        add_bias(out, bias);
        return out;
    }

    namespace
    {
        class ConvOp final : public Op
        {
            public:
                std::vector<TensorSpec> infer(std::span<const TensorSpec> inputs,
                                              const Attributes& attrs) const override
                {
                    return {TensorSpec(geometry(inputs, attrs).out_shape, DType::Float32)};
                }

                std::vector<Tensor> run(std::span<const Tensor> inputs,
                                        const Attributes& attrs) const override
                {
                    std::vector<TensorSpec> specs;
                    for(const Tensor& in : inputs)
                    {
                        specs.push_back(spec_of(in));
                    }
                    const Geometry geo = geometry(specs, attrs);
                    const Tensor* bias = inputs.size() == 3 ? &inputs[2] : nullptr;
                    return {conv2d_im2col(inputs[0], inputs[1], bias, geo.window, geo.group)};
                }

            private:
                struct Geometry
                {
                    Window2d window;
                    std::int64_t group;
                    std::vector<std::int64_t> out_shape;
                };

                static Geometry geometry(std::span<const TensorSpec> inputs, const Attributes& attrs)
                {
                    if(inputs.size() != 2 && inputs.size() != 3)
                    {
                        throw std::invalid_argument("Conv: expected 2 or 3 inputs, got " +
                                                    std::to_string(inputs.size()));
                    }
                    for(const TensorSpec& in : inputs)
                    {
                        expect_dtype("Conv", in.dtype, DType::Float32);
                    }

                    const std::vector<std::int64_t>& x = inputs[0].shape;
                    const std::vector<std::int64_t>& w = inputs[1].shape;
                    if(x.size() != 4 || w.size() != 4)
                    {
                        throw std::invalid_argument("Conv: only 2-D convolution (4-D X and W) is supported, got X " +
                                                    format_shape(x) + ", W " + format_shape(w));
                    }

                    const std::int64_t group = attrs.get_or<std::int64_t>("group", 1);
                    if(group < 1 || x[1] % group != 0 || w[0] % group != 0 || w[1] * group != x[1])
                    {
                        throw std::invalid_argument("Conv: X " + format_shape(x) + " and W " + format_shape(w) +
                                                    " do not fit group " + std::to_string(group));
                    }
                    if(inputs.size() == 3 && inputs[2].shape != std::vector<std::int64_t>{w[0]})
                    {
                        throw std::invalid_argument("Conv: bias must have shape {" + std::to_string(w[0]) +
                                                    "}, got " + format_shape(inputs[2].shape));
                    }

                    const Window2d window = make_window2d("Conv", attrs, x[2], x[3], w[2], w[3], false);
                    if(window.kernel_h != w[2] || window.kernel_w != w[3])
                    {
                        throw std::invalid_argument("Conv: kernel_shape does not match W " + format_shape(w));
                    }
                    return {window, group, {x[0], w[0], window.out_h, window.out_w}};
                }
        };
    }

    void register_conv_ops(OpRegistry& registry)
    {
        registry.add("Conv", std::make_unique<ConvOp>());
    }
}

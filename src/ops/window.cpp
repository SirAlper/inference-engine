#include "ops/window.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

#include "ops/op.hpp"

namespace engine
{
    namespace
    {
        using Ints = std::vector<std::int64_t>;

        // A two-element attribute ([h, w]), or {fallback, fallback} when missing.
        Ints pair_attr(std::string_view op, const Attributes& attrs, std::string_view name,
                       std::int64_t fallback, std::int64_t minimum)
        {
            Ints values = attrs.get_or<Ints>(name, Ints{fallback, fallback});
            if(values.size() != 2)
            {
                throw std::invalid_argument(std::string(op) + ": " + std::string(name) +
                                            " must have 2 values (only 2-D windows are supported), got " +
                                            format_shape(values));
            }
            for(std::int64_t v : values)
            {
                if(v < minimum)
                {
                    throw std::invalid_argument(std::string(op) + ": invalid " + std::string(name) + " " +
                                                format_shape(values));
                }
            }
            return values;
        }

        std::int64_t ceil_div(std::int64_t a, std::int64_t b)
        {
            return (a + b - 1) / b;
        }

        // Output size along one axis with explicit padding.
        std::int64_t output_size(std::int64_t in, std::int64_t pad_begin, std::int64_t pad_end,
                                 std::int64_t kernel, std::int64_t stride, std::int64_t dilation, bool ceil_mode)
        {
            const std::int64_t span = (kernel - 1) * dilation + 1;   // input extent of one window
            const std::int64_t room = in + pad_begin + pad_end - span;
            if(room < 0)
            {
                return 0;
            }
            std::int64_t out = (ceil_mode ? ceil_div(room, stride) : room / stride) + 1;

            // With ceil_mode the last window may start past the input and the begin
            // padding, where it would only see end padding; PyTorch and onnxruntime drop it.
            if(ceil_mode && (out - 1) * stride >= in + pad_begin)
            {
                out--;
            }
            return out;
        }

        // auto_pad SAME_*: total padding so that out = ceil(in / stride).
        void same_padding(std::int64_t in, std::int64_t kernel, std::int64_t stride, std::int64_t dilation,
                          bool upper, std::int64_t& pad_begin, std::int64_t& pad_end)
        {
            const std::int64_t out = ceil_div(in, stride);
            const std::int64_t span = (kernel - 1) * dilation + 1;
            const std::int64_t total = std::max<std::int64_t>(0, (out - 1) * stride + span - in);
            pad_begin = upper ? total / 2 : total - total / 2;
            pad_end = total - pad_begin;
        }
    }

    Window2d make_window2d(std::string_view op, const Attributes& attrs,
                           std::int64_t in_h, std::int64_t in_w,
                           std::int64_t kernel_h, std::int64_t kernel_w,
                           bool allow_ceil_mode)
    {
        Window2d w;

        const Ints kernel = pair_attr(op, attrs, "kernel_shape", 0, 0);
        w.kernel_h = attrs.has("kernel_shape") ? kernel[0] : kernel_h;
        w.kernel_w = attrs.has("kernel_shape") ? kernel[1] : kernel_w;
        if(w.kernel_h < 1 || w.kernel_w < 1)
        {
            throw std::invalid_argument(std::string(op) + ": kernel_shape is required and must be positive");
        }

        const Ints strides = pair_attr(op, attrs, "strides", 1, 1);
        const Ints dilations = pair_attr(op, attrs, "dilations", 1, 1);
        w.stride_h = strides[0];
        w.stride_w = strides[1];
        w.dilation_h = dilations[0];
        w.dilation_w = dilations[1];

        const bool ceil_mode = attrs.get_or<std::int64_t>("ceil_mode", 0) != 0;
        if(ceil_mode && !allow_ceil_mode)
        {
            throw std::invalid_argument(std::string(op) + ": ceil_mode is not an attribute of this op");
        }

        const std::string auto_pad = attrs.get_or<std::string>("auto_pad", "NOTSET");
        if(auto_pad == "NOTSET")
        {
            const Ints pads = attrs.get_or<Ints>("pads", Ints{0, 0, 0, 0});
            if(pads.size() != 4 || std::any_of(pads.begin(), pads.end(), [](std::int64_t p) { return p < 0; }))
            {
                throw std::invalid_argument(std::string(op) + ": pads must be 4 non-negative values, got " +
                                            format_shape(pads));
            }
            // [begin_h, begin_w, end_h, end_w]
            w.pad_top = pads[0];
            w.pad_left = pads[1];
            w.pad_bottom = pads[2];
            w.pad_right = pads[3];
        }
        else if(auto_pad == "SAME_UPPER" || auto_pad == "SAME_LOWER")
        {
            const bool upper = auto_pad == "SAME_UPPER";
            same_padding(in_h, w.kernel_h, w.stride_h, w.dilation_h, upper, w.pad_top, w.pad_bottom);
            same_padding(in_w, w.kernel_w, w.stride_w, w.dilation_w, upper, w.pad_left, w.pad_right);
        }
        else if(auto_pad != "VALID")
        {
            throw std::invalid_argument(std::string(op) + ": unknown auto_pad " + auto_pad);
        }

        w.out_h = output_size(in_h, w.pad_top, w.pad_bottom, w.kernel_h, w.stride_h, w.dilation_h, ceil_mode);
        w.out_w = output_size(in_w, w.pad_left, w.pad_right, w.kernel_w, w.stride_w, w.dilation_w, ceil_mode);
        if((w.out_h == 0 || w.out_w == 0) && in_h > 0 && in_w > 0)
        {
            throw std::invalid_argument(std::string(op) + ": the window does not fit the input (" +
                                        std::to_string(in_h) + "x" + std::to_string(in_w) + ")");
        }
        return w;
    }
}

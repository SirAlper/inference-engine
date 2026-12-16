#pragma once

#include <cstdint>
#include <string_view>

#include "ops/attributes.hpp"

namespace engine
{
    // Where a 2-D sliding window (Conv, MaxPool, AveragePool) reads its input.
    // Output pixel (oh, ow) covers input rows
    //     oh * stride_h - pad_top + ki * dilation_h,   ki = 0 .. kernel_h - 1
    // and the same for columns. Rows or columns outside [0, H) are padding.
    struct Window2d
    {
        std::int64_t kernel_h = 1, kernel_w = 1;
        std::int64_t stride_h = 1, stride_w = 1;
        std::int64_t dilation_h = 1, dilation_w = 1;
        std::int64_t pad_top = 0, pad_left = 0, pad_bottom = 0, pad_right = 0;
        std::int64_t out_h = 0, out_w = 0;
    };

    // Reads the window attributes shared by Conv and the pooling ops:
    //   kernel_shape  [kH, kW]; when missing, kernel_h / kernel_w are used (Conv
    //                 takes them from the weight) or, if those are 0, it is an error
    //   strides       [sH, sW], default 1
    //   dilations     [dH, dW], default 1
    //   pads          [top, left, bottom, right]: ONNX lists every begin first, then
    //                 every end, NOT (top, bottom), (left, right)
    //   auto_pad      NOTSET (use pads), VALID (no padding), SAME_UPPER / SAME_LOWER
    //                 (pad so out = ceil(in / stride); an odd total puts the extra
    //                 pixel at the end for UPPER, at the start for LOWER)
    //   ceil_mode     pools only (allow_ceil_mode): round the output size up
    // Throws std::invalid_argument with the op name for invalid values or an empty output.
    Window2d make_window2d(std::string_view op, const Attributes& attrs,
                           std::int64_t in_h, std::int64_t in_w,
                           std::int64_t kernel_h, std::int64_t kernel_w,
                           bool allow_ceil_mode);
}

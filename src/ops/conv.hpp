#pragma once

#include <cstdint>

#include "ops/window.hpp"
#include "tensor/tensor.hpp"

namespace engine
{
    class OpRegistry;

    // 2-D convolution kernels on float32 NCHW tensors.
    //   x:    {N, C, H, W}
    //   w:    {M, C / group, kH, kW}
    //   bias: {M}, or nullptr
    //   out:  {N, M, window.out_h, window.out_w}
    // Inputs may be non-contiguous. Shapes must already be validated (the Conv op does that).

    // The definition, written as directly as possible: for every output pixel,
    // sum input * weight over the window. Slow; the reference the faster kernel is tested against.
    Tensor conv2d_direct(const Tensor& x, const Tensor& w, const Tensor* bias,
                         const Window2d& window, std::int64_t group);

    // im2col + GEMM: copy every window of the input into a column of a matrix,
    // then one matrix multiply per group computes all output pixels.
    Tensor conv2d_im2col(const Tensor& x, const Tensor& w, const Tensor* bias,
                         const Window2d& window, std::int64_t group);

    // Registers Conv (2-D, group / depthwise, dilation, padding, auto_pad), using conv2d_im2col.
    void register_conv_ops(OpRegistry& registry);
}

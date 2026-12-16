#pragma once

#include <cstdint>
#include <vector>

namespace engine
{
    // NumPy broadcasting: align shapes from the right; two dims are compatible
    // if they are equal or one of them is 1. Missing leading dims count as 1.
    // Throws std::invalid_argument if the shapes are not compatible.
    std::vector<std::int64_t> broadcast_shapes(const std::vector<std::int64_t>& a,
                                               const std::vector<std::int64_t>& b);

    // Strides that read a tensor of (shape, strides) as if it had out_shape:
    // a broadcast dim (size 1 stretched to N, or a missing leading dim) gets
    // stride 0, so every step along it reads the same element. No data is copied.
    // Throws std::invalid_argument if shape cannot be broadcast to out_shape.
    std::vector<std::int64_t> broadcast_strides(const std::vector<std::int64_t>& shape,
                                                const std::vector<std::int64_t>& strides,
                                                const std::vector<std::int64_t>& out_shape);
}

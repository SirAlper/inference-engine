#pragma once

namespace engine
{
    class OpRegistry;

    // Registers Reshape, Flatten and Transpose.
    void register_shape_ops(OpRegistry& registry);
}

#pragma once

namespace engine
{
    class OpRegistry;

    // Registers Constant: no inputs, one output whose value is an attribute.
    void register_constant_ops(OpRegistry& registry);
}

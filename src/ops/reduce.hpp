#pragma once

namespace engine
{
    class OpRegistry;

    // Registers ReduceMean (axes as an input since opset 18, or as an attribute before).
    void register_reduce_ops(OpRegistry& registry);
}

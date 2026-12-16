#pragma once

namespace engine
{
    class OpRegistry;

    // Registers Softmax (opset 13 semantics: normalize along one axis, default -1).
    void register_softmax_ops(OpRegistry& registry);
}

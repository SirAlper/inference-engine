#pragma once

namespace engine
{
    class OpRegistry;

    // Registers Add, Sub, Mul, Div (with NumPy broadcasting) and Relu.
    void register_elementwise_ops(OpRegistry& registry);
}

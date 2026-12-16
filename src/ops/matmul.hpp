#pragma once

namespace engine
{
    class OpRegistry;

    // Registers MatMul (NumPy matmul semantics, batched with broadcasting) and Gemm.
    void register_matmul_ops(OpRegistry& registry);
}

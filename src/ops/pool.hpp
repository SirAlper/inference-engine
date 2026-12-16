#pragma once

namespace engine
{
    class OpRegistry;

    // Registers MaxPool, AveragePool (2-D windows) and GlobalAveragePool.
    void register_pool_ops(OpRegistry& registry);
}

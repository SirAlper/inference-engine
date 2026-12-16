#pragma once

namespace engine
{
    class OpRegistry;

    // Registers BatchNormalization (inference mode).
    void register_normalization_ops(OpRegistry& registry);
}

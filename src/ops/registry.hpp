#pragma once

#include <functional>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "ops/op.hpp"

namespace engine
{
    // Maps an ONNX op_type ("Add", "Relu", ...) to the Op that runs it.
    class OpRegistry
    {
        public:
            // Throws std::invalid_argument if the name is already registered or op is null.
            void add(std::string name, std::unique_ptr<Op> op);

            bool contains(std::string_view name) const;

            // Throws std::invalid_argument("unsupported operator: <name>") if unknown.
            const Op& get(std::string_view name) const;

            // Registered names in sorted order.
            std::vector<std::string> names() const;

        private:
            std::map<std::string, std::unique_ptr<Op>, std::less<>> ops_;
    };

    // Registers every operator the engine implements.
    // Registration is an explicit call instead of static self-registering objects:
    // engine_core is a static library, and the linker drops object files that
    // nothing references, which would silently drop their registrations too.
    void register_builtin_ops(OpRegistry& registry);
}

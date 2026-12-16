#include "ops/registry.hpp"

#include <stdexcept>
#include <utility>

#include "ops/constant.hpp"
#include "ops/conv.hpp"
#include "ops/elementwise.hpp"
#include "ops/matmul.hpp"
#include "ops/normalization.hpp"
#include "ops/pool.hpp"
#include "ops/reduce.hpp"
#include "ops/shape_ops.hpp"
#include "ops/softmax.hpp"

namespace engine
{
    void OpRegistry::add(std::string name, std::unique_ptr<Op> op)
    {
        if(op == nullptr)
        {
            throw std::invalid_argument("OpRegistry: null op for " + name);
        }
        if(contains(name))
        {
            throw std::invalid_argument("OpRegistry: operator already registered: " + name);
        }
        ops_.emplace(std::move(name), std::move(op));
    }

    bool OpRegistry::contains(std::string_view name) const
    {
        return ops_.find(name) != ops_.end();
    }

    const Op& OpRegistry::get(std::string_view name) const
    {
        auto it = ops_.find(name);
        if(it == ops_.end())
        {
            throw std::invalid_argument("unsupported operator: " + std::string(name));
        }
        return *it->second;
    }

    std::vector<std::string> OpRegistry::names() const
    {
        std::vector<std::string> result;
        result.reserve(ops_.size());
        for(const auto& entry : ops_)
        {
            result.push_back(entry.first);
        }
        return result;
    }

    void register_builtin_ops(OpRegistry& registry)
    {
        register_elementwise_ops(registry);
        register_matmul_ops(registry);
        register_shape_ops(registry);
        register_softmax_ops(registry);
        register_constant_ops(registry);
        register_conv_ops(registry);
        register_pool_ops(registry);
        register_reduce_ops(registry);
        register_normalization_ops(registry);
    }
}

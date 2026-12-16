#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "tensor/tensor.hpp"

namespace engine
{
    // One node attribute. The alternatives mirror the ONNX attribute kinds
    // the engine needs: INT, FLOAT, STRING, INTS, FLOATS and TENSOR
    // (the value of a Constant node).
    using AttrValue = std::variant<std::int64_t,
                                   float,
                                   std::string,
                                   std::vector<std::int64_t>,
                                   std::vector<float>,
                                   Tensor>;

    // Named attributes of one node, such as Gemm's transA or Softmax's axis.
    class Attributes
    {
        public:
            void set(std::string name, AttrValue value)
            {
                values_.insert_or_assign(std::move(name), std::move(value));
            }

            bool has(std::string_view name) const
            {
                return values_.find(name) != values_.end();
            }

            // Throws std::invalid_argument if the attribute is missing or holds another type.
            template <typename T>
            const T& get(std::string_view name) const
            {
                auto it = values_.find(name);
                if(it == values_.end())
                {
                    throw std::invalid_argument("missing attribute: " + std::string(name));
                }

                const T* value = std::get_if<T>(&it->second);
                if(value == nullptr)
                {
                    throw std::invalid_argument("attribute has a different type: " + std::string(name));
                }
                return *value;
            }

            // Returns fallback if the attribute is missing; still throws on a type mismatch.
            template <typename T>
            T get_or(std::string_view name, T fallback) const
            {
                return has(name) ? get<T>(name) : std::move(fallback);
            }

        private:
            // std::less<> enables lookup by std::string_view without building a std::string.
            std::map<std::string, AttrValue, std::less<>> values_;
    };
}

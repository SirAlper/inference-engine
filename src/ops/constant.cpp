#include "ops/constant.hpp"

#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "ops/registry.hpp"

namespace engine
{
    namespace
    {
        // Exactly one of value (tensor), value_float, value_floats, value_int or
        // value_ints. The scalar forms give a rank-0 tensor, the list forms a 1-D one.
        // (value_string(s) and sparse_value are not supported: no string dtype.)
        Tensor constant_value(const Attributes& attrs)
        {
            int found = 0;
            for(const char* name : {"value", "value_float", "value_floats", "value_int", "value_ints",
                                    "value_string", "value_strings", "sparse_value"})
            {
                found += attrs.has(name) ? 1 : 0;
            }
            if(found != 1)
            {
                throw std::invalid_argument("Constant: expected exactly one value attribute, got " +
                                            std::to_string(found));
            }

            if(attrs.has("value"))
            {
                return attrs.get<Tensor>("value");
            }
            if(attrs.has("value_float"))
            {
                return Tensor::from_vector(std::vector<float>{attrs.get<float>("value_float")}, {});
            }
            if(attrs.has("value_int"))
            {
                return Tensor::from_vector(std::vector<std::int64_t>{attrs.get<std::int64_t>("value_int")}, {});
            }
            if(attrs.has("value_floats"))
            {
                const auto& values = attrs.get<std::vector<float>>("value_floats");
                return Tensor::from_vector(values, {static_cast<std::int64_t>(values.size())});
            }
            if(attrs.has("value_ints"))
            {
                const auto& values = attrs.get<std::vector<std::int64_t>>("value_ints");
                return Tensor::from_vector(values, {static_cast<std::int64_t>(values.size())});
            }
            throw std::invalid_argument("Constant: string and sparse values are not supported");
        }

        class ConstantOp final : public Op
        {
            public:
                // The output's contents are known without running anything, so the
                // spec carries the value too: a Reshape fed by a Constant can still
                // infer its output shape.
                std::vector<TensorSpec> infer(std::span<const TensorSpec> inputs,
                                              const Attributes& attrs) const override
                {
                    expect_input_count("Constant", inputs.size(), 0);
                    return {constant_spec(constant_value(attrs))};
                }

                std::vector<Tensor> run(std::span<const Tensor> inputs,
                                        const Attributes& attrs) const override
                {
                    expect_input_count("Constant", inputs.size(), 0);
                    return {constant_value(attrs)};
                }
        };
    }

    void register_constant_ops(OpRegistry& registry)
    {
        registry.add("Constant", std::make_unique<ConstantOp>());
    }
}

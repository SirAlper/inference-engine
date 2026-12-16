#pragma once

#include "ops/registry.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace engine_test
{
    using Shape = std::vector<std::int64_t>;

    // Fixture with every built-in op registered.
    class OpTest : public ::testing::Test
    {
        protected:
            OpTest() { engine::register_builtin_ops(registry_); }

            // Runs a single-output op and returns its output.
            engine::Tensor run(const std::string& op, std::vector<engine::Tensor> inputs,
                               const engine::Attributes& attrs = {}) const
            {
                std::vector<engine::Tensor> outputs = registry_.get(op).run(inputs, attrs);
                EXPECT_EQ(outputs.size(), 1u);
                return outputs.front();
            }

            engine::OpRegistry registry_;
            engine::Attributes attrs_;
    };

    // Exact comparison, element by element in logical (row-major) order.
    template <typename T>
    void expect_values(const engine::Tensor& t, const std::vector<T>& expected)
    {
        ASSERT_TRUE(t.is_contiguous());
        ASSERT_EQ(t.numel(), static_cast<std::int64_t>(expected.size()));
        const T* p = t.data<T>();
        for(std::size_t i = 0; i < expected.size(); i++)
        {
            EXPECT_EQ(p[i], expected[i]) << "at index " << i;
        }
    }

    // Float comparison with an absolute tolerance.
    inline void expect_near(const engine::Tensor& t, const std::vector<float>& expected,
                            float tolerance = 1e-5f)
    {
        ASSERT_TRUE(t.is_contiguous());
        ASSERT_EQ(t.numel(), static_cast<std::int64_t>(expected.size()));
        const float* p = t.data<float>();
        for(std::size_t i = 0; i < expected.size(); i++)
        {
            EXPECT_NEAR(p[i], expected[i], tolerance) << "at index " << i;
        }
    }

    inline engine::Tensor floats(std::vector<float> values, Shape shape)
    {
        return engine::Tensor::from_vector(values, std::move(shape));
    }

    inline engine::Tensor ints(std::vector<std::int64_t> values, Shape shape)
    {
        return engine::Tensor::from_vector(values, std::move(shape));
    }
}

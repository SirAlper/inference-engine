#include "ops/registry.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
    using Shape = std::vector<std::int64_t>;

    class ElementwiseTest : public ::testing::Test
    {
        protected:
            ElementwiseTest() { engine::register_builtin_ops(registry_); }

            engine::Tensor run(const std::string& op, std::vector<engine::Tensor> inputs) const
            {
                std::vector<engine::Tensor> outputs = registry_.get(op).run(inputs, attrs_);
                EXPECT_EQ(outputs.size(), 1u);
                return outputs.front();
            }

            engine::OpRegistry registry_;
            engine::Attributes attrs_;
    };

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
}

TEST_F(ElementwiseTest, AddSameShape)
{
    auto a = engine::Tensor::from_vector(std::vector<float>{1, 2, 3, 4}, {2, 2});
    auto b = engine::Tensor::from_vector(std::vector<float>{10, 20, 30, 40}, {2, 2});

    engine::Tensor c = run("Add", {a, b});

    EXPECT_EQ(c.shape(), (Shape{2, 2}));
    expect_values<float>(c, {11, 22, 33, 44});
}

TEST_F(ElementwiseTest, SubBroadcastsRowVector)
{
    auto a = engine::Tensor::from_vector(std::vector<float>{1, 2, 3, 4, 5, 6}, {2, 3});
    auto b = engine::Tensor::from_vector(std::vector<float>{1, 2, 3}, {3});

    engine::Tensor c = run("Sub", {a, b});

    EXPECT_EQ(c.shape(), (Shape{2, 3}));
    expect_values<float>(c, {0, 0, 0, 3, 3, 3});
}

TEST_F(ElementwiseTest, MulBroadcastsBothSides)
{
    // {2, 1} * {1, 3} -> {2, 3}: an outer product.
    auto a = engine::Tensor::from_vector(std::vector<float>{1, 2}, {2, 1});
    auto b = engine::Tensor::from_vector(std::vector<float>{10, 20, 30}, {1, 3});

    engine::Tensor c = run("Mul", {a, b});

    EXPECT_EQ(c.shape(), (Shape{2, 3}));
    expect_values<float>(c, {10, 20, 30, 20, 40, 60});
}

TEST_F(ElementwiseTest, MulByScalarTensor)
{
    auto a = engine::Tensor::from_vector(std::vector<float>{1, 2, 3}, {3});
    auto s = engine::Tensor::from_vector(std::vector<float>{2}, {});

    expect_values<float>(run("Mul", {a, s}), {2, 4, 6});
    expect_values<float>(run("Mul", {s, a}), {2, 4, 6});
}

TEST_F(ElementwiseTest, DivFloat)
{
    auto a = engine::Tensor::from_vector(std::vector<float>{1, 4, -9}, {3});
    auto b = engine::Tensor::from_vector(std::vector<float>{2, 4, 3}, {3});

    expect_values<float>(run("Div", {a, b}), {0.5f, 1.0f, -3.0f});
}

TEST_F(ElementwiseTest, DivFloatByZeroGivesInf)
{
    auto a = engine::Tensor::from_vector(std::vector<float>{1}, {1});
    auto z = engine::Tensor::from_vector(std::vector<float>{0}, {1});

    EXPECT_TRUE(std::isinf(run("Div", {a, z}).data<float>()[0]));
}

TEST_F(ElementwiseTest, Int64ArithmeticAndTruncatingDiv)
{
    auto a = engine::Tensor::from_vector(std::vector<std::int64_t>{7, -7, 9}, {3});
    auto b = engine::Tensor::from_vector(std::vector<std::int64_t>{2, 2, 3}, {3});

    engine::Tensor sum = run("Add", {a, b});
    EXPECT_EQ(sum.dtype(), engine::DType::Int64);
    expect_values<std::int64_t>(sum, {9, -5, 12});
    expect_values<std::int64_t>(run("Div", {a, b}), {3, -3, 3});
}

TEST_F(ElementwiseTest, Int64DivByZeroThrows)
{
    auto a = engine::Tensor::from_vector(std::vector<std::int64_t>{1, 2}, {2});
    auto b = engine::Tensor::from_vector(std::vector<std::int64_t>{1, 0}, {2});

    EXPECT_THROW(run("Div", {a, b}), std::domain_error);
}

TEST_F(ElementwiseTest, NonContiguousInputIsReadThroughStrides)
{
    auto a = engine::Tensor::from_vector(std::vector<float>{1, 2, 3, 4, 5, 6}, {2, 3});
    engine::Tensor at = a.transpose({0, 1});   // {3, 2}: rows {1,4}, {2,5}, {3,6}
    auto b = engine::Tensor::from_vector(std::vector<float>{100, 200}, {2});

    engine::Tensor c = run("Add", {at, b});

    EXPECT_EQ(c.shape(), (Shape{3, 2}));
    expect_values<float>(c, {101, 204, 102, 205, 103, 206});
}

TEST_F(ElementwiseTest, SlicedInputUsesOffset)
{
    auto a = engine::Tensor::from_vector(std::vector<float>{1, 2, 3, 4, 5, 6}, {6});
    auto b = engine::Tensor::from_vector(std::vector<float>{1}, {1});

    // Elements 1, 3, 5 of a: offset 1, stride 2.
    expect_values<float>(run("Add", {a.slice(0, 1, 6, 2), b}), {3, 5, 7});
}

TEST_F(ElementwiseTest, ZeroSizedOutput)
{
    engine::Tensor a({0, 3}, engine::DType::Float32);
    auto b = engine::Tensor::from_vector(std::vector<float>{1, 2, 3}, {3});

    engine::Tensor c = run("Add", {a, b});

    EXPECT_EQ(c.shape(), (Shape{0, 3}));
    EXPECT_EQ(c.numel(), 0);
}

TEST_F(ElementwiseTest, DtypeMismatchThrows)
{
    auto a = engine::Tensor::from_vector(std::vector<float>{1}, {1});
    auto b = engine::Tensor::from_vector(std::vector<std::int64_t>{1}, {1});

    EXPECT_THROW(run("Add", {a, b}), std::invalid_argument);
}

TEST_F(ElementwiseTest, IncompatibleShapesThrow)
{
    engine::Tensor a({2, 3}, engine::DType::Float32);
    engine::Tensor b({2}, engine::DType::Float32);

    EXPECT_THROW(run("Mul", {a, b}), std::invalid_argument);
}

TEST_F(ElementwiseTest, WrongInputCountThrows)
{
    engine::Tensor a({2}, engine::DType::Float32);

    EXPECT_THROW(run("Add", {a}), std::invalid_argument);
    EXPECT_THROW(run("Relu", {a, a}), std::invalid_argument);
}

TEST_F(ElementwiseTest, ReluFloatAndInt64)
{
    auto f = engine::Tensor::from_vector(std::vector<float>{-2, -0.5f, 0, 3}, {2, 2});
    engine::Tensor rf = run("Relu", {f});
    EXPECT_EQ(rf.shape(), (Shape{2, 2}));
    expect_values<float>(rf, {0, 0, 0, 3});

    auto i = engine::Tensor::from_vector(std::vector<std::int64_t>{-5, 5}, {2});
    expect_values<std::int64_t>(run("Relu", {i}), {0, 5});
}

TEST_F(ElementwiseTest, ReluOnTransposedInput)
{
    auto a = engine::Tensor::from_vector(std::vector<float>{-1, 2, -3, 4, -5, 6}, {2, 3});

    engine::Tensor r = run("Relu", {a.transpose({0, 1})});

    EXPECT_EQ(r.shape(), (Shape{3, 2}));
    expect_values<float>(r, {0, 4, 2, 0, 0, 6});
}

TEST_F(ElementwiseTest, InferMatchesRun)
{
    const engine::Op& add = registry_.get("Add");
    const engine::TensorSpec specs[] = {
        {{4, 1, 3}, engine::DType::Float32},
        {{2, 1}, engine::DType::Float32},
    };

    std::vector<engine::TensorSpec> out = add.infer(specs, attrs_);

    ASSERT_EQ(out.size(), 1u);
    EXPECT_EQ(out[0].shape, (Shape{4, 2, 3}));
    EXPECT_EQ(out[0].dtype, engine::DType::Float32);

    engine::Tensor a = engine::Tensor::zeros({4, 1, 3}, engine::DType::Float32);
    engine::Tensor b = engine::Tensor::zeros({2, 1}, engine::DType::Float32);
    EXPECT_EQ(run("Add", {a, b}).shape(), out[0].shape);
}

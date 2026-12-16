#include "ops/attributes.hpp"
#include "ops/broadcast.hpp"
#include "ops/registry.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using Shape = std::vector<std::int64_t>;

// ---------------------------------------------------------
//  Attributes
// ---------------------------------------------------------

TEST(AttributesTest, SetAndGet)
{
    engine::Attributes attrs;
    attrs.set("axis", std::int64_t{-1});
    attrs.set("alpha", 0.5f);
    attrs.set("perm", Shape{1, 0});

    EXPECT_TRUE(attrs.has("axis"));
    EXPECT_FALSE(attrs.has("beta"));
    EXPECT_EQ(attrs.get<std::int64_t>("axis"), -1);
    EXPECT_EQ(attrs.get<float>("alpha"), 0.5f);
    EXPECT_EQ(attrs.get<Shape>("perm"), (Shape{1, 0}));
}

TEST(AttributesTest, GetOrUsesFallbackOnlyWhenMissing)
{
    engine::Attributes attrs;
    attrs.set("transA", std::int64_t{1});

    EXPECT_EQ(attrs.get_or<std::int64_t>("transA", 0), 1);
    EXPECT_EQ(attrs.get_or<std::int64_t>("transB", 0), 0);
}

TEST(AttributesTest, SetOverwrites)
{
    engine::Attributes attrs;
    attrs.set("axis", std::int64_t{0});
    attrs.set("axis", std::int64_t{2});

    EXPECT_EQ(attrs.get<std::int64_t>("axis"), 2);
}

TEST(AttributesTest, MissingOrWrongTypeThrows)
{
    engine::Attributes attrs;
    attrs.set("alpha", 1.0f);

    EXPECT_THROW(attrs.get<float>("beta"), std::invalid_argument);
    EXPECT_THROW(attrs.get<std::int64_t>("alpha"), std::invalid_argument);
    EXPECT_THROW(attrs.get_or<std::int64_t>("alpha", 0), std::invalid_argument);
}

// ---------------------------------------------------------
//  Broadcasting
// ---------------------------------------------------------

TEST(BroadcastTest, CompatibleShapes)
{
    EXPECT_EQ(engine::broadcast_shapes({2, 3}, {2, 3}), (Shape{2, 3}));
    EXPECT_EQ(engine::broadcast_shapes({2, 3}, {3}), (Shape{2, 3}));
    EXPECT_EQ(engine::broadcast_shapes({4, 1, 3}, {2, 1}), (Shape{4, 2, 3}));
    EXPECT_EQ(engine::broadcast_shapes({}, {2}), (Shape{2}));
    EXPECT_EQ(engine::broadcast_shapes({}, {}), (Shape{}));
    EXPECT_EQ(engine::broadcast_shapes({0, 3}, {1, 3}), (Shape{0, 3}));
}

TEST(BroadcastTest, IncompatibleShapesThrow)
{
    EXPECT_THROW(engine::broadcast_shapes({2, 3}, {2}), std::invalid_argument);
    EXPECT_THROW(engine::broadcast_shapes({0}, {2}), std::invalid_argument);
}

TEST(BroadcastTest, StridesAreZeroOnBroadcastDims)
{
    // {3} read as {2, 3}: a new leading dim.
    EXPECT_EQ(engine::broadcast_strides({3}, {1}, {2, 3}), (Shape{0, 1}));
    // {2, 1} read as {4, 2, 3}: a leading dim and a stretched size-1 dim.
    EXPECT_EQ(engine::broadcast_strides({2, 1}, {1, 1}, {4, 2, 3}), (Shape{0, 1, 0}));
    // Same shape keeps the strides, even non-row-major ones.
    EXPECT_EQ(engine::broadcast_strides({3, 2}, {1, 3}, {3, 2}), (Shape{1, 3}));
}

TEST(BroadcastTest, StridesToIncompatibleShapeThrows)
{
    EXPECT_THROW(engine::broadcast_strides({2, 3}, {3, 1}, {3}), std::invalid_argument);
    EXPECT_THROW(engine::broadcast_strides({2}, {1}, {3}), std::invalid_argument);
}

// ---------------------------------------------------------
//  OpRegistry
// ---------------------------------------------------------

TEST(OpRegistryTest, BuiltinOpsAreRegistered)
{
    engine::OpRegistry registry;
    engine::register_builtin_ops(registry);

    for(const char* name : {"Add", "Sub", "Mul", "Div", "Relu", "Clip", "MatMul", "Gemm", "Reshape", "Flatten",
                             "Transpose", "Concat", "Softmax", "Constant", "Conv", "MaxPool", "AveragePool",
                             "GlobalAveragePool", "ReduceMean", "BatchNormalization"})
    {
        EXPECT_TRUE(registry.contains(name)) << name;
    }
    EXPECT_FALSE(registry.contains("LSTM"));
}

TEST(OpRegistryTest, UnknownOpThrowsWithItsName)
{
    engine::OpRegistry registry;
    engine::register_builtin_ops(registry);

    try
    {
        registry.get("LSTM");
        FAIL() << "expected std::invalid_argument";
    }
    catch(const std::invalid_argument& e)
    {
        EXPECT_NE(std::string(e.what()).find("LSTM"), std::string::npos);
    }
}

TEST(OpRegistryTest, DuplicateRegistrationThrows)
{
    engine::OpRegistry registry;
    engine::register_builtin_ops(registry);

    EXPECT_THROW(engine::register_builtin_ops(registry), std::invalid_argument);
}

TEST(OpRegistryTest, NullOpThrows)
{
    engine::OpRegistry registry;

    EXPECT_THROW(registry.add("Nothing", nullptr), std::invalid_argument);
}

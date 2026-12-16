#include "op_test_util.hpp"

#include <cstdint>
#include <stdexcept>
#include <vector>

using engine_test::expect_near;
using engine_test::floats;
using engine_test::ints;
using engine_test::Shape;

class ShapeOpsTest : public engine_test::OpTest
{
    protected:
        engine::Tensor x_ = floats({1, 2, 3, 4, 5, 6}, {2, 3});
};

// ---------------------------------------------------------
//  Reshape
// ---------------------------------------------------------

TEST_F(ShapeOpsTest, ReshapeContiguousInputIsAView)
{
    engine::Tensor r = run("Reshape", {x_, ints({3, 2}, {2})});

    EXPECT_EQ(r.shape(), (Shape{3, 2}));
    EXPECT_EQ(r.data<float>(), x_.data<float>());
}

TEST_F(ShapeOpsTest, ReshapeMinusOneAndZero)
{
    engine::Tensor x({2, 3, 4}, engine::DType::Float32);

    // 0 copies dim 0 (= 2), -1 takes the rest (= 12).
    EXPECT_EQ(run("Reshape", {x, ints({0, -1}, {2})}).shape(), (Shape{2, 12}));
    EXPECT_EQ(run("Reshape", {x, ints({-1}, {1})}).shape(), (Shape{24}));
    EXPECT_EQ(run("Reshape", {x, ints({4, 0, 2, -1}, {4})}).shape(), (Shape{4, 3, 2, 1}));
}

TEST_F(ShapeOpsTest, ReshapeAllowZeroKeepsRealZeros)
{
    engine::Tensor empty({0, 3}, engine::DType::Float32);
    engine::Attributes attrs;
    attrs.set("allowzero", std::int64_t{1});

    EXPECT_EQ(run("Reshape", {empty, ints({3, 0}, {2})}, attrs).shape(), (Shape{3, 0}));
    // Without allowzero the 0 would copy input dim 1 (= 3) and the count would not fit.
    EXPECT_THROW(run("Reshape", {empty, ints({3, 0}, {2})}), std::invalid_argument);
}

TEST_F(ShapeOpsTest, ReshapeNonContiguousInputCopies)
{
    engine::Tensor r = run("Reshape", {x_.transpose({0, 1}), ints({6}, {1})});

    EXPECT_NE(r.data<float>(), x_.data<float>());
    expect_near(r, {1, 4, 2, 5, 3, 6});
}

TEST_F(ShapeOpsTest, ReshapeInvalidThrows)
{
    EXPECT_THROW(run("Reshape", {x_, floats({3, 2}, {2})}), std::invalid_argument);     // float shape
    EXPECT_THROW(run("Reshape", {x_, ints({3, 2}, {1, 2})}), std::invalid_argument);    // 2-D shape
    EXPECT_THROW(run("Reshape", {x_, ints({-1, -1}, {2})}), std::invalid_argument);
    EXPECT_THROW(run("Reshape", {x_, ints({4, -1}, {2})}), std::invalid_argument);
    EXPECT_THROW(run("Reshape", {x_, ints({5}, {1})}), std::invalid_argument);
    EXPECT_THROW(run("Reshape", {x_, ints({-3, 2}, {2})}), std::invalid_argument);
    EXPECT_THROW(run("Reshape", {x_, ints({6, 1, 0}, {3})}), std::invalid_argument);    // 0 past the input rank
}

TEST_F(ShapeOpsTest, ReshapeInferNeedsConstantShape)
{
    const engine::Op& reshape = registry_.get("Reshape");
    engine::Tensor shape = ints({-1}, {1});

    const engine::TensorSpec unknown[] = {engine::spec_of(x_), engine::spec_of(shape)};
    EXPECT_THROW(reshape.infer(unknown, attrs_), std::invalid_argument);

    const engine::TensorSpec known[] = {engine::spec_of(x_), engine::constant_spec(shape)};
    EXPECT_EQ(reshape.infer(known, attrs_).front().shape, (Shape{6}));
}

// ---------------------------------------------------------
//  Flatten
// ---------------------------------------------------------

TEST_F(ShapeOpsTest, FlattenAxes)
{
    engine::Tensor x({2, 3, 4}, engine::DType::Float32);
    auto flatten = [&](std::int64_t axis)
    {
        engine::Attributes attrs;
        attrs.set("axis", axis);
        return run("Flatten", {x}, attrs).shape();
    };

    EXPECT_EQ(run("Flatten", {x}).shape(), (Shape{2, 12}));   // default axis 1
    EXPECT_EQ(flatten(0), (Shape{1, 24}));
    EXPECT_EQ(flatten(3), (Shape{24, 1}));
    EXPECT_EQ(flatten(-1), (Shape{6, 4}));
    EXPECT_THROW(flatten(4), std::invalid_argument);
    EXPECT_THROW(flatten(-4), std::invalid_argument);
}

TEST_F(ShapeOpsTest, FlattenSharesStorage)
{
    engine::Tensor f = run("Flatten", {x_});

    EXPECT_EQ(f.shape(), (Shape{2, 3}));
    EXPECT_EQ(f.data<float>(), x_.data<float>());
}

// ---------------------------------------------------------
//  Transpose
// ---------------------------------------------------------

TEST_F(ShapeOpsTest, TransposeDefaultReversesDims)
{
    engine::Tensor t = run("Transpose", {x_});

    EXPECT_EQ(t.shape(), (Shape{3, 2}));
    expect_near(t, {1, 4, 2, 5, 3, 6});
}

TEST_F(ShapeOpsTest, TransposeWithPerm)
{
    // x[a][b][c] = a*6 + b*3 + c; with perm {2, 0, 1}, out[c][a][b] = x[a][b][c].
    engine::Tensor x = floats({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, {2, 2, 3});
    engine::Attributes attrs;
    attrs.set("perm", Shape{2, 0, 1});

    engine::Tensor t = run("Transpose", {x}, attrs);

    EXPECT_EQ(t.shape(), (Shape{3, 2, 2}));
    expect_near(t, {0, 3, 6, 9, 1, 4, 7, 10, 2, 5, 8, 11});
}

TEST_F(ShapeOpsTest, TransposeInvalidPermThrows)
{
    for(const Shape& perm : {Shape{0}, Shape{0, 0}, Shape{0, 2}, Shape{-1, 0}})
    {
        engine::Attributes attrs;
        attrs.set("perm", perm);
        EXPECT_THROW(run("Transpose", {x_}, attrs), std::invalid_argument) << engine::format_shape(perm);
    }
}

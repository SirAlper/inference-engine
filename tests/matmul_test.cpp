#include "op_test_util.hpp"

#include <cstdint>
#include <stdexcept>
#include <vector>

using engine_test::expect_near;
using engine_test::expect_values;
using engine_test::floats;
using engine_test::ints;
using engine_test::Shape;

class MatMulTest : public engine_test::OpTest
{
    protected:
        // A = [[1, 2, 3], [4, 5, 6]], B = [[7, 8], [9, 10], [11, 12]], A * B = [[58, 64], [139, 154]]
        engine::Tensor a_ = floats({1, 2, 3, 4, 5, 6}, {2, 3});
        engine::Tensor b_ = floats({7, 8, 9, 10, 11, 12}, {3, 2});
};

// ---------------------------------------------------------
//  MatMul
// ---------------------------------------------------------

TEST_F(MatMulTest, TwoByTwoDimensional)
{
    engine::Tensor c = run("MatMul", {a_, b_});

    EXPECT_EQ(c.shape(), (Shape{2, 2}));
    expect_near(c, {58, 64, 139, 154});
}

TEST_F(MatMulTest, OneDimensionalOperandsArePromotedAndDropped)
{
    engine::Tensor v = floats({1, 2, 3}, {3});

    engine::Tensor left = run("MatMul", {v, b_});        // {3} x {3, 2} -> {2}
    EXPECT_EQ(left.shape(), (Shape{2}));
    expect_near(left, {58, 64});

    engine::Tensor ones = floats({1, 1, 1}, {3});
    engine::Tensor right = run("MatMul", {a_, ones});    // {2, 3} x {3} -> {2}
    EXPECT_EQ(right.shape(), (Shape{2}));
    expect_near(right, {6, 15});

    engine::Tensor dot = run("MatMul", {v, floats({4, 5, 6}, {3})});   // {3} x {3} -> {}
    EXPECT_EQ(dot.shape(), (Shape{}));
    expect_near(dot, {32});
}

TEST_F(MatMulTest, BatchedWithSharedRightOperand)
{
    // Batch 0 is I, batch 1 is 2I, so the outputs are B and 2B.
    engine::Tensor a = floats({1, 0, 0, 1, 2, 0, 0, 2}, {2, 2, 2});
    engine::Tensor b = floats({1, 2, 3, 4}, {2, 2});

    engine::Tensor c = run("MatMul", {a, b});

    EXPECT_EQ(c.shape(), (Shape{2, 2, 2}));
    expect_near(c, {1, 2, 3, 4, 2, 4, 6, 8});
}

TEST_F(MatMulTest, BatchDimsBroadcastOnBothSides)
{
    // A: {2, 1, 1, 2} holds rows [1, 2] and [3, 4]; B: {3, 2, 1} holds columns [1, 1], [2, 0], [0, 3].
    engine::Tensor a = floats({1, 2, 3, 4}, {2, 1, 1, 2});
    engine::Tensor b = floats({1, 1, 2, 0, 0, 3}, {3, 2, 1});

    engine::Tensor c = run("MatMul", {a, b});

    EXPECT_EQ(c.shape(), (Shape{2, 3, 1, 1}));
    expect_near(c, {3, 2, 6, 7, 6, 12});
}

TEST_F(MatMulTest, TransposedInputIsReadThroughStrides)
{
    engine::Tensor at = floats({1, 4, 2, 5, 3, 6}, {3, 2}).transpose({0, 1});   // equals a_
    ASSERT_FALSE(at.is_contiguous());

    expect_near(run("MatMul", {at, b_}), {58, 64, 139, 154});
}

TEST_F(MatMulTest, Int64)
{
    engine::Tensor c = run("MatMul", {ints({1, 2, 3, 4}, {2, 2}), ints({5, 6, 7, 8}, {2, 2})});

    EXPECT_EQ(c.dtype(), engine::DType::Int64);
    expect_values<std::int64_t>(c, {19, 22, 43, 50});
}

TEST_F(MatMulTest, EmptyInnerDimensionGivesZeros)
{
    engine::Tensor a({2, 0}, engine::DType::Float32);
    engine::Tensor b({0, 3}, engine::DType::Float32);

    engine::Tensor c = run("MatMul", {a, b});

    EXPECT_EQ(c.shape(), (Shape{2, 3}));
    expect_near(c, {0, 0, 0, 0, 0, 0});
}

TEST_F(MatMulTest, InvalidInputsThrow)
{
    EXPECT_THROW(run("MatMul", {a_, a_}), std::invalid_argument);                     // 3 != 2
    EXPECT_THROW(run("MatMul", {floats({1}, {}), b_}), std::invalid_argument);        // rank 0
    EXPECT_THROW(run("MatMul", {a_, ints({1, 2, 3, 4, 5, 6}, {3, 2})}), std::invalid_argument);
    EXPECT_THROW(run("MatMul", {floats({1, 2, 3, 4}, {2, 1, 2}), floats({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, {3, 2, 2})}),
                 std::invalid_argument);                                              // batch 2 vs 3
}

// ---------------------------------------------------------
//  Gemm
// ---------------------------------------------------------

TEST_F(MatMulTest, GemmWithoutC)
{
    expect_near(run("Gemm", {a_, b_}), {58, 64, 139, 154});

    engine::Attributes attrs;
    attrs.set("alpha", 2.0f);
    expect_near(run("Gemm", {a_, b_}, attrs), {116, 128, 278, 308});
}

TEST_F(MatMulTest, GemmTransposeFlags)
{
    engine::Tensor a_stored = floats({1, 4, 2, 5, 3, 6}, {3, 2});        // a_ transposed
    engine::Tensor b_stored = floats({7, 9, 11, 8, 10, 12}, {2, 3});     // b_ transposed

    engine::Attributes attrs;
    attrs.set("transA", std::int64_t{1});
    attrs.set("transB", std::int64_t{1});

    engine::Tensor c = run("Gemm", {a_stored, b_stored}, attrs);

    EXPECT_EQ(c.shape(), (Shape{2, 2}));
    expect_near(c, {58, 64, 139, 154});
}

TEST_F(MatMulTest, GemmBroadcastsBiasWithBeta)
{
    engine::Attributes attrs;
    attrs.set("beta", 0.5f);

    // Row bias {N}, the shape a Linear layer's bias has.
    expect_near(run("Gemm", {a_, b_, floats({1, 2}, {2})}, attrs), {58.5f, 65, 139.5f, 155});
    // Scalar bias.
    expect_near(run("Gemm", {a_, b_, floats({10}, {})}), {68, 74, 149, 164});
    // Full {M, N} bias, with alpha too.
    attrs.set("alpha", 2.0f);
    expect_near(run("Gemm", {a_, b_, floats({2, 4, 6, 8}, {2, 2})}, attrs), {117, 130, 281, 312});
}

TEST_F(MatMulTest, GemmInvalidInputsThrow)
{
    EXPECT_THROW(run("Gemm", {a_}), std::invalid_argument);
    EXPECT_THROW(run("Gemm", {a_, a_}), std::invalid_argument);                           // K mismatch
    EXPECT_THROW(run("Gemm", {floats({1, 2, 3}, {3}), b_}), std::invalid_argument);       // 1-D A
    EXPECT_THROW(run("Gemm", {a_, b_, floats({1, 2, 3}, {3})}), std::invalid_argument);   // C {3} vs {2, 2}
    EXPECT_THROW(run("Gemm", {a_, b_, floats({1, 2, 3, 4, 5, 6, 7, 8}, {2, 2, 2})}),
                 std::invalid_argument);                                                  // C would grow the output
    EXPECT_THROW(run("Gemm", {ints({1, 2, 3, 4}, {2, 2}), ints({1, 2, 3, 4}, {2, 2})}),
                 std::invalid_argument);                                                  // int64
}

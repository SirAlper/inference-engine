#include "op_test_util.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

using engine_test::expect_near;
using engine_test::floats;
using engine_test::ints;
using engine_test::Shape;

class SoftmaxTest : public engine_test::OpTest
{
    protected:
        engine::Tensor softmax(const engine::Tensor& x, std::int64_t axis) const
        {
            engine::Attributes attrs;
            attrs.set("axis", axis);
            return run("Softmax", {x}, attrs);
        }
};

// softmax([1, 2, 3]) = [e^-2, e^-1, 1] / (e^-2 + e^-1 + 1)
static const std::vector<float> kSoftmax123{0.0900306f, 0.2447285f, 0.6652410f};

TEST_F(SoftmaxTest, LastAxisByDefault)
{
    engine::Tensor y = run("Softmax", {floats({1, 2, 3, 1, 2, 3}, {2, 3})});

    EXPECT_EQ(y.shape(), (Shape{2, 3}));
    std::vector<float> expected = kSoftmax123;
    expected.insert(expected.end(), kSoftmax123.begin(), kSoftmax123.end());
    expect_near(y, expected);
}

TEST_F(SoftmaxTest, LargeInputsDoNotOverflow)
{
    // Without subtracting the max, exp(1000) is inf and the result is nan.
    expect_near(run("Softmax", {floats({1000, 1001, 1002}, {3})}), kSoftmax123);
    expect_near(run("Softmax", {floats({-1000, -999, -998}, {3})}), kSoftmax123);
}

TEST_F(SoftmaxTest, NegativeInfinityGetsZero)
{
    const float inf = std::numeric_limits<float>::infinity();

    expect_near(run("Softmax", {floats({-inf, 0}, {2})}), {0, 1});
}

TEST_F(SoftmaxTest, AxisZeroNormalizesColumns)
{
    // Columns [1, 3] and [2, 4]: softmax([1, 3]) = [0.1192029, 0.8807971].
    engine::Tensor y = softmax(floats({1, 2, 3, 4}, {2, 2}), 0);

    expect_near(y, {0.1192029f, 0.1192029f, 0.8807971f, 0.8807971f});
}

TEST_F(SoftmaxTest, MiddleAxisSumsToOne)
{
    std::vector<float> values(24);
    for(std::size_t i = 0; i < values.size(); i++)
    {
        values[i] = static_cast<float>(i % 7) - 3.0f;
    }
    engine::Tensor y = softmax(floats(values, {2, 3, 4}), 1);

    // Sum over axis 1 for every (outer, inner) pair.
    const float* p = y.data<float>();
    for(int o = 0; o < 2; o++)
    {
        for(int in = 0; in < 4; in++)
        {
            float sum = 0.0f;
            for(int j = 0; j < 3; j++)
            {
                sum += p[o * 12 + j * 4 + in];
            }
            EXPECT_NEAR(sum, 1.0f, 1e-6f);
        }
    }
}

TEST_F(SoftmaxTest, NonContiguousInput)
{
    // Rows of the transposed view are the columns of the original.
    engine::Tensor xt = floats({1, 2, 3, 4}, {2, 2}).transpose({0, 1});

    expect_near(run("Softmax", {xt}), {0.1192029f, 0.8807971f, 0.1192029f, 0.8807971f});
}

TEST_F(SoftmaxTest, InvalidInputsThrow)
{
    EXPECT_THROW(run("Softmax", {ints({1, 2}, {2})}), std::invalid_argument);
    EXPECT_THROW(softmax(floats({1, 2}, {2}), 1), std::invalid_argument);
    EXPECT_THROW(softmax(floats({1, 2}, {2}), -2), std::invalid_argument);
    EXPECT_THROW(run("Softmax", {floats({1}, {})}), std::invalid_argument);   // rank 0 has no axis
}

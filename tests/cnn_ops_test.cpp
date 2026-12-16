#include "op_test_util.hpp"

#include "ops/conv.hpp"
#include "ops/window.hpp"

#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using engine_test::expect_near;
using engine_test::expect_values;
using engine_test::floats;
using engine_test::ints;
using engine_test::Shape;

// Expected values marked "onnxruntime" come from running a one-node ONNX model
// with the same inputs and attributes through onnxruntime 1.32 (opset 20).

namespace
{
    // (first + i - shift) / 10 for i = 0 .. n-1: the inputs used for the onnxruntime references.
    std::vector<float> ramp(std::int64_t n, float first, float shift = 0.0f)
    {
        std::vector<float> v(static_cast<std::size_t>(n));
        for(std::size_t i = 0; i < v.size(); i++)
        {
            v[i] = (first + static_cast<float>(i) - shift) / 10.0f;
        }
        return v;
    }

    std::vector<float> first_n(const std::vector<float>& v, std::size_t n)
    {
        return std::vector<float>(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(n));
    }

    engine::Attributes attrs_of(std::initializer_list<std::pair<std::string, engine::AttrValue>> list)
    {
        engine::Attributes attrs;
        for(const auto& [name, value] : list)
        {
            attrs.set(name, value);
        }
        return attrs;
    }

    const std::vector<float> kX55{3, -1, 4, 1, -5, 9, 2, -6, 5, 3, -5, 8, 9, -7, 9,
                                  3, 2, 3, -8, 4, 6, -2, 6, 4, 3};
}

class CnnOpsTest : public engine_test::OpTest
{
    protected:
        engine::Tensor x45_ = floats(ramp(50, 1), {1, 2, 5, 5});          // 2 channels, 5x5
        engine::Tensor w_ = floats(ramp(36, 1, 18), {4, 1, 3, 3});        // 4 filters, 1 channel each
        engine::Tensor x46_ = floats(ramp(24, 1), {1, 1, 4, 6});
        engine::Tensor w22_ = floats({1, -1, 2, 0.5f}, {1, 1, 2, 2});
        engine::Tensor x55_ = floats(kX55, {1, 1, 5, 5});
};

// ---------------------------------------------------------
//  Window geometry
// ---------------------------------------------------------

TEST(Window2dTest, PadsAreBeginsThenEnds)
{
    // ONNX order: [top, left, bottom, right].
    const engine::Window2d w = engine::make_window2d(
        "T", attrs_of({{"pads", Shape{1, 2, 3, 4}}}), 10, 10, 3, 3, false);

    EXPECT_EQ(w.pad_top, 1);
    EXPECT_EQ(w.pad_left, 2);
    EXPECT_EQ(w.pad_bottom, 3);
    EXPECT_EQ(w.pad_right, 4);
    EXPECT_EQ(w.out_h, 10 + 1 + 3 - 3 + 1);
    EXPECT_EQ(w.out_w, 10 + 2 + 4 - 3 + 1);
}

TEST(Window2dTest, SamePaddingPutsTheOddPixelAtTheEndForUpper)
{
    const engine::Window2d upper = engine::make_window2d(
        "T", attrs_of({{"auto_pad", std::string("SAME_UPPER")}}), 4, 6, 2, 2, false);
    EXPECT_EQ(upper.pad_top, 0);
    EXPECT_EQ(upper.pad_bottom, 1);
    EXPECT_EQ(upper.out_h, 4);

    const engine::Window2d lower = engine::make_window2d(
        "T", attrs_of({{"auto_pad", std::string("SAME_LOWER")}}), 4, 6, 2, 2, false);
    EXPECT_EQ(lower.pad_top, 1);
    EXPECT_EQ(lower.pad_bottom, 0);
}

TEST(Window2dTest, InvalidAttributesThrow)
{
    EXPECT_THROW(engine::make_window2d("T", attrs_of({{"pads", Shape{1, 1}}}), 5, 5, 3, 3, false),
                 std::invalid_argument);
    EXPECT_THROW(engine::make_window2d("T", attrs_of({{"strides", Shape{0, 1}}}), 5, 5, 3, 3, false),
                 std::invalid_argument);
    EXPECT_THROW(engine::make_window2d("T", attrs_of({{"auto_pad", std::string("SAME")}}), 5, 5, 3, 3, false),
                 std::invalid_argument);
    EXPECT_THROW(engine::make_window2d("T", attrs_of({{"ceil_mode", std::int64_t{1}}}), 5, 5, 3, 3, false),
                 std::invalid_argument);
    EXPECT_THROW(engine::make_window2d("T", {}, 2, 2, 3, 3, false), std::invalid_argument);   // does not fit
    EXPECT_THROW(engine::make_window2d("T", {}, 5, 5, 0, 0, true), std::invalid_argument);    // no kernel
}

// ---------------------------------------------------------
//  Conv
// ---------------------------------------------------------

TEST_F(CnnOpsTest, ConvNoPadding)
{
    engine::Tensor x = floats({1, 2, 3, 4, 5, 6, 7, 8, 9}, {1, 1, 3, 3});
    engine::Tensor w = floats({1, 1, 1, 1}, {1, 1, 2, 2});

    engine::Tensor y = run("Conv", {x, w});

    EXPECT_EQ(y.shape(), (Shape{1, 1, 2, 2}));
    expect_near(y, {12, 16, 24, 28});
}

TEST_F(CnnOpsTest, ConvPaddingAndStrideMatchOnnxRuntime)
{
    engine::Tensor x = floats(first_n(ramp(50, 1), 25), {1, 1, 5, 5});
    engine::Tensor w = floats(first_n(ramp(36, 1, 18), 9), {1, 1, 3, 3});

    engine::Tensor y = run("Conv", {x, w}, attrs_of({{"pads", Shape{1, 1, 1, 1}}, {"strides", Shape{2, 2}}}));

    EXPECT_EQ(y.shape(), (Shape{1, 1, 3, 3}));
    expect_near(y, {-1.6f, -3.53f, -3.2f, -8.01f, -14.25f, -11.13f, -10.48f, -17.57f, -13.04f});   // onnxruntime
}

TEST_F(CnnOpsTest, ConvGroupsDilationAsymmetricPadsAndBiasMatchOnnxRuntime)
{
    engine::Tensor bias = floats({0.5f, -0.5f, 1, -1}, {4});

    engine::Tensor y = run("Conv", {x45_, w_, bias},
                           attrs_of({{"group", std::int64_t{2}}, {"dilations", Shape{2, 2}},
                                     {"pads", Shape{2, 1, 0, 1}}}));

    EXPECT_EQ(y.shape(), (Shape{1, 4, 3, 3}));
    expect_near(y, {-2.7f, -4.49f, -3.02f, -4.9f, -7.94f, -5.42f, -8.02f, -12.79f, -8.8f,       // onnxruntime
                    -0.82f, -1.17f, -1.14f, -1.22f, -1.92f, -1.74f, -2, -3.26f, -2.78f,
                    10.56f, 14.4f, 9.24f, 11.96f, 16.35f, 10.44f, 14.77f, 20.02f, 12.49f,
                    20.44f, 30.22f, 19.12f, 23.64f, 34.87f, 22.12f, 33.29f, 48.8f, 31.01f}, 1e-4f);
}

TEST_F(CnnOpsTest, ConvAutoPadMatchesOnnxRuntime)
{
    auto conv = [&](const engine::Tensor& w, const std::string& mode, std::int64_t stride)
    {
        return run("Conv", {x46_, w}, attrs_of({{"auto_pad", mode}, {"strides", Shape{stride, stride}}}));
    };

    engine::Tensor s2 = conv(w22_, "SAME_UPPER", 2);
    EXPECT_EQ(s2.shape(), (Shape{1, 1, 2, 3}));   // ceil(4/2), ceil(6/2)
    expect_near(s2, {1.7f, 2.2f, 2.7f, 4.7f, 5.2f, 5.7f});

    // Even kernel, stride 1: one pixel of padding, at the end (UPPER) or the start (LOWER).
    expect_near(conv(w22_, "SAME_UPPER", 1), {1.7f, 1.95f, 2.2f, 2.45f, 2.7f, 3, 3.2f, 3.45f, 3.7f, 3.95f, 4.2f, 4.8f,
                                              4.7f, 4.95f, 5.2f, 5.45f, 5.7f, 6.6f, -0.1f, -0.1f, -0.1f, -0.1f, -0.1f, 2.4f});
    expect_near(conv(w22_, "SAME_LOWER", 1), {0.05f, 0.3f, 0.55f, 0.8f, 1.05f, 1.3f, 0.25f, 1.7f, 1.95f, 2.2f, 2.45f, 2.7f,
                                              -0.05f, 3.2f, 3.45f, 3.7f, 3.95f, 4.2f, -0.35f, 4.7f, 4.95f, 5.2f, 5.45f, 5.7f});

    engine::Tensor w33 = floats(ramp(9, 0), {1, 1, 3, 3});
    expect_near(conv(w33, "SAME_LOWER", 1), {1.27f, 1.96f, 2.29f, 2.62f, 2.95f, 1.89f, 2.76f, 4.02f, 4.38f, 4.74f, 5.1f, 3.15f,
                                             4.38f, 6.18f, 6.54f, 6.9f, 7.26f, 4.41f, 2.17f, 2.86f, 3.01f, 3.16f, 3.31f, 1.83f});
}

TEST_F(CnnOpsTest, Im2colMatchesDirectConvolution)
{
    // Random shapes, strides, dilations, paddings and groups (including depthwise):
    // the fast kernel must agree with the definition.
    std::mt19937 rng(1234);
    auto pick = [&](std::int64_t lo, std::int64_t hi)
    {
        return std::uniform_int_distribution<std::int64_t>(lo, hi)(rng);
    };
    std::normal_distribution<float> normal;

    int tested = 0;
    for(int round = 0; round < 60; round++)
    {
        const std::int64_t group = pick(1, 3);
        const bool depthwise = pick(0, 3) == 0;
        const std::int64_t c_per_group = depthwise ? 1 : pick(1, 3);
        const std::int64_t m_per_group = depthwise ? 1 : pick(1, 3);
        const std::int64_t n = pick(1, 2), h = pick(1, 8), w = pick(1, 8);
        const std::int64_t kh = pick(1, 3), kw = pick(1, 3);

        const engine::Attributes attrs = attrs_of({
            {"strides", Shape{pick(1, 3), pick(1, 3)}},
            {"dilations", Shape{pick(1, 2), pick(1, 2)}},
            {"pads", Shape{pick(0, 2), pick(0, 2), pick(0, 2), pick(0, 2)}},
        });
        engine::Window2d window;
        try
        {
            window = engine::make_window2d("Conv", attrs, h, w, kh, kw, false);
        }
        catch(const std::invalid_argument&)
        {
            continue;   // the window does not fit this input
        }

        auto random_tensor = [&](Shape shape)
        {
            std::vector<float> v(static_cast<std::size_t>(engine::shape_numel(shape)));
            for(float& f : v)
            {
                f = normal(rng);
            }
            return floats(v, shape);
        };
        const engine::Tensor x = random_tensor({n, group * c_per_group, h, w});
        const engine::Tensor wt = random_tensor({group * m_per_group, c_per_group, kh, kw});
        const engine::Tensor b = random_tensor({group * m_per_group});

        const engine::Tensor direct = engine::conv2d_direct(x, wt, &b, window, group);
        const engine::Tensor fast = engine::conv2d_im2col(x, wt, &b, window, group);

        ASSERT_EQ(direct.shape(), fast.shape());
        for(std::int64_t i = 0; i < direct.numel(); i++)
        {
            ASSERT_NEAR(direct.data<float>()[i], fast.data<float>()[i], 1e-4f) << "round " << round << ", index " << i;
        }
        tested++;
    }
    EXPECT_GT(tested, 40);
}

TEST_F(CnnOpsTest, ConvReadsNonContiguousInput)
{
    // The input transposed twice over H and W is the same tensor, but strided.
    engine::Tensor x = floats(ramp(9, 1), {1, 1, 3, 3});
    engine::Tensor xt = floats(ramp(9, 1), {1, 1, 3, 3}).transpose({2, 3}).contiguous().transpose({2, 3});
    ASSERT_FALSE(xt.is_contiguous());
    engine::Tensor w = floats({1, 2, 3, 4}, {1, 1, 2, 2});

    const engine::Tensor a = run("Conv", {x, w});
    expect_near(run("Conv", {xt, w}), std::vector<float>(a.data<float>(), a.data<float>() + a.numel()));
}

TEST_F(CnnOpsTest, ConvInvalidInputsThrow)
{
    engine::Tensor w = floats(ramp(9, 0), {1, 1, 3, 3});

    EXPECT_THROW(run("Conv", {x45_, w}), std::invalid_argument);                                    // C 2 vs W 1
    EXPECT_THROW(run("Conv", {x45_, w_}, attrs_of({{"group", std::int64_t{3}}})), std::invalid_argument);
    EXPECT_THROW(run("Conv", {x45_, w_, floats({1, 2}, {2})}, attrs_of({{"group", std::int64_t{2}}})),
                 std::invalid_argument);                                                         // bias {2} vs M 4
    EXPECT_THROW(run("Conv", {x46_, w, }, attrs_of({{"kernel_shape", Shape{2, 2}}})), std::invalid_argument);
    EXPECT_THROW(run("Conv", {floats(ramp(6, 0), {1, 1, 6}), floats({1}, {1, 1, 1})}), std::invalid_argument);   // 1-D
}

// ---------------------------------------------------------
//  Pooling
// ---------------------------------------------------------

TEST_F(CnnOpsTest, MaxPoolMatchesOnnxRuntime)
{
    auto maxpool = [&](engine::Attributes attrs) { return run("MaxPool", {x55_}, attrs); };

    expect_near(maxpool(attrs_of({{"kernel_shape", Shape{3, 3}}, {"strides", Shape{2, 2}}, {"pads", Shape{1, 1, 1, 1}}})),
                {9, 5, 5, 9, 9, 9, 6, 6, 4});
    // ceil_mode: 5 / 2 rounds up to 3 windows; the last ones see only real pixels.
    expect_near(maxpool(attrs_of({{"kernel_shape", Shape{2, 2}}, {"strides", Shape{2, 2}}, {"ceil_mode", std::int64_t{1}}})),
                {9, 5, 3, 8, 9, 9, 6, 6, 3});
    expect_near(maxpool(attrs_of({{"kernel_shape", Shape{2, 2}}, {"dilations", Shape{2, 2}}})),
                {9, 8, 9, 9, 5, 4, 9, 8, 9});
}

TEST_F(CnnOpsTest, AveragePoolMatchesOnnxRuntime)
{
    auto avgpool = [&](const engine::Tensor& x, engine::Attributes attrs) { return run("AveragePool", {x}, attrs); };
    const Shape k3{3, 3}, k2{2, 2}, s2{2, 2}, p1{1, 1, 1, 1};

    // Padding excluded from the divisor (the default) ...
    expect_near(avgpool(x55_, attrs_of({{"kernel_shape", k3}, {"strides", s2}, {"pads", p1}})),
                {3.25f, 0.8333333f, 1, 3.166667f, 0.8888889f, 1, 2.25f, 0.8333333f, 0.75f});
    // ... or included.
    expect_near(avgpool(x55_, attrs_of({{"kernel_shape", k3}, {"strides", s2}, {"pads", p1},
                                        {"count_include_pad", std::int64_t{1}}})),
                {1.444444f, 0.5555556f, 0.4444444f, 2.111111f, 0.8888889f, 0.6666667f, 1, 0.5555556f, 0.3333333f});
    // Window positions that ceil_mode pushes past the end padding never count.
    expect_near(avgpool(x55_, attrs_of({{"kernel_shape", k2}, {"strides", s2}, {"ceil_mode", std::int64_t{1}},
                                        {"count_include_pad", std::int64_t{1}}})),
                {3.25f, 1, -1, 2, -0.75f, 6.5f, 2, 5, 3});

    engine::Tensor x54 = floats({3, -1, 4, 1, 9, 2, -6, 5, -5, 8, 9, -7, 3, 2, 3, -8, 6, -2, 6, 4}, {1, 1, 5, 4});
    expect_near(avgpool(x54, attrs_of({{"kernel_shape", k2}, {"strides", s2}, {"pads", Shape{0, 1, 0, 1}},
                                       {"ceil_mode", std::int64_t{1}}, {"count_include_pad", std::int64_t{1}}})),
                {3, -0.25f, 1.5f, -0.5f, 5.5f, -3.75f, 3, 2, 2});
}

TEST_F(CnnOpsTest, PoolInvalidInputsThrow)
{
    EXPECT_THROW(run("MaxPool", {x55_}), std::invalid_argument);   // kernel_shape is required
    EXPECT_THROW(run("MaxPool", {x55_}, attrs_of({{"kernel_shape", Shape{2, 2}}, {"storage_order", std::int64_t{1}}})),
                 std::invalid_argument);
    EXPECT_THROW(run("AveragePool", {floats({1, 2}, {1, 1, 2})}, attrs_of({{"kernel_shape", Shape{2, 2}}})),
                 std::invalid_argument);
}

TEST_F(CnnOpsTest, GlobalAveragePool)
{
    engine::Tensor y = run("GlobalAveragePool", {floats({1, 2, 3, 4, 5, 6, 7, 8}, {1, 2, 2, 2})});

    EXPECT_EQ(y.shape(), (Shape{1, 2, 1, 1}));
    expect_near(y, {2.5f, 6.5f});
}

// ---------------------------------------------------------
//  ReduceMean
// ---------------------------------------------------------

TEST_F(CnnOpsTest, ReduceMeanAxes)
{
    // x[a][b][c] = 6a + 2b + c
    const engine::Tensor x = floats({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, {2, 3, 2});

    // Axes as an input (opset 18+).
    engine::Tensor middle = run("ReduceMean", {x, ints({1}, {1})});
    EXPECT_EQ(middle.shape(), (Shape{2, 1, 2}));
    expect_near(middle, {2, 3, 8, 9});

    // Axes as an attribute (before opset 18), negative, without keepdims.
    engine::Tensor last = run("ReduceMean", {x}, attrs_of({{"axes", Shape{-1}}, {"keepdims", std::int64_t{0}}}));
    EXPECT_EQ(last.shape(), (Shape{2, 3}));
    expect_near(last, {0.5f, 2.5f, 4.5f, 6.5f, 8.5f, 10.5f});

    // The pattern exported for adaptive average pooling: spatial dims, keepdims.
    engine::Tensor spatial = run("ReduceMean", {x, ints({-2, -1}, {2})});
    EXPECT_EQ(spatial.shape(), (Shape{2, 1, 1}));
    expect_near(spatial, {2.5f, 8.5f});
}

TEST_F(CnnOpsTest, ReduceMeanWithoutAxes)
{
    engine::Tensor x = floats({1, 2, 3, 4}, {2, 2});

    engine::Tensor all = run("ReduceMean", {x});
    EXPECT_EQ(all.shape(), (Shape{1, 1}));
    expect_near(all, {2.5f});

    engine::Tensor same = run("ReduceMean", {x, ints({}, {0})}, attrs_of({{"noop_with_empty_axes", std::int64_t{1}}}));
    EXPECT_EQ(same.shape(), (Shape{2, 2}));
    expect_near(same, {1, 2, 3, 4});
}

TEST_F(CnnOpsTest, ReduceMeanInvalidThrows)
{
    engine::Tensor x = floats({1, 2, 3, 4}, {2, 2});

    EXPECT_THROW(run("ReduceMean", {x, ints({0, 0}, {2})}), std::invalid_argument);
    EXPECT_THROW(run("ReduceMean", {x, ints({2}, {1})}), std::invalid_argument);

    // Shape inference needs the axes' values.
    const engine::TensorSpec specs[] = {engine::spec_of(x), engine::spec_of(ints({0}, {1}))};
    EXPECT_THROW(registry_.get("ReduceMean").infer(specs, attrs_), std::invalid_argument);
}

// ---------------------------------------------------------
//  BatchNormalization, Concat, Clip
// ---------------------------------------------------------

TEST_F(CnnOpsTest, BatchNormalization)
{
    engine::Tensor x = floats({1, 2, 3, 4}, {1, 2, 1, 2});
    engine::Tensor scale = floats({1, 2}, {2});
    engine::Tensor bias = floats({0, 1}, {2});
    engine::Tensor mean = floats({1, 2}, {2});
    engine::Tensor var = floats({4, 0.25f}, {2});

    // Channel 0: (x - 1) / 2.  Channel 1: 2 * (x - 2) / 0.5 + 1.
    engine::Tensor y = run("BatchNormalization", {x, scale, bias, mean, var}, attrs_of({{"epsilon", 0.0f}}));

    EXPECT_EQ(y.shape(), (Shape{1, 2, 1, 2}));
    expect_near(y, {0, 0.5f, 5, 9});

    EXPECT_THROW(run("BatchNormalization", {x, scale, bias, mean, floats({1}, {1})}), std::invalid_argument);
    EXPECT_THROW(run("BatchNormalization", {x, scale, bias, mean, var}, attrs_of({{"training_mode", std::int64_t{1}}})),
                 std::invalid_argument);
}

TEST_F(CnnOpsTest, Concat)
{
    engine::Tensor a = floats({1, 2}, {2, 1});
    engine::Tensor b = floats({3, 4, 5, 6}, {2, 2});

    engine::Tensor y = run("Concat", {a, b}, attrs_of({{"axis", std::int64_t{1}}}));
    EXPECT_EQ(y.shape(), (Shape{2, 3}));
    expect_near(y, {1, 3, 4, 2, 5, 6});
    expect_near(run("Concat", {a, b}, attrs_of({{"axis", std::int64_t{-1}}})), {1, 3, 4, 2, 5, 6});

    engine::Tensor rows = run("Concat", {ints({1, 2}, {1, 2}), ints({3, 4, 5, 6}, {2, 2})},
                              attrs_of({{"axis", std::int64_t{0}}}));
    EXPECT_EQ(rows.shape(), (Shape{3, 2}));
    expect_values<std::int64_t>(rows, {1, 2, 3, 4, 5, 6});

    EXPECT_THROW(run("Concat", {a, b}), std::invalid_argument);                                       // no axis
    EXPECT_THROW(run("Concat", {a, b}, attrs_of({{"axis", std::int64_t{0}}})), std::invalid_argument);   // dim 1 differs
    EXPECT_THROW(run("Concat", {a, ints({1, 2}, {2, 1})}, attrs_of({{"axis", std::int64_t{0}}})), std::invalid_argument);
}

TEST_F(CnnOpsTest, Clip)
{
    engine::Tensor x = floats({-2, -0.5f, 0.5f, 2}, {4});
    engine::Tensor zero = floats({0}, {});
    engine::Tensor one = floats({1}, {});

    expect_near(run("Clip", {x, zero, one}), {0, 0, 0.5f, 1});
    expect_near(run("Clip", {x, zero}), {0, 0, 0.5f, 2});
    expect_near(run("Clip", {x}), {-2, -0.5f, 0.5f, 2});
    expect_near(run("Clip", {x, one, zero}), {0, 0, 0, 0});   // min > max: everything becomes max
    expect_values<std::int64_t>(run("Clip", {ints({-5, 0, 5}, {3}), ints({-1}, {}), ints({1}, {1})}), {-1, 0, 1});

    EXPECT_THROW(run("Clip", {x, floats({0, 1}, {2})}), std::invalid_argument);
    EXPECT_THROW(run("Clip", {x, ints({0}, {})}), std::invalid_argument);
}

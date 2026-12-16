#include "graph/graph.hpp"
#include "loader/onnx_loader.hpp"
#include "ops/registry.hpp"
#include "runtime/executor.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace
{
    using Shape = std::vector<std::int64_t>;
    using Inputs = std::map<std::string, engine::Tensor>;

    const std::filesystem::path kDataDir = ENGINE_TEST_DATA_DIR;
    const std::filesystem::path kModelsDir = ENGINE_MODELS_DIR;

    engine::Tensor floats(std::vector<float> values, Shape shape)
    {
        return engine::Tensor::from_vector(values, std::move(shape));
    }

    engine::Node node(const std::string& name, const std::string& op_type,
                      const std::vector<std::string>& inputs, const std::vector<std::string>& outputs)
    {
        engine::Node n;
        n.name = name;
        n.op_type = op_type;
        n.inputs = inputs;
        n.outputs = outputs;
        return n;
    }

    engine::ValueInfo value(const std::string& name, std::optional<std::vector<engine::Dim>> shape = std::nullopt)
    {
        return engine::ValueInfo{name, engine::DType::Float32, std::move(shape)};
    }

    engine::Model model_of(std::vector<engine::ValueInfo> inputs, std::vector<std::string> outputs,
                           std::vector<engine::Node> nodes)
    {
        engine::Model m;
        m.opset_imports[""] = 17;
        m.graph.inputs = std::move(inputs);
        for(const std::string& name : outputs)
        {
            m.graph.outputs.push_back(value(name));
        }
        m.graph.nodes = std::move(nodes);
        return m;
    }

    float max_abs_diff(const engine::Tensor& a, const engine::Tensor& b)
    {
        float diff = 0.0f;
        for(std::int64_t i = 0; i < a.numel(); i++)
        {
            diff = std::max(diff, std::fabs(a.data<float>()[i] - b.data<float>()[i]));
        }
        return diff;
    }

    std::vector<std::int64_t> argmax_rows(const engine::Tensor& t)
    {
        std::vector<std::int64_t> classes;
        const std::int64_t cols = t.shape()[1];
        for(std::int64_t r = 0; r < t.shape()[0]; r++)
        {
            const float* row = t.data<float>() + r * cols;
            classes.push_back(std::max_element(row, row + cols) - row);
        }
        return classes;
    }

    class ExecutorTest : public ::testing::Test
    {
        protected:
            ExecutorTest() { engine::register_builtin_ops(registry_); }

            engine::Executor tiny_mlp() const
            {
                return engine::Executor(engine::load_onnx(kDataDir / "tiny_mlp.onnx"), registry_);
            }

            std::string run_error(const engine::Executor& executor, const Inputs& inputs) const
            {
                try
                {
                    executor.run(inputs);
                }
                catch(const engine::ExecutionError& e)
                {
                    return e.what();
                }
                return "";
            }

            engine::OpRegistry registry_;
    };
}

// ---------------------------------------------------------
//  tiny_mlp: MatMul -> Add -> Relu -> Gemm -> Softmax
// ---------------------------------------------------------

TEST_F(ExecutorTest, TinyMlpMatchesOnnxRuntime)
{
    const engine::Executor executor = tiny_mlp();
    const engine::Tensor x = engine::load_tensor(kDataDir / "tiny_mlp_data" / "input_0.pb");
    const engine::Tensor expected = engine::load_tensor(kDataDir / "tiny_mlp_data" / "output_0.pb");

    const std::map<std::string, engine::Tensor> outputs = executor.run({{"x", x}});

    ASSERT_EQ(outputs.size(), 1u);
    const engine::Tensor& probs = outputs.at("probs");
    EXPECT_EQ(probs.shape(), (Shape{2, 2}));
    EXPECT_LT(max_abs_diff(probs, expected), 1e-6f);
}

TEST_F(ExecutorTest, RunsManyTimesWithAnyBatchSize)
{
    const engine::Executor executor = tiny_mlp();

    for(std::int64_t batch : {1, 3, 0})
    {
        const engine::Tensor x = engine::Tensor::zeros({batch, 4}, engine::DType::Float32);
        const engine::Tensor probs = executor.run({{"x", x}}).at("probs");

        EXPECT_EQ(probs.shape(), (Shape{batch, 2})) << "batch " << batch;
    }
}

TEST_F(ExecutorTest, ReleasePlanDropsEachIntermediateAfterItsLastUse)
{
    const engine::Executor executor = tiny_mlp();

    // Order is the file order; each value is freed by the step that last reads it.
    // The graph output "probs" is never freed.
    using Plan = std::vector<std::vector<std::string>>;
    EXPECT_EQ(executor.order(), (std::vector<std::size_t>{0, 1, 2, 3, 4}));
    EXPECT_EQ(executor.release_plan(), (Plan{{}, {"h0"}, {"h1"}, {"h2"}, {"logits"}}));
}

TEST_F(ExecutorTest, OutputsDoNotKeepFreedIntermediatesAlive)
{
    // y = Relu(Relu(x)): the inner result must be gone after the run, so the only
    // owners of the output's storage are the returned map and our copy.
    const engine::Executor executor(
        model_of({value("x")}, {"y"},
                 {node("r1", "Relu", {"x"}, {"h"}), node("r2", "Relu", {"h"}, {"y"})}),
        registry_);

    std::map<std::string, engine::Tensor> outputs = executor.run({{"x", floats({-1, 2}, {2})}});
    const engine::Tensor y = outputs.at("y");
    outputs.clear();

    EXPECT_EQ(y.data<float>()[1], 2.0f);
    EXPECT_EQ(executor.release_plan(), (std::vector<std::vector<std::string>>{{}, {"h"}}));
}

// ---------------------------------------------------------
//  Input checks
// ---------------------------------------------------------

TEST_F(ExecutorTest, InvalidInputsAreRejected)
{
    const engine::Executor executor = tiny_mlp();
    const engine::Tensor good = engine::Tensor::zeros({2, 4}, engine::DType::Float32);

    EXPECT_NE(run_error(executor, {}).find("missing input 'x'"), std::string::npos);
    EXPECT_NE(run_error(executor, {{"x", good}, {"extra", good}}).find("unknown input 'extra'"),
              std::string::npos);
    EXPECT_NE(run_error(executor, {{"x", engine::Tensor::zeros({2, 4}, engine::DType::Int64)}}).find("dtype"),
              std::string::npos);

    // Declared {batch, 4}: any batch, but the 4 is fixed and so is the rank.
    const std::string wrong_dim = run_error(executor, {{"x", engine::Tensor::zeros({2, 5}, engine::DType::Float32)}});
    EXPECT_NE(wrong_dim.find("expected shape {batch, 4}, got {2, 5}"), std::string::npos) << wrong_dim;
    EXPECT_NE(run_error(executor, {{"x", engine::Tensor::zeros({8}, engine::DType::Float32)}}), "");
}

// ---------------------------------------------------------
//  Errors at construction and while running
// ---------------------------------------------------------

TEST_F(ExecutorTest, UnsupportedModelIsRejectedUpFront)
{
    const engine::Model model = model_of({value("x")}, {"y"}, {node("c", "LSTM", {"x"}, {"y"})});

    try
    {
        engine::Executor executor(model, registry_);
        FAIL() << "expected ExecutionError";
    }
    catch(const engine::ExecutionError& e)
    {
        EXPECT_NE(std::string(e.what()).find("unsupported operator LSTM"), std::string::npos) << e.what();
    }
}

TEST_F(ExecutorTest, MalformedGraphIsRejectedUpFront)
{
    EXPECT_THROW(engine::Executor(model_of({value("x")}, {"y"}, {node("a", "Relu", {"nope"}, {"y"})}), registry_),
                 engine::GraphError);
    EXPECT_THROW(engine::Executor(model_of({value("x")}, {"never"}, {node("a", "Relu", {"x"}, {"y"})}), registry_),
                 engine::GraphError);
}

TEST_F(ExecutorTest, OperatorErrorNamesTheNode)
{
    const engine::Executor executor(
        model_of({value("a"), value("b")}, {"y"}, {node("bad_add", "Add", {"a", "b"}, {"y"})}), registry_);

    const std::string error = run_error(executor, {{"a", floats({1, 2}, {2})}, {"b", floats({1, 2, 3}, {3})}});

    EXPECT_NE(error.find("node 'bad_add' (Add)"), std::string::npos) << error;
    EXPECT_NE(error.find("cannot broadcast"), std::string::npos) << error;
}

// ---------------------------------------------------------
//  Constant
// ---------------------------------------------------------

TEST_F(ExecutorTest, ConstantFeedsReshape)
{
    engine::Node shape = node("shape", "Constant", {}, {"target"});
    shape.attrs.set("value_ints", Shape{-1});

    const engine::Executor executor(
        model_of({value("x")}, {"y"}, {node("reshape", "Reshape", {"x", "target"}, {"y"}), shape}), registry_);

    const engine::Tensor y = executor.run({{"x", floats({1, 2, 3, 4, 5, 6}, {2, 3})}}).at("y");

    // Listed after its consumer in the file, the Constant still runs first.
    EXPECT_EQ(executor.order(), (std::vector<std::size_t>{1, 0}));
    EXPECT_EQ(y.shape(), (Shape{6}));
}

TEST_F(ExecutorTest, ConstantForms)
{
    const engine::Op& constant = registry_.get("Constant");
    auto run_constant = [&](const std::string& name, engine::AttrValue v)
    {
        engine::Attributes attrs;
        attrs.set(name, std::move(v));
        return constant.run({}, attrs).front();
    };

    EXPECT_EQ(run_constant("value_float", 2.5f).shape(), (Shape{}));
    EXPECT_EQ(run_constant("value_int", std::int64_t{7}).data<std::int64_t>()[0], 7);
    EXPECT_EQ(run_constant("value_floats", std::vector<float>{1, 2, 3}).shape(), (Shape{3}));
    EXPECT_EQ(run_constant("value", floats({4, 5}, {2})).data<float>()[1], 5.0f);

    engine::Attributes none;
    EXPECT_THROW(constant.run({}, none), std::invalid_argument);

    engine::Attributes two;
    two.set("value_int", std::int64_t{1});
    two.set("value_float", 1.0f);
    EXPECT_THROW(constant.run({}, two), std::invalid_argument);

    // infer() carries the value, so a Reshape fed by a Constant can infer its shape.
    engine::Attributes ints;
    ints.set("value_ints", Shape{2, 3});
    const std::vector<engine::TensorSpec> spec = constant.infer({}, ints);
    ASSERT_TRUE(spec.front().value.has_value());
    EXPECT_EQ(spec.front().shape, (Shape{2}));
}

// ---------------------------------------------------------
//  MNIST MLP exported from PyTorch (tools/export_mnist_mlp.py)
// ---------------------------------------------------------

TEST_F(ExecutorTest, MnistMlpMatchesOnnxRuntime)
{
    const std::filesystem::path dir = kModelsDir / "mnist_mlp";
    if(!std::filesystem::exists(dir / "model.onnx"))
    {
        GTEST_SKIP() << "run tools/.venv/bin/python -I tools/export_mnist_mlp.py to generate " << dir;
    }

    const engine::Executor executor(engine::load_onnx(dir / "model.onnx"), registry_);
    const engine::Tensor x = engine::load_tensor(dir / "test_data_set_0" / "input_0.pb");
    const engine::Tensor expected = engine::load_tensor(dir / "test_data_set_0" / "output_0.pb");

    const engine::Tensor logits = executor.run({{"x", x}}).at("logits");

    ASSERT_EQ(logits.shape(), expected.shape());
    EXPECT_LT(max_abs_diff(logits, expected), 1e-4f);
    EXPECT_EQ(argmax_rows(logits), argmax_rows(expected));
}

// ---------------------------------------------------------
//  Pretrained CNNs exported from torchvision (tools/export_cnn.py)
// ---------------------------------------------------------

namespace
{
    std::vector<std::vector<std::int64_t>> top5_rows(const engine::Tensor& t)
    {
        std::vector<std::vector<std::int64_t>> result;
        const std::int64_t cols = t.shape()[1];
        for(std::int64_t r = 0; r < t.shape()[0]; r++)
        {
            const float* row = t.data<float>() + r * cols;
            std::vector<std::int64_t> index(static_cast<std::size_t>(cols));
            for(std::int64_t c = 0; c < cols; c++)
            {
                index[static_cast<std::size_t>(c)] = c;
            }
            std::partial_sort(index.begin(), index.begin() + 5, index.end(),
                              [row](std::int64_t a, std::int64_t b) { return row[a] > row[b]; });
            index.resize(5);
            result.push_back(index);
        }
        return result;
    }

    class CnnModelTest : public ExecutorTest, public ::testing::WithParamInterface<const char*> {};
}

TEST_P(CnnModelTest, MatchesOnnxRuntime)
{
    const std::filesystem::path dir = kModelsDir / GetParam();
    if(!std::filesystem::exists(dir / "model.onnx"))
    {
        GTEST_SKIP() << "run tools/.venv/bin/python -I tools/export_cnn.py " << GetParam() << " to generate " << dir;
    }

    // The batch-1 set keeps the debug-build test short; engine_cli check runs every set.
    const std::filesystem::path data = dir / "test_data_set_1";
    const engine::Executor executor(engine::load_onnx(dir / "model.onnx"), registry_);
    const engine::Tensor logits = executor.run({{"x", engine::load_tensor(data / "input_0.pb")}}).at("logits");
    const engine::Tensor expected = engine::load_tensor(data / "output_0.pb");

    ASSERT_EQ(logits.shape(), expected.shape());
    EXPECT_LT(max_abs_diff(logits, expected), 1e-4f);
    EXPECT_EQ(top5_rows(logits), top5_rows(expected));
}

INSTANTIATE_TEST_SUITE_P(Torchvision, CnnModelTest, ::testing::Values("resnet18", "mobilenet_v2"));

#include "graph/graph.hpp"
#include "loader/onnx_loader.hpp"
#include "ops/registry.hpp"

#include "onnx.pb.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace
{
    using Shape = std::vector<std::int64_t>;

    const std::filesystem::path kDataDir = ENGINE_TEST_DATA_DIR;

    // Builders for small in-memory models.

    onnx::ModelProto make_model(std::int64_t opset = 17)
    {
        onnx::ModelProto model;
        model.set_ir_version(8);
        model.set_producer_name("loader_test");
        onnx::OperatorSetIdProto* op = model.add_opset_import();
        op->set_domain("");
        op->set_version(opset);
        model.mutable_graph()->set_name("g");
        return model;
    }

    onnx::TensorProto* add_initializer(onnx::ModelProto& model, const std::string& name,
                                       int data_type, const Shape& dims)
    {
        onnx::TensorProto* t = model.mutable_graph()->add_initializer();
        t->set_name(name);
        t->set_data_type(data_type);
        for(std::int64_t d : dims)
        {
            t->add_dims(d);
        }
        return t;
    }

    onnx::NodeProto* add_node(onnx::ModelProto& model, const std::string& op_type,
                              const std::vector<std::string>& inputs,
                              const std::vector<std::string>& outputs)
    {
        onnx::NodeProto* node = model.mutable_graph()->add_node();
        node->set_op_type(op_type);
        for(const std::string& in : inputs)
        {
            node->add_input(in);
        }
        for(const std::string& out : outputs)
        {
            node->add_output(out);
        }
        return node;
    }

    void set_float_value(onnx::ValueInfoProto* v, const std::string& name)
    {
        v->set_name(name);
        v->mutable_type()->mutable_tensor_type()->set_elem_type(onnx::TensorProto::FLOAT);
    }

    engine::Model reload(const onnx::ModelProto& model)
    {
        return engine::parse_onnx(model.SerializeAsString());
    }

    template <typename T>
    std::string raw_bytes(const std::vector<T>& values)
    {
        std::string bytes(values.size() * sizeof(T), '\0');
        std::memcpy(bytes.data(), values.data(), bytes.size());
        return bytes;
    }

    template <typename T>
    std::vector<T> values_of(const engine::Tensor& t)
    {
        const T* p = t.data<T>();
        return std::vector<T>(p, p + t.numel());
    }
}

// ---------------------------------------------------------
//  The tiny MLP file (tests/data/tiny_mlp.txtpb, encoded at build time)
// ---------------------------------------------------------

TEST(OnnxLoaderTest, LoadsTinyMlpFile)
{
    const engine::Model model = engine::load_onnx(kDataDir / "tiny_mlp.onnx");

    EXPECT_EQ(model.ir_version, 8);
    EXPECT_EQ(model.producer_name, "inference-engine tests");
    EXPECT_EQ(model.default_opset(), 17);

    const engine::Graph& g = model.graph;
    EXPECT_EQ(g.name, "tiny_mlp");

    ASSERT_EQ(g.inputs.size(), 1u);
    EXPECT_EQ(g.inputs[0].name, "x");
    EXPECT_EQ(g.inputs[0].dtype, engine::DType::Float32);
    ASSERT_TRUE(g.inputs[0].shape.has_value());
    ASSERT_EQ(g.inputs[0].shape->size(), 2u);
    EXPECT_FALSE((*g.inputs[0].shape)[0].is_known());
    EXPECT_EQ((*g.inputs[0].shape)[0].param, "batch");
    EXPECT_EQ((*g.inputs[0].shape)[1].value, 4);

    ASSERT_EQ(g.outputs.size(), 1u);
    EXPECT_EQ(g.outputs[0].name, "probs");

    ASSERT_EQ(g.initializers.size(), 4u);
    const engine::Tensor& w1 = g.initializers.at("W1");
    EXPECT_EQ(w1.shape(), (Shape{4, 3}));
    EXPECT_EQ(values_of<float>(w1)[4], 0.5f);
    // B2 comes from raw_data.
    EXPECT_EQ(values_of<float>(g.initializers.at("B2")), (std::vector<float>{0.1f, -0.1f}));

    ASSERT_EQ(g.nodes.size(), 5u);
    const std::vector<std::string> ops{"MatMul", "Add", "Relu", "Gemm", "Softmax"};
    for(std::size_t i = 0; i < ops.size(); i++)
    {
        EXPECT_EQ(g.nodes[i].op_type, ops[i]);
        EXPECT_EQ(g.nodes[i].domain, "");
    }
    EXPECT_EQ(g.nodes[3].name, "fc2");
    EXPECT_EQ(g.nodes[3].inputs, (std::vector<std::string>{"h2", "W2", "B2"}));
    EXPECT_EQ(g.nodes[3].attrs.get<std::int64_t>("transB"), 1);
    EXPECT_EQ(g.nodes[4].attrs.get<std::int64_t>("axis"), -1);

    engine::OpRegistry registry;
    engine::register_builtin_ops(registry);
    EXPECT_TRUE(engine::check_model(model, registry).empty());
}

TEST(OnnxLoaderTest, MissingFileThrows)
{
    EXPECT_THROW(engine::load_onnx(kDataDir / "does_not_exist.onnx"), engine::OnnxLoadError);
}

TEST(OnnxLoaderTest, InvalidBytesThrow)
{
    EXPECT_THROW(engine::parse_onnx("this is not protobuf"), engine::OnnxLoadError);
    // An empty message parses as a ModelProto, but it has no graph.
    EXPECT_THROW(engine::parse_onnx(""), engine::OnnxLoadError);
}

// ---------------------------------------------------------
//  Initializers (TensorProto -> Tensor)
// ---------------------------------------------------------

TEST(OnnxLoaderTest, RawDataInitializers)
{
    onnx::ModelProto m = make_model();
    add_initializer(m, "f", onnx::TensorProto::FLOAT, {2, 2})
        ->set_raw_data(raw_bytes<float>({1.5f, -2.0f, 3.25f, 0.0f}));
    add_initializer(m, "i", onnx::TensorProto::INT64, {3})
        ->set_raw_data(raw_bytes<std::int64_t>({-1, 0, 1LL << 40}));

    const engine::Model model = reload(m);

    const engine::Tensor& f = model.graph.initializers.at("f");
    EXPECT_EQ(f.dtype(), engine::DType::Float32);
    EXPECT_EQ(f.shape(), (Shape{2, 2}));
    EXPECT_EQ(values_of<float>(f), (std::vector<float>{1.5f, -2.0f, 3.25f, 0.0f}));

    const engine::Tensor& i = model.graph.initializers.at("i");
    EXPECT_EQ(i.dtype(), engine::DType::Int64);
    EXPECT_EQ(values_of<std::int64_t>(i), (std::vector<std::int64_t>{-1, 0, 1LL << 40}));
}

TEST(OnnxLoaderTest, TypedDataInitializers)
{
    onnx::ModelProto m = make_model();
    onnx::TensorProto* shape = add_initializer(m, "shape", onnx::TensorProto::INT64, {2});
    shape->add_int64_data(-1);
    shape->add_int64_data(4);
    add_initializer(m, "scalar", onnx::TensorProto::FLOAT, {})->add_float_data(7.0f);

    const engine::Model model = reload(m);

    EXPECT_EQ(values_of<std::int64_t>(model.graph.initializers.at("shape")), (std::vector<std::int64_t>{-1, 4}));
    const engine::Tensor& scalar = model.graph.initializers.at("scalar");
    EXPECT_EQ(scalar.shape(), (Shape{}));
    EXPECT_EQ(values_of<float>(scalar), (std::vector<float>{7.0f}));
}

TEST(OnnxLoaderTest, EmptyInitializerNeedsNoData)
{
    onnx::ModelProto m = make_model();
    add_initializer(m, "empty", onnx::TensorProto::FLOAT, {0, 3});

    EXPECT_EQ(reload(m).graph.initializers.at("empty").numel(), 0);
}

TEST(OnnxLoaderTest, InitializerSizeMismatchThrows)
{
    onnx::ModelProto raw = make_model();
    add_initializer(raw, "w", onnx::TensorProto::FLOAT, {3})->set_raw_data(raw_bytes<float>({1, 2}));
    EXPECT_THROW(reload(raw), engine::OnnxLoadError);

    onnx::ModelProto typed = make_model();
    add_initializer(typed, "w", onnx::TensorProto::FLOAT, {2})->add_float_data(1.0f);
    EXPECT_THROW(reload(typed), engine::OnnxLoadError);

    onnx::ModelProto missing = make_model();
    add_initializer(missing, "w", onnx::TensorProto::FLOAT, {2});
    EXPECT_THROW(reload(missing), engine::OnnxLoadError);
}

TEST(OnnxLoaderTest, UnsupportedTensorsThrowWithTheirName)
{
    onnx::ModelProto m = make_model();
    add_initializer(m, "weights_fp64", onnx::TensorProto::DOUBLE, {1})->add_double_data(1.0);

    try
    {
        reload(m);
        FAIL() << "expected OnnxLoadError";
    }
    catch(const engine::OnnxLoadError& e)
    {
        const std::string message = e.what();
        EXPECT_NE(message.find("weights_fp64"), std::string::npos) << message;
        EXPECT_NE(message.find("DOUBLE"), std::string::npos) << message;
    }

    onnx::ModelProto external = make_model();
    add_initializer(external, "big", onnx::TensorProto::FLOAT, {1})
        ->set_data_location(onnx::TensorProto::EXTERNAL);
    EXPECT_THROW(reload(external), engine::OnnxLoadError);
}

// ---------------------------------------------------------
//  Graph inputs, nodes and attributes
// ---------------------------------------------------------

TEST(OnnxLoaderTest, InitializersListedAsInputsAreDropped)
{
    // Before IR version 4 every initializer was also a graph input.
    onnx::ModelProto m = make_model();
    add_initializer(m, "W", onnx::TensorProto::FLOAT, {1})->add_float_data(1.0f);
    set_float_value(m.mutable_graph()->add_input(), "x");
    set_float_value(m.mutable_graph()->add_input(), "W");

    const engine::Model model = reload(m);

    ASSERT_EQ(model.graph.inputs.size(), 1u);
    EXPECT_EQ(model.graph.inputs[0].name, "x");
    // No shape in the file: the rank is unknown, which is not the same as a scalar.
    EXPECT_FALSE(model.graph.inputs[0].shape.has_value());
}

TEST(OnnxLoaderTest, AiOnnxDomainIsTheDefaultDomain)
{
    onnx::ModelProto m = make_model();
    m.mutable_opset_import(0)->set_domain("ai.onnx");
    add_node(m, "Relu", {"x"}, {"y"})->set_domain("ai.onnx");

    const engine::Model model = reload(m);

    EXPECT_EQ(model.default_opset(), 17);
    EXPECT_EQ(model.graph.nodes[0].domain, "");
}

TEST(OnnxLoaderTest, AttributeKinds)
{
    onnx::ModelProto m = make_model();
    onnx::NodeProto* node = add_node(m, "Constant", {}, {"c"});

    auto add_attr = [&](const std::string& name, onnx::AttributeProto::AttributeType type)
    {
        onnx::AttributeProto* a = node->add_attribute();
        a->set_name(name);
        a->set_type(type);
        return a;
    };
    add_attr("f", onnx::AttributeProto::FLOAT)->set_f(0.5f);
    add_attr("i", onnx::AttributeProto::INT)->set_i(-3);
    add_attr("s", onnx::AttributeProto::STRING)->set_s("NOTSET");
    onnx::AttributeProto* ints = add_attr("ints", onnx::AttributeProto::INTS);
    ints->add_ints(1);
    ints->add_ints(0);
    onnx::AttributeProto* floats = add_attr("floats", onnx::AttributeProto::FLOATS);
    floats->add_floats(1.0f);
    onnx::TensorProto* value = add_attr("value", onnx::AttributeProto::TENSOR)->mutable_t();
    value->set_data_type(onnx::TensorProto::INT64);
    value->add_dims(2);
    value->add_int64_data(3);
    value->add_int64_data(4);

    // Keep the Model alive: a reference into reload(m)'s temporary would dangle.
    const engine::Model model = reload(m);
    const engine::Attributes& attrs = model.graph.nodes.at(0).attrs;

    EXPECT_EQ(attrs.get<float>("f"), 0.5f);
    EXPECT_EQ(attrs.get<std::int64_t>("i"), -3);
    EXPECT_EQ(attrs.get<std::string>("s"), "NOTSET");
    EXPECT_EQ(attrs.get<Shape>("ints"), (Shape{1, 0}));
    EXPECT_EQ(attrs.get<std::vector<float>>("floats"), (std::vector<float>{1.0f}));
    EXPECT_EQ(values_of<std::int64_t>(attrs.get<engine::Tensor>("value")), (std::vector<std::int64_t>{3, 4}));
}

TEST(OnnxLoaderTest, UnsupportedAttributeKindThrows)
{
    onnx::ModelProto m = make_model();
    onnx::NodeProto* node = add_node(m, "If", {"cond"}, {"y"});
    node->set_name("branch");
    onnx::AttributeProto* a = node->add_attribute();
    a->set_name("then_branch");
    a->set_type(onnx::AttributeProto::GRAPH);

    try
    {
        reload(m);
        FAIL() << "expected OnnxLoadError";
    }
    catch(const engine::OnnxLoadError& e)
    {
        const std::string message = e.what();
        EXPECT_NE(message.find("branch"), std::string::npos) << message;
        EXPECT_NE(message.find("then_branch"), std::string::npos) << message;
    }
}

// ---------------------------------------------------------
//  check_model
// ---------------------------------------------------------

class CheckModelTest : public ::testing::Test
{
    protected:
        CheckModelTest() { engine::register_builtin_ops(registry_); }

        std::vector<std::string> problems(const onnx::ModelProto& m) const
        {
            return engine::check_model(reload(m), registry_);
        }

        engine::OpRegistry registry_;
};

TEST_F(CheckModelTest, SupportedModelHasNoProblems)
{
    onnx::ModelProto m = make_model(13);
    add_node(m, "Relu", {"x"}, {"y"});

    EXPECT_TRUE(problems(m).empty());
}

TEST_F(CheckModelTest, OldOrMissingOpsetIsReported)
{
    onnx::ModelProto old = make_model(11);
    ASSERT_EQ(problems(old).size(), 1u);
    EXPECT_NE(problems(old)[0].find("opset 11"), std::string::npos);

    onnx::ModelProto none = make_model();
    none.clear_opset_import();
    EXPECT_EQ(problems(none).size(), 1u);
}

TEST_F(CheckModelTest, UnsupportedOperatorsAreCountedOnce)
{
    onnx::ModelProto m = make_model();
    add_node(m, "Conv", {"x", "w"}, {"a"});
    add_node(m, "Conv", {"a", "w"}, {"b"});
    add_node(m, "Relu", {"b"}, {"c"});
    add_node(m, "FusedGemm", {"c"}, {"d"})->set_domain("com.microsoft");

    const std::vector<std::string> found = problems(m);

    ASSERT_EQ(found.size(), 2u);
    EXPECT_EQ(found[0], "unsupported operator Conv (2 nodes)");
    EXPECT_EQ(found[1], "unsupported operator com.microsoft::FusedGemm (1 node)");
}

#include "loader/onnx_loader.hpp"

#include <algorithm>
#include <bit>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

// The only place in the engine that sees protobuf types.
#include "onnx.pb.h"

namespace engine
{
    namespace
    {
        // ONNX stores raw_data little-endian; copying it straight into memory is
        // only correct on a little-endian host (x86-64 and arm64 both are).
        static_assert(std::endian::native == std::endian::little,
                      "the ONNX loader assumes a little-endian host");

        std::string quoted(const std::string& name)
        {
            return "'" + name + "'";
        }

        DType dtype_from_onnx(std::int32_t type, const std::string& what)
        {
            switch(type)
            {
                case onnx::TensorProto::FLOAT:
                    return DType::Float32;
                case onnx::TensorProto::INT64:
                    return DType::Int64;
                default:
                    break;
            }

            std::string type_name = onnx::TensorProto::DataType_IsValid(type)
                                        ? onnx::TensorProto::DataType_Name(type)
                                        : "#" + std::to_string(type);
            throw OnnxLoadError(what + ": unsupported data type " + type_name +
                                " (supported: FLOAT, INT64)");
        }

        template <typename T>
        void fill_from_raw(Tensor& t, const std::string& raw, const std::string& what)
        {
            if(raw.size() != t.nbytes())
            {
                throw OnnxLoadError(what + ": raw_data has " + std::to_string(raw.size()) +
                                    " bytes, expected " + std::to_string(t.nbytes()));
            }
            if(t.nbytes() > 0)
            {
                std::memcpy(t.data<T>(), raw.data(), t.nbytes());
            }
        }

        template <typename T, typename Repeated>
        void fill_from_typed(Tensor& t, const Repeated& values, const std::string& what)
        {
            if(static_cast<std::int64_t>(values.size()) != t.numel())
            {
                throw OnnxLoadError(what + ": has " + std::to_string(values.size()) +
                                    " values, expected " + std::to_string(t.numel()));
            }
            std::copy(values.begin(), values.end(), t.data<T>());
        }

        // A TensorProto holds its data in one of two ways: raw_data (packed
        // little-endian bytes, what exporters normally write) or a typed repeated
        // field (float_data, int64_data, ...). Both are handled.
        Tensor tensor_from_proto(const onnx::TensorProto& proto, const std::string& what)
        {
            if(proto.data_location() == onnx::TensorProto::EXTERNAL)
            {
                throw OnnxLoadError(what + ": external data is not supported");
            }
            if(proto.has_segment())
            {
                throw OnnxLoadError(what + ": segmented tensors are not supported");
            }

            const DType dtype = dtype_from_onnx(proto.data_type(), what);

            std::vector<std::int64_t> shape(proto.dims().begin(), proto.dims().end());
            for(std::int64_t dim : shape)
            {
                if(dim < 0)
                {
                    throw OnnxLoadError(what + ": negative dimension " + std::to_string(dim));
                }
            }

            Tensor t = Tensor::empty(std::move(shape), dtype);
            switch(dtype)
            {
                case DType::Float32:
                    if(proto.has_raw_data())
                    {
                        fill_from_raw<float>(t, proto.raw_data(), what);
                    }
                    else
                    {
                        fill_from_typed<float>(t, proto.float_data(), what);
                    }
                    break;
                case DType::Int64:
                    if(proto.has_raw_data())
                    {
                        fill_from_raw<std::int64_t>(t, proto.raw_data(), what);
                    }
                    else
                    {
                        fill_from_typed<std::int64_t>(t, proto.int64_data(), what);
                    }
                    break;
            }
            return t;
        }

        AttrValue attr_from_proto(const onnx::AttributeProto& attr, const std::string& what)
        {
            switch(attr.type())
            {
                case onnx::AttributeProto::FLOAT:
                    return attr.f();
                case onnx::AttributeProto::INT:
                    return attr.i();
                case onnx::AttributeProto::STRING:
                    return std::string(attr.s());
                case onnx::AttributeProto::INTS:
                    return std::vector<std::int64_t>(attr.ints().begin(), attr.ints().end());
                case onnx::AttributeProto::FLOATS:
                    return std::vector<float>(attr.floats().begin(), attr.floats().end());
                case onnx::AttributeProto::TENSOR:
                    return tensor_from_proto(attr.t(), what);
                default:
                    break;
            }
            throw OnnxLoadError(what + ": unsupported attribute type " +
                                onnx::AttributeProto::AttributeType_Name(attr.type()));
        }

        // "" and "ai.onnx" both name the default operator set.
        std::string normalize_domain(const std::string& domain)
        {
            return domain == "ai.onnx" ? std::string() : domain;
        }

        ValueInfo value_info_from_proto(const onnx::ValueInfoProto& proto)
        {
            const std::string what = "value " + quoted(proto.name());
            if(!proto.type().has_tensor_type())
            {
                throw OnnxLoadError(what + ": only tensor types are supported");
            }

            const onnx::TypeProto::Tensor& tensor_type = proto.type().tensor_type();
            ValueInfo info{proto.name(), dtype_from_onnx(tensor_type.elem_type(), what), std::nullopt};

            if(tensor_type.has_shape())
            {
                std::vector<Dim> dims;
                for(const onnx::TensorShapeProto::Dimension& d : tensor_type.shape().dim())
                {
                    Dim dim;
                    if(d.has_dim_value())
                    {
                        dim.value = d.dim_value();
                    }
                    else if(d.has_dim_param())
                    {
                        dim.param = d.dim_param();
                    }
                    dims.push_back(std::move(dim));
                }
                info.shape = std::move(dims);
            }
            return info;
        }

        Node node_from_proto(const onnx::NodeProto& proto, int index)
        {
            Node node;
            node.name = proto.name();
            node.op_type = proto.op_type();
            node.domain = normalize_domain(proto.domain());
            node.inputs.assign(proto.input().begin(), proto.input().end());
            node.outputs.assign(proto.output().begin(), proto.output().end());

            const std::string label = proto.name().empty()
                                          ? proto.op_type() + " node #" + std::to_string(index)
                                          : "node " + quoted(proto.name());
            for(const onnx::AttributeProto& attr : proto.attribute())
            {
                node.attrs.set(attr.name(), attr_from_proto(attr, label + " attribute " + quoted(attr.name())));
            }
            return node;
        }

        Model model_from_proto(const onnx::ModelProto& proto)
        {
            if(!proto.has_graph())
            {
                throw OnnxLoadError("the model has no graph");
            }

            Model model;
            model.ir_version = proto.ir_version();
            model.producer_name = proto.producer_name();
            model.producer_version = proto.producer_version();
            for(const onnx::OperatorSetIdProto& opset : proto.opset_import())
            {
                model.opset_imports[normalize_domain(opset.domain())] = opset.version();
            }

            const onnx::GraphProto& g = proto.graph();
            Graph& graph = model.graph;
            graph.name = g.name();

            for(const onnx::TensorProto& init : g.initializer())
            {
                graph.initializers.insert_or_assign(init.name(),
                                                    tensor_from_proto(init, "initializer " + quoted(init.name())));
            }

            // Before IR version 4 every initializer also had to be listed as a graph
            // input. Those are weights, not inputs the caller provides, so drop them.
            for(const onnx::ValueInfoProto& input : g.input())
            {
                if(graph.initializers.find(input.name()) == graph.initializers.end())
                {
                    graph.inputs.push_back(value_info_from_proto(input));
                }
            }
            for(const onnx::ValueInfoProto& output : g.output())
            {
                graph.outputs.push_back(value_info_from_proto(output));
            }

            graph.nodes.reserve(static_cast<std::size_t>(g.node_size()));
            for(int i = 0; i < g.node_size(); i++)
            {
                graph.nodes.push_back(node_from_proto(g.node(i), i));
            }
            return model;
        }
    }

    namespace
    {
        // protobuf messages are limited to 2 GiB; bigger models keep their weights
        // in external data files, which the loader does not support.
        int checked_size(std::string_view bytes)
        {
            if(bytes.size() > static_cast<std::size_t>(INT_MAX))
            {
                throw OnnxLoadError("the input is larger than 2 GiB");
            }
            return static_cast<int>(bytes.size());
        }

        std::string read_file(const std::filesystem::path& path)
        {
            std::ifstream file(path, std::ios::binary);
            if(!file)
            {
                throw OnnxLoadError("cannot open " + path.string());
            }

            std::string bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
            if(file.bad())
            {
                throw OnnxLoadError("cannot read " + path.string());
            }
            return bytes;
        }

        // Runs parse(bytes) and prefixes any OnnxLoadError with the file name.
        template <typename Parse>
        auto parse_file(const std::filesystem::path& path, Parse parse)
        {
            const std::string bytes = read_file(path);
            try
            {
                return parse(bytes);
            }
            catch(const OnnxLoadError& e)
            {
                throw OnnxLoadError(path.string() + ": " + e.what());
            }
        }
    }

    Model parse_onnx(std::string_view bytes)
    {
        onnx::ModelProto proto;
        if(!proto.ParseFromArray(bytes.data(), checked_size(bytes)))
        {
            throw OnnxLoadError("not a valid ONNX model (protobuf parsing failed)");
        }
        return model_from_proto(proto);
    }

    Model load_onnx(const std::filesystem::path& path)
    {
        return parse_file(path, [](std::string_view bytes) { return parse_onnx(bytes); });
    }

    Tensor parse_tensor(std::string_view bytes)
    {
        onnx::TensorProto proto;
        if(!proto.ParseFromArray(bytes.data(), checked_size(bytes)))
        {
            throw OnnxLoadError("not a valid TensorProto (protobuf parsing failed)");
        }
        return tensor_from_proto(proto, "tensor " + quoted(proto.name()));
    }

    Tensor load_tensor(const std::filesystem::path& path)
    {
        return parse_file(path, [](std::string_view bytes) { return parse_tensor(bytes); });
    }
}

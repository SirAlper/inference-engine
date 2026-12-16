#pragma once

#include <filesystem>
#include <stdexcept>
#include <string_view>

#include "graph/graph.hpp"

namespace engine
{
    // Thrown when a file cannot be read, is not a valid ONNX model, or uses
    // something the loader does not handle (a data type, external data, an
    // attribute kind). The message names the tensor, node or attribute involved.
    class OnnxLoadError : public std::runtime_error
    {
        public:
            using std::runtime_error::runtime_error;
    };

    // Reads and converts an .onnx file. Loading only parses: whether every
    // operator can run is a separate question, answered by check_model().
    Model load_onnx(const std::filesystem::path& path);

    // Same, from the serialized ModelProto bytes.
    Model parse_onnx(std::string_view bytes);

    // Reads one serialized TensorProto, as stored in ONNX test data
    // (test_data_set_N/input_0.pb, output_0.pb, ...).
    Tensor load_tensor(const std::filesystem::path& path);
    Tensor parse_tensor(std::string_view bytes);
}

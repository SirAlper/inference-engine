# ---------------------------------------------------------
#  onnx_proto: C++ code generated from onnx.proto
# ---------------------------------------------------------
# onnx.proto is copied unchanged from https://github.com/onnx/onnx (tag v1.23.2,
# Apache-2.0). The generated onnx.pb.h / onnx.pb.cc go to the build directory
# and are never committed.
add_library(onnx_proto STATIC)

protobuf_generate(
    TARGET         onnx_proto
    LANGUAGE       cpp
    PROTOS         ${CMAKE_CURRENT_SOURCE_DIR}/onnx.proto
    IMPORT_DIRS    ${CMAKE_CURRENT_SOURCE_DIR}
    PROTOC_OUT_DIR ${CMAKE_CURRENT_BINARY_DIR})

# Generated headers are included as "onnx.pb.h".
target_include_directories(onnx_proto PUBLIC ${CMAKE_CURRENT_BINARY_DIR})

# PUBLIC: onnx.pb.h includes protobuf headers. No engine_warnings here:
# generated code is not ours to fix.
target_link_libraries(onnx_proto PUBLIC protobuf::libprotobuf)

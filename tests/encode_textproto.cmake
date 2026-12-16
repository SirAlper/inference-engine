# Turns a text-format protobuf message (.txtpb) into its binary encoding, e.g. a
# ModelProto into an .onnx file or a TensorProto into a test-data .pb file.
# Run with: cmake -DPROTOC=... -DPROTO_DIR=... -DMESSAGE=onnx.ModelProto -DINPUT=... -DOUTPUT=...
#                 -P encode_textproto.cmake
# execute_process handles stdin/stdout redirection the same way on every platform,
# which a shell "<" / ">" in add_custom_command does not.
execute_process(
    COMMAND "${PROTOC}" "--proto_path=${PROTO_DIR}" "--encode=${MESSAGE}" "${PROTO_DIR}/onnx.proto"
    INPUT_FILE  "${INPUT}"
    OUTPUT_FILE "${OUTPUT}"
    RESULT_VARIABLE result
    ERROR_VARIABLE  error)

if(NOT result EQUAL 0)
    file(REMOVE "${OUTPUT}")
    message(FATAL_ERROR "protoc --encode failed for ${INPUT}: ${error}")
endif()

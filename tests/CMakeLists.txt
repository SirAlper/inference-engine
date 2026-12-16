find_package(GTest CONFIG REQUIRED)
include(GoogleTest)

add_executable(engine_tests
    storage_test.cpp
    dtype_test.cpp
    tensor_test.cpp
    ops_core_test.cpp
    elementwise_test.cpp
    matmul_test.cpp
    shape_ops_test.cpp
    softmax_test.cpp
)

target_link_libraries(engine_tests PRIVATE engine_core engine_warnings GTest::gtest_main)

gtest_discover_tests(engine_tests)

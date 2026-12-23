cmake_minimum_required(VERSION 3.16)

project(CacheSenseIR LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(gemm STATIC
    src/gemm.cpp
    src/gemm_typed.cpp
    src/convolution.cpp
)
target_include_directories(gemm PUBLIC include)
set_target_properties(gemm PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(cachesense_gemm SHARED src/gemm_c_api.cpp)
target_link_libraries(cachesense_gemm PRIVATE gemm)
target_include_directories(cachesense_gemm PUBLIC include)
target_compile_definitions(cachesense_gemm PRIVATE CACHESENSE_GEMM_BUILD)
set_target_properties(cachesense_gemm PROPERTIES
    OUTPUT_NAME cachesense_gemm
)
if(WIN32)
    set_target_properties(cachesense_gemm PROPERTIES PREFIX "")
endif()

add_executable(cachesense src/main.cpp)
target_link_libraries(cachesense PRIVATE gemm)

add_executable(gemm_benchmark benchmarks/gemm_benchmark.cpp)
target_link_libraries(gemm_benchmark PRIVATE gemm)

add_library(cachesense_profiling STATIC
    src/profiling/benchmark_profiler.cpp
    src/profiling/convolution_benchmark.cpp
    src/profiling/hardware_counters.cpp
    src/profiling/performance_regression.cpp
)
target_include_directories(cachesense_profiling PUBLIC include)
target_link_libraries(cachesense_profiling PUBLIC gemm)
target_compile_definitions(cachesense_profiling PRIVATE
    CACHESENSE_BUILD_TYPE="$<CONFIG>"
)

add_library(cachesense_ir STATIC
    src/ir/tensor_descriptor.cpp
    src/ir/shape_inference.cpp
    src/ir/graph.cpp
    src/ir/kernel_selection.cpp
    src/ir/lowering.cpp
    src/ir/tile_optimizer.cpp
    src/ir/autotuner.cpp
)
target_include_directories(cachesense_ir PUBLIC include)
target_link_libraries(cachesense_ir PUBLIC gemm cachesense_profiling)

enable_testing()
add_executable(ir_core_tests tests/ir_core_tests.cpp)
target_link_libraries(ir_core_tests PRIVATE cachesense_ir)
add_test(NAME ir_core_tests COMMAND ir_core_tests)

add_executable(ir_lowering_tests tests/ir_lowering_tests.cpp)
target_link_libraries(ir_lowering_tests PRIVATE cachesense_ir)
add_test(NAME ir_lowering_tests COMMAND ir_lowering_tests)

add_executable(tile_optimizer_tests tests/tile_optimizer_tests.cpp)
target_link_libraries(tile_optimizer_tests PRIVATE cachesense_ir)
add_test(NAME tile_optimizer_tests COMMAND tile_optimizer_tests)

add_executable(autotuner_tests tests/autotuner_tests.cpp)
target_link_libraries(autotuner_tests PRIVATE cachesense_ir)
add_test(NAME autotuner_tests COMMAND autotuner_tests)

add_executable(typed_gemm_tests tests/typed_gemm_tests.cpp)
target_link_libraries(typed_gemm_tests PRIVATE cachesense_ir)
add_test(NAME typed_gemm_tests COMMAND typed_gemm_tests)

add_executable(convolution_tests tests/convolution_tests.cpp)
target_link_libraries(convolution_tests PRIVATE cachesense_ir)
add_test(NAME convolution_tests COMMAND convolution_tests)

add_executable(c_api_tests tests/c_api_tests.cpp)
target_link_libraries(c_api_tests PRIVATE cachesense_gemm)
add_test(NAME c_api_tests COMMAND c_api_tests)

add_executable(tile_optimizer_benchmark benchmarks/tile_optimizer_benchmark.cpp)
target_link_libraries(tile_optimizer_benchmark PRIVATE cachesense_ir)
add_executable(autotuner_benchmark benchmarks/autotuner_benchmark.cpp)
target_link_libraries(autotuner_benchmark PRIVATE cachesense_ir)

add_executable(profiling_benchmark benchmarks/profiling_benchmark.cpp)
target_link_libraries(profiling_benchmark PRIVATE cachesense_profiling)

add_executable(profiling_tests tests/profiling_tests.cpp)
target_link_libraries(profiling_tests PRIVATE cachesense_profiling)
add_test(NAME profiling_tests COMMAND profiling_tests)

add_executable(convolution_benchmark benchmarks/convolution_benchmark.cpp)
target_link_libraries(convolution_benchmark PRIVATE cachesense_profiling)

add_executable(convolution_benchmark_tests tests/convolution_benchmark_tests.cpp)
target_link_libraries(convolution_benchmark_tests PRIVATE cachesense_profiling)
add_test(NAME convolution_benchmark_tests COMMAND convolution_benchmark_tests)

add_executable(hardware_counter_tests tests/hardware_counter_tests.cpp)
target_link_libraries(hardware_counter_tests PRIVATE cachesense_profiling)
add_test(NAME hardware_counter_tests COMMAND hardware_counter_tests)

add_executable(performance_regression benchmarks/performance_regression.cpp)
target_link_libraries(performance_regression PRIVATE cachesense_profiling)

add_executable(performance_regression_tests tests/performance_regression_tests.cpp)
target_link_libraries(performance_regression_tests PRIVATE cachesense_profiling)
add_test(NAME performance_regression_tests COMMAND performance_regression_tests)

add_test(
    NAME performance_regression_cli_tests
    COMMAND ${CMAKE_COMMAND}
        "-DCLI=$<TARGET_FILE:performance_regression>"
        "-DGEMM_BENCHMARK=$<TARGET_FILE:profiling_benchmark>"
        "-DCONV_BENCHMARK=$<TARGET_FILE:convolution_benchmark>"
        "-DTEST_ROOT=${CMAKE_CURRENT_BINARY_DIR}/ci_cli_test_outputs"
        -P
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/performance_regression_cli_tests.cmake"
)

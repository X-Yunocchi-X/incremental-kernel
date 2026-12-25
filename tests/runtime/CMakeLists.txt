cmake_minimum_required(VERSION 3.16)
project(ik_runtime_tests LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_executable(ik_test_runtime_primitives test_runtime_primitives.cpp)
target_include_directories(ik_test_runtime_primitives PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/../.."
    "${CMAKE_CURRENT_SOURCE_DIR}"
)

add_executable(ik_test_w_comp_kernel test_w_comp_kernel.cpp)
target_include_directories(ik_test_w_comp_kernel PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/../.."
    "${CMAKE_CURRENT_SOURCE_DIR}"
)

if(MSVC)
    target_compile_options(ik_test_runtime_primitives PRIVATE /O2 /arch:AVX2 /W4 /EHsc /utf-8)
    target_compile_definitions(ik_test_runtime_primitives PRIVATE NOMINMAX)
    target_compile_options(ik_test_w_comp_kernel PRIVATE /O2 /arch:AVX2 /W4 /EHsc /utf-8)
    target_compile_definitions(ik_test_w_comp_kernel PRIVATE NOMINMAX)
else()
    target_compile_options(ik_test_runtime_primitives PRIVATE -O3 -march=native -Wall -Wextra)
    target_compile_options(ik_test_w_comp_kernel PRIVATE -O3 -march=native -Wall -Wextra)
endif()

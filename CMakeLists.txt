cmake_minimum_required(VERSION 3.16)
project(ZeroDepLinAlg VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(linalg_core STATIC
    src/Matrix.cpp
    src/Solver.cpp
)

target_include_directories(linalg_core PUBLIC include)

if(MSVC)
    target_compile_options(linalg_core PRIVATE /W4 $<$<CONFIG:Release>:/O2>)
else()
    target_compile_options(linalg_core PRIVATE -Wall -Wextra -Wpedantic $<$<CONFIG:Release>:-O3>)
endif()

add_executable(run_tests tests/test_linalg.cpp)
target_link_libraries(run_tests PRIVATE linalg_core)

add_executable(run_benchmarks benchmarks/bench_solver.cpp)
target_link_libraries(run_benchmarks PRIVATE linalg_core)

enable_testing()
add_test(NAME LinearAlgebraTests COMMAND run_tests)
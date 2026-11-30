# Separate build for the CUDA-Q ("qaoa") module: it must be compiled by nvq++, which the
# main GCC/NASM build (../../CMakeLists.txt) does not use, so this is its own CMake project
# rather than an add_subdirectory(). Driven by scripts/build_native.sh; by hand:
#   cmake -S src/qaoa -B build-cudaq -DCMAKE_CXX_COMPILER=nvq++ -DPython_EXECUTABLE=<venv>/bin/python3
#   cmake --build build-cudaq --parallel 1
# By hand it needs paths without spaces (nvq++ splits them; build_native.sh works around
# this), and one job at a time (nvq++ writes each object into the build folder first, so
# parallel jobs take each other's). See docs/setup/cuda-q.md for installing nvq++.
cmake_minimum_required(VERSION 3.22)
project(ad_combo_cudaq LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# GPU state-vector simulator (cuStateVec). Use qpp-cpu to build without a GPU.
set(AD_CUDAQ_TARGET "nvidia" CACHE STRING "CUDA-Q target for module_3_qaoa")

# No find_package(CUDAQ): nvq++ is the compiler and links the CUDA-Q runtime itself.
find_package(Python 3.11 COMPONENTS Interpreter Development.Module REQUIRED)
execute_process(COMMAND "${Python_EXECUTABLE}" -c "import pybind11; print(pybind11.get_cmake_dir())"
                OUTPUT_VARIABLE pybind11_DIR OUTPUT_STRIP_TRAILING_WHITESPACE)
find_package(pybind11 CONFIG REQUIRED)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)  # for clangd

# Sources follow the repo layout: pipeline in src/qaoa/, headers in include/qaoa/, the
# pybind11 binding next to the others in src/, and the math test in tests/.
get_filename_component(AD_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)

# The QAOA pipeline (include/qaoa/*.hpp): problem -> encoding -> ansatz ->
# optimizer -> decoder -> solver, plus the Sub-QUBO decomposition layer.
set(AD_QAOA_SOURCES problem.cpp encoding.cpp ansatz.cpp optimizer.cpp decoder.cpp solver.cpp
                    decomposition.cpp)

pybind11_add_module(module_3_qaoa ${AD_ROOT}/src/module_3_qaoa.cpp ${AD_QAOA_SOURCES})
target_include_directories(module_3_qaoa PRIVATE ${AD_ROOT}/include)
target_compile_definitions(module_3_qaoa PRIVATE AD_CUDAQ_TARGET="${AD_CUDAQ_TARGET}")
target_compile_options(module_3_qaoa PRIVATE --target ${AD_CUDAQ_TARGET})
target_link_options(module_3_qaoa PRIVATE --target ${AD_CUDAQ_TARGET})

# Math tests (QUBO / Ising / penalty bound / restrict / INTERP / decoder), no GPU needed:
#   ctest --test-dir build-cudaq
enable_testing()
add_executable(qaoa_math_test ${AD_ROOT}/tests/qaoa_math_test.cpp ${AD_QAOA_SOURCES})
target_include_directories(qaoa_math_test PRIVATE ${AD_ROOT}/include)
target_compile_options(qaoa_math_test PRIVATE --target qpp-cpu)
target_link_options(qaoa_math_test PRIVATE --target qpp-cpu)
add_test(NAME qaoa_math_test COMMAND qaoa_math_test)

# Python loads extensions with RTLD_LOCAL, but CUDA-Q finds its platform and simulator
# plugins by looking up getQuantumPlatform/getCircuitSimulator in the global symbol
# table. So module_interface.py first loads the libraries listed in this sidecar file
# with RTLD_GLOBAL, then imports the module. The simulator library follows the target.
if(AD_CUDAQ_TARGET STREQUAL "nvidia")
  set(_ad_simulator nvqir-custatevec-fp32)
elseif(AD_CUDAQ_TARGET STREQUAL "qpp-cpu")
  set(_ad_simulator nvqir-qpp)
else()
  message(FATAL_ERROR "AD_CUDAQ_TARGET must be nvidia or qpp-cpu (got ${AD_CUDAQ_TARGET})")
endif()
get_filename_component(_ad_cudaq_bin "${CMAKE_CXX_COMPILER}" DIRECTORY)
get_filename_component(_ad_cudaq_lib "${_ad_cudaq_bin}/../lib" ABSOLUTE)
file(GENERATE OUTPUT "$<TARGET_FILE_DIR:module_3_qaoa>/module_3_qaoa.preload"
     CONTENT "${_ad_cudaq_lib}/libcudaq-platform-default.so\n${_ad_cudaq_lib}/lib${_ad_simulator}.so\n")

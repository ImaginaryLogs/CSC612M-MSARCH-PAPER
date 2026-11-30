cmake_minimum_required(VERSION 3.15)
project(ad_combo_native LANGUAGES C CXX)

set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(AD_BUILD_PYTHON "Build the pybind11 extension modules (needs Python and pybind11)" ON)

# sa_scalar: scalar simulated annealing, plain C (src/sa_scalar.c), plus its standalone
# test (tests/sa_scalar_test.c, no Python needed: run `ctest`).
# -O2 -fno-tree-vectorize keeps the compiler from quietly vectorizing the scalar baseline
# that the AVX2 version is timed against (paper decision D4).
enable_testing()

# sa_mem: counts the heap memory the C annealers hold (include/sa_mem.h), for the
# evaluation's peak-memory figures. ad_track_allocations() force-includes
# src/sa_mem_hooks.h into a target's C sources, which routes their malloc/free through it
# without editing them.
add_library(sa_mem STATIC src/sa_mem.c)
target_include_directories(sa_mem PUBLIC include)
set_target_properties(sa_mem PROPERTIES POSITION_INDEPENDENT_CODE ON)
function(ad_track_allocations target)
  set(hooks "${CMAKE_CURRENT_SOURCE_DIR}/src/sa_mem_hooks.h")
  target_compile_options(${target} PRIVATE
    "$<$<AND:$<COMPILE_LANGUAGE:C>,$<C_COMPILER_ID:MSVC>>:/FI${hooks}>"
    "$<$<AND:$<COMPILE_LANGUAGE:C>,$<C_COMPILER_ID:GNU,Clang>>:SHELL:-include \"${hooks}\">")
  target_link_libraries(${target} PUBLIC sa_mem)
endfunction()

function(add_sa_scalar target)
  add_library(${target} STATIC src/sa_scalar.c)
  target_include_directories(${target} PUBLIC include)
  set_target_properties(${target} PROPERTIES POSITION_INDEPENDENT_CODE ON)
  if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(${target} PRIVATE -O2 -fno-tree-vectorize -Wall -Wextra)
  endif()
  if(NOT WIN32)
    target_link_libraries(${target} PUBLIC m)
  endif()
  ad_track_allocations(${target})

  add_executable(${target}_test tests/sa_scalar_test.c)
  target_link_libraries(${target}_test PRIVATE ${target})
  add_test(NAME ${target}_test COMMAND ${target}_test)
endfunction()

add_sa_scalar(sa_scalar)

# The same core with the drift check compiled in (paper test T9): every 10,000 accepted
# swaps it rebuilds g and E from scratch and aborts if the running values have drifted.
add_sa_scalar(sa_scalar_checked)
target_compile_definitions(sa_scalar_checked PUBLIC SA_CHECK_G)

# sa_avx2: the same simulated annealing with the hot loop in AVX2 assembly
# (src/asm/sa_avx2.asm, NASM; elf64 on Linux, win64 on Windows) and a C driver
# (src/sa_avx2.c). Same decisions as sa_scalar for the same seed (paper test T7, checked
# by tests/sa_avx2_test.c). Needs NASM on PATH (on Windows CMake also looks in
# C:/Program Files/NASM), or set CMAKE_ASM_NASM_COMPILER. Skipped on any other OS or CPU.
option(AD_BUILD_AVX2 "Build the AVX2 (NASM) simulated-annealing backend (x86-64)" ON)
if(AD_BUILD_AVX2 AND NOT ((WIN32 OR CMAKE_SYSTEM_NAME STREQUAL "Linux")
                          AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|amd64|x86_64|x64)$"))
  message(STATUS "AVX2 backend skipped: it needs 64-bit x86 Linux or Windows")
  set(AD_BUILD_AVX2 OFF)
endif()
if(AD_BUILD_AVX2)
  include(CheckLanguage)
  check_language(ASM_NASM)
  if(CMAKE_ASM_NASM_COMPILER)
    # Say the object format outright: CMake guesses it from the C compiler's pointer
    # size, and falls back to win32 when that probe fails (seen with MinGW).
    if(WIN32)
      set(CMAKE_ASM_NASM_OBJECT_FORMAT win64)
    else()
      set(CMAKE_ASM_NASM_OBJECT_FORMAT elf64)
    endif()
    enable_language(ASM_NASM)
  else()
    message(WARNING
      "NASM not found, so the AVX2 backends (sa_avx2, sa_avx2_test, sa_bench, exact_avx2, "
      "module_2_avx, module_1_avx) are not built. Install NASM (https://www.nasm.us) or "
      "configure with -DAD_BUILD_AVX2=OFF.")
    set(AD_BUILD_AVX2 OFF)
  endif()
endif()

if(AD_BUILD_AVX2)
  add_library(sa_avx2 STATIC src/sa_avx2.c src/asm/sa_avx2.asm)
  target_include_directories(sa_avx2 PUBLIC include)
  target_link_libraries(sa_avx2 PUBLIC sa_scalar) # shared types and sa_status_message
  set_target_properties(sa_avx2 PROPERTIES POSITION_INDEPENDENT_CODE ON)
  if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(sa_avx2 PRIVATE $<$<COMPILE_LANGUAGE:C>:-O2 -Wall -Wextra>)
  endif()
  ad_track_allocations(sa_avx2)

  # exact_avx2: exact_cpu's brute-force search with each team's last drug scored four at a
  # time (src/asm/exact_avx2.asm, driven by src/exact_avx2.cpp). Same team, energy bit for
  # bit and tie count as exact_cpu (tests/test_exact_avx2.py).
  add_library(exact_avx2 STATIC src/exact_avx2.cpp src/asm/exact_avx2.asm)
  target_include_directories(exact_avx2 PUBLIC include)
  target_link_libraries(exact_avx2 PRIVATE sa_avx2) # sa_avx2_supported()
  set_target_properties(exact_avx2 PROPERTIES POSITION_INDEPENDENT_CODE ON)

  add_executable(sa_avx2_test tests/sa_avx2_test.c)
  target_link_libraries(sa_avx2_test PRIVATE sa_avx2)
  add_test(NAME sa_avx2_test COMMAND sa_avx2_test)

  # sa_bench: scalar vs AVX2 timing tables (bench/sa_bench.c). Build it Release. With
  # GCC/Clang the scalar baseline is -O2 -fno-tree-vectorize (decision D4), and a second
  # copy of sa_scalar.c built -O3 -march=native is timed too, as "auto-vec". (MSVC has no
  # switch to turn its auto-vectorizer off, so use a GCC/Clang build for the paper.)
  add_executable(sa_bench bench/sa_bench.c)
  target_link_libraries(sa_bench PRIVATE sa_avx2)
  if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(sa_bench PRIVATE -O2 -fno-tree-vectorize)
    add_library(sa_scalar_autovec OBJECT src/sa_scalar.c)
    target_include_directories(sa_scalar_autovec PRIVATE include)
    target_compile_options(sa_scalar_autovec PRIVATE -O3 -march=native)
    if(MINGW)
      # MinGW cannot always 32-byte align the stack; let the assembler use unaligned
      # moves for any ymm spill the vectorizer emits.
      target_compile_options(sa_scalar_autovec PRIVATE -Wa,-muse-unaligned-vector-move)
    endif()
    target_compile_definitions(sa_scalar_autovec PRIVATE
      sa_scalar_solve=sa_scalar_autovec_solve
      sa_scalar_solve_traced=sa_scalar_autovec_solve_traced
      sa_philox4x32_10=sa_scalar_autovec_philox
      sa_status_message=sa_scalar_autovec_status_message)
    target_sources(sa_bench PRIVATE $<TARGET_OBJECTS:sa_scalar_autovec>)
    target_compile_definitions(sa_bench PRIVATE SA_BENCH_AUTOVEC)
  endif()
endif()

# CUDA backends: exact_cuda (GPU brute force, src/exact_cuda.cu) and sa_cuda (simulated
# annealing: v1, one thread per chain, src/sa_cuda.cu; v2, one warp per chain,
# src/sa_cuda_v2.cu). Built when a CUDA compiler is found.
# --fmad=false (no fused multiply-add) and --ftz=false (keep denormals) make the GPU's float
# results bit-identical to the CPU's, so exact_cuda returns exact_cpu's energies and sa_cuda
# makes sa_scalar's decisions (paper test T7, tests/sa_cuda_test.cpp).
#
# On Windows, CMake finds CUDA with the Visual Studio generator only if CUDA's Visual Studio
# integration is installed; otherwise use a Ninja generator from a VS developer prompt
# (run.bat does this when nvcc is present).
option(AD_BUILD_CUDA "Build the CUDA backends (sa_cuda, exact_cuda, module_4_cuda)" ON)
if(AD_BUILD_CUDA)
  # CUDA 13.x's front end crashes on Visual Studio 2026 headers unless told to accept them.
  if(MSVC AND MSVC_VERSION GREATER_EQUAL 1950 AND "$ENV{CUDAFLAGS}" STREQUAL "")
    set(ENV{CUDAFLAGS} "-allow-unsupported-compiler -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH")
  endif()
  include(CheckLanguage)
  check_language(CUDA)
endif()
if(AD_BUILD_CUDA AND CMAKE_CUDA_COMPILER)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
  endif()
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  add_library(exact_cuda STATIC src/exact_cuda.cu)
  add_library(sa_cuda STATIC src/sa_cuda.cu src/sa_cuda_v2.cu)
  foreach(target exact_cuda sa_cuda)
    target_include_directories(${target} PUBLIC include)
    set_target_properties(${target} PROPERTIES POSITION_INDEPENDENT_CODE ON CUDA_STANDARD 17)
    # -lineinfo changes no code; it lets Nsight Compute map its counters to source lines.
    target_compile_options(${target} PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:--fmad=false;--ftz=false;-lineinfo>")
    target_link_libraries(${target} PUBLIC CUDA::cudart_static)
  endforeach()
  target_link_libraries(sa_cuda PUBLIC sa_scalar) # shared types and sa_status_message

  add_executable(sa_cuda_test tests/sa_cuda_test.cpp)
  target_link_libraries(sa_cuda_test PRIVATE sa_cuda)
  if(AD_BUILD_AVX2)
    target_link_libraries(sa_cuda_test PRIVATE sa_avx2)
    target_compile_definitions(sa_cuda_test PRIVATE SA_TEST_HAVE_AVX2)
  endif()
  add_test(NAME sa_cuda_test COMMAND sa_cuda_test)
  set_tests_properties(sa_cuda_test PROPERTIES SKIP_RETURN_CODE 77) # no CUDA device

  # sa_cuda_bench: CUDA throughput against the CPU annealers over a range of chain counts.
  add_executable(sa_cuda_bench bench/sa_cuda_bench.cpp)
  target_link_libraries(sa_cuda_bench PRIVATE sa_cuda)
  if(AD_BUILD_AVX2)
    target_link_libraries(sa_cuda_bench PRIVATE sa_avx2)
    target_compile_definitions(sa_cuda_bench PRIVATE SA_BENCH_HAVE_AVX2)
  endif()
else()
  message(STATUS "CUDA backends skipped: no CUDA compiler found (on Windows without CUDA's "
                 "Visual Studio integration, use a Ninja generator; run.bat does)")
endif()

if(AD_BUILD_PYTHON)
  find_package(Python COMPONENTS Interpreter Development REQUIRED)

  # pybind11 ships its own CMake config inside the venv -- ask the interpreter for it
  # rather than requiring a system install.
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -c "import pybind11; print(pybind11.get_cmake_dir())"
    OUTPUT_VARIABLE pybind11_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE pybind11_DIR_result
  )
  if(NOT pybind11_DIR_result EQUAL 0)
    message(FATAL_ERROR
      "could not locate pybind11 via ${Python_EXECUTABLE} -- build with ./run.sh "
      "(Linux, WSL) or run.bat (Windows), which set up Python first, or configure with "
      "-DAD_BUILD_PYTHON=OFF to build only the C core and its test")
  endif()

  find_package(pybind11 CONFIG REQUIRED)

  # module_1: the exact_cpu brute-force oracle (src/module_1.cpp against module.hpp).
  pybind11_add_module(module_1 src/module_1.cpp)
  target_include_directories(module_1 PRIVATE include)

  # module_2: the scalar SA backend (src/module_2.cpp adapting src/sa_scalar.c).
  # module_3_qaoa (platform "qaoa") is not built here: it needs nvq++, so it is its own
  # CMake project, src/qaoa/CMakeLists.txt (scripts/build_native.sh builds both).
  pybind11_add_module(module_2 src/module_2.cpp)
  target_link_libraries(module_2 PRIVATE sa_scalar)
  set(ad_python_modules module_1 module_2)

  # module_2_avx: the AVX2 SA backend, platform "avx2" (src/module_2_avx.cpp adapting
  # src/sa_avx2.c + src/asm/sa_avx2.asm), and module_1_avx: the AVX2 exact search,
  # platform "exact_avx2" (src/module_1_avx.cpp).
  if(AD_BUILD_AVX2)
    pybind11_add_module(module_2_avx src/module_2_avx.cpp)
    target_link_libraries(module_2_avx PRIVATE sa_avx2)
    pybind11_add_module(module_1_avx src/module_1_avx.cpp)
    target_link_libraries(module_1_avx PRIVATE exact_avx2)
    list(APPEND ad_python_modules module_2_avx module_1_avx)
  endif()

  # module_4_cuda: platforms "exact_cuda" (src/exact_cuda.cu), "cuda" (src/sa_cuda.cu) and
  # "cuda_v2" (src/sa_cuda_v2.cu), built above when a CUDA compiler is found; elsewhere they
  # report that they are not built.
  if(TARGET sa_cuda)
    pybind11_add_module(module_4_cuda src/module_4_cuda.cpp)
    target_link_libraries(module_4_cuda PRIVATE exact_cuda sa_cuda)
    list(APPEND ad_python_modules module_4_cuda)
  endif()

  # A MinGW-built extension must not depend on MinGW runtime DLLs that the Python
  # process cannot find, so link the compiler runtime in statically.
  if(MINGW)
    foreach(mod ${ad_python_modules})
      target_link_options(${mod} PRIVATE -static -static-libgcc -static-libstdc++)
    endforeach()
  endif()
endif()

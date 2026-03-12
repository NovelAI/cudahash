cmake_minimum_required(VERSION 3.18)

# Get CUDA architectures from environment or use default
if(DEFINED ENV{CUDAHASH_CUDA_ARCHS})
    set(CUDAHASH_CUDA_ARCHS $ENV{CUDAHASH_CUDA_ARCHS})
else()
    set(CUDAHASH_CUDA_ARCHS "80;90")
endif()

message(STATUS "Using CUDAHASH_CUDA_ARCHS: ${CUDAHASH_CUDA_ARCHS}")
set(CMAKE_CUDA_ARCHITECTURES ${CUDAHASH_CUDA_ARCHS})

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

project(cudahash LANGUAGES CXX CUDA)

set(CMAKE_INSTALL_RPATH "$ORIGIN/nvidia/cuda_runtime/lib")
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH FALSE)

if(PYTHON_VENV AND EXISTS ${PYTHON_VENV}/bin/python)
    get_filename_component(PYTHON_VENV "${PYTHON_VENV}" ABSOLUTE)
    execute_process(
        COMMAND ${PYTHON_VENV}/bin/python -c "import sysconfig; print(sysconfig.get_path('purelib'))"
        OUTPUT_VARIABLE PYTHON_SITE_PACKAGES
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    message(STATUS "Python site-packages: ${PYTHON_SITE_PACKAGES}")
    set(Python_EXECUTABLE ${PYTHON_VENV}/bin/python)
    set(Python_FIND_STRATEGY LOCATION)
    set(CMAKE_PREFIX_PATH
        ${PYTHON_SITE_PACKAGES}
        ${PYTHON_VENV})
endif()

# == Find dependencies ==
find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)

message(STATUS "Python executable: ${Python_EXECUTABLE}")

execute_process(
    COMMAND ${Python_EXECUTABLE} -m nanobind --cmake_dir
    OUTPUT_VARIABLE nanobind_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
)

find_package(nanobind CONFIG REQUIRED)

# == Setup CUDA ==
find_program(CCACHE_PROGRAM ccache)
if(CCACHE_PROGRAM)
    set(CMAKE_CUDA_COMPILER_LAUNCHER "${CCACHE_PROGRAM}")
    message(STATUS "Using ccache: ${CCACHE_PROGRAM}")
endif()

message(STATUS "CMAKE_CUDA_ARCHITECTURES: ${CMAKE_CUDA_ARCHITECTURES}")

find_package(CUDAToolkit REQUIRED)

set(CMAKE_CXX_EXTENSIONS OFF)
set(CUDA_FLAGS
    -O3
    --use_fast_math
    --expt-relaxed-constexpr
    --expt-extended-lambda
)

# == Build nanobind module ==
nanobind_add_module(cudahash_ffi
    csrc/cudahash/blake3_api.cpp
    csrc/cudahash/blake3_hash.cu
    csrc/cudahash/blake3_reduce.cu
)

target_compile_options(cudahash_ffi PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:${CUDA_FLAGS}>
)

target_include_directories(cudahash_ffi PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc/cudahash
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc
)

target_link_libraries(cudahash_ffi PRIVATE
    CUDA::cudart
)

# Installation
install(TARGETS cudahash_ffi
        DESTINATION ${SKBUILD_PLATLIB_DIR}/cudahash_lib
)

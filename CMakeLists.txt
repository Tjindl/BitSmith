cmake_minimum_required(VERSION 3.18)
project(bitsmith LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ─────────────────────────────────────────────────────────────────────────────
# Architecture detection — enables NEON on ARM64 (Apple Silicon, Linux ARM)
# ─────────────────────────────────────────────────────────────────────────────

if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64|ARM64")
    message(STATUS "BitSmith: ARM64 detected — enabling NEON SIMD")
    add_compile_definitions(BITSMITH_NEON)
    add_compile_options(-march=armv8-a+fp+simd)
else()
    message(STATUS "BitSmith: non-ARM platform — using scalar fallback")
endif()

# ─────────────────────────────────────────────────────────────────────────────
# Python + pybind11
# ─────────────────────────────────────────────────────────────────────────────

find_package(Python COMPONENTS Interpreter Development REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

# ─────────────────────────────────────────────────────────────────────────────
# Source files
# ─────────────────────────────────────────────────────────────────────────────

set(BITSMITH_SOURCES
    csrc/ops_scalar.cpp
    csrc/ops_neon.cpp
    csrc/weights_io.cpp
    csrc/gpt2.cpp
    csrc/bindings.cpp
)

# ─────────────────────────────────────────────────────────────────────────────
# Build the Python extension module
# ─────────────────────────────────────────────────────────────────────────────

pybind11_add_module(bitsmith_cpp ${BITSMITH_SOURCES})

target_include_directories(bitsmith_cpp PRIVATE csrc)

target_compile_options(bitsmith_cpp PRIVATE
    -O3
    -ffast-math
    -funroll-loops
)

# Silence the "unused parameter" warning in the NEON guard block in ops_scalar.cpp
target_compile_options(bitsmith_cpp PRIVATE -Wno-unused-parameter)

# ─────────────────────────────────────────────────────────────────────────────
# Post-build: copy .so into python/ so it can be imported directly
# ─────────────────────────────────────────────────────────────────────────────

add_custom_command(TARGET bitsmith_cpp POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy
        $<TARGET_FILE:bitsmith_cpp>
        ${CMAKE_SOURCE_DIR}/python/
    COMMENT "Copying bitsmith_cpp extension to python/"
)

cmake_minimum_required(VERSION 3.14)
project(tiny_mlp C)

set(CMAKE_C_STANDARD 99)

# Locate ggml. Two options:
#   1. Set GGML_DIR to the directory containing ggmlConfig.cmake (an installed ggml).
#   2. Set GGML_SOURCE_DIR to the root of a ggml clone with a build/ directory.
#
# The simplest path is (2): clone ggml next to this repo and build it once.
if(DEFINED GGML_SOURCE_DIR)
    add_subdirectory(${GGML_SOURCE_DIR} ${CMAKE_BINARY_DIR}/ggml-build)
elseif(EXISTS "${CMAKE_SOURCE_DIR}/../../../../ggml/CMakeLists.txt")
    add_subdirectory("${CMAKE_SOURCE_DIR}/../../../../ggml" "${CMAKE_BINARY_DIR}/ggml-build")
else()
    message(FATAL_ERROR
        "ggml not found. Either:\n"
        "  cmake -DGGML_SOURCE_DIR=/path/to/ggml -B build .\n"
        "or clone ggml next to this repo:\n"
        "  cd ../../../.. && git clone https://github.com/ggerganov/ggml.git")
endif()

add_executable(tiny_mlp tiny_mlp.c)
target_link_libraries(tiny_mlp PRIVATE ggml ggml-cpu)

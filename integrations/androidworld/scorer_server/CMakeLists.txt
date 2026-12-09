cmake_minimum_required(VERSION 3.22.1)
project(hopa_scorer_server LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include(FetchContent)

# llama.cpp b12534 build flags, mirroring DroidFlowBench (native host build).
set(GGML_NATIVE ON CACHE BOOL "" FORCE)
set(GGML_LLAMAFILE ON CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
set(LLAMA_CURL OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)

# llama.cpp source: use a local checkout when LLAMA_SRC_DIR is set (fast, no network),
# otherwise FetchContent downloads b12534.
if(DEFINED LLAMA_SRC_DIR AND EXISTS "${LLAMA_SRC_DIR}/CMakeLists.txt")
    set(_llama_src "${LLAMA_SRC_DIR}")
    message(STATUS "scorer_server: using local llama.cpp at ${_llama_src}")
else()
    FetchContent_Declare(
        llama
        URL https://github.com/ggml-org/llama.cpp/archive/refs/tags/b12534.tar.gz
    )
    FetchContent_GetProperties(llama)
    if(NOT llama_POPULATED)
        FetchContent_Populate(llama)
    endif()
    set(_llama_src "${llama_SOURCE_DIR}")
endif()

# Apply the DROIDFLOW_MMBERT_PACKED packed shared-prefix asymmetric-attention patch
# (2-kernel CPU op + seq_set subset masking) BEFORE configuring/compiling llama.
execute_process(
    COMMAND "${CMAKE_COMMAND}" -DLLAMA_SRC_DIR=${_llama_src} -P "${CMAKE_CURRENT_SOURCE_DIR}/patches/apply_mmbert_packed.cmake"
    RESULT_VARIABLE _patch_rc
)
if(NOT _patch_rc EQUAL 0)
    message(FATAL_ERROR "apply_mmbert_packed.cmake failed with code ${_patch_rc}")
endif()

if(DEFINED LLAMA_SRC_DIR AND EXISTS "${LLAMA_SRC_DIR}/CMakeLists.txt")
    add_subdirectory("${_llama_src}" llama_build)
else()
    add_subdirectory("${llama_SOURCE_DIR}" "${llama_BINARY_DIR}")
endif()

add_executable(scorer_server scorer_server.cpp)
target_include_directories(scorer_server PRIVATE
    "${_llama_src}/include"
    "${_llama_src}/ggml/include"
)
target_link_libraries(scorer_server PRIVATE llama)
target_compile_options(scorer_server PRIVATE -O2)
if(MINGW)
    target_link_options(scorer_server PRIVATE -static -static-libgcc -static-libstdc++)
endif()

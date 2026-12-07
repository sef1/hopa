cmake_minimum_required(VERSION 3.22.1)
project(mai_ui_server CXX C)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(HOPA_ENABLE_VULKAN "Enable Vulkan GPU offload in ggml" OFF)
set(LLAMA_CPP_DIR "" CACHE PATH "Path to local llama.cpp checkout (optional; fetches v1.0.0 if empty)")

if(LLAMA_CPP_DIR AND EXISTS "${LLAMA_CPP_DIR}/CMakeLists.txt")
    set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_MTMD ON CACHE BOOL "" FORCE)
    set(LLAMA_CURL OFF CACHE BOOL "" FORCE)
    if(HOPA_ENABLE_VULKAN)
        set(GGML_VULKAN ON CACHE BOOL "" FORCE)
    endif()
    add_subdirectory("${LLAMA_CPP_DIR}" llama_build EXCLUDE_FROM_ALL)
    set(LLAMA_SRC_ROOT "${LLAMA_CPP_DIR}")
else()
    include(FetchContent)
    set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_MTMD ON CACHE BOOL "" FORCE)
    set(LLAMA_CURL OFF CACHE BOOL "" FORCE)
    if(HOPA_ENABLE_VULKAN)
        set(GGML_VULKAN ON CACHE BOOL "" FORCE)
    endif()
    FetchContent_Declare(
        llama
        GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git
        GIT_TAG v1.0.0
        GIT_SHALLOW TRUE
    )
    FetchContent_MakeAvailable(llama)
    set(LLAMA_SRC_ROOT "${llama_SOURCE_DIR}")
endif()

add_executable(mai_ui_server mai_ui_server.cpp)
target_include_directories(mai_ui_server PRIVATE "${LLAMA_SRC_ROOT}/tools/mtmd")
target_link_libraries(mai_ui_server PRIVATE llama mtmd)

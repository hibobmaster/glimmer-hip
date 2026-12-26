cmake_minimum_required(VERSION 3.21)
project(glimmer_hip LANGUAGES CXX HIP)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)

# Hardcode target to AMD Radeon RX 9070 XT (RDNA4 gfx1201, Wave32)
set(CMAKE_HIP_ARCHITECTURES "gfx1201" CACHE STRING "HIP target arch" FORCE)

if(NOT DEFINED ROCM_PATH OR ROCM_PATH STREQUAL "")
    if(DEFINED ENV{ROCM_PATH} AND NOT "$ENV{ROCM_PATH}" STREQUAL "")
        set(ROCM_PATH "$ENV{ROCM_PATH}")
    else()
        set(ROCM_PATH "/opt/rocm")
    endif()
endif()
list(PREPEND CMAKE_PREFIX_PATH "${ROCM_PATH}")

find_package(hip REQUIRED)
find_package(hipblaslt REQUIRED)
find_package(rocprim REQUIRED)
find_package(rocjpeg QUIET)
find_package(Threads REQUIRED)

# Optional libnettle for fast hardware-accelerated SHA-256
find_library(NETTLE_LIB nettle)
find_path(NETTLE_INC nettle/sha2.h)

set(CMAKE_BUILD_RPATH "${ROCM_PATH}/lib")
set(CMAKE_INSTALL_RPATH "${ROCM_PATH}/lib")

# ROCm 10.2 / Clang 24 / gfx1201 mandatory flags:
# -fno-offload-lto (prevent register spilling & peak link RAM spike on 22 GiB host)
# -fno-gpu-rdc
set(GLIMMER_CXX_FLAGS -O3 -march=native -Wall -Wextra -Wno-unused-parameter)
set(GLIMMER_HIP_FLAGS -O3 --offload-arch=gfx1201 -fno-offload-lto -fno-gpu-rdc -ffp-contract=fast -fno-math-errno -fno-trapping-math -Wall -Wno-unused-parameter)

add_library(glimmer_core STATIC
    src/fitq_loader.cpp
    src/kernels_fitq.hip
    src/kv_pool.cpp
    src/cache/prefix_cache.cpp
    src/kernels_glimmer.hip
    src/glimmer_model.cpp
    src/kernels_dflash2.hip
    src/dflash2_runner.cpp
    src/tokenizer.cpp
    src/atem_server.cpp
    src/vision/image_decoder.cpp
    src/vision/kernels_vision.hip
    src/vision/glimmer_vision.cpp
    src/server/conversation_store.cpp
    src/server/http_server.cpp
)

target_include_directories(glimmer_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${ROCM_PATH}/include
)

target_compile_options(glimmer_core PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${GLIMMER_CXX_FLAGS}>
    $<$<COMPILE_LANGUAGE:HIP>:${GLIMMER_HIP_FLAGS}>
)

target_link_directories(glimmer_core PUBLIC ${ROCM_PATH}/lib)
target_link_libraries(glimmer_core PUBLIC
    hip::host
    roc::hipblaslt
    roc::rocprim
    z
    webpdecoder
    Threads::Threads
)

if(rocjpeg_FOUND)
    message(STATUS "Found rocJPEG ${rocjpeg_VERSION}: enabling hardware VCN JPEG decode support")
    target_link_libraries(glimmer_core PRIVATE rocjpeg::rocjpeg)
    target_compile_definitions(glimmer_core PRIVATE GLIMMER_HAVE_ROCJPEG=1)
    if(rocjpeg_VERSION VERSION_GREATER_EQUAL "1.13.0")
        target_compile_definitions(glimmer_core PRIVATE GLIMMER_HAVE_ROCJPEG_CAPS=1)
    endif()
endif()

if(NETTLE_LIB AND NETTLE_INC)
    message(STATUS "Found libnettle: ${NETTLE_LIB} (fast SHA-256 enabled)")
    target_include_directories(glimmer_core PUBLIC ${NETTLE_INC})
    target_link_libraries(glimmer_core PUBLIC ${NETTLE_LIB})
    target_compile_definitions(glimmer_core PUBLIC GLIMMER_HAVE_NETTLE=1)
endif()

enable_testing()

# FITQ kernel unit tests
add_executable(test_fitq_kernels tests/test_fitq_kernels.cpp)
target_link_libraries(test_fitq_kernels PRIVATE glimmer_core)
target_compile_options(test_fitq_kernels PRIVATE ${GLIMMER_CXX_FLAGS})
add_test(NAME test_fitq_kernels COMMAND test_fitq_kernels WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

# Main model oracle verification
add_executable(test_glimmer_oracle tests/test_glimmer_oracle.cpp)
target_link_libraries(test_glimmer_oracle PRIVATE glimmer_core)
target_compile_options(test_glimmer_oracle PRIVATE ${GLIMMER_CXX_FLAGS})
add_test(NAME test_glimmer_oracle COMMAND test_glimmer_oracle WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

# DFlash-2 speculative parity
add_executable(test_dflash2_parity tests/test_dflash2_parity.cpp)
target_link_libraries(test_dflash2_parity PRIVATE glimmer_core)
target_compile_options(test_dflash2_parity PRIVATE ${GLIMMER_CXX_FLAGS})
add_test(NAME test_dflash2_parity COMMAND test_dflash2_parity WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

# ATEM chat template & BPE tokenizer
add_executable(test_atem_tokenizer tests/test_atem_tokenizer.cpp)
target_link_libraries(test_atem_tokenizer PRIVATE glimmer_core)
target_compile_options(test_atem_tokenizer PRIVATE ${GLIMMER_CXX_FLAGS})
add_test(NAME test_atem_tokenizer COMMAND test_atem_tokenizer WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

# 3-tier hybrid prefix KV cache & abortable prefill
add_executable(test_prefix_cache tests/test_prefix_cache.cpp)
target_link_libraries(test_prefix_cache PRIVATE glimmer_core)
target_compile_options(test_prefix_cache PRIVATE ${GLIMMER_CXX_FLAGS})
add_test(NAME test_prefix_cache COMMAND test_prefix_cache WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

# Multi-protocol HTTP/SSE gateway & continuity
add_executable(test_api_compatibility tests/test_api_compatibility.cpp)
target_link_libraries(test_api_compatibility PRIVATE glimmer_core)
target_compile_options(test_api_compatibility PRIVATE ${GLIMMER_CXX_FLAGS})
add_test(NAME test_api_compatibility COMMAND test_api_compatibility WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

# Layer-streamed multimodal vision encoder
add_executable(test_vision_multimodal tests/test_vision_multimodal.cpp)
target_link_libraries(test_vision_multimodal PRIVATE glimmer_core)
target_compile_options(test_vision_multimodal PRIVATE ${GLIMMER_CXX_FLAGS})
add_test(NAME test_vision_multimodal COMMAND test_vision_multimodal WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

# Production OpenAI/ATEM HTTP server
add_executable(glimmer-serve src/glimmer_serve.cpp)
target_link_libraries(glimmer-serve PRIVATE glimmer_core)
target_compile_options(glimmer-serve PRIVATE ${GLIMMER_CXX_FLAGS})

# Acceptance benchmark suite (VRAM/RAM ledger, Prefill/Decode speed, 256K/512K/1M UUID NIAH)
add_executable(glimmer-bench src/glimmer_bench.cpp)
target_link_libraries(glimmer-bench PRIVATE glimmer_core)
target_compile_options(glimmer-bench PRIVATE ${GLIMMER_CXX_FLAGS})

# Modified for chonkengine-dual-sparks from qwengine-dual-sparks/CMakeLists.txt. See NOTICE.
cmake_minimum_required(VERSION 3.28)

option(CHONKENGINE_CPU_ONLY "Build CPU-only libraries and tests without CUDA" OFF)
option(CHONKENGINE_SMOKE_ONLY "Build core + kernels + model forward + smoke/kernel tests only" OFF)
option(CHONKENGINE_BUILD_TESTS "Build chonkengine tests" OFF)
option(CHONKENGINE_BUILD_BENCH "Build chonkengine-bench" ON)

if(NOT CHONKENGINE_CPU_ONLY)
  # chonkengine targets NVIDIA Blackwell GPUs: sm_121a (DGX Spark / GB10) and sm_120a (RTX PRO 6000 / 5090).
  # Set and validate the architecture before CUDA compiler detection.
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(_chonkengine_default_arch 121a)
    find_program(_chonkengine_nvidia_smi nvidia-smi)
    if(_chonkengine_nvidia_smi)
      execute_process(
        COMMAND "${_chonkengine_nvidia_smi}" --query-gpu=compute_cap --format=csv,noheader
        OUTPUT_VARIABLE _chonkengine_gpu_cap
        RESULT_VARIABLE _chonkengine_smi_rc
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
      )
      if(_chonkengine_smi_rc EQUAL 0)
        string(REGEX REPLACE "\n.*" "" _chonkengine_gpu_cap "${_chonkengine_gpu_cap}")
        string(STRIP "${_chonkengine_gpu_cap}" _chonkengine_gpu_cap)
        if(_chonkengine_gpu_cap STREQUAL "12.1")
          set(_chonkengine_default_arch 121a)
        elseif(_chonkengine_gpu_cap STREQUAL "12.0")
          set(_chonkengine_default_arch 120a)
        endif()
      endif()
    endif()
    set(CMAKE_CUDA_ARCHITECTURES "${_chonkengine_default_arch}" CACHE STRING "CUDA architectures to build")
  endif()
  foreach(_arch IN LISTS CMAKE_CUDA_ARCHITECTURES)
    if(NOT _arch STREQUAL "120a" AND NOT _arch STREQUAL "121a")
      message(FATAL_ERROR
        "chonkengine supports only CMAKE_CUDA_ARCHITECTURES in {120a, 121a}; got "
        "'${CMAKE_CUDA_ARCHITECTURES}'")
    endif()
  endforeach()
  project(chonkengine LANGUAGES C CXX CUDA)
else()
  project(chonkengine LANGUAGES C CXX)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CHONKENGINE_CPU_ONLY)
  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
endif()
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

if(CMAKE_GENERATOR MATCHES "Ninja")
  set_property(GLOBAL PROPERTY JOB_POOLS chonkengine_link=1)
  set(CMAKE_JOB_POOL_LINK chonkengine_link)
endif()

include(cmake/Dependencies.cmake)

if(NOT CHONKENGINE_CPU_ONLY)
  # Host dispatch is shared by every architecture in a fat binary. Use GB10
  # schedules only when the executable cannot also run on sm_120a.
  if("121a" IN_LIST CMAKE_CUDA_ARCHITECTURES AND NOT "120a" IN_LIST CMAKE_CUDA_ARCHITECTURES)
    add_compile_definitions(CHONKENGINE_GB10=1)
  endif()
endif()

add_subdirectory(src)
if(NOT CHONKENGINE_CPU_ONLY)
  add_subdirectory(apps)
endif()
if(CHONKENGINE_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

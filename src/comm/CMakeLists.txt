find_library(IBVERBS_LIB ibverbs REQUIRED)
find_library(MLX5_LIB mlx5)
find_path(MLX5DV_INCLUDE_DIR infiniband/mlx5dv.h)

add_library(chonkengine_comm STATIC
  idle_heartbeat.cpp
  rdma_transport.cpp
  allreduce_kernels.cu
)
chonkengine_cuda_target(chonkengine_comm)
chonkengine_internal_includes(chonkengine_comm)
target_include_directories(chonkengine_comm PUBLIC
  ${PROJECT_SOURCE_DIR}/src
  ${PROJECT_SOURCE_DIR}/include
)
target_link_libraries(chonkengine_comm PUBLIC
  CUDA::cudart
  Threads::Threads
  ${IBVERBS_LIB}
)

if(MLX5_LIB AND MLX5DV_INCLUDE_DIR)
  target_include_directories(chonkengine_comm PRIVATE ${MLX5DV_INCLUDE_DIR})
  target_link_libraries(chonkengine_comm PUBLIC ${MLX5_LIB})
  target_compile_definitions(chonkengine_comm PRIVATE CHONKENGINE_HAVE_MLX5DV=1)
endif()

option(CHONKENGINE_USE_BLOOD "Build and link Blood v0.0.24 host/RDMA accelerators when available" ON)

if(CHONKENGINE_USE_BLOOD)
  if(MLX5_LIB AND MLX5DV_INCLUDE_DIR)
    set(_blood_rdma_dir "${PROJECT_SOURCE_DIR}/blood/rdma_proxy")
    set(_blood_rdma_inc "${CMAKE_CURRENT_BINARY_DIR}/blood_rdma_include")
    set(_blood_rdma_enabled FALSE)
    if(DEFINED CHONKENGINE_BLOOD_RDMA_LIB AND EXISTS "${CHONKENGINE_BLOOD_RDMA_LIB}")
      set(_blood_rdma_lib "${CHONKENGINE_BLOOD_RDMA_LIB}")
      set(_blood_rdma_enabled TRUE)
    else()
      find_program(CHONKENGINE_BLOOD_BIN
        NAMES blood
        HINTS "$ENV{HOME}/.blood/bin"
      )
      if(CHONKENGINE_BLOOD_BIN)
        set(_blood_rdma_lib "${CMAKE_CURRENT_BINARY_DIR}/libblood_rdma_proxy.a")
        set(_blood_cc "$ENV{BLOOD_CC}")
        if(NOT _blood_cc)
          set(_blood_cc "clang-19")
        endif()
        set(_blood_cpu "$ENV{BLOOD_CPU}")
        if(NOT _blood_cpu)
          set(_blood_cpu "native")
        endif()
        add_custom_command(
          OUTPUT "${_blood_rdma_lib}" "${_blood_rdma_inc}/blood_rdma_proxy.h"
          COMMAND ${CMAKE_COMMAND} -E make_directory "${_blood_rdma_inc}"
          COMMAND ${CMAKE_COMMAND} -E env
            "BLOOD_CC=${_blood_cc}"
            "BLOOD_CPU=${_blood_cpu}"
            "${CHONKENGINE_BLOOD_BIN}" build blood_rdma_proxy
              --opt 3
              --lto thin
              --emit staticlib
              --rt-prefix chonk_rdma
              --emit-header "${_blood_rdma_inc}/blood_rdma_proxy.h"
              -o "${_blood_rdma_lib}"
          WORKING_DIRECTORY "${_blood_rdma_dir}"
          DEPENDS
            "${_blood_rdma_dir}/package.blood"
            "${_blood_rdma_dir}/blood-lint.json"
            "${_blood_rdma_dir}/src/lib.blood"
            "${_blood_rdma_dir}/csrc/mlx5_mmio.c"
          COMMENT "Building Blood Direct-WQE RDMA proxy (libblood_rdma_proxy.a)"
          VERBATIM
        )
        add_custom_target(chonkengine_blood_rdma_proxy
          DEPENDS "${_blood_rdma_lib}" "${_blood_rdma_inc}/blood_rdma_proxy.h"
        )
        add_dependencies(chonkengine_comm chonkengine_blood_rdma_proxy)
        set(_blood_rdma_enabled TRUE)
        message(STATUS "chonkengine: Blood RDMA Direct-WQE proxy ENABLED (${CHONKENGINE_BLOOD_BIN} -> ${_blood_rdma_lib})")
      else()
        message(STATUS "chonkengine: Blood compiler not found; building C++ mlx5dv Direct-WQE fallback for comm")
      endif()
    endif()
    if(_blood_rdma_enabled)
      target_include_directories(chonkengine_comm PRIVATE
        "${_blood_rdma_inc}"
        "${_blood_rdma_dir}/include"
      )
      target_link_libraries(chonkengine_comm PUBLIC "${_blood_rdma_lib}" m ${CMAKE_DL_LIBS})
      target_compile_definitions(chonkengine_comm PRIVATE CHONKENGINE_HAVE_BLOOD_RDMA=1)
    endif()
  else()
    message(STATUS "chonkengine: libmlx5/mlx5dv.h not found; building ibv_post_send fallback for comm")
  endif()
endif()

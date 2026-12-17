find_library(IBVERBS_LIB ibverbs REQUIRED)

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

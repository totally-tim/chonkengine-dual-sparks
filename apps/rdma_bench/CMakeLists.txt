add_executable(chonkengine-rdma-bench chonkengine_rdma_bench.cu)
chonkengine_cuda_target(chonkengine-rdma-bench)
chonkengine_internal_includes(chonkengine-rdma-bench)
target_link_libraries(chonkengine-rdma-bench PRIVATE
  chonkengine_comm
  CUDA::cudart
  Threads::Threads
)

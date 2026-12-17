add_library(chonkengine_kernels_dsa STATIC
  dsa_kv.cu
  dsa_indexer.cu
  dsa_attention.cu
)
chonkengine_internal_includes(chonkengine_kernels_dsa)
chonkengine_cuda_target(chonkengine_kernels_dsa)
target_link_libraries(chonkengine_kernels_dsa PUBLIC chonkengine_core CUDA::cudart)

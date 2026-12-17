add_library(chonkengine_kernels_linear STATIC
  mxfp8_kernels.cu
  linear_bf16.cu
  quantize.cu
)
chonkengine_internal_includes(chonkengine_kernels_linear)
chonkengine_cuda_target(chonkengine_kernels_linear)
target_link_libraries(chonkengine_kernels_linear PUBLIC chonkengine_core CUDA::cudart CUDA::cublasLt)

add_library(chonkengine_kernels_linear STATIC
  blood_ptx_kernels.cpp
  coalesced_mma.cu
  e2m3_kernels.cu
  mxfp8_kernels.cu
  linear_bf16.cu
  q5_q6_v5.cu
  quantize.cu
)
chonkengine_internal_includes(chonkengine_kernels_linear)
chonkengine_cuda_target(chonkengine_kernels_linear)
target_link_libraries(chonkengine_kernels_linear PUBLIC chonkengine_core CUDA::cudart CUDA::cuda_driver CUDA::cublasLt)

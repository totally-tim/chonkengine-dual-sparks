include(${PROJECT_SOURCE_DIR}/blood/host_accel/blood_host.cmake)

add_library(chonkengine_kernels_head STATIC
  argmax.cu
  embed_gather.cu
  mtp_round.cu
  sampling.cu
  speculative_round.cu
  tp2_topk_sample.cu
)
chonkengine_cuda_target(chonkengine_kernels_head)
chonkengine_internal_includes(chonkengine_kernels_head)
target_link_libraries(chonkengine_kernels_head PUBLIC chonkengine_core chonkengine_blood_host)

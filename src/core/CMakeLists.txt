add_library(chonkengine_core STATIC
  arena.cu
  decode_graph.cpp
  device.cu
  dtype.cpp
  host_memory.cpp
  safetensors.cpp
  tensor.cpp
)
chonkengine_cuda_target(chonkengine_core)
chonkengine_internal_includes(chonkengine_core)
target_include_directories(chonkengine_core PUBLIC ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(chonkengine_core PUBLIC CUDA::cudart Threads::Threads chonkengine::json spdlog::spdlog)
